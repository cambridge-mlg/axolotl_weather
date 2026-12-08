import logging
# Silence httpx warnings about connection pooling, which can be verbose in distributed settings, mostly for transformers.
loggers = ["httpx", "urllib3", "transformers", "huggingface_hub"]
for log_name in loggers:
    logging.getLogger(log_name).setLevel(logging.ERROR)

import os
import socket
import time
import math
from argparse import Namespace

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from transformers import get_cosine_schedule_with_warmup

from peft import PeftModel

from utils.train_utils import (print_trainable_parameters, maybe_init_wandb, get_optimizer)
from utils.dist_utils import (setup_ddp, print0, cleanup_ddp, get_rank,
                              get_world_size, is_main_process, ddp_sync)
from utils.misc import (set_seed, get_hf_model_tokenizer, set_logger, print_pred_answers,
                        get_dataloader, get_metric_str, save_to_json, get_dict_wb,
                        get_autocast_dtype, save_model, print_gpu_memory, load_model)
from utils.eval_utils import validate_ddp


def train(args: Namespace):
    # DDP setup    
    device, device_id = setup_ddp(args.backend)
    rank = get_rank()
    world_size = get_world_size()
    
    # Reproducibility
    set_seed(args.seed + rank)
    
    # Set Logger
    if is_main_process():
        set_logger(args)
    print0(args)
    print0(f"Hostname: {socket.gethostname()}")
    print0(f"SLURM node: {os.environ.get('SLURMD_NODENAME', 'Not running under SLURM')}")
    print0(f"Start date and time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")
    
    # Base model (optionally quantized)
    model, tokenizer = get_hf_model_tokenizer(args, os.getenv("HF_TOKEN"), device)
    model.train()
    print_gpu_memory(device)

    # Data
    train_loader, train_sampler = get_dataloader(args, tokenizer, split="train", rank=rank, world_size=world_size)
    val_loader = get_dataloader(args, tokenizer, split="val", rank=rank, world_size=world_size)
    
    if args.task == 'gen':
        val_loader_gen = get_dataloader(args, 
                                        tokenizer, 
                                        split="val", 
                                        rank=rank, 
                                        world_size=world_size, 
                                        use_val_loss=False)
    
    # Optimizer
    optimizer = get_optimizer(model, args)
    num_batches = len(train_loader)
    remainder = num_batches % args.grad_accum_steps
    updates_per_epoch = math.ceil(num_batches / args.grad_accum_steps)
    total_updates = updates_per_epoch * args.epochs
    warmup_updates = max(1, int(total_updates * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, 
                                                num_warmup_steps=warmup_updates, 
                                                num_training_steps=int(1.5 * total_updates))
    
    # W&B init (main process only)
    wb = maybe_init_wandb(args, world_size, len(tokenizer), total_updates)
    print_trainable_parameters(model, optimizer)
    print0(f"Train: {len(train_loader.dataset)} samples | Val: {len(val_loader.dataset)} samples")
    if args.task == 'gen':
        print0(f"Gen Val: {len(val_loader_gen.dataset)} samples")
    
    # DDP
    model = DistributedDataParallel(model, 
                                    device_ids=[device.index],
                                    find_unused_parameters=False,
                                    gradient_as_bucket_view=True) if world_size > 1 and device.type == "cuda" else model

    amp_enabled = device.type == "cuda"
    amp_dtype = get_autocast_dtype()
    use_grad_scaler = amp_enabled and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler(enabled=use_grad_scaler)
    print0(f"Using AMP: {amp_enabled} | autocast dtype: {amp_dtype} | GradScaler enabled: {scaler.is_enabled()}")

    eff_bsz = args.bsize_per_gpu * args.grad_accum_steps * world_size
    print0(f"World size: {world_size} | effective batch size: {eff_bsz}")
    print0(f"Total updates: {total_updates} (warmup: {warmup_updates}) | num_batches: {num_batches} | remainder: {remainder} | updates_per_epoch: {updates_per_epoch}")
    
    if is_main_process():
        ckpt_dir = os.path.join(args.output_path, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        
        if wb:         
            wb.config.update(
                {"effective_batch_size": eff_bsz, "warmup_updates": warmup_updates}, allow_val_change=True
            )
            
            
    if args.task == "gen":
        torch.cuda.empty_cache()
        dict_pred_answer, _ = validate_ddp(model, 
                                           tokenizer, 
                                           val_loader_gen, 
                                           args.task, 
                                           gather_outputs=True)
        torch.cuda.empty_cache()
        if is_main_process():
            if args.task == "gen":
                print_pred_answers(dict_pred_answer)

    global_step = 0            # counts optimizer updates
    should_stop = False        # collective flag to break outer loop (all ranks)
    use_projector = args.config in ['latents_ft', 'gridded_ft']

    best_val_metric = float("-inf")
    patience_counter = 0
    # Same name-based split as get_parameter_groups in utils/train_utils.py
    projector_params = [p for n, p in model.named_parameters()
                        if p.requires_grad and ("latents_encoder" in n or "gridded_encoder" in n)]
    lora_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and "lora_" in n and not ("latents_encoder" in n or "gridded_encoder" in n)]
    
    stop_state = torch.zeros(2, device=device, dtype=torch.int64)
    stats = torch.empty(2, device=device, dtype=torch.float32)

    optimizer.zero_grad(set_to_none=True)
    
    for epoch_idx in range(args.epochs):               
        if train_sampler is not None:
            train_sampler.set_epoch(epoch_idx)
            
        model.train()
        
        window_loss = torch.zeros((), device=device, dtype=torch.float32)
        window_updates = 0
        interval_start = time.perf_counter()
        
        # Iterate over one full pass
        for step_in_epoch, batch in enumerate(train_loader, start=1):
            is_last_batch = step_in_epoch == num_batches
            is_update_step = step_in_epoch % args.grad_accum_steps == 0 or is_last_batch

            # Correct divisor for a final partial window.
            in_partial_final_window = remainder != 0 and step_in_epoch > num_batches - remainder
            loss_divisor = remainder if in_partial_final_window else args.grad_accum_steps
        
            processed_batch: dict[str, torch.Tensor] = batch[0]
            inputs = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) 
                           else v for k, v in processed_batch.items()}

            with ddp_sync(model, should_sync=is_update_step):
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                    outputs = model(**inputs, use_cache=False)
                    scaled_loss = outputs.loss / loss_divisor

                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                    
            # GPU-side accumulation; no per-microbatch .item().
            window_loss.add_(scaled_loss.detach().float())
            
            if not is_update_step:
                continue
            
            if scaler.is_enabled():
                scaler.unscale_(optimizer)

            grad_norm_lora = torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
            grad_norm_projector = torch.nn.utils.clip_grad_norm_(projector_params, max_norm=1.0) if use_projector else None
            
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
                
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            
            global_step += 1
            window_updates += 1
                        
            if global_step % args.log_every == 0:
                stats[0].copy_(window_loss)
                stats[1].fill_(window_updates)

                if world_size > 1:
                    dist.all_reduce(
                        stats,
                        op=dist.ReduceOp.SUM,
                    )

                if is_main_process():
                    avg_loss = (stats[0] / stats[1].clamp_min(1.0)).item()
                    grad_norm_lora_val = grad_norm_lora.item()
                    grad_norm_projector_val = grad_norm_projector.item() if use_projector else None
                    
                    elapsed = (
                        time.perf_counter()
                        - interval_start
                    )
                    lr_projector = f"| lr projector {scheduler.get_last_lr()[0]:.3e} " if use_projector else ''
                    gn_projector = f"| grad_norm projector {grad_norm_projector_val:.4f} " if use_projector else ''
                    print(
                        f"[epoch {epoch_idx + 1}] "
                        f"step {global_step}/{total_updates} "
                        f"| loss {avg_loss:.4f} "
                        f"| grad_norm LoRA {grad_norm_lora_val:.4f} {gn_projector}"
                        f"| lr LoRA {scheduler.get_last_lr()[-1]:.3e} {lr_projector}"
                        f"| {elapsed:.1f}s"
                    )

                    if wb:
                        wb.log(
                            {
                                "train/loss": avg_loss,
                                "lr": scheduler.get_last_lr()[-1],
                                "epoch": epoch_idx + 1,
                                "time/interval_s": elapsed,
                                "train/grad_norm_lora": grad_norm_lora_val,
                                **({"train/grad_norm_projector": grad_norm_projector_val} if use_projector else {}),
                            },
                            step=global_step,
                        )

                window_loss.zero_()
                window_updates = 0
                interval_start = time.perf_counter()
                
            if global_step % args.validate_every == 0:
                torch.cuda.empty_cache()
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                    dict_pred_answer, val_metric = validate_ddp(model, tokenizer, val_loader, args.task)
                    if args.task == "gen":
                        dict_pred_answer, _ = validate_ddp(model, tokenizer, val_loader_gen, args.task, gather_outputs=True)
                torch.cuda.empty_cache()
                
                if args.task== "gen":                        
                    val_metric = -val_metric

                if is_main_process():
                    metric_str = f"Val {get_metric_str(val_metric, args.task)}"
                    print(f"[epoch {epoch_idx+1}] step {global_step}/{total_updates} | {metric_str}")
                    if args.task == "gen":
                        print_pred_answers(dict_pred_answer)
                    if wb:
                        dict_wab = get_dict_wb(val_metric, args.task, key_suffix="Validation")
                        dict_wab["epoch"] = epoch_idx + 1
                        wb.log(dict_wab, step=global_step)

                    peft_wrapped: PeftModel = model.module if isinstance(model, DistributedDataParallel) else model
                    print(f"Model saved at 'checkpoints/lora_last.pt' at step {global_step}")
                    save_model(peft_wrapped, os.path.join(ckpt_dir, f"lora_last.pt"))
                    
                    if isinstance(val_metric, dict):
                        val_metric = -val_metric["overall"]
                    
                    improved = val_metric > best_val_metric
                    if improved:
                        best_val_metric = val_metric
                        patience_counter = 0
                        metric_str = get_metric_str(val_metric, args.task)
                        print(f"New best validation {metric_str} at step {global_step}")
                        print(f"Model saved at 'checkpoints/lora_best.pt' at step {global_step}")
                        save_model(peft_wrapped, os.path.join(ckpt_dir, f"lora_best.pt"))
                    else:
                        patience_counter += 1
                        print(f"[epoch {epoch_idx+1}] step {global_step}/{total_updates} | {metric_str} | Patience {patience_counter}/{args.patience}")
                    
                    should_stop = patience_counter >= args.patience
                    
                    stop_state[0] = patience_counter
                    stop_state[1] = int(should_stop)
                    

                if world_size > 1:
                    dist.broadcast(stop_state, src=0)

                patience_counter = int(stop_state[0].item())
                should_stop = bool(stop_state[1].item())

                interval_start = time.perf_counter()
                
                if should_stop:
                    break
        
        if should_stop:
            print0(f"-------- Early stopping at step {global_step} (epoch {epoch_idx+1}) --------")
            break
        
        print_gpu_memory(device)
        print0(f"----- Completed epoch {epoch_idx+1} -----")
        
        
    del train_loader, val_loader

    # Test-split evaluation after training is only defined for the MCQ-style tasks (mcq, mcq_tf).
    # Generation models are evaluated separately with --evaluate (see README).
    run_test_eval = 'mcq' in args.task

    if run_test_eval:
        print0(f"\n-------- Evaluate model on the test dataset --------")
        test_loader_time = get_dataloader(args,
                                            tokenizer, 
                                            split="test_time", 
                                            rank=rank, 
                                            world_size=world_size)
        test_loader_region = get_dataloader(args, 
                                            tokenizer, 
                                            split="test_region", 
                                            rank=rank, 
                                            world_size=world_size)
    
        print0(f"[time] Test: {len(test_loader_time.dataset)} samples")
        print0(f"[region] Test: {len(test_loader_region.dataset)} samples")
        torch.cuda.empty_cache()
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            _, test_metric_time = validate_ddp(model, tokenizer, test_loader_time, args.task)
            _, test_metric_region = validate_ddp(model, tokenizer, test_loader_region, args.task)
                
        print0(f"[time] Test {get_metric_str(test_metric_time, args.task, use_neg_value=False)}")
        print0(f"[region] Test {get_metric_str(test_metric_region, args.task, use_neg_value=False)}")

    if is_main_process():
        if wb and run_test_eval:
            dict_wab = get_dict_wb(test_metric_time, args.task, key_suffix="Test-time", use_neg_value=False)
            wb.log(dict_wab)
            dict_wab = get_dict_wb(test_metric_region, args.task, key_suffix="Test-region", use_neg_value=False)
            wb.log(dict_wab)
            
        peft_wrapped: PeftModel = model.module if isinstance(model, DistributedDataParallel) else model
        print(f"Model saved at 'checkpoints/lora_last.pt' at step {global_step}.")
        save_model(peft_wrapped, os.path.join(ckpt_dir, f"lora_last.pt"))
            
    # load best model
    ckpt_dir = os.path.join(args.output_path, "checkpoints")  # define for all ranks
    best_ckpt_path = os.path.join(ckpt_dir, "lora_best.pt")

    if not run_test_eval:
        print0(f"Skipping test evaluation for task '{args.task}'; run with --evaluate to generate test predictions")
    elif os.path.exists(best_ckpt_path):
        print0(f"Loading best model from '{best_ckpt_path}'")
        peft_wrapped: PeftModel = model.module if isinstance(model, DistributedDataParallel) else model
        load_model(peft_wrapped, best_ckpt_path)
        
        if world_size > 1:
            dist.barrier()
        
        torch.cuda.empty_cache()
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
            _, test_metric_time = validate_ddp(model, tokenizer, test_loader_time, args.task)
            _, test_metric_region = validate_ddp(model, tokenizer, test_loader_region, args.task)

        print0(f"[time] Test {get_metric_str(test_metric_time, args.task, use_neg_value=False)}")
        print0(f"[region] Test {get_metric_str(test_metric_region, args.task, use_neg_value=False)}")
        
        if is_main_process():
            if wb:
                dict_wab = get_dict_wb(test_metric_time, args.task, key_suffix="Best-Test-time", use_neg_value=False)
                wb.log(dict_wab)
                dict_wab = get_dict_wb(test_metric_region, args.task, key_suffix="Best-Test-region", use_neg_value=False)
                wb.log(dict_wab)
    else:
        print0(f"Best checkpoint not found at '{best_ckpt_path}', skipping best model evaluation")
            
    
    if wb is not None:
        try:
            wb.finish(quiet=True)
        except Exception as e:
            print0(f"wb.finish failed: {e}")

    print0(f"End date and time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")
    cleanup_ddp(device_id)
