import os
from pathlib import Path
from argparse import Namespace
import time

import torch

import wandb

from utils.dist_utils import (setup_ddp, print0, cleanup_ddp, get_rank, 
                              get_world_size, is_main_process)
from utils.misc import (set_seed, get_hf_model_tokenizer, set_logger, save_to_json,
                        get_autocast_dtype, get_dataloader, get_metric_str, get_dict_wb,
                        get_tf_test_dataloader)
from utils.eval_utils import extract_scores, print_stats, validate_ddp
 

def run_eval(args: Namespace):   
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
    print0(f"Start date and time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")
    
    # Initialize wandb only on main process
    if is_main_process() and args.use_wandb:
        # Set wandb directory - you can change this path     
        wandb.init(
            project="vlm_weather_eval", 
            config=vars(args),
            mode="online",  # Use offline mode if no API key
        )

    # Load model and tokenizer
    model, tokenizer = get_hf_model_tokenizer(args, os.getenv("HF_TOKEN"), device)
    str_cpu_gpu = "CPU" if args.use_cpu else f"{world_size} GPU(s)"
    print0(f"Judge Model {args.model_judge} loaded on {str_cpu_gpu} with dtype {model.dtype if hasattr(model, 'dtype') else 'mixed'}")
    
    amp_enabled = device.type == "cuda"
    amp_dtype = get_autocast_dtype()
    print0(f"Using AMP: {amp_enabled} | autocast dtype: {amp_dtype}")
    
    # Load test datasets   
    if 'mcq' in args.task:  
        test_loader_time = get_dataloader(args, tokenizer, split="test_time", rank=rank, world_size=world_size)
        test_loader_region = get_dataloader(args, tokenizer, split="test_region", rank=rank, world_size=world_size)
        print0(f"[time] Test: {len(test_loader_time.dataset)} samples")
        print0(f"[region] Test: {len(test_loader_region.dataset)} samples")
    
    elif args.task == 'gen':
        test_loader_time_gen = get_dataloader(args, 
                                              tokenizer, 
                                              split="test_time", 
                                              rank=rank, 
                                              world_size=world_size, 
                                              use_val_loss=False)
        
        test_loader_region_gen = get_dataloader(args, 
                                                tokenizer, 
                                                split="test_region", 
                                                rank=rank, 
                                                world_size=world_size, 
                                                use_val_loss=False)
    
        print0(f"[time-gen] Test: {len(test_loader_time_gen.dataset)} samples")
        print0(f"[region-gen] Test: {len(test_loader_region_gen.dataset)} samples")
            
    eff_bsz = args.bsize_per_gpu * world_size
    print0(f"World size: {world_size} | autocast dtype: {get_autocast_dtype()} | effective batch size: {eff_bsz}")
     
    # Run validation
    with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
        if 'mcq' in args.task:
            dict_pred_answer_time, val_metric_time = validate_ddp(model, tokenizer, test_loader_time, args.task, args.check_answers and not args.task == "gen")
            dict_pred_answer_region, val_metric_region = validate_ddp(model, tokenizer, test_loader_region, args.task, args.check_answers and not args.task == "gen")

        elif args.task == "gen":
            dict_pred_answer_time, _ = validate_ddp(model, tokenizer, test_loader_time_gen, args.task, gather_outputs=True)
            dict_pred_answer_region, _ = validate_ddp(model, tokenizer, test_loader_region_gen, args.task, gather_outputs=True)
    
    # Log results only on main process
    if is_main_process():
        if args.task == "gen":
            for split, dict_pred_answer in zip(["time", "region"], [dict_pred_answer_time, dict_pred_answer_region]):
                file_path = os.path.join(args.output_path, f"test_gen_{split}_pred_answer.json")
                save_to_json(dict_pred_answer, file_path)
                print(f"Test [{split}] predictions saved at '{file_path}'")    
        else:
            print(f"[time] Test {get_metric_str(val_metric_time, args.task, use_neg_value=False)}")
            print(f"[region] Test {get_metric_str(val_metric_region, args.task, use_neg_value=False)}")
            
        if wandb.run:
            if 'mcq' in args.task:  # gen has no scalar test metric here
                dict_wab = get_dict_wb(val_metric_time, args.task, key_suffix="Test-time", use_neg_value=False)
                wandb.log(dict_wab)
                dict_wab = get_dict_wb(val_metric_region, args.task, key_suffix="Test-region", use_neg_value=False)
                wandb.log(dict_wab)
            wandb.finish()
    
    print0(f"End date and time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")
    # Clean up distributed process group
    cleanup_ddp(device_id)
    
    
def run_eval_tf_csv(args: Namespace):
    """Evaluate a trained ``mcq_tf`` model on forecast statements read from a CSV.

    Every statement is labelled ground-truth ``True``, so the reported accuracy
    is the fraction of forecasts the model marks as True given the associated
    weather data. Per-statement predictions are saved to a JSON file.
    """
    device, device_id = setup_ddp(args.backend)
    rank = get_rank()
    world_size = get_world_size()
    
    # Reproducibility
    set_seed(args.seed + rank)
    
    # Set Logger
    if is_main_process():
        set_logger(args)
    print0(args)
    print0(f"Start date and time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")  
    
    if is_main_process() and args.use_wandb:
        wandb.init(project="vlm_weather_eval", config=vars(args), mode="online")

    # Load model and tokenizer
    model, tokenizer = get_hf_model_tokenizer(args, os.getenv("HF_TOKEN"), device)
    str_cpu_gpu = "CPU" if args.use_cpu else f"{world_size} GPU(s)"
    print0(f"Judge Model {args.model_judge} loaded on {str_cpu_gpu} with dtype {model.dtype if hasattr(model, 'dtype') else 'mixed'}")
    
    amp_enabled = device.type == "cuda"
    amp_dtype = get_autocast_dtype()
    print0(f"Using AMP: {amp_enabled} | autocast dtype: {amp_dtype}")

    test_loader = get_tf_test_dataloader(args, tokenizer, args.tf_forecast_csv, rank=rank, world_size=world_size)
    print0(f"[tf-csv] Test: {len(test_loader.dataset)} forecast statements from {args.tf_forecast_csv}")

    eff_bsz = args.bsize_per_gpu * world_size
    print0(f"World size: {world_size} | autocast dtype: {get_autocast_dtype()} | effective batch size: {eff_bsz}")

    # Run evaluation (gather per-statement outputs on rank 0)
    with torch.amp.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
        dict_pred, frac_true = validate_ddp(model, tokenizer, test_loader, "mcq_tf", gather_outputs=True)

    if is_main_process():
        print(f"[tf-csv] Fraction marked True: {100 * frac_true:.2f}%")

        flat = {"predictions": [], "ground_truths": [], "fnames": [], "prompts": []}
        for b in (dict_pred or []):
            for k in flat:
                flat[k].extend(b[k])

        print(f"Number of statements evaluated: {len(flat['fnames'])}")
        csv_stem = Path(args.tf_forecast_csv).stem
        json_dir = os.path.join(args.output_path, f"mcq_tf_csv_{csv_stem}_results.json")
        all_results = [
            {"fname": f, "prompt": p, "prediction": pred}
            for f, p, pred in zip(flat["fnames"], flat["prompts"], flat["predictions"])
        ]
        n_true = sum(r["prediction"] == "1" for r in all_results)
        save_to_json(
            {
                "fraction_true": frac_true,
                "num_true": n_true,
                "num_total": len(all_results),
                "results": all_results,
            },
            json_dir,
        )
        print(f"Saved results to {json_dir}")

        if wandb.run:
            wandb.log({"TF-CSV Fraction True": 100 * frac_true})
            wandb.finish()

    print0(f"End date and time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")
    cleanup_ddp(device_id)


def run_eval_llm_judge_ddp(args: Namespace):   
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
    print0(f"Start date and time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")

    # Load model and tokenizer
    model, tokenizer = get_hf_model_tokenizer(args, os.getenv("HF_TOKEN"), device)
    str_cpu_gpu = "CPU" if args.use_cpu else f"{world_size} GPU(s)"
    print0(f"Judge Model {args.model_judge} loaded on {str_cpu_gpu} with dtype {model.dtype if hasattr(model, 'dtype') else 'mixed'}")
    
    # Load test dataset      
    test_loader = get_dataloader(args, tokenizer, llm_judge=True, rank=rank, world_size=world_size)
    print0(f"Test: {len(test_loader.dataset)} samples")
    
    eff_bsz = args.bsize_per_gpu * world_size
    print0(f"World size: {world_size} | autocast dtype: {get_autocast_dtype()} | effective batch size: {eff_bsz}")
    
    # Run validation
    with torch.amp.autocast(device_type=device.type, enabled=True, dtype=get_autocast_dtype()):
        dict_pred_judge, _ = validate_ddp(model, tokenizer, test_loader, "gen", gather_outputs=True, llm_judge=True)
    
    # Verify each sample was evaluated exactly once
    if world_size > 1:
        samples_processed_time = len(test_loader.sampler)
        print(f"GPU {rank}: Processed {samples_processed_time} samples")
        
        # Gather sample counts from all GPUs
        samples_per_rank = torch.tensor([samples_processed_time], device=device, dtype=torch.long)
        all_sample_counts = [torch.zeros(1, device=device, dtype=torch.long) for _ in range(world_size)]
        torch.distributed.all_gather(all_sample_counts, samples_per_rank)
        
        if is_main_process():
            total_samples_processed = sum(s.item() for s in all_sample_counts)
            print(f"Total samples processed across all GPUs: {total_samples_processed}")
            print(f"Expected total samples: {len(test_loader.dataset)}")
            
            # When drop_last=False, DistributedSampler may pad the dataset with duplicate samples
            # to ensure each GPU gets an equal number of samples
            expected_with_padding = ((len(test_loader.dataset) + world_size - 1) // world_size) * world_size
            assert total_samples_processed == expected_with_padding, f"Sample count mismatch: processed {total_samples_processed}, expected {expected_with_padding} (with padding)"
            
            if total_samples_processed > len(test_loader.dataset):
                print(f"Note: {total_samples_processed - len(test_loader.dataset)} duplicate samples were added for even distribution across GPUs")
    
    # Log results only on main process
    if is_main_process():                          
        file_path = os.path.join(args.output_path, f"llm_judge_{args.model_judge.split('/')[-1]}_results.json")
        final_dict = {k: dict_pred_judge[k] for k in ["predictions", "prompts", "fnames"]}
        save_to_json(final_dict, file_path)
        print(f"Number of samples in dict_pred_judge:", len(final_dict["predictions"]))
        print(f"Test scores saved at '{file_path}'")      
        
        scores = extract_scores(file_path)
        print_stats(scores, f"LLM Judge Scores ({args.model_judge})")
    
    print0(f"End date and time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")
    # Clean up distributed process group
    cleanup_ddp(device_id)
    