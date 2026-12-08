import os
import sys
import json
import argparse
from argparse import Namespace
from typing import Any, Optional, Union
from collections import OrderedDict

import random

import numpy as np

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from peft import LoraConfig, get_peft_model, PeftModel

from utils.dist_utils import print0
from utils.train_utils import find_text_targets
from model.latents_model import LatentsWrapperGemma4
from model.gridded_model import GriddedWrapperGemma4
from dataset.mcq_dataset import MCQDataset
from dataset.gen_dataset import GenDataset
from dataset.llm_judge_dataset import LLMJudgeDataset
from dataset.collator import Collator, CollatorJudge, CollatorTFTest
from dataset.tf_test_dataset import TFForecastTestDataset


def parse_command_line() -> Namespace:
    parser = argparse.ArgumentParser()
    
    # Misc
    parser.add_argument('--schema_path_mcq', help='Path to directory containing the processed MCQ or Regression schemas with their statistics.', 
                        type=str, default='./data/mcq_strict.db')
    parser.add_argument('--schema_path_gen', help='Path to directory containing the processed MCQ or Regression schemas with their statistics.', 
                            type=str, default='./data/schemas_gen.db')
    parser.add_argument('--latents_data_path', help='Path to directory containing the Aurora latents gzip.npy files.', 
                        type=str, default='./data/latents.db') 
    parser.add_argument('--gridded_data_path', help='Path to directory containing the npy gridded data.', 
                        type=str, default='./data/gridded.db')
    parser.add_argument('--stats_data_path', help='Path to directory containing the json statistics.', 
                        type=str, default='./data/statistics.db') 
    parser.add_argument('--output_path', help='Output directory for results.', type=str, required=True)
    parser.add_argument('--model_id', help='Hugging Face model ID', type=str, default="google/gemma-4-E4B-it") 
    parser.add_argument('--task', type=str, choices=['mcq', 'gen', 'mcq_tf'], default='mcq',
                        help='Weather text generation, answer multiple choice questions or regression in training.')
    parser.add_argument('--config', help='Type of the data to use', type=str, 
                        default='latents_ft', choices=['no_weather_0',
                                                       'no_weather_ft',
                                                       'statistics_0', 
                                                       'statistics_ft', 
                                                       'gridded_ft', 
                                                       'latents_ft'])
    parser.add_argument('--gen_strategy', help='Type of the generation strategy', type=str, default='random', choices=['temperature', 'pressure', 'wind', 'humidity', 'random', 'full'])

    # Training
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--base_lr", type=float, default=5e-5)
    parser.add_argument("--projector_lr", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--max_seq_len", type=int, default=4096)
    parser.add_argument('--bsize_per_gpu', help='Batch size per GPU.', type=int, default=2)
    parser.add_argument('--bsize_per_gpu_eval', help='Batch size for evaluation.', type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--patience", type=int, default=1000000)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--validate_every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument('--num_workers', help='Number of data loader workers.', type=int, default=4)
    parser.add_argument("--grad_checkpointing", action="store_true", help="enable gradient checkpointing")
    
    # LoRA
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    
    # W&B
    parser.add_argument("--use_wandb", action="store_true", help="enable wandb logging (main rank only)")
    parser.add_argument("--wandb_project", type=str, default="ft-gemma3-lora")
    
    # Evaluation
    parser.add_argument('--responses_path', help='File path of the predictions to be used for LLM-as-a-Judge evaluation.', 
                        type=str, default='')
    parser.add_argument("--ddp_judge", action="store_true", help='Score the generated forecasts in --responses_path with the LLM-as-a-Judge model (--model_judge).')
    parser.add_argument('--model_judge', help='Hugging Face model ID', type=str, default="google/gemma-4-31B-it") 
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--use_cpu", action="store_true", help="Force CPU usage even if CUDA is available (useful for debugging).")
    parser.add_argument("--check_answers", action="store_true", help="Check answers for evaluation.")
    parser.add_argument('--backend', help='Backend for distributed training.', type=str, default='nccl', choices=['nccl', 'gloo'])
    parser.add_argument('--train_range', help='Year range for training split, e.g., 2007-2020.', type=str, default='all')
    parser.add_argument('--tf_forecast_csv', help='Path to a CSV (fname, forecast-json) of forecast statements to evaluate with the mcq_tf model. Triggers True/False CSV evaluation.', type=str, default="")
    parser.add_argument('--adapter_path', help='Path to directory containing the LoRA adapter weights.', type=str, default="") 
    
    args = parser.parse_args()

    if not args.ddp_judge:  # the LLM judge uses neither --config nor --adapter_path
        _check_adapter_args(parser, args)

    if "_0" in args.config:
        args.evaluate = True  # If using a frozen model, we only evaluate

    return args


def _check_adapter_args(parser: argparse.ArgumentParser, args: Namespace) -> None:
    """Stop early when --config and --adapter_path do not fit together, instead of
    evaluating a model whose LoRA adapters / projector were never trained."""
    eval_only = args.evaluate or bool(args.tf_forecast_csv)
    if args.config.endswith("_ft") and eval_only and not args.adapter_path:
        parser.error(f"--config {args.config} is evaluated with trained weights, so --adapter_path is required "
                     f"(without it the LoRA adapters, and the projector if the config has one, are untrained and the scores are meaningless). "
                     f"For a zero-shot evaluation use --config no_weather_0 or statistics_0.")
    if args.config.endswith("_0") and args.adapter_path:
        parser.error(f"--config {args.config} is a zero-shot configuration and does not use --adapter_path. "
                     f"To evaluate trained weights, pass the --config they were trained with "
                     f"(no_weather_ft, statistics_ft, gridded_ft or latents_ft).")
    if args.adapter_path and not os.path.isfile(args.adapter_path):
        parser.error(f"--adapter_path not found: {args.adapter_path}")


def bf16_supported() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def get_autocast_dtype() -> torch.dtype:
    return torch.bfloat16 if bf16_supported() else torch.float16


def set_seed(seed: int):    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    
@torch.inference_mode()
def save_model(model: torch.nn.Module, file_path: str):
    sd: dict[str, torch.Tensor] = model.state_dict()
    subset = OrderedDict((name, sd[name].cpu()) for name, param in model.named_parameters() if param.requires_grad)
    torch.save(subset, file_path)
    
    
def _guess_config_from_checkpoint(keys: set[str]) -> str:
    if any("latents_encoder" in k for k in keys):
        return "latents_ft"
    if any("gridded_encoder" in k for k in keys):
        return "gridded_ft"
    return "no_weather_ft or statistics_ft"


def load_model(model: PeftModel, adapters_path: str):
    """Load the trainable weights saved by `save_model`.

    The checkpoint holds only the trainable parameters, so the load itself is
    non-strict, but every checkpoint tensor must match a model parameter (name and
    shape) and every trainable parameter must be in the checkpoint. Otherwise a
    checkpoint loaded with the wrong --config or LoRA settings would be partly or
    completely skipped without any error.
    """
    device = next(model.parameters()).device
    state_dict = torch.load(adapters_path, map_location=device)

    model_sd = model.state_dict()
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    unexpected = sorted(set(state_dict) - set(model_sd))
    missing = sorted(trainable - set(state_dict))
    mismatched = sorted(k for k in state_dict
                        if k in model_sd and tuple(state_dict[k].shape) != tuple(model_sd[k].shape))

    if unexpected or missing or mismatched:
        def _fmt(keys: list[str]) -> str:
            return ", ".join(keys[:3]) + (f", ... ({len(keys)} in total)" if len(keys) > 3 else "")
        details = []
        if unexpected:
            details.append(f"checkpoint weights not in the model: {_fmt(unexpected)}")
        if missing:
            details.append(f"trainable model weights not in the checkpoint: {_fmt(missing)}")
        if mismatched:
            details.append(f"weights with a different shape (check --lora_r): {_fmt(mismatched)}")
        raise ValueError(
            f"Checkpoint '{adapters_path}' does not match the model built for these arguments. "
            f"It looks like a '{_guess_config_from_checkpoint(set(state_dict))}' checkpoint; pass the "
            f"--config, --lora_r and --lora_alpha it was trained with.\n  - " + "\n  - ".join(details))

    model.load_state_dict(state_dict, strict=False)


def set_logger(args: Namespace):
    os.makedirs(args.output_path, exist_ok=True)  
    Logger(file_name=os.path.join(args.output_path, 'log.txt'), file_mode='a', should_flush=True)


def add_aurora_special_tokens(tokenizer: PreTrainedTokenizerBase):
    special_tokens = {"additional_special_tokens": ["<PH>"]}
    num_added = tokenizer.add_special_tokens(special_tokens)
    print0(f"Added {num_added} special tokens!")
        
    
def get_hf_model_tokenizer(args: Namespace, 
                           hf_token: str, 
                           device: torch.device) -> Optional[tuple[torch.nn.Module | PeftModel, PreTrainedTokenizerBase]]:

    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(args.model_judge if args.ddp_judge else args.model_id, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
            args.model_judge if args.ddp_judge else args.model_id,
            token=hf_token,
            attn_implementation="sdpa",
            quantization_config=None,
            low_cpu_mem_usage=True,
            dtype=get_autocast_dtype() if not args.use_cpu else torch.float32, 
            device_map={"": device} if not args.use_cpu else None,
    )
    
    args.num_layers = model.config.text_config.num_hidden_layers
    if hasattr(model, 'gradient_checkpointing_enable') and args.grad_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        print0("✓ Gradient checkpointing enabled")
        
    print0(f"Tokenizer's length: {len(tokenizer)} | Model's token embeddings shape: {model.get_input_embeddings().weight.shape}")

    # The LLM judge is a plain frozen text model: no weather wrapper, no LoRA, no adapter weights.
    if args.ddp_judge:
        tokenizer.padding_side = "left"
        return model, tokenizer

    use_wrapper = args.config in ['latents_ft', 'gridded_ft']
    if use_wrapper:
        add_aurora_special_tokens(tokenizer)
        wrapper_class = LatentsWrapperGemma4 if args.config == 'latents_ft' else GriddedWrapperGemma4
        model = wrapper_class(model, tokenizer).to(device)
        
    if 'ft' in args.config:        
        text_only_targets = find_text_targets(model, use_wrapper)
        
        # LoRA config
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=text_only_targets,
            use_rslora=False,
        )
        model: PeftModel = get_peft_model(model, lora_cfg)
    
        # Sanity check: ensure no 'vision_tower' or 'multi_modal_projector' got LoRA params
        prefix = "base_model." if use_wrapper else ""
        bad = [n for n, p in model.named_parameters()
            if "lora_" in n and prefix + "model.language_model." not in n]
        assert not bad, f"Unexpected LoRA params outside language_model: {bad}"
        
    if use_wrapper:
        list_params = ["latents_encoder", "gridded_encoder"]
        list_params.append("lora_")    
        for name, param in model.named_parameters():
            param.requires_grad = any(p in name for p in list_params)
        
    if args.adapter_path and 'ft' in args.config:
        load_model(model, args.adapter_path)
        print0("Model weights loaded from", args.adapter_path)
        # Merge LoRA weights into base model
        if args.evaluate:
            model = model.merge_and_unload()
            print0("Model weights merged into base model!")
    
    tokenizer.padding_side = "left" if args.evaluate else "right"
    
    return model, tokenizer


def get_dataloader(args: Namespace, 
                   tokenizer: PreTrainedTokenizerBase, 
                   split: str = "train", 
                   rank: int = 0, 
                   world_size: int = 1,
                   llm_judge: bool = False,
                   use_val_loss: bool = True) -> DataLoader | tuple[DataLoader, DistributedSampler]:
    if llm_judge:
        dataset = LLMJudgeDataset(responses_path=args.responses_path)
        sampler = DistributedSampler(dataset, 
                                        num_replicas=world_size, 
                                        rank=rank, 
                                        shuffle=False) if world_size > 1 else None
        
        custom_collator_judge = CollatorJudge(tokenizer, args.max_seq_len)
        
        data_loader = DataLoader(
            dataset,
            batch_size=args.bsize_per_gpu,
            shuffle=False,
            sampler=sampler,
            collate_fn=custom_collator_judge,
            num_workers=args.num_workers,
            pin_memory=False,  # Set to False to avoid potential issues with large tensors and shared memory
            drop_last=False,
        )            
            
        return data_loader
    
    assert tokenizer is not None, "Tokenizer must be provided"   
    if 'mcq' in args.task:
        dataset = MCQDataset(mcq_schema_path=args.schema_path_mcq, 
                             config=args.config, 
                             latents_data_path=args.latents_data_path,
                             gridded_data_path=args.gridded_data_path,
                             stats_data_path=args.stats_data_path,
                             split=split,
                             train_range=args.train_range)
    else:
        dataset = GenDataset(schema_path=args.schema_path_gen, 
                             config=args.config,
                             latents_data_path=args.latents_data_path,
                             gridded_data_path=args.gridded_data_path,
                             stats_data_path=args.stats_data_path,
                             split=split,
                             use_val_loss=use_val_loss)
    
    is_training_flag = (split == "train") or (use_val_loss and split in ["val", "test_time", "test_region"] and args.task == 'gen') 
    custom_collator = Collator(task=args.task,
                               config=args.config,
                               tokenizer=tokenizer, 
                               max_length=args.max_seq_len, 
                               is_training=is_training_flag,
                               seed=args.seed,
                               gen_strategy=args.gen_strategy,
                               )

    sampler = DistributedSampler(dataset, 
                                 num_replicas=world_size, 
                                 rank=rank, 
                                 shuffle=(split == "train")) if world_size > 1 else None
    
    data_loader = DataLoader(
        dataset,
        batch_size=args.bsize_per_gpu if split == "train" else args.bsize_per_gpu_eval,
        shuffle=(sampler is None) and (split == "train"),
        sampler=sampler,
        collate_fn=custom_collator,
        num_workers=args.num_workers,
        pin_memory=False,  # Set to False to avoid potential issues with large tensors and shared memory
        drop_last=(split == "train"),
    )
    
    if split == "train":
        return data_loader, sampler
    
    return data_loader


def get_tf_test_dataloader(args: Namespace,
                           tokenizer: PreTrainedTokenizerBase,
                           csv_path: str,
                           rank: int = 0,
                           world_size: int = 1) -> DataLoader:
    """Build a DataLoader that feeds forecast statements from a CSV through the
    test-time True/False collator (``mcq_tf`` task)."""
    assert tokenizer is not None, "Tokenizer must be provided"
    dataset = TFForecastTestDataset(csv_path=csv_path,
                                    config=args.config,
                                    latents_data_path=args.latents_data_path,
                                    gridded_data_path=args.gridded_data_path,
                                    stats_data_path=args.stats_data_path)

    custom_collator = CollatorTFTest(config=args.config,
                                     tokenizer=tokenizer,
                                     max_length=args.max_seq_len)

    sampler = DistributedSampler(dataset,
                                 num_replicas=world_size,
                                 rank=rank,
                                 shuffle=False) if world_size > 1 else None

    data_loader = DataLoader(
        dataset,
        batch_size=args.bsize_per_gpu,
        shuffle=False,
        sampler=sampler,
        collate_fn=custom_collator,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False,
    )
    return data_loader


def get_metric_str(val_metric: float | dict[str, float],
                   task: str = "mcq", 
                   use_neg_value: bool = True) -> str:
    if "mcq" in task:
        return f"acc={100*val_metric:.2f}%"
    else:
        return f"loss={-val_metric if use_neg_value else val_metric:.4f}"
    

def get_dict_wb(val_metric: float | dict[str, float],
                task: str = "mcq", 
                key_suffix: str = "", 
                use_neg_value: bool = True) -> dict[str, float]:
    if "mcq" in task:
        dict_wb = {f"{key_suffix} MCQ Accuracy": 100 * val_metric}  
    else:
        dict_wb = {f"{key_suffix} loss": -val_metric if use_neg_value else val_metric}
    return dict_wb
    
    
def save_to_json(data: dict, path: str):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        
        
def print_pred_answers(dict_pred_answer: list[dict[str, str]], print_first_n: int = 5):  
    for pred, gt in zip(dict_pred_answer["predictions"][:print_first_n], dict_pred_answer["ground_truths"][:print_first_n]):
        print("\nPRED:", pred)
        print("ANSWER:", gt)
    print()


def print_gpu_memory(device: torch.device):
    if torch.cuda.is_available() and device.type == "cuda":
        allocated = torch.cuda.memory_allocated(device.index) / 1024**3
        reserved = torch.cuda.memory_reserved(device.index) / 1024**3
        print(f"GPU {device}: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")
            
            
class Logger(object):
    """Redirect stderr to stdout, optionally print stdout to a file, and optionally force flushing on both stdout and the file."""

    def __init__(self, file_name: Optional[str] = None, file_mode: str = "w", should_flush: bool = True):
        self.file = None

        if file_name is not None:
            self.file = open(file_name, file_mode)

        self.should_flush = should_flush
        self.stdout = sys.stdout
        self.stderr = sys.stderr

        sys.stdout = self
        
    def __enter__(self) -> "Logger":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def write(self, text: Union[str, bytes]) -> None:
        """Write text to stdout (and a file) and optionally flush."""
        if isinstance(text, bytes):
            text = text.decode()
        if len(text) == 0: # workaround for a bug in VSCode debugger: sys.stdout.write(''); sys.stdout.flush() => crash
            return

        if self.file is not None:
            self.file.write(text)

        self.stdout.write(text)

        if self.should_flush:
            self.flush()

    def flush(self) -> None:
        """Flush written text to both stdout and a file, if open."""
        if self.file is not None:
            self.file.flush()

        self.stdout.flush()
        
    def isatty(self) -> bool:
        """Return whether this is an interactive terminal."""
        return self.stdout.isatty()

    def close(self) -> None:
        """Flush, close possible files, and remove stdout/stderr mirroring."""
        self.flush()

        # if using multiple loggers, prevent closing in wrong order
        if sys.stdout is self:
            sys.stdout = self.stdout
        if sys.stderr is self:
            sys.stderr = self.stderr

        if self.file is not None:
            self.file.close()
            self.file = None
