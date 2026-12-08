import os
from argparse import Namespace
from datetime import datetime
import re
from typing import Optional
from dataclasses import dataclass

import torch

from peft import PeftModel

from utils.dist_utils import is_main_process


LORA_LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


@dataclass
class LRConfig:
    """Configuration for layer-wise learning rates."""
    base_lr: float = 2e-4              # Base learning rate for LoRA layers
    projector_lr: float = 1e-4         # Learning rate for multimodal projector
    weight_decay: float = 0.01         # Weight decay for AdamW

# ----------------------------
# Utilities
# ----------------------------
def find_text_targets(model: torch.nn.Module, use_wrapper: bool = False, last_k: int = 0, num_layers: int = 0) -> list[str]:
    """
    Return full module names under model.language_model.* whose last segment
    is one of LORA_LEAFS and whose module is a Linear.
    If last_k > 0, restrict to modules in the last k transformer layers only.
    """
    lora_leaves = LORA_LEAVES.copy()
    targets = []
    prefix = "base_model." if use_wrapper else ""
    for full_name, module in model.named_modules():
        if not full_name.startswith(prefix + "model.language_model."):
            continue
        leaf = full_name.split(".")[-1]
        if leaf in lora_leaves and isinstance(module, torch.nn.Linear):
            if last_k > 0 and num_layers > 0:
                layer_idx = get_layer_index(full_name)
                if layer_idx is None or layer_idx < num_layers - last_k:
                    continue
            targets.append(full_name)

    return targets


# ----------------------------
# Train / Eval
# ----------------------------


def print_trainable_parameters(model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    if is_main_process():
        param_to_group = {}

        for group_idx, group in enumerate(optimizer.param_groups):
            group_name = group.get("name", f"group_{group_idx}")
            group_lr = group["lr"]
            group_wd = group["weight_decay"]

            for param in group["params"]:
                param_id = id(param)

                if param_id in param_to_group:
                    raise RuntimeError(
                        f"Parameter appears in multiple optimizer groups: "
                        f"{param_to_group[param_id]['name']} and {group_name}"
                    )

                param_to_group[param_id] = {
                    "name": group_name,
                    "lr": group_lr,
                    "weight_decay": group_wd,
                }

        trainable = 0
        total = 0
        missing_from_optimizer = []
        optimizer_param_count = 0

        for name, param in model.named_parameters():
            count = param.numel()
            total += count

            if not param.requires_grad:
                print(f"[FROZEN] {name}: {tuple(param.shape)}")
                continue

            trainable += count
            group_info = param_to_group.get(id(param))

            if group_info is None:
                missing_from_optimizer.append(name)
                print(
                    f"[ERROR: NOT IN OPTIMIZER] "
                    f"{name}: {tuple(param.shape)}"
                )
            else:
                optimizer_param_count += count
                print(
                    f"[TRAINABLE] {name}: {tuple(param.shape)} "
                    f"| group={group_info['name']} "
                    f"| lr={group_info['lr']:.3e} "
                    f"| wd={group_info['weight_decay']:.3e}"
                )

        pct = 100.0 * trainable / total

        print()
        print(
            f"Trainable params: {trainable:,} / {total:,} "
            f"({pct:.2f}%)"
        )
        print(f"Trainable params in optimizer: {optimizer_param_count:,}")

        if missing_from_optimizer:
            raise RuntimeError(
                "The following trainable parameters are missing from "
                "the optimizer:\n"
                + "\n".join(missing_from_optimizer)
            )
                   

def maybe_init_wandb(args: Namespace, world_size: int, tokenizer_len: int, total_updates: int):
    """
    Robust W&B init for torchrun/DDP:
    - Hard-disable on non-rank0 (prevents any side effects if wandb is imported elsewhere)
    - Use thread start method (more stable than forked service on clusters)
    - Put files in a safe directory (read from env if set)
    - Return the wandb module (so callers can wb.log / wb.finish)
    """
    rank = int(os.environ.get("RANK", "0"))

    # Hard disable everywhere unless explicitly enabled AND rank0
    if (not getattr(args, "use_wandb", False)) or (rank != 0) or (not is_main_process()):
        os.environ["WANDB_MODE"] = "disabled"
        os.environ["WANDB_DISABLED"] = "true"
        return None

    # Import only on rank0
    import wandb

    dt = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"exp_{os.path.basename(args.model_id)}_r{args.lora_r}_{dt}"

    # Prefer thread start method for stability
    settings = wandb.Settings(_service_wait=300, start_method="thread")

    wandb.init(
        project=args.wandb_project,
        name=run_name,
        config={
            **vars(args),
            "world_size": world_size,
            "tokenizer_len": tokenizer_len,
            "total_updates": total_updates,
        },
        settings=settings,
    )
    return wandb


def get_layer_index(name: str) -> Optional[int]:
    """
    Extract layer index from parameter name.
    Returns None if not a numbered layer (e.g., embeddings, final norm).
    """
    # Match patterns like "layers.0.", "layers.15.", etc.
    match = re.search(r"layers\.(\d+)\.", name)
    if match:
        return int(match.group(1))
    return None


def get_parameter_groups(
    model: torch.nn.Module,
    config: LRConfig, 
    num_layers: int,
) -> list[dict]:
    """    
    Args:
        model: The PEFT model with LoRA adapters
        config: Learning rate configuration
        num_layers: Total number of transformer layers in the model
    
    Returns:
        List of parameter groups for the optimizer
    """
    # Organize parameters into groups
    projector_params = []
    lora_layer_params = {i: [] for i in range(num_layers)}
    lora_other_params = []  # LoRA params not in numbered layers
    other_params = []       # Any other trainable params
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        # Check if it's a multimodal projector parameter
        if "latents_encoder" in name or "gridded_encoder" in name:
            projector_params.append(param)
            
        # Check if it's a LoRA parameter
        elif "lora_" in name:
            layer_idx = get_layer_index(name)
            if layer_idx is not None:
                lora_layer_params[layer_idx].append(param)
            else:
                lora_other_params.append(param)
                
        # Other trainable parameters
        else:
            other_params.append(param)
    
    # Build parameter groups with LLRD
    param_groups = []
    
    # Multimodal projector (often needs careful tuning)
    if projector_params:
        param_groups.append({
            "params": projector_params,
            "lr": config.projector_lr,
            "weight_decay": 0.001,
            "name": "multimodal_projector",
        })
        
    for layer_idx in range(num_layers):
        if not lora_layer_params[layer_idx]:
            continue
            
        layer_lr = config.base_lr
        
        param_groups.append({
            "params": lora_layer_params[layer_idx],
            "lr": layer_lr,
            "weight_decay": 0.0,
        })

    # Any other trainable parameters
    if other_params:
        param_groups.append({
            "params": other_params,
            "lr": config.base_lr,
            "weight_decay": 0.0,
        })
    
    return param_groups


def get_optimizer(model: PeftModel, args: Namespace) -> torch.optim.Optimizer:
    lr_config = LRConfig(
        base_lr=args.base_lr,
        projector_lr=args.projector_lr, 
    )
    param_groups = get_parameter_groups(model, lr_config, args.num_layers)
    fused_ok = "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    optimizer = torch.optim.AdamW(param_groups, fused=fused_ok)
    
    return optimizer
