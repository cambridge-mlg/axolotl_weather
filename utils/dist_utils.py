import os
import contextlib

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def is_dist_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()


def get_rank():
    return dist.get_rank() if is_dist_avail_and_initialized() else 0


def get_world_size():
    return dist.get_world_size() if is_dist_avail_and_initialized() else 1


def is_main_process():
    return get_rank() == 0


def print0(*args, **kwargs):
    if is_main_process():
        print(*args, **kwargs)


def is_torchrun_launch() -> bool:
    """
    Returns True if this script was launched with torchrun (i.e., part of a DDP job).
    """
    # torchrun sets RANK and WORLD_SIZE; plain python doesn't
    return "RANK" in os.environ or "WORLD_SIZE" in os.environ



def setup_ddp(backend: str = "nccl", use_cpu: bool = False) -> tuple[torch.device, int | None]:
    if torch.cuda.is_available() and not use_cpu:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        device_id = local_rank
    else:
        device = torch.device("cpu")
        local_rank = None
        device_id = None
    
    if is_torchrun_launch():
        # initialize DDP
        if dist.is_available() and not dist.is_initialized():
            dist.init_process_group(backend=backend, init_method="env://", device_id=device_id)
        print0(f"Running under torchrun (DDP mode)\tWorld size={get_world_size()}")
    else:
        print(f"Running as a single process (no DDP)\tWorld size={get_world_size()}")   
        
    return device, device_id


def distributed_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def distributed_is_active() -> bool:
    return distributed_is_initialized() and dist.get_world_size() > 1


def cleanup_ddp(device_id: int | None) -> None:
    if distributed_is_active():
        if dist.get_backend() == "nccl" and device_id is not None:
            dist.barrier(device_ids=[device_id])
        else:
            dist.barrier()
            
    if distributed_is_initialized():
        dist.destroy_process_group()
        

def unwrap_ddp(model: torch.nn.Module) -> torch.nn.Module | DistributedDataParallel:
    # For DDP, unwrap to .module so callers can access generate() and other HF methods.
    # For FSDP, return the wrapper as-is: FSDP proxies attribute access and handles
    # parameter all-gather during forward/generate automatically.
    if isinstance(model, DistributedDataParallel):
        return model.module
    return model


@contextlib.contextmanager
def ddp_sync(module: torch.nn.Module, should_sync: bool):
    """
    Use with gradient accumulation: sync=False on micro-steps, True on the final
    micro-step to trigger DDP all-reduce once.
    """
    if (not isinstance(module, DistributedDataParallel)) or should_sync:
        yield
    else:
        with module.no_sync():
            yield
