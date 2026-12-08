import json
from collections import Counter
import statistics
import sys
from typing import Optional
import re

import torch
from torch.utils.data import DataLoader
import torch.distributed as dist

from transformers import PreTrainedTokenizerBase
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

from utils.dist_utils import is_main_process, is_dist_avail_and_initialized, get_world_size, unwrap_ddp


def _pick_single_token_id(tokenizer, candidates: list[str]) -> tuple[int, str]:
    """
    Pick the first candidate that tokenizes into exactly 1 token (no special tokens).
    Returns (token_id, chosen_string).
    """
    for s in candidates:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0], s
    raise ValueError(f"None of the candidates were single-token under this tokenizer: {candidates}")
    

@torch.inference_mode()
def compute_mcq_acc(model: Gemma4ForConditionalGeneration,
                    tokenizer: PreTrainedTokenizerBase,
                    iterator: DataLoader,
                    gather_outputs: bool = False,
                    is_tf: bool = False) -> tuple[Optional[list[dict[str, list[str]]]], float]:
        
    device = next(model.parameters()).device
    correct_t = torch.zeros((), device=device, dtype=torch.long)
    attempts_t = torch.zeros((), device=device, dtype=torch.long)
    eval_fn = text_evaluation_counts_tf if is_tf else text_evaluation_counts
    
    # Only rank 0 accumulates the structured outputs if requested
    val_out_rank0: list[dict[str, list[str]]] = [] if (gather_outputs and is_main_process()) else None
    for step, batch in enumerate(iterator):
        processed_batch, ground_truths, fnames, prompts = batch
        local_correct, local_attempts, preds = eval_fn(model,
                                                       tokenizer,
                                                       processed_batch,
                                                       ground_truths)
        correct_t += int(local_correct)
        attempts_t += int(local_attempts)
        
        if gather_outputs:
            payload = {
                "predictions": list(preds),
                "ground_truths": list(ground_truths),
                "fnames": list(fnames),
                "prompts": list(prompts),
            }

            if is_dist_avail_and_initialized():
                gathered = [None for _ in range(get_world_size())]
                dist.all_gather_object(gathered, payload)

                if is_main_process():
                    merged = {"predictions": [], "ground_truths": [], "fnames": [], "prompts": []}
                    for obj in gathered:
                        for k in merged:
                            merged[k].extend(obj[k])
                    val_out_rank0.append(merged)
            else:
                if val_out_rank0 is not None:
                    val_out_rank0.append(payload)

    if is_dist_avail_and_initialized():
        dist.all_reduce(correct_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(attempts_t, op=dist.ReduceOp.SUM)

    mcq_accuracy = correct_t.item() / max(1, attempts_t.item())
    return val_out_rank0, mcq_accuracy


@torch.inference_mode()
def compute_gen_preds(model: Gemma4ForConditionalGeneration, 
                      tokenizer: PreTrainedTokenizerBase, 
                      iterator: DataLoader,
                      is_judge: bool = False) -> tuple[Optional[dict[str, list[str]]], float]:   
    # Only rank 0 accumulates the structured outputs if requested
    if is_main_process():
        val_out_rank0: Optional[dict[str, list[str]]] = {"predictions": [], "ground_truths": [], "fnames": [], "prompts": []}
        if is_judge:
            val_out_rank0["categories"] = []
    else:
        val_out_rank0 = None

    for batch in iterator:
        if is_judge:
            processed_batch, ground_truths, fnames, prompts, categories = batch
        else:
            processed_batch, ground_truths, fnames, prompts = batch
        preds = text_generation(model, tokenizer, processed_batch)
        
        # First build the per-rank payload for this batch:
        payload = {"predictions": list(preds), 
                   "ground_truths": list(ground_truths), 
                   "fnames": list(fnames), 
                   "prompts": list(prompts)}
        if is_judge:
            payload["categories"] = list(categories)
        if is_dist_avail_and_initialized():
            gathered = [None for _ in range(get_world_size())] if is_main_process() else None
            dist.gather_object(payload, gathered, dst=0)
            if is_main_process():
                for obj in gathered:
                    if obj is None:
                        continue
                    val_out_rank0["predictions"].extend(obj["predictions"])
                    val_out_rank0["ground_truths"].extend(obj["ground_truths"])
                    val_out_rank0["fnames"].extend(obj["fnames"])
                    val_out_rank0["prompts"].extend(obj["prompts"])
                    if is_judge:
                        val_out_rank0["categories"].extend(obj["categories"])
        else:
            # Single process: extend the lists directly
            if val_out_rank0 is not None:
                val_out_rank0["predictions"].extend(payload["predictions"])
                val_out_rank0["ground_truths"].extend(payload["ground_truths"])
                val_out_rank0["fnames"].extend(payload["fnames"])
                val_out_rank0["prompts"].extend(payload["prompts"])
                if is_judge:
                    val_out_rank0["categories"].extend(payload["categories"])
    return val_out_rank0, 0.0


@torch.inference_mode()
def compute_gen_loss(model: Gemma4ForConditionalGeneration, iterator: DataLoader) -> float:
    device = next(model.parameters()).device
    total_loss_t = torch.zeros((), device=device, dtype=torch.float)
    total_count_t = torch.zeros((), device=device, dtype=torch.long)
    
    for batch in iterator:
        processed_batch, ground_truths, fnames, prompts = batch
        dict_inputs = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) 
                           else v for k, v in processed_batch.items()}
        out = model(**dict_inputs, use_cache=False)
        total_loss_t += out.loss.detach()  # Keep as tensor, avoid .item()
        total_count_t += 1

    # Global reduce - now only one synchronization point
    if is_dist_avail_and_initialized():
        dist.all_reduce(total_loss_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_count_t, op=dist.ReduceOp.SUM)

    # Only convert to Python scalar at the end
    total_loss = total_loss_t.item()
    total_count = max(1, total_count_t.item())
    loss = total_loss / total_count
    
    return loss


@torch.inference_mode()
def validate_ddp(model: Gemma4ForConditionalGeneration, 
                 tokenizer: PreTrainedTokenizerBase, 
                 data_loader: DataLoader,
                 task: str,
                 gather_outputs: bool = False,
                 llm_judge: bool = False) -> tuple[Optional[list[dict[str, list[str]]]], float | dict[str, float]]:
    """
    DDP-safe validation.
    - Aggregates accuracy globally.
    - If gather_outputs=True: collects per-batch {predictions, ground_truths, fnames} only on rank 0.
      Returns (val_out_on_rank0_or_None, global_accuracy_float)
    """
    tokenizer.padding_side = "left" # Just need to change one of them and both changes
    model.eval()

    # Avoid tqdm on non-main ranks
    iterator = data_loader if not is_main_process() else __import__("tqdm").tqdm(data_loader, desc=f"{task.upper()} Evaluation")
    
    if "mcq" in task:
        tokenizer.padding_side = "right"
        val_out_rank0, metric_value = compute_mcq_acc(model, tokenizer, iterator, gather_outputs, is_tf=(task == "mcq_tf"))
    elif task == "gen":
        if gather_outputs:
            val_out_rank0, metric_value = compute_gen_preds(model, tokenizer, iterator, llm_judge)
        else:
            tokenizer.padding_side = "right"
            val_out_rank0 = None
            metric_value = compute_gen_loss(model, iterator)
    
    model.train()
    tokenizer.padding_side = "right"

    return val_out_rank0, metric_value


@torch.inference_mode()
def text_evaluation_counts(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    processed_batch: dict[str, torch.Tensor],
    ground_truths: list[str],
) -> tuple[int, int, list[str]]:
    device = next(model.parameters()).device

    # Move tensors to device; do NOT include labels/messages if present
    inputs = {
        k: v.to(device, non_blocking=True)
        for k, v in processed_batch.items()
        if isinstance(v, torch.Tensor) and v is not None and k not in ["labels", "messages"]
    }

    base = unwrap_ddp(model)

    # Forward pass
    out = base(**inputs, use_cache=False, return_dict=True)
    logits = out.logits  # (B, seq_len, vocab)

    # Last non-pad token index per sample
    attn = inputs["attention_mask"]  # (B, seq_len)
    last_pos = attn.sum(dim=1) - 1   # (B,)

    # Next-token distribution at the generation point
    batch_idx = torch.arange(logits.size(0), device=logits.device)
    next_logits = logits[batch_idx, last_pos, :]  # (B, vocab)

    # Score the 4 options using your tokenizer's confirmed IDs for "A", "B", "C", "D"
    # A [236776], B [236799], C [236780], D [236796]
    option_ids = torch.tensor([236776, 236799, 236780, 236796], device=next_logits.device, dtype=torch.long)
    scores = next_logits.index_select(dim=-1, index=option_ids)  # (B, 4)

    pred_idx = torch.argmax(scores, dim=-1).tolist()
    pred_letters = ["A", "B", "C", "D"]
    raw_predictions = [pred_letters[i] for i in pred_idx]

    # Count correct
    gt_letters = [gt.strip()[0].upper() for gt in ground_truths]
    correct = sum(p == g for p, g in zip(raw_predictions, gt_letters))
    attempts = len(gt_letters)

    return correct, attempts, raw_predictions


@torch.inference_mode()
def text_evaluation_counts_tf(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    processed_batch: dict[str, torch.Tensor],
    ground_truths: list[str],
) -> tuple[int, int, list[str]]:
    device = next(model.parameters()).device

    # Move tensors to device; do NOT include labels/messages if present
    inputs = {
        k: v.to(device, non_blocking=True)
        for k, v in processed_batch.items()
        if isinstance(v, torch.Tensor) and v is not None and k not in ["labels", "messages"]
    }

    base = unwrap_ddp(model)

    # Forward pass
    out = base(**inputs, use_cache=False, return_dict=True)
    logits = out.logits  # (B, seq_len, vocab)

    # Last non-pad token index per sample
    attn = inputs["attention_mask"]  # (B, seq_len)
    last_pos = attn.sum(dim=1) - 1   # (B,)

    # Next-token distribution at the generation point
    batch_idx = torch.arange(logits.size(0), device=logits.device)
    next_logits = logits[batch_idx, last_pos, :]  # (B, vocab)

    # Score the two options "1" / "0"
    true_id, _ = _pick_single_token_id(tokenizer, ["1", " 1"])
    false_id, _ = _pick_single_token_id(tokenizer, ["0", " 0"])
    option_ids = torch.tensor([true_id, false_id], device=next_logits.device, dtype=torch.long)
    scores = next_logits.index_select(dim=-1, index=option_ids)  # (B, 2)

    pred_idx = torch.argmax(scores, dim=-1).tolist()
    pred_words = ["1", "0"]
    raw_predictions = [pred_words[i] for i in pred_idx]

    # Count correct
    gt_words = [gt.strip() for gt in ground_truths]
    correct = sum(p == g for p, g in zip(raw_predictions, gt_words))
    attempts = len(gt_words)

    return correct, attempts, raw_predictions


@torch.inference_mode()
def text_generation(model: torch.nn.Module, 
                    tokenizer: PreTrainedTokenizerBase, 
                    processed_batch: dict[str, torch.Tensor], 
                    max_new_tokens: int = 128) -> list[str]:
    """Evaluates text predictions against ground truth answers."""
    device = next(model.parameters()).device
    # Move tensors to device
    gen_inputs = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in processed_batch.items() if v is not None}
    sz = gen_inputs["input_ids"].size(1)

    base = unwrap_ddp(model)
    generated_ids = base.generate(
            **gen_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True, 
            temperature=0.1, 
            top_p=0.3,
            pad_token_id=getattr(tokenizer, "pad_token_id", tokenizer.eos_token_id),
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
        )
    raw_predictions = [s.strip() for s in tokenizer.batch_decode(generated_ids[:, sz:], skip_special_tokens=True)]

    return raw_predictions


def extract_scores(path: str) -> list[int]:
    """Parse all scores from a judge results JSON file."""
    with open(path) as f:
        data = json.load(f)
    
    is_dict = isinstance(data, dict)
    assert is_dict or isinstance(data, list), f"Unexpected JSON structure in {path}"
    predictions = data["predictions"] if is_dict else [entry["response"] for entry in data]
    if not predictions:
        print(f"[warn] No 'predictions' key found in {path}", file=sys.stderr)
        return []

    scores = []
    failed = 0
    for i, pred in enumerate(predictions):
        if is_dict:
            match = re.search(r'"score":\s*(\d+)', pred)
            if not match:
                print(f"[warn] Could not extract score from prediction {i} in {path}", file=sys.stderr)
                failed += 1
                continue
            scores.append(int(match.group(1)))
        else:
            scores.append(int(pred["score"]))

    if failed:
        print(f"[warn] {failed}/{len(predictions)} predictions had no parseable score", file=sys.stderr)
    return scores


def print_stats(scores: list[int], label: str) -> None:
    if not scores:
        print(f"{label}: no scores found")
        return
    
    median = statistics.median_low(scores)
    freq = Counter(scores)
    total = len(scores)

    print(f"\n=== {label} ===")
    print(f"  N      : {total}")
    print(f"  Median : {median}")
    print(f"  Min    : {min(scores)}")
    print(f"  Max    : {max(scores)}")
    print(f"\n  Score distribution:")
    for score in sorted(freq):
        count = freq[score]
        bar = "#" * int(count / total * 40)
        print(f"    {score:3d} | {bar:<40} {count:5d} ({100*count/total:5.1f}%)")

