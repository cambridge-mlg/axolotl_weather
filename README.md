# Axolotl: Generation of Area Forecast Discussions From AI Weather Models

This repository contains the code to reproduce the experiments carried out in [Axolotl: Generation of Area Forecast Discussions From AI Weather Models](https://arxiv.org/pdf/2612.03043v1).

This code has been authored by: Aristeidis Panos and John Bronskill.

Axolotl connects a frozen AI weather model (Aurora) to a frozen LLM (Gemma-4-E4B-it). Aurora's latent forecast state for a region is projected into the LLM's input embedding space, and only a lightweight projector and LoRA adapters are trained. The code supports:

- **MCQ task**: pick the forecast statement (out of four) that matches the supplied weather state.
- **Generation task**: generate a near-term forecast for a weather variable (temperature, pressure, humidity or wind).
- **LLM-as-a-judge evaluation** of generated forecasts (Gemma-4-31B-it, 7-point scale).
- **Weather-state–text consistency discriminator**: a True/False model used to score generated forecasts.

## GPU Requirements

All experiments in the paper were run on 4 NVIDIA RTX PRO 6000 Blackwell GPUs (96 GB each), with a per-GPU batch size of 2 and 4 gradient-accumulation steps, giving an effective batch size of 32. Approximate wall-clock times on this setup:

| Run | Time |
| --- | --- |
| Latents, MCQ task (train + evaluate) | ~43 h |
| Latents, generation task (train + evaluate + LLM judge) | ~57 h |

Training uses bf16 mixed precision where supported. With fewer or smaller GPUs, reduce `--bsize_per_gpu` and increase `--grad_accum_steps` so that `bsize_per_gpu × grad_accum_steps × num_gpus` stays at 32. The LLM judge loads a full copy of Gemma-4-31B-it on every GPU, so each GPU needs roughly 70 GB of memory for that step.

## Installation

The code was developed and tested with Python 3.12.

```bash
git clone https://github.com/cambridge-mlg/axolotl_weather axolotl
cd axolotl

python3.12 -m venv .venv
source .venv/bin/activate

pip install torch==2.9.0 transformers==5.6.2 peft==0.19.1 numpy==2.2.6 scipy==1.18.1 matplotlib==3.10.8 wandb==0.23.1
```

The Gemma models are gated on Hugging Face. Accept the licences for [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) and [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) (the judge), then export a token:

```bash
export HF_TOKEN=<your_hugging_face_token>
```

In the commands below, set `DATA` to the directory that holds the files downloaded from the next section:

```bash
export DATA=/path/to/axolotl_data
```

## Data

- You will need approximately 4TB of free disk space to accommodate the data and models needed to train or run Axolotl.
- Run:
```bash
hf download jfb54/axolotl --repo-type dataset --include "data/*" --local-dir $DATA
```
- Reassemble the latents.db file from its component parts by running the following command in the same directory as the downloaded files ($DATA).  This step will take a long time.
```bash
cat $DATA/data/latents.db.zst.part-* | zstd -d > $DATA/data/latents.db
```
- Run the following and verify that the resulting checksum is `ee381ae91e637dcc060e12a4fc57ff7c9c54de5748fa0323c6206fb8c9fc8b9a`:
```bash
sha256sum $DATA/data/latents.db
```
- Once the previous step is complete, delete the component parts to free up space:
```bash
rm $DATA/data/latents.db.zst.part-*
```

Each data file is a read-only SQLite database (`.db`). A directory holding the same files is also accepted. The files are:

| File | Contents | Flag |
| --- | --- | --- |
| `mcq_relaxed.db` | MCQs with distractors drawn from AFDs 7–14 days away (stage 1 of MCQ training) | `--schema_path_mcq` |
| `mcq_strict.db` | MCQs with distractors from AFDs exactly 7/14/21 days away and within 2 h of issuance (stage 2 of MCQ training, and all MCQ evaluation) | `--schema_path_mcq` |
| `gen.db` | Gemini-summarised near-term AFDs (temperature / pressure / humidity / wind) used as generation targets | `--schema_path_gen` |
| `latents.db` | Aurora 1-day rollout latents cropped to a 4°×4° region at t−12h, t, t+12h, t+24h, shape `(4, 4, 4, 4, 1024)` | `--latents_data_path` |
| `gridded.db` | Aurora 1-day rollout decoded gridded fields (5 variables, 16×16 grid) used by `gridded_ft` | `--gridded_data_path` |
| `statistics.db` | 1-day rollout regional means of the decoded variables used by `statistics_*` | `--stats_data_path` |

Note: `--latents_data_path` is required for **every** configuration, including the text-only ones, because the latent index determines which (region, time) samples are complete.

The train / validation / test splits are fixed in the code:

| Split | Years | Regions |
| --- | --- | --- |
| Train | 2007–2020 (change with `--train_range`) | OKX, HUN, APX, MHX, RLX, CLE, BTV |
| Validation | 2021 | same 7 regions |
| Test (time split) | 2022 | same 7 regions |
| Test (region split) | 2021–2022 | JAX, CAR, IND |


## Running the code

Run every command from the repository root. `run.py` is the single entry point; the flags choose what it does:

| Flags | Action |
| --- | --- |
| *(none)* | Train, then evaluate on both test splits (MCQ tasks only) |
| `--evaluate` | Evaluate on both test splits (`test_time`, `test_region`) without training (see [Evaluating without training](#evaluating-without-training)) |
| `--ddp_judge` | Score generated forecasts with the LLM judge |
| `--tf_forecast_csv <file>` | Score forecast statements from a CSV with a trained consistency discriminator |

Use `torchrun` for multi-GPU runs (DDP), or `python run.py ...` for a single GPU.

### Weather-state configurations

`--config` selects the weather-state interface. The names match the paper as follows:

| `--config` | Paper name | Weather input | Trained? |
| --- | --- | --- | --- |
| `no_weather_0` | No-Weather-0 | none (region, lat/lon, local time only) | no (zero-shot) |
| `no_weather_ft` | No-Weather-ft | none | LoRA |
| `statistics_0` | Statistics-0 | regional means as text | no (zero-shot) |
| `statistics_ft` | Statistics-ft | regional means as text | LoRA |
| `gridded_ft` | Gridded-ft | 5 gridded fields → 5 projected tokens | LoRA + projector |
| `latents_ft` | Latents-ft | Aurora latents → 256 projected tokens | LoRA + projector |

Configurations ending in `_0` always run evaluation only (`--evaluate` is set automatically).

### Outputs

Each run writes to `--output_path`:

- `log.txt`: the full console log, including test accuracies.
- `checkpoints/lora_best.pt`: trainable weights (LoRA + projector) with the best validation score.
- `checkpoints/lora_last.pt`: the most recent trainable weights (often outperforms lora_best.pt).
- `test_gen_{time,region}_pred_answer.json`: generated forecasts (generation evaluation only).
- `llm_judge_<judge>_results.json`: judge scores (`--ddp_judge` only).

Add `--use_wandb --wandb_project <name>` to log to Weights & Biases.

The LoRA rank is 16 (`--lora_r 16 --lora_alpha 32`, the defaults). When you load a checkpoint with `--adapter_path`, pass the same `--config`, `--lora_r` and `--lora_alpha` that were used to train it.

---

### Evaluating without training

You can evaluate without training anything in two ways:

- **Zero-shot**: run the frozen Gemma-4-E4B-it with no weights to load (`no_weather_0`, `statistics_0`).
- **Released checkpoints**: load the trained Latents-ft weights that we provide on Hugging Face.

Evaluation needs only some of the data files:

| Task | Files needed |
| --- | --- |
| MCQ | `mcq_strict.db`, `latents.db` (+ `statistics.db` for `statistics_0`) |
| Generation | `gen.db`, `latents.db` (+ `statistics.db` for `statistics_0`) |

`latents.db` is needed in every case, including zero-shot, because it decides which (region, time) samples are evaluated (see [Data](#data)). `mcq_relaxed.db` and `gridded.db` are needed only for training or for `gridded_ft`.

The commands below use 4 GPUs. On a single GPU, replace `torchrun --standalone --nproc_per_node=4` with `python`.

#### Option A: Zero-shot (no checkpoint)

`_0` configurations always run in evaluation mode, so `--evaluate` and `--adapter_path` are not needed.

```bash
# MCQ: accuracy on both test splits is printed and written to log.txt
for cfg in no_weather_0 statistics_0; do
  torchrun --standalone --nproc_per_node=4 run.py \
      --task mcq --config $cfg \
      --schema_path_mcq $DATA/data/mcq_strict.db \
      --latents_data_path $DATA/data/latents.db \
      --stats_data_path  $DATA/data/statistics.db \
      --bsize_per_gpu_eval 8 \
      --output_path runs/mcq/${cfg}
done

# Generation: writes test_gen_{time,region}_pred_answer.json
for cfg in no_weather_0 statistics_0; do
  torchrun --standalone --nproc_per_node=4 run.py \
      --task gen --config $cfg --gen_strategy full \
      --schema_path_gen $DATA/data/gen.db \
      --latents_data_path $DATA/data/latents.db \
      --stats_data_path  $DATA/data/statistics.db \
      --bsize_per_gpu_eval 8 \
      --output_path runs/gen/${cfg}_eval
done
```

#### Option B: Released checkpoints from Hugging Face

The `models` folder of the [Hugging Face dataset](https://huggingface.co/datasets/jfb54/axolotl/tree/main/models) holds the trainable weights (LoRA adapters + latents projector) of the Latents-ft models from the paper:

| File | Task | `--task` | `--config` |
| --- | --- | --- | --- |
| `models/latents_ft_mcq.pt` | MCQ | `mcq` | `latents_ft` |
| `models/latents_ft_gen.pt` | Generation | `gen` | `latents_ft` |

Both were trained with the default LoRA settings (`--lora_r 16 --lora_alpha 32`), so you do not need to pass these flags. Each file is about 150 MB and contains only the trained weights; the frozen Gemma-4-E4B-it base model is downloaded from Hugging Face automatically (this needs the `HF_TOKEN` from [Installation](#installation)). No checkpoint is released for the consistency discriminator (`mcq_tf`); to use it, train it as described in [Section 3](#3-weather-statetext-consistency-discriminator).

**1. Download the checkpoints.** The `hf` command-line tool comes with `huggingface_hub`, which is installed with `transformers`:

```bash
hf download jfb54/axolotl --repo-type dataset --include "models/*" --local-dir $DATA
```

This saves the files to `$DATA/models/`. You can also download them by hand from the link above.

**2. Evaluate the MCQ model.** Accuracy on both test splits is printed and written to `log.txt`:

```bash
torchrun --standalone --nproc_per_node=4 run.py --evaluate \
    --task mcq --config latents_ft \
    --schema_path_mcq $DATA/data/mcq_strict.db \
    --latents_data_path $DATA/data/latents.db \
    --adapter_path $DATA/models/latents_ft_mcq.pt \
    --bsize_per_gpu_eval 8 \
    --output_path runs/mcq/latents_ft_hf_eval
```

**3. Generate forecasts with the generation model.** This writes `test_gen_time_pred_answer.json` and `test_gen_region_pred_answer.json` to `--output_path`:

```bash
torchrun --standalone --nproc_per_node=4 run.py --evaluate \
    --task gen --config latents_ft --gen_strategy full \
    --schema_path_gen $DATA/data/gen.db \
    --latents_data_path $DATA/data/latents.db \
    --adapter_path $DATA/models/latents_ft_gen.pt \
    --bsize_per_gpu_eval 8 \
    --output_path runs/gen/latents_ft_hf_eval
```

To score these forecasts, pass each file as `--responses_path` to the LLM judge ([Section 2](#2-generation-task), *Score with the LLM judge*).

> **Note:** evaluating an `_ft` configuration requires `--adapter_path`, and the run stops with an error if it is missing. It also stops if the checkpoint does not match `--config` or `--lora_r`; the error message names the configuration the checkpoint appears to be for. `_0` configurations do not accept `--adapter_path`. `--lora_alpha` cannot be checked, because it is not stored in the checkpoint, so keep the default (32) for the released checkpoints.

---

### 1. MCQ task

MCQ models are trained in two stages (Section 4.1 of the paper): 3 epochs on the relaxed distractors, then 1 epoch on the strict distractors, starting from the stage-1 weights.

**Stage 1: relaxed distractors**

```bash
torchrun --standalone --nproc_per_node=4 run.py \
    --task mcq --config latents_ft \
    --schema_path_mcq $DATA/data/mcq_relaxed.db \
    --latents_data_path $DATA/data/latents.db \
    --gridded_data_path $DATA/data/gridded.db \
    --stats_data_path  $DATA/data/statistics.db \
    --epochs 3 --base_lr 1e-4 --projector_lr 7e-5 \
    --bsize_per_gpu 2 --grad_accum_steps 4 \
    --output_path runs/mcq/latents_ft_stage1
```

**Stage 2: strict distractors**

```bash
torchrun --standalone --nproc_per_node=4 run.py \
    --task mcq --config latents_ft \
    --schema_path_mcq $DATA/data/mcq_strict.db \
    --latents_data_path $DATA/data/latents.db \
    --gridded_data_path $DATA/data/gridded.db \
    --stats_data_path  $DATA/data/statistics.db \
    --adapter_path runs/mcq/latents_ft_stage1/checkpoints/lora_last.pt \
    --epochs 1 --base_lr 5e-5 --projector_lr 5e-5 \
    --bsize_per_gpu 2 --grad_accum_steps 4 \
    --output_path runs/mcq/latents_ft_stage2
```

After stage 2 finishes, the time-split and region-split test accuracies are printed and written to `log.txt`.

For the other trained baselines, change `--config` to `statistics_ft`, `gridded_ft` or `no_weather_ft`. `--projector_lr` has no effect on `statistics_ft` and `no_weather_ft`, which have no projector.

**Evaluate a trained MCQ model**

```bash
torchrun --standalone --nproc_per_node=4 run.py --evaluate \
    --task mcq --config latents_ft \
    --schema_path_mcq $DATA/data/mcq_strict.db \
    --latents_data_path $DATA/data/latents.db \
    --adapter_path runs/mcq/latents_ft_stage2/checkpoints/lora_last.pt \
    --bsize_per_gpu_eval 8 \
    --output_path runs/mcq/latents_ft_eval
```

**Zero-shot baselines** (No-Weather-0, Statistics-0)

```bash
for cfg in no_weather_0 statistics_0; do
  torchrun --standalone --nproc_per_node=4 run.py \
      --task mcq --config $cfg \
      --schema_path_mcq $DATA/data/mcq_strict.db \
      --latents_data_path $DATA/data/latents.db \
      --stats_data_path  $DATA/data/statistics.db \
      --output_path runs/mcq/${cfg}
done
```

**Ablations**

- *Rollout horizon* (Figure 5): point `--latents_data_path`, `--gridded_data_path` and `--stats_data_path` to the 3-, 5- or 7-day rollout data, for both training stages (we currently provide data only for 1-day rollouts due to online storage constraints).
- *Training-set size* (Figure 6): add `--train_range 2020-2020`, `2019-2020`, `2017-2020` or `2013-2020` to both training stages.

---

### 2. Generation task

**Train**

During training, each AFD contributes one randomly chosen variable per epoch (`--gen_strategy random`).

```bash
torchrun --standalone --nproc_per_node=4 run.py \
    --task gen --config latents_ft --gen_strategy random \
    --schema_path_gen $DATA/data/gen.db \
    --latents_data_path $DATA/data/latents.db \
    --gridded_data_path $DATA/data/gridded.db \
    --stats_data_path  $DATA/data/statistics.db \
    --epochs 15 --base_lr 1e-4 --projector_lr 7e-5 \
    --bsize_per_gpu 2 --grad_accum_steps 4 \
    --output_path runs/gen/latents_ft
```

For generation, the best checkpoint is the one with the lowest validation loss. Training does not generate test forecasts; run the evaluation command below to produce them.

**Generate forecasts on the test splits**

`--gen_strategy full` generates a forecast for every variable that the reference AFD covers.

```bash
torchrun --standalone --nproc_per_node=4 run.py --evaluate \
    --task gen --config latents_ft --gen_strategy full \
    --schema_path_gen $DATA/data/gen.db \
    --latents_data_path $DATA/data/latents.db \
    --adapter_path runs/gen/latents_ft/checkpoints/lora_last.pt \
    --bsize_per_gpu_eval 8 \
    --output_path runs/gen/latents_ft_eval
```

This writes `test_gen_time_pred_answer.json` and `test_gen_region_pred_answer.json`. Each file holds the predictions, reference summaries, source AFD filenames and prompts. For the zero-shot baselines, use `--config no_weather_0` or `--config statistics_0` and drop `--adapter_path`.

**Score with the LLM judge**

```bash
torchrun --standalone --nproc_per_node=4 run.py --ddp_judge \
    --model_judge google/gemma-4-31B-it \
    --schema_path_gen $DATA/data/gen.db \
    --responses_path runs/gen/latents_ft_eval/test_gen_time_pred_answer.json \
    --bsize_per_gpu 8 \
    --output_path runs/gen/latents_ft_eval/judge_time
```

This prints the score distribution (1–7) and saves the raw judge outputs to `llm_judge_gemma-4-31B-it_results.json`. Repeat with `test_gen_region_pred_answer.json` for the region split.

---

### 3. Weather-state–text consistency discriminator

The discriminator is the MCQ task reformulated as True/False (`--task mcq_tf`). It is trained with the same two-stage procedure as the MCQ models:

```bash
# Stage 1
torchrun --standalone --nproc_per_node=4 run.py \
    --task mcq_tf --config latents_ft \
    --schema_path_mcq $DATA/data/mcq_relaxed.db \
    --latents_data_path $DATA/data/latents.db \
    --epochs 3 --base_lr 1e-4 --projector_lr 7e-5 \
    --bsize_per_gpu 2 --grad_accum_steps 4 \
    --output_path runs/tf/latents_ft_stage1

# Stage 2
torchrun --standalone --nproc_per_node=4 run.py \
    --task mcq_tf --config latents_ft \
    --schema_path_mcq $DATA/data/mcq_strict.db \
    --latents_data_path $DATA/data/latents.db \
    --adapter_path runs/tf/latents_ft_stage1/checkpoints/lora_last.pt \
    --epochs 1 --base_lr 5e-5 --projector_lr 5e-5 \
    --bsize_per_gpu 2 --grad_accum_steps 4 \
    --output_path runs/tf/latents_ft_stage2
```

After stage 2, the True/False accuracy on both test splits is printed and written to `log.txt`.

**Score generated forecasts**

The discriminator reads a CSV with a header row and two columns:

1. The AFD filename (`AFD<REGION>_<YYYYMMDDHHMM>_schema.json`).
2. A JSON string `{"variable": ..., "forecast": ...}`.

The region and time are parsed from the filename, so the matching weather state is loaded automatically. To build the CSV from the generation outputs:

```bash
python - <<'EOF'
import csv, json
src = "runs/gen/latents_ft_eval/test_gen_time_pred_answer.json"
dst = "runs/gen/latents_ft_eval/latents_ft_time_predictions.csv"
d = json.load(open(src))
with open(dst, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["fname", "forecast"])
    for fname, pred in zip(d["fnames"], d["predictions"]):   # use d["ground_truths"] for the Ground Truth row
        w.writerow([fname, pred])
EOF
```

Then run:

```bash
torchrun --standalone --nproc_per_node=4 run.py \
    --task mcq_tf --config latents_ft \
    --tf_forecast_csv runs/gen/latents_ft_eval/latents_ft_time_predictions.csv \
    --latents_data_path $DATA/data/latents.db \
    --adapter_path runs/tf/latents_ft_stage2/checkpoints/lora_last.pt \
    --bsize_per_gpu 8 \
    --output_path runs/tf/scores_latents_ft_time
```

The run prints the percentage of statements classified as consistent with the weather state (the pass rate in Figure 9). It also saves per-statement predictions to `mcq_tf_csv_<csv-name>_results.json`.

## Contact
To ask questions or report issues, please open an issue on the issues tracker.

## Citation
```
@article{panos2026axolotl,
  title={Axolotl: Generation of Area Forecast Discussions From AI Weather Models}, 
  author={Aristeidis Panos and John Bronskill and Rupert Menneer and Cristiana Diaconu and Aliaksandra Shysheya and Katherine Collins and Shoaib Ahmed Siddiqui and Ryan Sze-Yin Chan and Wessel Bruinsma and Will Tebbutt and Anna Allen and Jonathan Weyn and Miri Zilka and Richard E. Turner},
  year={2026},
  eprint={2612.03043},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.03043},
}
```
