# Quickstart

Use Python 3.12 and uv from the repository root. The lock installs CPU PyTorch on WSL/Linux.

```bash
uv sync --locked --group analysis
uv run --locked --group analysis pytest -q
uv run --locked efficient-transformer-training-engine prepare-data \
  --train-documents 32 --validation-documents 8 --test-documents 8 \
  --vocab-size 512 --split-seed 42
```

The command prints the immutable TinyStories revision, actual vocabulary size, document and token counts, checksums and cache directory. The vocabulary caps BPE size and may be smaller than requested on small subsets. On a cache miss, the pipeline streams the official validation split to exclude duplicate identities and reads enough of official train to satisfy the requested cap. To change the source revision, pass a full Hugging Face commit SHA with `--revision`. Choose a `--cache-dir` outside version-controlled paths for other caches. Once the prepared cache and uv dependencies are present, rerun the same preparation with `uv run --locked --offline` and `HF_HUB_OFFLINE=1` to reuse them offline.

Run the following in `uv run --locked python` to score a training batch with the baseline decoder. Set the decoder vocabulary size from the manifest and use the same context length for packing and the model.

```python
from pathlib import Path

import torch

from efficient_transformer_training_engine.data import (
    TinyStoriesConfig,
    make_loader,
    prepare_tinystories,
)
from efficient_transformer_training_engine.model import DecoderConfig, DecoderLM, next_token_loss

config = TinyStoriesConfig(
    train_documents=32, validation_documents=8, test_documents=8, vocab_size=512
)
data = prepare_tinystories(config, Path("artifacts/data"))
context_length = 32
train = data.dataset("train", context_length=context_length)
loader = make_loader(train, batch_size=4, shuffle=True, seed=42)
inputs, targets = next(iter(loader))

torch.manual_seed(42)
model = DecoderLM(
    DecoderConfig(
        vocab_size=data.manifest["vocab_size"],
        context_length=context_length,
        d_model=32,
        num_heads=4,
        num_layers=2,
        ffn_dim=128,
    )
).eval()
with torch.no_grad():
    logits = model(inputs)
    loss = next_token_loss(logits, targets)
print(logits.shape, model.parameter_count(), loss.item())
```

The loss scores the shifted targets emitted by the loader and ignores padding. The displayed loss comes from a randomly initialized model. To run the seeded tiny-batch correctness test, use `uv run --locked pytest -q tests/test_model_integration.py`.

## Train, resume, and generate

Set `tiny_cache` to the prepared directory printed by `prepare-data`. Choose a new run directory. [CPU smoke configuration](configs/smoke.toml)

```bash
tiny_cache=/path/to/printed/cache/directory
OMP_NUM_THREADS=1 uv run --locked efficient-transformer-training-engine train \
  --data "$tiny_cache" --config configs/smoke.toml --run-dir runs/smoke \
  --pause-after-step 3
OMP_NUM_THREADS=1 uv run --locked efficient-transformer-training-engine train \
  --data "$tiny_cache" --config configs/smoke.toml --run-dir runs/smoke --resume
uv run --locked efficient-transformer-training-engine generate \
  --data "$tiny_cache" --checkpoint runs/smoke/last.pt \
  --prompt 'Once upon a time' --max-new-tokens 12 \
  --temperature 0.8 --top-k 20 --top-p 0.9 --seed 42
```

Use temperature zero for greedy decoding. The generation command accepts the latest checkpoint or the best decoder path printed by training. It uses the tokenizer from the supplied prepared cache. The short CPU smoke run verifies that training and generation execute.

`run.json` records the effective configuration and dataset manifest. `metrics.jsonl` contains one line per optimizer update, including scheduled validation metrics. `last.pt` contains resume state, and `best-*.pt` files contain decoder weights from validation improvements. Resume uses the same data and TOML configuration. For a token-only run, set `max_tokens` and `schedule_steps` in the training table and omit `max_steps`. With both limits present, training stops at the first one reached.

Use the `validation` split for model selection and reserve `test` for final scoring with a frozen configuration. Preserve the dataset manifest, tokenizer and evaluation context for comparisons. [Split decision](docs/decisions/0001-evaluation-split.md), [Packing example](docs/learning/next-token-packing.md)

The default loader uses zero worker processes. To enable spawned workers in a Python script, set `num_workers` and create and iterate the loader under an `if __name__ == "__main__":` guard. Each worker opens the same token file read-only.

## Choose attention and positions

Copy `configs/smoke.toml` and add these two settings inside its existing `[model]` table to run grouped-query attention with RoPE.

```toml
num_kv_heads = 2
position_encoding = "rope"
```

With the profile's four query heads, `num_kv_heads = 1` selects MQA, `2` selects GQA, and `4` selects MHA. Omit `num_kv_heads` for MHA. The KV count must divide the query count, and RoPE requires an even head width. Set `position_encoding = "learned"` or omit it for learned absolute positions. Pass the copied TOML to `train --config` with a new run directory for each variant. Resume a baseline M3 run with its original configuration. [Parameter counts](EXPERIMENTS.md#reference-model-parameter-counts)

## Choose normalization and feedforward

Set `normalization = "rmsnorm"` and `feedforward = "swiglu"` independently in the model table. Omit either option to use its baseline value, `"layernorm"` or `"gelu"`. The `ffn_dim` field controls the width of each hidden branch. For the smoke profile, set `ffn_dim = 85` when switching the width-128 GELU block to SwiGLU for approximately matched projection compute. Resume earlier checkpoints with their original configuration. [Width and cost comparison](EXPERIMENTS.md#normalization-and-feedforward-costs)

## Choose an optimizer

Set `optimizer = "sgd"`, `"adam"`, or `"adamw"` in the existing `[training]` table. Omit the option for AdamW. The trainer uses the selected PyTorch implementation with the existing learning-rate, weight-decay, warmup, and cosine settings. Start a new run to change algorithms. A checkpoint saved before M6 resumes with AdamW.

For equation checks in Python, import `ReferenceSGD`, `ReferenceAdam`, or `ReferenceAdamW` from `efficient_transformer_training_engine.training`. They accept parameters or parameter groups and follow the PyTorch `zero_grad`, `step`, and `state_dict` API. [Optimizer design and supported scope](docs/decisions/0006-optimizers-and-schedules.md)

## Configure precision and activation checkpointing

Set `activation_checkpointing = true` in the existing `[training]` table to recompute decoder block activations during backward. It can be used with CPU FP32. The defaults are `precision = "fp32"` and activation checkpointing off.

For CUDA mixed precision use `device = "cuda"` and `precision = "fp16"` or `"bf16"`. BF16 requires native support on the selected device. Set `allow_precision_fallback = true` to allow an unsupported precision request to use FP32 on the selected available device. The CLI and `run.json` report the effective precision and fallback reason. Validation uses FP32. Resume preserves the effective precision, scaler state, and training configuration. [Precision decision](docs/decisions/0007-mixed-precision-and-activation-checkpointing.md)

The project lock selects CPU PyTorch on WSL/Linux. To prepare a separate CUDA environment on a machine that exposes a compatible GPU, set `pytorch_cuda_index` to the wheel index for the CUDA build of PyTorch 2.15.0 supported by your driver. The tested RTX 3050 Ti setup uses `https://download.pytorch.org/whl/cu132`. The following commands keep the CUDA wheel in an ignored environment and leave the project lock intact. [PyTorch CUDA 13.2 wheels](https://download.pytorch.org/whl/cu132/torch/), [uv project environment](https://docs.astral.sh/uv/concepts/projects/config/#project-environment-path)

```bash
export UV_PROJECT_ENVIRONMENT=artifacts/cuda-venv
uv sync --locked --group analysis
uv pip install --no-config --python artifacts/cuda-venv/bin/python --reinstall-package torch \
  --index-url "$pytorch_cuda_index" 'torch==2.15.0'
uv run --no-sync python -c 'import torch; print(torch.version.cuda, torch.cuda.is_available())'
uv run --no-sync pytest -q -rs tests/test_training.py -k cuda_amp
```

On WSL, a successful `nvidia-smi` listing can coexist with a CUDA initialization crash. If a loader trace shows `/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1` loading alongside the WSL driver, use the PTX compiler from the active Windows driver directory. Set `wsl_cuda_driver_dir` to the `/usr/lib/wsl/drivers/...` directory containing the `libcuda.so.1.1` loaded by WSL and its matching `libnvidia-ptxjitcompiler.so.1`. Apply the setting in the shell running the CUDA jobs. [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/)

```bash
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$wsl_cuda_driver_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
uv run --no-sync python -c 'import torch; assert torch.cuda.is_available(); print(torch.ones(1, device="cuda").cpu())'
```

Use `uv run --no-sync` for the CUDA training command in this environment so uv preserves the selected wheel.

## Profile attention and training

The default `attention_backend = "reference"` uses the grouped tensor implementation. To profile PyTorch SDPA, copy the same TOML and add `attention_backend = "sdpa"` under `[model]`. Keep the rest of the settings fixed for comparison. With `tiny_cache` set to the prepared cache and the copy saved as `runs/sdpa.toml`, run these bounded probes sequentially.

```bash
mkdir -p runs
OMP_NUM_THREADS=1 uv run --locked efficient-transformer-training-engine profile \
  --data "$tiny_cache" --config configs/smoke.toml --warmup-steps 2 --steps 3 \
  > runs/profile-reference.json
OMP_NUM_THREADS=1 uv run --locked efficient-transformer-training-engine profile \
  --data "$tiny_cache" --config runs/sdpa.toml --warmup-steps 2 --steps 3 \
  --trace runs/profile-sdpa.trace.json > runs/profile-sdpa.json
```

Each result includes timings, scored targets, optimizer state bytes, estimated matmul FLOPs, and attention operator evidence. View the optional trace in a Chrome trace viewer. CUDA profiles require a CUDA build and an available device, with `device = "cuda"` in `[training]`. Run them with `uv run --no-sync` in the CUDA environment above. CPU results report CUDA memory fields as null. A configuration that exhausts allocator memory produces an `oom` result with the stage and message. [Measurement scope](DESIGN.md#bounded-training-profiling)

## Run a budgeted study

With `tiny_cache` set to the prepared cache, run the smoke matrix for 128 training targets per candidate. The five candidates share development validation with a context of 16. The smoke uses one seed and checks the execution paths. [Smoke matrix](configs/study-smoke.toml)

```bash
OMP_NUM_THREADS=1 uv run --locked efficient-transformer-training-engine study \
  --data "$tiny_cache" --config configs/study-smoke.toml --run-dir runs/study-smoke
```

Copy the TOML to change the candidate matrix or protocol. Each `[[candidates]]` entry has a unique name and optional `model` and `training` overrides. Set the common model seeds and validation context in `[study]`. Keep the device and validation batch size common to all candidates. The base training configuration supplies the schedule horizon through `schedule_steps` or `max_steps`.

| `protocol` in `[budget]` | Required fields | Optional field |
| --- | --- | --- |
| `"tokens"` | `train_tokens` | |
| `"parameters"` | `train_tokens`, `target_parameters` | `parameter_tolerance`, a fraction defaulting to `0.05` |
| `"wall_time"` | `train_seconds` | |
| `"peak_memory"` | `train_tokens`, `peak_allocated_cuda_bytes` | |

Use a separate run directory for each protocol. The wall-time budget measures active training updates. The peak-memory protocol requires the CUDA environment above and `device = "cuda"` in `[training]`. Set `cuda_headroom_bytes` in `[study]` to reserve some live free device memory during feasibility screening. Start with bounded probe and training budgets when checking a new device. [Measurement and selection rules](DESIGN.md#budgeted-candidate-studies)

Read `summary.json` for outcomes, search costs, selection, and Pareto frontiers. `plan.json` records the immutable study inputs and environment. The `trials/` tree contains probe reports and per-attempt results, training metrics, and checkpoints where available. Repeat the command with the same configuration, cache, environment, and directory to reuse finished trials and retry interrupted ones from their original seed.

## Analyze and finalize a study

The [research report](REPORT.md) and its [evidence bundle](docs/evidence/m10/README.md) can be read directly from a checkout. The commands below generate reports from complete local study directories.

Run the controlled [CPU matrix](configs/m10-cpu.toml) with the same prepared TinyStories cache and one CPU thread. The parameter and time profiles replace only the budget table. Use separate run directories for each protocol.

```bash
OMP_NUM_THREADS=1 uv run --locked efficient-transformer-training-engine study \
  --data "$tiny_cache" --config configs/m10-cpu.toml --run-dir runs/controlled-tokens
OMP_NUM_THREADS=1 uv run --locked efficient-transformer-training-engine study \
  --data "$tiny_cache" --config configs/m10-cpu.toml --budget configs/m10-parameters.toml \
  --run-dir runs/controlled-parameters
OMP_NUM_THREADS=1 uv run --locked efficient-transformer-training-engine study \
  --data "$tiny_cache" --config configs/m10-cpu.toml --budget configs/m10-wall-time.toml \
  --run-dir runs/controlled-wall-time
```

Set `final_evaluation = true` before training to declare a final study. Once the matrix and validation selection are frozen, finalize the selected checkpoints and export the report. The figure command uses the optional uv analysis group and requires a new output directory. A report can also be generated before finalization from development metrics alone.

```bash
OMP_NUM_THREADS=1 uv run --locked efficient-transformer-training-engine finalize \
  --data "$tiny_cache" --study runs/controlled-tokens
uv run --locked --group analysis efficient-transformer-training-engine report \
  --study runs/controlled-tokens --output runs/report-tokens --reference conventional
```

The report contains `trials.csv`, paired `ablations.csv`, `report.json`, and figures backed by the available measurements. When held-out scoring finishes, `heldout/summary.json` includes the per-seed cross-entropy, perplexity, and scored-target count. Repeating `finalize` reuses committed scores. [Experiment protocols](EXPERIMENTS.md)

## Run the bounded CUDA study

Use the CUDA environment from the precision section. Check that PyTorch can see a device, then run the hardware-gated tests. The analysis group supplies Matplotlib for the test that generates memory figures.

```bash
UV_PROJECT_ENVIRONMENT=artifacts/cuda-venv uv run --no-sync python -c \
  'import torch; assert torch.cuda.is_available(), "CUDA device unavailable"; print(torch.cuda.get_device_name())'
UV_PROJECT_ENVIRONMENT=artifacts/cuda-venv uv run --no-sync pytest -q -rs \
  tests/test_analysis.py tests/test_experiments.py tests/test_profiling.py tests/test_training.py -k cuda
```

Run the [bounded CUDA matrix](configs/m10-local-cuda.toml) with the same prepared TinyStories cache used for the CPU studies. Choose a fresh study directory when moving from an unavailable-device run to working hardware. Study plans retain the original device and terminal outcomes.

```bash
UV_PROJECT_ENVIRONMENT=artifacts/cuda-venv uv run --no-sync efficient-transformer-training-engine study \
  --data "$tiny_cache" --config configs/m10-local-cuda.toml --run-dir runs/controlled-peak-cuda
```

If the study selects a feasible winner, finalize its checkpoints and generate the report in the CPU environment. Review the memory figures and per-trial precision and allocation fields alongside the previously recorded CPU studies.

```bash
UV_PROJECT_ENVIRONMENT=.venv OMP_NUM_THREADS=1 uv run --locked efficient-transformer-training-engine finalize \
  --data "$tiny_cache" --study runs/controlled-peak-cuda
UV_PROJECT_ENVIRONMENT=.venv uv run --locked --group analysis efficient-transformer-training-engine report \
  --study runs/controlled-peak-cuda --output runs/report-peak-cuda --reference conventional
```
