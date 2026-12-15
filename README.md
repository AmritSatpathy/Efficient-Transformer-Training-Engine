# Efficient Transformer Training Engine

A single-device research engine for training and profiling small decoder-only Transformers. It compares architecture and runtime choices under matched token and parameter budgets, fixed training time, and fixed GPU memory. The engine records feasibility failures and search costs, selects candidates on development data, and ties final held-out scores to frozen checkpoints.

**[Interactive Project Showcase](https://satpathy-amrit.vercel.app/projects/transformer-engine)**

Explore the decoder architecture, inspect causal attention head by head, estimate model resources, and browse measured training curves, ablations, and Pareto frontiers. The browser attention playground uses small PyTorch-exported fixtures and deterministic synthetic examples for other shapes. The calculator uses analytical estimates. The dashboard reads recorded experiments. Training, profiling, and checkpoint evaluation run in the Python engine.

## Motivation

A model that fits a laptop GPU may still miss a time budget, and the fastest update may produce a worse model at equal token exposure. The engine makes those constraints explicit so practitioners can choose model and training settings for small-scale language-model research, classroom experiments, or hardware-limited prototyping. It asks whether changing attention, position encoding, block design, optimizer, or execution strategy changes the best feasible configuration.

## Architecture

```mermaid
flowchart LR
    Hub["Pinned TinyStories revision"] --> Prep["Filter, split and fit byte-level BPE"]
    Prep --> Cache["Tokenizer, token streams and manifest"]
    Cache --> Train["Pack train and development batches"]
    Train --> Decoder["Pre-norm causal decoder"]
    Config["TOML model, runtime and budget settings"] --> Run["Trainer, profiler and study planner"]
    Decoder <--> Run
    Run --> Artifacts["Metrics, trial records and checkpoints"]
    Artifacts --> Finalize["Freeze development winner and checkpoints"]
    Cache --> Finalize
    Finalize --> Receipts["Held-out scores and receipts"]
    Artifacts --> Report["Report tables and figures"]
    Receipts --> Report
    Cache --> Generate["Autoregressive generation"]
    Artifacts --> Generate
```

Python 3.12 and uv provide the CLI and locked environment. PyTorch implements tensors, autograd, optimizers, CUDA autocast and SDPA. Hugging Face Datasets streams the source corpus and Tokenizers fits byte-level BPE. NumPy backs the memory-mapped token streams, FileLock coordinates local writers, and the analysis group adds Matplotlib. Pytest exercises the Python engine. The companion showcase uses static HTML, CSS and JavaScript ES modules.

## Technical approach

- **Decoder.** The baseline uses multi-head attention, learned positions, LayerNorm and GELU. Blocks use pre-normalized attention and FFN residuals. Final normalization feeds a bias-free vocabulary projection, tied to the token embedding by default. Q, K and V come from a fused projection. For head width `d`, attention applies `softmax(QKᵀ / √d + causal_mask)V`. GQA and MQA share K and V across query heads, shrinking the projections while the reference backend still materializes one score matrix per query head.
- **Positions and blocks.** RoPE rotates adjacent Q and K features by angle `p × 10000^(−2i/d)` for position `p` and pair `i`. RMSNorm applies `γ ⊙ x / √(mean(x²) + ε)` with a higher-precision reduction for low-precision inputs. SwiGLU computes `down(SiLU(gate(x)) ⊙ up(x))`. The study uses a SwiGLU width near two-thirds of the GELU width to approximately match projection FLOPs.
- **Parameter accounting.** Let `D` be model width, `K = Hkv × d` the width of one KV projection, `F` the FFN width, `V` vocabulary, `C` context and `L` depth. The tied decoder has `VD + P + L(A + M + 2N) + N` parameters, plus `VD` if untied. The position term `P` is `CD` for learned positions and zero for RoPE. The attention term `A` is `2(D+K)(D+1)`, including bias. The FFN term `M` is `2DF+F+D` for GELU or `3DF+2F+D` for SwiGLU. A norm contributes `N=2D` for LayerNorm or `N=D` for RMSNorm.
- **Training and resume.** With valid target counts `nᵢ` and summed cross-entropies `Sᵢ`, each micro-batch backpropagates `Sᵢ / Σnᵢ`. A short or padded tail therefore contributes in proportion to its valid targets. The trainer clips accumulated gradients and supports SGD, Adam and AdamW, linear warmup, cosine decay, interval validation and early stopping. The training path uses PyTorch optimizers and ships reference implementations for inspecting the update rules. The latest checkpoint includes optimizer, scaler, random state and the next data cursor. Best decoder weights are saved for inference.
- **Execution and profiling.** The grouped reference backend serves as a baseline for PyTorch SDPA. Eligible PyTorch kernels depend on shape and hardware. CPU SDPA expands shared K/V for compatibility, and the engine falls back to grouped reference attention when PyTorch reports no eligible kernel. CUDA FP16 uses gradient scaling and unscales before clipping. Native BF16 and FP16 use autocast with FP32 weights and optimizer state. Block activation checkpointing preserves dropout RNG and trades recomputation for saved activations. The profiler records phase and update timings, scored targets, dispatch, and CUDA allocated and reserved peaks. Its FLOP estimate counts dense matmuls at two FLOPs per multiply-add, models backward and recomputation, and excludes pointwise and optimizer work.
- **Generation and evaluation.** Generation supports greedy or seeded temperature, top-k and top-p sampling. It recomputes the current context window per token. A study must opt in to final evaluation before training. Finalization hashes the selected terminal checkpoint for each seed, evaluates in CPU FP32 and writes a per-seed receipt. Subsequent invocations reuse committed scores and decline to replay an interrupted held-out pass.

## Dataset and workload

The studies use synthetic English short stories from Eldan and Li's TinyStories, pinned to revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. The dataset card lists CDLA-Sharing-1.0. [Pinned dataset card and license](https://huggingface.co/datasets/roneneldan/TinyStories/blob/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/README.md)

Preparation filters normalized exact duplicates and uses a seeded content hash to partition the official validation split into development and test. It fits BPE on official training documents only, appends an end-of-document delimiter, and packs each split into shifted input/target windows without losing boundary transitions between adjacent windows. The controlled cache has 32 train, eight development and eight test documents, vocabulary 512, 2,508 scored development targets and 2,085 held-out targets per seed. `prepare-data` reconstructs the tokenizer and token caches. The manifest records input revisions, package versions, split and token digests, and the tokenizer hash. [Recorded manifest](docs/evidence/m10/tinystories-manifest.json)

## Experimental methodology

The conventional reference competes with a modern arm (GQA, RoPE, RMSNorm, SwiGLU), a system-optimized arm (SDPA and checkpointing, with FP16 in the CUDA matrix), their combination, and single-factor or smaller-model arms. The research hypothesis is that execution choices can reduce resource use while architecture choices can shift loss, with the winning configuration dependent on the constraint. The planner prescreens setup and feasibility, then records completed, rejected and failed trials and their costs.

Each main protocol pairs model seeds 42 and 43 and fixes the prepared cache, target order, development context and validation batch size within the comparison. Selection minimizes mean final development cross-entropy over complete seed sets, with estimated FLOPs, parameter count and candidate name as tie-breakers. Cross-entropy is mean negative log-likelihood per valid next-token target in nats. Perplexity is its exponential. Active wall time covers synchronized updates and batch retrieval, with probe, validation and checkpoint work tracked outside that budget. The memory frontier uses the largest measured allocated peak across seeds. Pareto points minimize development loss and one resource independently. The optimizer screen gives Adam and AdamW the same grid and checks their development results on three different seeds. [Frozen CPU matrix](configs/m10-cpu.toml), [CUDA matrix](configs/m10-local-cuda.toml), [optimizer screen](configs/m10-optimizer-screen.toml)

The CPU studies used PyTorch 2.15.0+cpu in one thread, with a two-layer width-32 baseline and evaluation context 16. The GPU studies used PyTorch 2.15.0+cu132 on a 4 GiB RTX 3050 Ti Laptop GPU, with a four-layer width-256 baseline and evaluation context 128. [CPU trial records](docs/evidence/m10/tokens.json), [GPU trial records](docs/evidence/m10/peak-memory.json), [hardware record](docs/evidence/m10/cuda-hardware.csv)

## Results and findings

| Protocol | Per-trial budget | Accepted / rejected | Selected arm | Mean development CE | Mean held-out CE |
| --- | --- | ---: | --- | ---: | ---: |
| [Matched tokens](docs/evidence/m10/tokens.json) | 2,048 targets | 32 / 2 | RoPE | 5.915681 | 5.912691 |
| [Matched parameters](docs/evidence/m10/parameters.json) | 42,880 ±9%, 2,048 targets | 30 / 4 | RoPE | 5.915681 | 5.912691 |
| [Fixed active time](docs/evidence/m10/wall-time.json) | 0.45 s | 32 / 2 | MQA | 5.869684 | 5.866341 |
| [Fixed CUDA memory](docs/evidence/m10/peak-memory.json) | 1 GiB allocated, 8,192 targets | 18 / 0 | BF16 | 5.329714 | 5.314921 |

![Development cross-entropy versus measured peak GPU allocation](docs/evidence/m10/peak-memory-pareto.svg)

- On the CPU matched-token study, RoPE changed development CE by −0.018902 and RMSNorm by +0.002053 against the conventional baseline. The SwiGLU delta changed sign across seeds. The matched-token compute frontier uses estimated matmul work. [Paired results](docs/evidence/m10/tokens.json), [compute frontier](docs/evidence/m10/tokens-pareto-compute.svg)
- On CUDA, the conventional arm peaked at 84.62 MiB allocated, BF16 at 78.24 MiB, and the system-optimized arm at 64.27 MiB. BF16 had the lowest mean development CE among these trials, with a loss delta that changed sign across seeds. The combined arm used less memory than the system-optimized arm and had higher loss. All configurations fit the declared cap on the working device. An earlier attempt recorded 18 setup rejections when CUDA was unavailable. [Measured peaks and ablations](docs/evidence/m10/peak-memory.json), [setup rejections](docs/evidence/m10/cuda-unavailable.json)
- Adam and AdamW each selected learning rate 0.001 and zero weight decay. Both reached mean development CE 5.193771 on the independent confirmation seeds, where the decay rules give the same update. [Screen](docs/evidence/m10/optimizer-screen.json), [confirmation](docs/evidence/m10/optimizer-confirmation.json)

The results are measured training runs on a synthetic corpus. The [technical research report](REPORT.md) includes complete ablation and search-cost tables. The [evidence index](docs/evidence/m10/README.md) maps the portable JSON, SVGs, hardware record and held-out summaries to their original measurements.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run from the checkout root. The lock selects CPU PyTorch on Linux and Windows. The analysis group is required for plotting and the full regression suite. Models train from initialization. `prepare-data` reconstructs the tokenizer and corpus cache from the pinned source on first use.

```bash
uv python install 3.12
uv sync --locked --group analysis
uv run --locked efficient-transformer-training-engine prepare-data \
  --train-documents 32 --validation-documents 8 --test-documents 8 \
  --vocab-size 512 --split-seed 42
```

Use the cache directory printed by the data command. With a populated cache and the locked dependencies installed, set `HF_HUB_OFFLINE=1` and add `--offline` to `uv run` to reuse it without Hub access. Dataset files, checkpoints, and derived outputs stay in ignored local directories.

### CUDA environment

On Linux or WSL with a compatible NVIDIA driver, use a separate environment and the PyTorch wheel for your CUDA runtime. The verified RTX 3050 Ti environment used the CUDA 13.2 wheel below. Use `--no-sync` for commands in this environment to preserve the chosen wheel. BF16 requires native device support. [CUDA 13.2 wheel index](https://download.pytorch.org/whl/cu132/torch/)

```bash
UV_PROJECT_ENVIRONMENT=artifacts/cuda-venv uv sync --locked --group analysis
uv pip install --no-config --python artifacts/cuda-venv/bin/python --reinstall-package torch \
  --index-url https://download.pytorch.org/whl/cu132 'torch==2.15.0'
UV_PROJECT_ENVIRONMENT=artifacts/cuda-venv uv run --no-sync python -c \
  'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
```

If WSL CUDA initialization fails and a loader trace shows the guest `libnvidia-ptxjitcompiler.so.1` being loaded, locate the active Windows driver directory under `/usr/lib/wsl/drivers/` containing the loaded `libcuda.so.1.1` and its matching compiler. Set `wsl_cuda_driver_dir` to that directory, then apply `export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$wsl_cuda_driver_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"` in the shell running the jobs. [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/)

## Quick start

The smoke TOML runs six CPU training updates. Set `tiny_cache` to the prepared directory, and use a new output directory. This sequence pauses at update three, resumes to completion, then generates a short continuation from the resulting checkpoint.

```bash
tiny_cache=/path/to/printed/cache/directory
export OMP_NUM_THREADS=1
uv run --locked efficient-transformer-training-engine train \
  --data "$tiny_cache" --config configs/smoke.toml --run-dir runs/smoke --pause-after-step 3
uv run --locked efficient-transformer-training-engine train \
  --data "$tiny_cache" --config configs/smoke.toml --run-dir runs/smoke --resume
uv run --locked efficient-transformer-training-engine generate \
  --data "$tiny_cache" --checkpoint runs/smoke/last.pt \
  --prompt 'Once upon a time' --max-new-tokens 12 --temperature 0.8 --top-k 20 --top-p 0.9 --seed 42
```

`run.json` records the effective configuration and prepared-data identity. `metrics.jsonl` records each update. Resume uses the original data and TOML settings. Load checkpoints from trusted sources.

### Benchmark and reproduce experiments

Profile a few updates and run the small one-seed candidate matrix to check the study and report entry points. Report tables and figures are written to a new output directory.

```bash
mkdir -p runs
uv run --locked efficient-transformer-training-engine profile \
  --data "$tiny_cache" --config configs/smoke.toml --warmup-steps 2 --steps 3 \
  --trace runs/profile.trace.json > runs/profile.json
uv run --locked efficient-transformer-training-engine study \
  --data "$tiny_cache" --config configs/study-smoke.toml --run-dir runs/study-smoke
uv run --locked --group analysis efficient-transformer-training-engine report \
  --study runs/study-smoke --output runs/report-smoke --reference conventional
```

Use the recorded manifest and one CPU thread for the controlled comparisons. Use separate output directories. The parameter and time overlays replace only the CPU matrix's budget. These runs reproduce the protocol, and timings depend on the machine and load.

```bash
OMP_NUM_THREADS=1 uv run --locked efficient-transformer-training-engine study \
  --data "$tiny_cache" --config configs/m10-cpu.toml --run-dir runs/controlled-tokens
OMP_NUM_THREADS=1 uv run --locked efficient-transformer-training-engine study \
  --data "$tiny_cache" --config configs/m10-cpu.toml --budget configs/m10-parameters.toml \
  --run-dir runs/controlled-parameters
OMP_NUM_THREADS=1 uv run --locked efficient-transformer-training-engine study \
  --data "$tiny_cache" --config configs/m10-cpu.toml --budget configs/m10-wall-time.toml \
  --run-dir runs/controlled-wall-time
UV_PROJECT_ENVIRONMENT=artifacts/cuda-venv uv run --no-sync efficient-transformer-training-engine study \
  --data "$tiny_cache" --config configs/m10-local-cuda.toml --run-dir runs/controlled-peak-cuda
```

The controlled profiles declare final evaluation. Once a study has selected its complete validation winner, run `finalize` in the CPU environment. Then run `report` for the same study. The held-out scorer uses `last.pt` for each selected seed. The report can also regenerate development tables from historical trial records when the raw study directory is available. [Recorded run locations and SHA-256 values](docs/evidence/m10/sources.json)

```bash
OMP_NUM_THREADS=1 uv run --locked efficient-transformer-training-engine finalize \
  --data "$tiny_cache" --study runs/controlled-tokens
uv run --locked --group analysis efficient-transformer-training-engine report \
  --study runs/controlled-tokens --output runs/report-tokens --reference conventional
```

The optimizer comparisons use the same `study` entry point with [the screen TOML](configs/m10-optimizer-screen.toml) and [the development-only confirmation TOML](configs/m10-optimizer-confirmation.toml). The separate runs each require their own output directory. `plan.json`, `summary.json` and `trials/` preserve settings, budgets, results and search costs. Each study can resume with its original inputs and environment. The profile also accepts a copied smoke TOML with `attention_backend = "sdpa"` under `[model]` for a paired dispatch check.

## Testing

```bash
# Full CPU suite, including integration and evidence-contract tests
OMP_NUM_THREADS=1 uv run --locked --group analysis pytest -q -rs
# Local-data model and training smoke tests
OMP_NUM_THREADS=1 uv run --locked pytest -q tests/test_model_integration.py tests/test_training.py
# Full suite on a compatible CUDA machine after the separate environment setup
OMP_NUM_THREADS=1 UV_PROJECT_ENVIRONMENT=artifacts/cuda-venv uv run --no-sync pytest -q -rs
```

The Python suite uses local fixtures. The CPU build skips CUDA tests. The data-loader integration test uses spawned workers and needs local IPC support.

The production page is served from `public/projects/transformer-engine/` in the separate portfolio repository. The locally preserved `showcase/` directory is a self-contained preview and contains the export tools and regression harnesses. A fresh engine checkout contains the portable experiment exports. The local preview is excluded from its Git checkout and is available in the preservation archive. From a workspace containing `showcase/`, run the following with Node.js 18 or later. The preview has no build step. Browse `http://localhost:8777/` after starting the server.

```bash
node showcase/data/validate.mjs
node showcase/data/_domtest.mjs
node showcase/data/_xcheck.mjs
uv run --locked python -m http.server 8777 --directory showcase
```

Regenerate `data/fixtures.json` with `uv run --locked python showcase/data/gen_fixtures.py`. Regenerate `data/training-curves.json` with `uv run --locked python showcase/data/gen_curves.py` in the workspace containing the retained historical `runs/`. The preview's bundled experiment JSON and CSV are copies of the portable evidence. Regeneration and previewing are local operations. The portfolio site owns deployment.

## Repository structure

```text
README.md                              Project guide and reproduction commands
REPORT.md                              Detailed research results verified by tests
configs/                               Training, profiling smoke and study TOMLs
src/efficient_transformer_training_engine/
  data/                                Corpus, tokenizer and packed streams
  model/                               Decoder, attention, position and loss
  training/                            Updates, checkpoints and generation
  profiling/                           Update timings, dispatch and resource metrics
  experiments/                         Budgets, selection, reports and held-out scoring
tests/                                 Unit, integration, CUDA and evidence tests
docs/evidence/m10/                     Frozen measurements, figures and provenance
pyproject.toml, uv.lock, .python-version, .gitignore
```

## Limitations

The corpus is a small, source-order sample of synthetic English stories. Exact deduplication leaves possible paraphrase overlap. Two main study seeds and one GPU characterize this workload and provide limited estimates of variation. The CPU and GPU studies use different model sizes, evaluation contexts and training budgets. All nine CUDA configurations fit the memory ceiling on the tested device, and the allocator peaks cover PyTorch memory. The estimated FLOPs and browser calculator omit kernel-specific work and external allocations. Device load, thermals, kernel dispatch and software versions can affect timing. The trainer is single-device, generation recomputes its context, and the evaluation measures next-token loss. Story quality, multi-device scaling and production serving remain unevaluated. Portable evidence includes held-out summaries and checkpoint digests. Exact replay of historical weights requires the original local checkpoints.

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) and [TinyStories](https://arxiv.org/abs/2305.07759).
- [Multi-Query Attention](https://arxiv.org/abs/1911.02150), [Grouped-Query Attention](https://arxiv.org/abs/2305.13245), and [RoFormer](https://arxiv.org/abs/2104.09864).
- [RMSNorm](https://arxiv.org/abs/1910.07467), [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), and [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101).
- [FlashAttention](https://arxiv.org/abs/2205.14135), [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556), and [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).
