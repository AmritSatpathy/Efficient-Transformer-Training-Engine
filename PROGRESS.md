# Progress

## 2026-12-10

- Confirmed the working directory and Git root both resolve to `/home/amritsat/WorkSpace/Efficient-Transformer-Training-Engine`. The repository began on `main` without commits, with an empty README and starter uv package.
- Verified Python 3.12.3, uv 0.13.13, PyTorch 2.15.0+cpu, WSL2 kernel 6.6.87.2, and CUDA Toolkit 12.0.140. PyTorch reported zero visible CUDA devices. Outside the sandbox, `/dev/dxg` was present, NVML initialization failed, and the CUDA driver returned status 100 with zero devices. GPU model, driver version and available memory remain unmeasured.
- **M0 complete.** Verified all eleven requested papers, four official PyTorch documentation topics, and the official TinyStories source. Checked all 12 milestone acceptance rows and local documentation links. Published the research notes, design, risk assessment and planned comparison protocols.
- **M1 complete.** Implemented pinned TinyStories streaming, normalized exact-match exclusion, train-only byte-level BPE, atomically published token streams, context-length packing, and seeded single-process and spawned-worker loaders. Added a CLI and CPU quickstart. The uv lock and generated-artifact ignore paths were verified.
- **Tests.** `uv run --locked --offline pytest -q -rs` passed all **19 tests** with local socket IPC available. In the restricted sandbox, **18 passed and one skipped** because the test's two-worker path requires local socket IPC. The suite uses local data fixtures.
- **Official data smoke.** Independently prepared the pinned Hub revision twice with the command below. Both builds produced byte-identical manifests, tokenizer files and three token streams. Both caches opened offline. Context length 32 yielded input and target batches of shape `[4, 32]` for each split.

```bash
uv run --locked efficient-transformer-training-engine prepare-data \
  --cache-dir artifacts/m1-smoke --train-documents 32 \
  --validation-documents 8 --test-documents 8 --vocab-size 512
```

| Split | Documents | Stream tokens including EOS | Packed windows at context 32 |
| --- | ---: | ---: | ---: |
| Train | 32 | 8,316 | 260 |
| Validation | 8 | 2,509 | 79 |
| Held-out test | 8 | 2,086 | 66 |

### M2 baseline decoder

- **M1 reverified.** A fresh build through the official Hub path produced a byte-identical manifest, tokenizer and three split files for the pinned 32/8/8-document configuration. Both prior caches opened offline. Verified split sizes, token checksums, and context-32 batch shapes. The first regression run exposed two fixture failures caused by a read-only Hugging Face home cache. The local Parquet fixture now uses a temporary cache and the full suite covers both DataLoader worker modes.
- **M2 complete.** Added a configurable pre-LayerNorm decoder with learned positions, fused QKV projections, explicit causal MHA, GELU, dropout, optional tied embeddings, depth-scaled residual initialization, and distinct trainable parameter counts. Added token-summed and token-mean cross-entropy for the existing packed labels. [Baseline decision](docs/decisions/0002-decoder-baseline.md)
- **Regression suite.** `OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 uv run --locked --offline pytest -q -rs` passed **48 tests** with local socket IPC available. In the restricted sandbox, **47 passed and one skipped** because the M1 worker test needs local socket IPC. The targeted model suite passed **29 tests** covering configuration and shapes, analytic counts with and without tying, causal prefix invariance, attention outputs and gradients against PyTorch in FP64, initialization, dropout, ignored targets and tiny-batch overfitting.
- **Tiny-batch overfit.** With seed 42, the two-layer CPU decoder took 40 AdamW updates on a synthetic packed batch with 11 valid targets. Mean cross-entropy fell from **2.771738 to 0.006927**, which is **0.25%** of the initial loss and satisfies the M2 threshold of at most 10%.
- **TinyStories integration.** Verified a CPU forward and backward pass on a cached official training batch. The decoder had **42,880 trainable parameters**, logits of shape `[4,32,512]`, 128 valid targets and finite gradients. The overfit test and the real-data smoke check are correctness checks.

### M3 training and decoding

- **M2 reverified.** The 29 baseline acceptance tests passed again. The seeded overfit check reproduced the mean loss change from 2.771738 to 0.006927.
- **M3 complete.** Added a single-device FP32 AdamW trainer with token-weighted gradient accumulation, clipping, warmup and cosine scheduling, exact scored-token and update limits, validation and early stopping. Each update records structured metrics and throughput. Added atomic checkpoints, deterministic resume with a saved epoch cursor, and greedy, temperature, top-k and top-p generation. [Training and checkpoint decision](docs/decisions/0003-training-and-resume.md)
- **Regression tests.** `OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 uv run --locked --offline pytest -q -rs` passed **82 tests** with local socket IPC available. The restricted sandbox passed **81 tests** and skipped the two-worker M1 test. The M3 tests verify unequal-target accumulation against a combined batch, clipping, exact budgets, best-checkpoint selection, checkpoint and log recovery, RNG state, sampling, and both CLI paths. Interrupted and uninterrupted CPU runs with dropout matched in data order, learning rates, model weights, and optimizer state.
- **Official TinyStories CPU smoke.** Used the pinned 32/8/8-document cache and [smoke profile](configs/smoke.toml) with seed 42. Paused at update 3 and resumed through update 6. The resumed run matched uninterrupted weights, learning rates and loss records exactly, excluding wall-clock metrics. It scored **768 training targets** and **2,508 validation targets**. The final validation cross-entropy was **6.200783** and perplexity was **493.135**. Checkpoint generation with temperature 0.8, top-k 20 and top-p 0.9 produced 12 tokens from the prompt “Once upon a time”. The short completion was fragmented and included replacement characters. This single-seed smoke provides execution evidence for M3.

### M4 attention and positioning

- **M3 reverified.** All 34 training and generation acceptance tests passed before the M4 change. Loaded the actual M3 final checkpoint with bitwise-identical CPU logits before and after the change. A checkpoint captured with the M3 code at update 3 also resumed through update 6 under M4. Its final model weights, optimizer state, losses, learning rates, and validation records matched the original M3 run exactly.
- **M4 complete.** Added configurable KV head sharing for MHA, GQA, and MQA, and independent learned or rotary positions. Grouped matrix multiplications consume K and V at their projected head count. The learned-position MHA defaults retain the previous projection and checkpoint layouts. [Design decision](docs/decisions/0004-grouped-attention-and-rotary.md)
- **Regression tests.** `OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 uv run --locked --offline pytest -q -rs` passed **115 tests** with local socket IPC available. The restricted sandbox passed **114** and skipped the two-worker M1 test. The targeted attention, training, and generation suite passed **67 tests**. New coverage checks configuration constraints, forward and backward agreement with PyTorch SDPA in FP64 for all six attention and position combinations, RoPE pair rotations and relative-position identity, causal prefixes, parameter counts, legacy resume, and configurable CLI paths.
- **Parameter counts.** For the tied CPU smoke decoder with vocabulary 512 and context 32, MHA, GQA, and MQA have **42,880**, **40,768**, and **39,712** trainable parameters with learned positions. With RoPE the same layouts have **41,856**, **39,744**, and **38,688** parameters. The score tensors remain quadratic in sequence length and scale with query-head count. [Count breakdown](EXPERIMENTS.md#reference-model-parameter-counts)
- **GQA and RoPE CPU smoke.** The official TinyStories cache exercised CLI training, pause at update 1, resume through update 2, and checkpoint generation. The run scored **256 training targets** and **2,508 validation targets**. Final validation cross-entropy was **6.225861**. The greedy smoke completion repeated a single token. This check verified execution for the configured variant.

## 2026-12-11

### M5 normalization and feedforward

- **M4 reverified.** The 67 targeted attention, training, and generation tests passed before the M5 change, including reference SDPA output and gradient checks, rotary identities, and parameter counts. Actual M3 and M4 checkpoints preserved bitwise-identical CPU logits. The paused pre-M5 GQA+RoPE run resumed with bitwise-identical model and optimizer state and matching non-timing metrics.
- **M5 complete.** Added independent LayerNorm or RMSNorm and GELU or SwiGLU options. Both normalization choices use epsilon `1e-5`. RMSNorm uses gain only and promotes FP16 and BF16 inputs before squaring. Both feedforward choices use biased projections and expose the chosen branch width through `ffn_dim`. LayerNorm and GELU remain the defaults and preserve the previous parameter layout. [Design decision](docs/decisions/0005-normalization-and-feedforward.md)
- **Tests.** The targeted normalization, feedforward, and training suite passed **38 tests**. `OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 uv run --locked --offline pytest -q -rs` passed **128 tests** in the sandbox. The remaining two-worker M1 test passed in a separate run with local socket access, accounting for all **129 tests**. Coverage includes FP64 output and gradient comparisons, reduced-precision RMS arithmetic on CPU, independent selection and parameter counts, legacy checkpoints, and the combined GQA, RoPE, RMSNorm, and SwiGLU CLI path.
- **Cost accounting.** At decoder width 32, GELU width 128 has **8,352** FFN parameters and **16,384** forward matrix FLOPs per token per block. SwiGLU width 85 has **8,362** FFN parameters and **16,320** forward matrix FLOPs under the same convention. Biases are included in parameter counts. The FLOP estimates exclude bias additions and nonlinear operations, including the SwiGLU gate product. [Cost breakdown](EXPERIMENTS.md#normalization-and-feedforward-costs)

#### Matched-budget CPU smoke

Ran each configuration for two CPU updates and 256 scored training targets from the same pinned TinyStories cache. All used seed 42, learned positions, MHA, tied embeddings, and the same validation set with 2,508 targets. Different FFN shapes change the initialization draws even with a shared seed. These short single-seed runs verify training and validation.

| Normalization | FFN | FFN width | Trainable parameters | Final validation cross-entropy |
| --- | --- | ---: | ---: | ---: |
| LayerNorm | GELU | 128 | 42,880 | 6.236799 |
| LayerNorm | SwiGLU | 85 | 42,900 | 6.229390 |
| RMSNorm | GELU | 128 | 42,720 | 6.237977 |
| RMSNorm | SwiGLU | 85 | 42,740 | 6.230384 |

### M6 optimizers and schedules

- **M5 reverified.** All **38** targeted normalization, feedforward, and training tests passed before M6. Recomputed the width-128 GELU and width-85 SwiGLU parameter counts and forward matrix FLOPs from their model projections. A paused M5 RMSNorm and SwiGLU AdamW checkpoint resumed through its final update with bitwise-identical CPU model weights and optimizer state, and matching loss, learning-rate, and validation records.
- **M6 complete.** Added educational plain SGD, Adam, and AdamW with dense updates, parameter-group options, and optimizer state round trips. Adam uses coupled L2 and AdamW uses decoupled decay. Training selects the corresponding PyTorch optimizer and defaults to AdamW for both new and legacy configurations. The learning rate still follows the absolute optimizer step and the saved warmup and cosine settings. [Design decision](docs/decisions/0006-optimizers-and-schedules.md)
- **Tests.** The targeted optimizer and training suite passed **55 tests**. `OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 uv run --locked --offline pytest -q -rs` passed **157 tests** in the sandbox. The remaining two-worker M1 test passed separately with local socket access, accounting for all **158 tests**. Coverage includes deterministic FP64 equivalence to PyTorch, moment and per-parameter step checks, zero and absent gradients, nonzero decay, serialization, invalid inputs, legacy resume, optimizer selection, schedule endpoints, and exact CPU resume through warmup and the cosine floor for all three PyTorch optimizers.
- **Optimizer comparison plan.** Defined a matched screening allowance of 18 runs and 294,912 scored training targets per optimizer, with paired seeds and fixed validation coverage. This plan covers learning-rate and decay sensitivity, convergence, and training stability in M10. [Tuning budget](EXPERIMENTS.md#planned-optimizer-tuning-budget)

#### Optimizer CPU smoke

Ran each built-in optimizer for four CPU updates and 512 scored training targets on the pinned TinyStories cache with seed 42 and weight decay 0.01. Each run used the same batch order, model, and learning rates of 0.001, 0.000775, 0.000325, and 0.0001. Final validation scored 2,508 targets. The shared learning rate and short, single-seed budget verify the training paths and checkpoint configuration.

| PyTorch optimizer | Final update training cross-entropy | Final validation cross-entropy |
| --- | ---: | ---: |
| SGD | 6.242256 | 6.246703 |
| Adam | 6.226443 | 6.221784 |
| AdamW | 6.225624 | 6.220809 |

## 2026-12-12

### M7 mixed precision and activation checkpointing

- **M6 reverified.** All **55** targeted optimizer and training tests passed before M7. An actual pre-M7 Adam checkpoint also resumed under the new configuration defaults and reproduced the uninterrupted CPU weights, optimizer state, learning rates, and losses exactly.
- **M7 implemented.** Added runtime selection of FP32, CUDA FP16, and native CUDA BF16 with explicit, reported FP32 fallback. FP16 uses a single dynamic loss scale for each accumulation group and unscales before clipping. Overflowed attempts consume their data and schedule slot and are recorded as skips. The checkpoint stores effective precision and scaler state. Per-block non-reentrant activation checkpointing preserves dropout RNG and is independently configurable. FP32 and activation checkpointing off remain the defaults. [Design decision](docs/decisions/0007-mixed-precision-and-activation-checkpointing.md)
- **Tests.** The targeted precision and training suite passed **49 tests** with **2 CUDA skips**. The sandbox full suite passed **171 tests** with those two skips plus the existing two-worker DataLoader socket skip. The DataLoader test passed separately with local socket access, for **172 passing tests and 2 CUDA skips** overall. The tests cover bitwise CPU output, gradient, and RNG parity with checkpointed dropout, accumulation across unequal valid-target counts, and real CPU GradScaler checks for unscale-before-clip, overflow backoff, skip accounting, and state restoration.
- **CPU TinyStories smoke.** The GQA, RoPE, RMSNorm, and SwiGLU decoder with dropout ran for **3 update attempts and 192 training targets**. FP32 activation checkpointing and the explicit BF16 request that fell back to FP32 both resumed after step 1 and matched uninterrupted weights, optimizer state, and non-timing metrics bit for bit. Final validation cross-entropy was **6.227852** over **2,508 targets** in all three runs.
- **Hardware evidence.** The locked build reported PyTorch 2.15.0+cpu and no CUDA. The out-of-sandbox NVIDIA device listing also failed to initialize NVML. The FP16 and native BF16 CUDA integration cases were skipped on capability. CUDA execution and GPU memory or timing gains remain unverified.

M8–M11 are planned. Comparative model and optimizer quality remain unverified.
