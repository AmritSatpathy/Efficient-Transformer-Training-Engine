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
- **Optimizer comparison plan.** Defined a matched screening allowance of 18 runs and 294,912 scored training targets per optimizer, with paired seeds and fixed validation coverage. This plan covers learning-rate and decay sensitivity, convergence, and training stability in M10. [Tuning budget](EXPERIMENTS.md#optimizer-tuning-budget)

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

### M8 optimized attention and profiling

- **M7 reverified.** The targeted precision and training suite passed **49 tests** with two CUDA skips before M8. A checkpoint saved by M7 with activation checkpointing enabled resumed under M8 and reproduced the original weights, optimizer and scaler state, and non-timing metrics bit for bit.
- **M8 implemented.** Added opt-in PyTorch SDPA with automatic dispatch and a traced reference fallback for missing kernels. Reference attention remains the default. The bounded `profile` command records warmed data, forward, backward, optimizer, and throughput measurements. It also records CUDA allocator peaks when available, parameter and optimizer tensor bytes, estimated training matmul FLOPs, and dispatch evidence from a separate trace. An allocator failure produces an OOM result with its stage and a phase when available. [Design decision](docs/decisions/0008-sdpa-and-training-profiling.md)
- **Tests.** The targeted attention, profiling, and training suite passed **60 tests** with four CUDA skips. `OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 uv run --locked --offline pytest -q -rs` passed **192 tests** in the sandbox with those four skips and the existing two-worker DataLoader skip. The DataLoader case passed separately with local socket access, for **193 passing tests and four CUDA skips** overall. Coverage includes FP64 output and gradient parity, mask and dropout behavior, actual CPU dispatch, simulated missing-kernel fallback and allocator OOM, padded-tail and warmup accounting, CLI trace export, and checkpoint resume.
- **Hardware evidence.** PyTorch reported 2.15.0+cpu and zero visible CUDA devices. The out-of-sandbox NVIDIA listing failed to initialize NVML. The M8 CUDA event, allocator, and dispatch tests skipped on capability. GPU time, memory, dispatch, and CUDA OOM recovery remain unverified.

#### CPU profiling smoke

Ran reference and SDPA sequentially on the pinned TinyStories cache with one CPU thread, seed 42, FP32, two KV heads, and zero dropout in both arms. Each arm warmed up for two updates, measured three updates over **384 scored targets**, then traced one separate update. Both reported **163,072 parameter bytes**, **326,256 optimizer tensor bytes**, and **99,090,432 estimated training matmul FLOPs** over the measured updates. CUDA memory fields were null.

| Attention | Observed backend | Forward ms/update | Backward ms/update | Optimizer ms/update | Data ms/update | Scored targets/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Reference | Reference | 3.448 | 4.240 | 2.093 | 0.400 | 12,262 |
| PyTorch SDPA | CPU flash | 3.402 | 4.274 | 2.941 | 0.471 | 11,240 |

The SDPA trace contains `aten::_scaled_dot_product_flash_attention_for_cpu` and its backward operator. These single-probe timings verify instrumentation on this setup. Local configs, JSON reports, and the trace are in the ignored directory `runs/m8-cpu-smoke-46eVeN/`.

### M9 budget planner

- **M8 reverified.** The previous attention, profiling, and training acceptance suite passed **60 tests** with four CUDA skips. The compatibility suite now also checks that an M8-format SDPA checkpoint resumes to the same weights as uninterrupted CPU training.
- **M9 implemented.** The `study` command takes a curated matrix with paired seeds and one resource protocol. It screens candidates with warmed probes and persists feasibility decisions, OOMs, validation results, and search costs. Restart reuses finished trials and retries an interrupted seed in a separate attempt directory. Selection uses final development validation and reports separate compute, time, and measured-memory Pareto frontiers. [Design decision](docs/decisions/0009-compute-budget-planning.md), [Study quickstart](QUICKSTART.md#run-a-budgeted-study)
- **Tests.** The targeted experiment, SDPA, profiling, and training suite passed **77 tests** with five CUDA skips. `OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 uv run --locked --offline pytest -q -rs` passed **209 tests** with the same five CUDA skips and one sandbox socket IPC skip. The two-worker DataLoader test passed separately with local socket access, for **210 passing tests and five CUDA skips** overall. Tests verify all protocol rules, analytic parameter counts, tie handling, exact target order across packing settings, probe and training OOM simulation, deterministic same-seed retry, and isolation of held-out data. `uv lock --check --offline`, bytecode compilation, and `git diff --check` passed.

#### CPU budget-study smoke

The checked-in five-candidate matrix ran sequentially on the pinned TinyStories cache with one CPU thread and model seed 42. Every accepted trial scored the same **2,508 development validation targets**. Repeating the token study returned byte-identical output and reused all five terminal records.

| Protocol | Declared bound | Recorded outcomes | Total training targets | Probe targets |
| --- | --- | --- | ---: | ---: |
| Tokens | 128 training targets per trial | 5 accepted | 640 | 576 |
| Parameters | 42,880 parameters ±9% and 128 training targets per trial | 4 accepted, 1 rejected on parameter count | 512 | 512 |
| Wall time | 0.12 seconds of active training per trial | 5 accepted, 0.097–0.115 seconds per trial | 2,144 | 576 |
| Peak memory | 256 MiB allocated CUDA memory and 128 training targets per trial | 5 rejected because the CPU build has no CUDA memory measurement | 0 | 0 |

The smoke checks execution, with configs and raw JSON in the ignored `runs/m9-cpu-smoke-uvRUl6/` directory. Live CUDA cap enforcement and allocator OOM recovery remain unverified on hardware. The wall-time bound applies to active updates and allows a trial to be rejected after an overrun. Logged interruption costs omit work lost before it could be recorded.

### M10 controlled runs and analysis

- **M9 reverified.** The targeted suite passed 77 tests with five CUDA skips. The existing M9 token study reopened with its original plan and produced byte-identical results after the M10 changes.
- **Analysis and final scoring implemented.** The `report` command builds per-trial tables, paired ablations, search and failure costs, and SVG figures from committed study artifacts. The `finalize` command requires a study that opted in before training. It freezes the validation winner, terminal checkpoint digests, and evaluation settings, then scores each seed in CPU FP32. Repeated invocations reuse the recorded scores. An interrupted pass remains unresolved to avoid rescoring. [Design decision](docs/decisions/0010-experiment-analysis-and-heldout.md)
- **Tests.** `uv run --locked --offline --group analysis pytest -q -rs` passed 218 tests with five CUDA skips and local socket IPC available. The restricted run passed 217 tests with the same CUDA skips and the two-worker IPC skip. The suite covers paired deltas, provenance consistency, real figure generation, simulated CUDA plotting inputs, held-out opt-in and checkpoint integrity, result reuse, and interrupted-score protection. The uv lock check, bytecode compilation, and `git diff --check` passed.
- **CPU controls.** Ran the 17-candidate matrix on the pinned 32/8/8-document TinyStories cache with one CPU thread and paired seeds 42 and 43. The fixed-token ablations cover attention sharing, positional encoding, normalization, FFN, optimizer, SDPA, checkpointing, micro-batch size, context, and depth. The conventional, modern, system-optimized, and combined arms all ran. Every accepted trial evaluated the same 2,508 development targets. CPU mixed-precision requests were recorded as setup rejections. [Matrix and controls](EXPERIMENTS.md#controlled-m10-settings)

| Protocol | Accepted / rejected | Training targets | Probe targets / seconds | Total trial training wall seconds | Validation selection | Mean development CE | Mean held-out CE |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 2,048 targets | 32 / 2 | 65,536 | 6,144 / 4.318 | 16.339 | RoPE | 5.915681 | 5.912691 |
| 42,880 parameters ±9%, 2,048 targets | 30 / 4 | 61,440 | 5,760 / 3.425 | 15.464 | RoPE | 5.915681 | 5.912691 |
| 0.45 active seconds | 32 / 2 | 96,064 | 6,144 / 3.523 | 23.688 | MQA | 5.869684 | 5.866341 |
| 1 GiB allocated CUDA memory, 8,192 targets, initial unavailable-device attempt | 0 / 18 | 0 | 0 / 0 | 0 | No eligible trial | — | — |

The accepted wall-time trials used 0.422–0.449 active seconds. All controlled-study failures occurred during setup and consumed zero probe or training targets. The parameter protocol accounted for two parameter-band rejections. There were no allocator OOMs. Each final CPU protocol scored 2,085 held-out targets per seed. The repeated token-protocol finalization returned the same scores and left its per-seed receipts unchanged. Three CPU reports each contain five measured figures, including the quality-compute frontier. The CUDA report records the unavailable measurements and has no memory plots.

- **Optimizer screen and confirmation.** All 36 Adam and AdamW screening trials completed at 16,384 targets per trial, for 589,824 training targets and 4,608 probe targets. Both selected a peak learning rate of 0.001 and zero weight decay. They tied at mean development cross-entropy 5.179266 on seeds 42 and 43. All six confirmation trials on seeds 101, 102, and 103 completed for 98,304 training targets and 768 probe targets. Both optimizers had mean development cross-entropy 5.193771. These are development-only comparisons. [Screen configuration](configs/m10-optimizer-screen.toml)
- **Artifacts and scope.** Local plans, metrics, receipts, tables, and figures are in the ignored directory `runs/m10-controlled-h63IP8/`. The latest tables and figures are under its `analysis/` directory. The subset, small model, and seed counts limit broader conclusions. The locked runtime reported PyTorch 2.15.0+cpu, NVIDIA's listing failed to initialize NVML, and direct CUDA driver queries outside the sandbox returned status 100 with zero devices.

#### M10 acceptance recheck

- Replayed the existing M9 token study byte-for-byte. Audited the six M10 reports against their terminal trials and verified the three CPU held-out selections, including the frozen plan, summary, and checkpoint hashes. Regenerated the token and peak-memory report tables byte-for-byte from their recorded inputs.
- The full offline suite passed 218 tests with six CUDA skips and local socket IPC available. The uv lock check, bytecode compilation, and `git diff --check` passed.
- Added a bounded hardware-gated integration test that links measured CUDA peaks for FP32 and FP16 trials to memory figures and CPU held-out scoring. The direct CUDA probe still returned status 100 with zero devices. The [CUDA study instructions](QUICKSTART.md#run-the-bounded-cuda-study) preserve the failed hardware attempt and use a fresh study directory on working CUDA.

## 2026-12-14

### M10 CUDA acceptance

- **M9 reverified.** Replayed the previous M9 token study byte-for-byte. The targeted CPU suite passed 77 tests with five CUDA skips. The CUDA allocator-cap and study tests later passed on hardware.
- **CUDA environment verified.** WSL exposed a 4 GiB NVIDIA GeForce RTX 3050 Ti Laptop GPU, compute capability 8.6, driver 610.88, with 3,962 MiB free at the study preflight. PyTorch 2.15.0+cu132 used CUDA 13.2 in a separate uv environment. A loader trace showed CUDA initializing the guest Linux PTX compiler and crashing. Putting the active Windows driver directory after `/usr/lib/wsl/lib` in the process's library path selected the matching compiler and restored CUDA operations. The CPU lock and host libraries were preserved. [WSL setup](QUICKSTART.md#configure-precision-and-activation-checkpointing)
- **Bounded study complete.** Ran the predeclared 1 GiB allocated-memory protocol on the pinned TinyStories cache with seeds 42 and 43. All 18 trials completed at 8,192 training targets each, for 147,456 training targets. Probes consumed 23,040 targets and 13.572 seconds. Trial training consumed 60.260 wall seconds including validation and checkpointing. The hardware run had zero rejections and zero OOMs. Two FP16 updates and one system-optimized FP16 update were skipped by loss scaling, with their targets counted toward budget. The earlier unavailable-device attempt retains its 18 setup rejections and zero training cost. [CUDA settings and results](EXPERIMENTS.md#fixed-peak-cuda-memory-results)
- **Selection and analysis verified.** The memory frontier retained BF16, system optimized, and two layers. BF16 was selected with mean development cross-entropy **5.329714**, peak allocation **78.24 MiB**, and peak reservation **88 MiB**. Frozen CPU FP32 held-out scoring covered **2,085 targets per seed** and returned mean cross-entropy **5.314921**. Study and finalization replays both returned byte-identical results. Verified the terminal trials and frozen checkpoint hashes against the saved report and receipts. All seven report figures were generated from the saved study, including peak memory versus model size and the quality-memory Pareto frontier. Raw study, receipts, plots, ablations, and test logs are in the ignored `runs/m10-cuda-20261214-5CoLdT/` directory.
- **Tests.** All six targeted CUDA cases passed, covering FP16 and BF16 training, timer and allocator measurements, SDPA dispatch, cap enforcement, and the peak-memory report and held-out scoring path. The full suite passed **224 tests on CUDA** with local socket IPC. The locked CPU environment passed **218 tests with six CUDA skips**.

**M10 is complete** for the bounded protocols on the tested CPU and GPU. The CUDA results use one device, one small dataset subset, and two seeds. The CPU and CUDA studies use different model sizes, validation contexts, and budgets.

### M11 research report and portfolio handoff

- **M10 reverified.** The six hardware-gated acceptance tests passed on the RTX 3050 Ti Laptop GPU. Regenerated all seven archived study reports and both CSV tables per report from the original terminal trial records. Both published figures reproduced identical plotted coordinates. All four main protocols reused their frozen held-out receipts. [Evidence index](docs/evidence/m10/README.md)
- **Report and evidence added.** [REPORT.md](REPORT.md) covers the research question, related work, methodology, setup, results, paired ablations, discussion, limitations, and references. The portable bundle contains measured snapshots, source hashes, two original figures, and dataset and hardware metadata. Raw training logs, prepared data, and weights remain in ignored local directories.
- **Fresh-environment verification.** Installed the locked CPU and analysis dependencies into a new uv environment. Prepared the pinned TinyStories revision from an empty Hub cache and reproduced the original manifest, tokenizer, and three token streams byte-for-byte. The documented CPU workflow paused after update 3, resumed through update 6, generated 12 tokens, and produced a profile and figures for the five-candidate smoke study. Checked the handoff documentation's local links, headings, and shell examples.
- **Tests.** All 10 new evidence tests passed. The full suite passed **228 tests with six CUDA skips** in the fresh locked CPU environment with socket IPC. It passed **234 tests with no skips** in the CUDA environment. The uv lock check, bytecode compilation, and `git diff --check` passed. GPU activity was limited to bounded regression fixtures.

**M11 is complete.** All planned milestones are now complete. The measured conclusions remain scoped to the tested datasets, seeds, and hardware.
