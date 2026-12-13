# Design

The unit of comparison is a versioned run configuration linked to one dataset manifest, tokenizer and evaluation protocol. Each milestone should leave a usable entry point and a testable boundary.

## Repository layout

| Path | Responsibility | Milestone |
| --- | --- | --- |
| `src/efficient_transformer_training_engine/data/` | TinyStories ingestion, split assignment, tokenizer, cache, packed datasets and loaders | M1 |
| `src/efficient_transformer_training_engine/model/` | Baseline decoder, attention and architecture variants | M2, M4–M5, M8 |
| `src/efficient_transformer_training_engine/training/` | Loop, checkpoint state, decoding, schedules and reference optimizers | M3, M6–M7 |
| `src/efficient_transformer_training_engine/profiling/` | Runtime capabilities, timing, memory and SDPA dispatch traces | M8 |
| `src/efficient_transformer_training_engine/experiments/` | Candidate definitions, trials, Pareto selection, figures and final scoring | M9–M10 |
| `configs/` | Versioned smoke, controlled CPU studies and a bounded local CUDA profile | M2–M10 |
| `tests/` | Offline unit and integration tests, plus capability-dependent GPU tests | M1 onward |
| `docs/decisions/`, `docs/learning/` | Design decisions and mathematical implementation notes | M0 onward |
| `REPORT.md`, `docs/evidence/m10/` | Research report, measured figures, and portable analysis snapshots | M11 |
| `artifacts/`, `runs/` | Local data caches and generated experiment artifacts | M1 onward |

## Data and evaluation

Use official TinyStories train documents for tokenizer fitting and training. Partition the official validation split into development validation and held-out test by a seeded content hash before selecting subsets. Exclude normalized exact duplicates from development and test and exclude any matching official validation document from training. Hashing catches Unicode normalization, case and whitespace variants. Near-duplicate story templates and paraphrases remain a limitation. Take the first eligible documents in pinned source order and hold the data manifest constant across comparable runs. Small source-order prefixes can reflect shard ordering.

The cache key includes the resolved source revision, selection and tokenizer settings, and preprocessing versions. Store document and token counts and checksums in the manifest. Publish a complete cache directory in one rename. Cache hits verify the tokenizer checksum and split file lengths before opening streams. Preprocessing retains the selected stories and official validation fingerprints in CPU memory. Batch encoding and memory-mapped reads bound the in-memory size of token streams.

Train a byte-level BPE with reserved padding and end-of-document IDs. Store a single compact token stream for each split. The stream is the concatenation of documents, each followed by one end-of-document marker. For context length `T`, example `i` reads `T+1` tokens from offset `iT` and splits them into input and target, each of shape `[T]`. Consecutive windows share one boundary token so every adjacent transition is scored once. Pad the final window and map padded targets to `-100`. Adjacent stories in a window may attend to preceding story tokens, and the objective includes prediction of the next story's first token after EOS. Record this policy in comparisons and leave room for a separately evaluated boundary-masked policy.

At training time inputs and targets have shape `[B, T]` and logits have shape `[B, T, V]`. Define cross-entropy as summed negative log likelihood divided by the count of valid targets. Perplexity is its exponential. Accumulate summed gradients and normalize by the entire update's target count, including across unequal micro-batches. Fix a common evaluation context that all models support when varying training context. Keep validation available for model selection and use the held-out test only after selection.

## Model and execution

The baseline sums token and learned absolute position embeddings. Each block applies `z = x + dropout(Attention(Norm(x)))` followed by `z + dropout(FFN(Norm(z)))`. A final normalization precedes the bias-free vocabulary projection, which can share the input embedding weight. LayerNorm and GELU remain the defaults. [Baseline decision](docs/decisions/0002-decoder-baseline.md)

For `Hq` query heads, the head width is `d = D/Hq`. One fused projection maps `[B,T,D]` to Q of shape `[B,Hq,T,d]` and K and V each of shape `[B,Hkv,T,d]`. Every group of `Hq/Hkv` consecutive query heads shares one KV head. The reference implementation folds the query head within each group into the query rows of a batched matrix product, keeping K and V at their projected head count. The Boolean mask blocks key positions `j > i` before softmax. Scores and probabilities still have shape `[B,Hq,T,T]`. PyTorch module mode controls dropout on embeddings, attention probabilities, and residual branch outputs.

`position_encoding = "learned"` uses the absolute embedding table. `position_encoding = "rope"` removes that table and rotates adjacent coordinates in Q and K using angle `p × 10000^(−2i/d)` for position `p` and pair `i`. RoPE requires even `d`. Compute sine and cosine tables once per forward pass in FP32, or in FP64 when the model uses FP64, and reuse them across blocks. Values use the original projection. [Attention and positioning decision](docs/decisions/0004-grouped-attention-and-rotary.md)

`normalization` selects the same operation at both pre-residual sites and at the final normalization. Both operations use `ε = 1e-5` and start with gain one. LayerNorm subtracts the feature mean and learns a bias initialized to zero. RMSNorm uses `γ ⊙ x / √(mean(x²) + ε)` with gain only, computing the reduction in FP32 for FP16 and BF16 inputs before casting the result back.

`feedforward` selects GELU or SwiGLU independently of normalization. With affine projections `up`, `gate` and `down`, GELU computes `down(GELU(up(x)))` and SwiGLU computes `down(SiLU(gate(x)) ⊙ up(x))`. Both use biased projections and the configured `ffn_dim` for each hidden branch. Choose approximately two-thirds the GELU width for SwiGLU to match projection compute, then report bias and rounding differences. [Normalization and feedforward decision](docs/decisions/0005-normalization-and-feedforward.md)

Let `K = Hkv × d` be the width of each KV projection. The attention projections contribute `A = 2(D+K)(D+1)` parameters per block. With hidden width `F`, the FFN contributes `M = 2DF + F + D` for GELU or `M = 3DF + 2F + D` for SwiGLU. A normalization contributes `N = 2D` for LayerNorm or `N = D` for RMSNorm. The decoder count with vocabulary `V`, context `C`, and depth `L` is `VD + P + L(A + M + 2N) + N`, plus `VD` for an untied output weight. The position term `P` is `CD` for learned positions and zero for RoPE.

Linear and embedding weights start with normal standard deviation `0.02`, scaled to `0.02 / √(2L)` on the two residual output projections. Linear biases start at zero. Set the PyTorch seed before construction to reproduce initialization for a given architecture.

`next_token_loss` scores the loader's shifted targets, ignores `-100`, and can return the valid-token sum or mean. A batch with no valid targets returns a differentiable zero, leaving the trainer responsible for deciding whether to perform an update. With right padding, every scored query precedes the padding and the causal mask blocks padded keys for those queries. Other padding and document-boundary attention policies require explicit masks.

`attention_backend` defaults to `"reference"`. The `"sdpa"` option passes the actual Q, K, and V tensors to PyTorch SDPA. Ordinary decoder batches use its causal flag, and evaluation sets attention dropout to zero. CUDA shared-KV runs request PyTorch GQA. The CPU path expands shared K/V to the query-head count for SDPA compatibility. PyTorch selects the eligible kernel for the tensors and runtime. If it reports no available kernel, the call falls back to the grouped reference path. Allocator failures propagate to the probe. [SDPA and profiling decision](docs/decisions/0008-sdpa-and-training-profiling.md)

## Training and resume

The single-device trainer uses PyTorch SGD, Adam, or AdamW, with AdamW as the default. The configured learning rate and weight decay apply to all trainable parameters. SGD is plain SGD and the Adam family uses PyTorch's default moments and epsilon. The educational references expose the update equations and PyTorch optimizer state API for independent checks. [Optimizer decision](docs/decisions/0006-optimizers-and-schedules.md)

Each optimizer update groups up to the configured number of micro-batches within one epoch. For valid target counts `n_i` and summed cross-entropies `S_i`, backpropagate `S_i / sum(n_i)` for each micro-batch. Clip the accumulated loss gradient norm before the optimizer applies its weight-decay rule. The final update under a token limit scores just the first remaining valid targets in traversal order. A masked target may still consume forward compute.

The one-based update attempt controls linear warmup and cosine decay. Warmup reaches the peak rate at its last update. Without warmup, the first update uses the peak rate. Cosine decay reaches the floor at the schedule horizon when the horizon is longer than one update. A token-only run supplies an explicit horizon in update attempts. Loss-scaling skips still consume the data, the step and token budgets, and a schedule slot. Count optimizer updates that changed state separately from the attempts.

The trainer reads official train and development validation only. Validation reports total negative log likelihood divided by the valid target count, and perplexity is its exponential. Validate at the configured interval and at a step or token limit. Early stopping counts consecutive validations without the configured minimum improvement in cross-entropy. Keep the best decoder weights separately from the latest resumable checkpoint.

Standalone training defaults to a seeded permutation of packed examples for each epoch. Studies traverse each packed epoch in order. Both paths save the index of the next micro-batch. A checkpoint records model, optimizer and scaler state, update and skip counts, data cursor, budgets consumed, validation and early-stopping state, and Python, NumPy, CPU Torch, and selected-device CUDA RNG state. The scheduler position follows from the saved attempt count and immutable schedule configuration. Restore requires the same model, optimizer selection, training config, effective precision, and prepared dataset manifest. Legacy checkpoints with an implicit optimizer and precision load as AdamW and FP32. [Training and checkpoint decision](docs/decisions/0003-training-and-resume.md)

`run.json` records the environment, seeds, configuration, effective precision and dataset manifest. Each update writes one JSONL row with valid targets, learning rate, loss, pre-clip gradient norm, loss scale, skip status, update time, throughput and any validation metrics. Non-finite loss or norm values on skipped updates are JSON null. Update timing includes batch retrieval and gradient/optimizer work. It excludes epoch permutation construction, validation and checkpoint I/O. CUDA timing synchronizes after the update when CUDA is used. Use the separate profile command for warmed measurements.

## Precision and activation checkpointing

FP32 remains the default. CUDA FP16 and native CUDA BF16 use PyTorch autocast for the forward pass and loss, keeping parameters and optimizer state in FP32. Validation runs in FP32 for a common scoring path. FP16 scales each token-normalized micro-batch loss with the same scale during accumulation, then unscales once before inspecting and clipping gradients. GradScaler skips the optimizer step on detected overflow and adjusts the scale. BF16 uses unscaled gradients. Mixed precision requires an available CUDA device and autocast. BF16 additionally requires native support on the selected device. Explicitly enabled fallback records FP32 as effective and stores the reason alongside the requested precision. [Precision decision](docs/decisions/0007-mixed-precision-and-activation-checkpointing.md)

Activation checkpointing is independent of precision. It wraps each decoder block during gradient-enabled training with PyTorch's non-reentrant implementation and preserves dropout RNG during recomputation. It leaves inference and forward-only evaluation on the ordinary path. Recomputing block activations adds work in backward. Measure the resulting memory and time changes on the target device in M8.

## Decoding

Greedy decoding takes the maximum next-token logit. Sampling divides shifted logits by temperature, optionally keeps the top `k` tokens, then retains the smallest descending-probability prefix that reaches `p` under the retained distribution. A separate generator controls the sampling seed. The decoder reads the last context-length tokens at each step, starts the window's position indices at zero, and stops at EOS or the generation limit. It recomputes the active window at each step.

## Resource constraints and measurement

- **Smoke profile.** [CPU configuration](configs/smoke.toml) with two layers, width 32, context 32 and six updates. Use a small prepared dataset to verify training, checkpoint restore, evaluation and generation.
- **Local GPU profile.** The [bounded CUDA matrix](configs/m10-local-cuda.toml) starts at four layers, width 256, eight query heads, context 256, and micro-batch one. It derives vocabulary size from the prepared cache. The verified M10 run used vocabulary 512 with that cache. Probe a representative step that allocates optimizer state and record allocated and reserved peaks, device capability, and live free memory before admitting a candidate. [CUDA run evidence](PROGRESS.md#m10-cuda-acceptance)
- **Extended profile.** Larger subsets and models, multiple seeds, and the full candidate matrix. Require explicit approval to launch extended training.

## Bounded training profiling

The profile command seeds a fresh model and uses the same update, gradient accumulation, precision, and clipping path as training. Warmup and measured update counts come from the profiling arguments. The profile runs at the configured peak learning rate and uses the training batch sizes, data order, and epoch boundaries. It reports scored targets and padded positions separately. The measured region includes input retrieval and update work. Validation, training checkpoints, and the profiler trace sit outside this measurement.

Use CUDA events on the selected stream for forward, backward, and optimizer phases. On CPU use wall time for these phases. The forward phase includes transfers and loss computation. The optimizer phase includes unscaling, clipping, and the parameter update. End-to-end throughput divides scored targets by elapsed wall time through the synchronized update, which includes data fetch time. Stage timings aggregate micro-batches and report milliseconds per attempted update.

The probe records starting free and total CUDA memory and resets allocator peaks after warmup. The measured peak includes live model, gradient, and optimizer allocations. Reserved bytes also include caching allocator storage. CPU reports use null for CUDA memory. Parameter and optimizer-state bytes count logical tensor storage, with tied parameters counted once and CPU optimizer counters included. A separate profiler update replays a representative measured batch group and exposes its observed SDPA operators, optional CUDA activities, and shapes. Unrecognized dispatch retains the raw operator names. Report OOM with the benchmark stage and available update phase.

The FLOP estimate counts dense matrix multiplies at two FLOPs per multiply-add, two forward equivalents for backward, and one extra block forward for activation checkpointing. It uses the actual padded input shapes and projection widths, including the vocabulary projection. The score and value products use the full dense attention square as a common estimate. Effective work of causal kernels and checkpoint early exit can differ. The estimate excludes normalization, activations, softmax, loss, optimizer, and other pointwise operations. [Cost model and timing scope](docs/decisions/0008-sdpa-and-training-profiling.md)

## Budgeted candidate studies

The planner screens model size and runtime precision before a short warmed probe. CUDA trials record device capability, live free memory, and the largest allocations and reservations observed during setup, warmup, and measurement. The peak-memory protocol also checks final training peaks, including validation. Checks occur at update boundaries, so a single update can exceed a proposed cap or raise an allocator OOM. Rejections and OOMs remain in the trial log and the study moves on to the next candidate or seed.

Set one budget protocol per study. Token, approximate parameter, and peak-memory studies use the same number of valid training targets across candidates. The latter two also enforce their parameter band or CUDA allocation cap. Wall-time studies count elapsed wall time through each update, including data fetch and synchronization. They reserve the longest observed update duration and exclude timing overruns from selection. Probe and complete training wall time are reported separately so setup, validation, and checkpoint costs remain visible.

Candidates use the same training-token order, development validation context and batch size, and model seed list. Training window length and gradient grouping can vary. Rank by mean final validation cross-entropy across the full seed set. Compare its Pareto trade-off with each measured resource independently. Report exact ties and exclude candidates with incomplete seed coverage. An atomic result per attempt supports restart without repeating completed work. [Budget planning decision](docs/decisions/0009-compute-budget-planning.md)

## Trial design and risks

Start with conventional architecture + reference systems, modern architecture + reference systems, conventional architecture + optimized systems, and the combined candidate. Follow with one-factor ablations and a small depth/width/context feasibility matrix. Keep protocols for matched tokens, approximately matched parameters, fixed measured wall time, and fixed peak allocated CUDA memory as separately keyed trials. Report actual tokens, parameters, time and memory for every trial. Match optimizer tuning allowances, evaluation tokens, tokenizer, and seeds where applicable. Report search cost, failed probes and repeated-trial variability.

A laptop GPU can be constrained by shared VRAM, thermal and power limits, drivers and WSL integration. Check free memory immediately before each trial and record warmup, power context and competing workloads. On a CPU-only or inaccessible GPU environment, defer GPU claims. TinyStories' synthetic distribution, possible paraphrase overlap, context-dependent packing, variable GPU kernels and single-seed variance constrain the conclusions. A feasible candidate or a single run supports an engineering observation. Comparative claims require repeated controlled runs.

## Analysis and held-out evaluation

The report reads one completed study's plan, terminal results and metric logs. It records provenance, includes failed candidates and search cost, and uses shared successful seeds for paired ablation differences. Plot development loss and perplexity, active training throughput, and validation quality versus estimated FLOPs or measured CUDA memory. Count unavailable CUDA evidence explicitly.

The final scorer requires an opt-in in the immutable study plan. It freezes the validation winner's terminal checkpoints with a digest per seed before accessing held-out data. Score each checkpoint on the same held-out token stream and context with CPU FP32. Write a per-seed start receipt before evaluation and replace it atomically with the score. A restart reuses committed scores and refuses to replay an interrupted held-out pass. [Analysis and held-out decision](docs/decisions/0010-experiment-analysis-and-heldout.md)

The portfolio report links numerical results to preserved analysis snapshots and source artifact hashes. The snapshots include per-seed losses and resource measurements. Local runs retain the full logs and checkpoints for reproducing the analysis. [Evidence index](docs/evidence/m10/README.md)
