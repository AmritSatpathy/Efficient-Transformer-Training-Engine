# Experiment protocols

The budget planner supports four independent comparison protocols. M10 ran bounded CPU comparisons and a fixed-peak CUDA comparison on paired seeds. The research report summarizes the four protocols, and the evidence index maps its tables and figures to their saved run artifacts. [Research report](REPORT.md), [Evidence index](docs/evidence/m10/README.md)

| Protocol | Constraint | Report alongside validation cross-entropy |
| --- | --- | --- |
| Matched training tokens | Same number of valid next-token targets, tokenizer and source stream | Updates, actual data exposure, wall time and memory |
| Approximately matched parameters | Compare variants within a predeclared parameter tolerance and common training-token budget | Unique trainable parameter counts, mismatch and estimated compute |
| Fixed measured wall time | Same device, timing scope and active-update wall-time budget | Actual elapsed time, valid targets processed, memory and timing variation |
| Fixed peak allocated GPU memory | Feasibility probe with a complete training step under a declared cap, then check measured run peaks | Allocated and reserved peaks, available device memory, OOMs and rejected candidates |

For each protocol, declare the matrix, paired model seeds, validation context, schedule policy, and budget before running. The planner uses final development validation on every target, and averages cross-entropy over candidates with all required seeds. Wall time and estimated dense matmul FLOPs use seed means. Allocated peak memory uses the maximum across seeds with measurements. The summary reports probe and training cost across all recorded outcomes. Interrupted attempts contribute saved probe and update metrics, with unlogged work left unmeasured. Use separate study directories to preserve the comparability of each frontier. [Run a budgeted study](QUICKSTART.md#run-a-budgeted-study), [Selection and feasibility details](DESIGN.md#budgeted-candidate-studies)

## Reference model parameter counts

Counts use the smoke decoder with vocabulary 512, context 32, width 32, four query heads, two layers, FFN width 128, and tied embeddings. The per-block column includes the QKV and output projections with biases.

| Attention | KV heads | Attention per block | Model with learned positions | Model with RoPE |
| --- | ---: | ---: | ---: | ---: |
| MHA | 4 | 4,224 | 42,880 | 41,856 |
| GQA | 2 | 3,168 | 40,768 | 39,744 |
| MQA | 1 | 2,640 | 39,712 | 38,688 |

This matrix fixes widths and therefore varies the total parameter budget. Record both counts and budgets in ablations. The reference training implementation materializes one score matrix per query head. The bounded profiler measures update latency and CUDA allocation peaks where available. [Model and execution design](DESIGN.md#model-and-execution)

## Normalization and feedforward costs

For the width-32 smoke decoder, compare the width-128 GELU FFN with SwiGLU width 85, rounded from `2 × 128 / 3`. Both use bias in every FFN projection.

| FFN | Hidden width | Matrix parameters per block | Bias parameters per block | Total FFN parameters per block | Forward matrix FLOPs per token per block |
| --- | ---: | ---: | ---: | ---: | ---: |
| GELU | 128 | 8,192 | 160 | 8,352 | 16,384 |
| SwiGLU | 85 | 8,160 | 202 | 8,362 | 16,320 |

The estimate counts one multiply-add as two FLOPs. It excludes bias additions, GELU and SiLU evaluations, the 85 elementwise gate multiplications in SwiGLU, normalization, and backward operations. The selected widths leave SwiGLU with 10 additional trainable parameters and 64 fewer forward matrix FLOPs per token per block. RMSNorm removes 32 bias parameters at each normalization site, or 160 across the two-layer decoder. Validation from a matched two-update CPU smoke appears in the progress log. [CPU smoke results](PROGRESS.md#m5-normalization-and-feedforward)

## Candidate matrix

| Candidate | Architecture | Training system |
| --- | --- | --- |
| Conventional | MHA, learned positions, LayerNorm, GELU | FP32, reference attention |
| Modern | GQA, RoPE, RMSNorm, approximately parameter-matched SwiGLU | Same system settings as conventional |
| System-optimized | Conventional | SDPA and supported mixed precision, with checkpointing and micro-batch settings chosen by feasibility |
| Combined | Modern | Same optimized system settings where supported |
| Resource-constrained selection | Small depth, width, head-count, context and FFN sweep around feasible candidates | Measured feasibility filter and validation-based selection |

Run one-factor comparisons for MHA/MQA/GQA, learned positions/RoPE, LayerNorm/RMSNorm, GELU/SwiGLU, Adam/AdamW, FP32/mixed precision, reference/SDPA, checkpointing, micro-batch, context and model size. Use planned seed groups and equal tuning allowances. Keep evaluation context and scored targets fixed across comparable candidates. Use the development split for search, retain failed and rejected trial records, and score the test split only after freezing the selection.

For precision and activation-checkpointing trials, report requested and effective precision, dropout and seed, accumulation group size, processed targets, and skipped optimizer steps. Keep FP32 validation and its target count fixed across precision arms. Count attempted updates and processed targets toward resource budgets and disclose update skips. An explicit FP32 fallback belongs to the effective FP32 arm. Use the bounded profiler on the target device to measure CUDA memory and update time. Run benchmark arms sequentially with the same temperatures and power settings where feasible. Archive the reports and account for OOM outcomes. [Precision decision](docs/decisions/0007-mixed-precision-and-activation-checkpointing.md), [Profiler protocol](DESIGN.md#bounded-training-profiling)

Produce training and validation loss curves, perplexity versus tokens and elapsed time, throughput versus context, peak GPU memory versus model size, ablation tables, and quality-compute and quality-memory Pareto frontiers. Use persisted metric logs, record seeds and hardware, and include the time spent on feasibility probes and search. Report single-run observations with their seed and limit comparative claims to the collected evidence.

## Controlled M10 settings

The CPU matrix uses model seeds 42 and 43, a common validation context of 16, and an update schedule of four warmup attempts within a 32-attempt horizon. The token and parameter protocols score 2,048 targets per trial. The parameter band is ±9% around the 42,880-parameter reference at vocabulary 512. The active-time budget is 0.45 seconds per trial. All three studies use the same matrix. The local CUDA profile pairs seeds under a 1 GiB allocated-memory cap and a common 8,192-target budget. Its architecture starts with four layers, width 256, and context 256. [CPU matrix](configs/m10-cpu.toml), [CUDA matrix](configs/m10-local-cuda.toml)

The CPU system-optimized and combined arms use SDPA and activation checkpointing under FP32. The CUDA profiles request mixed precision explicitly. The CPU matrix keeps the BF16 request as an infeasible arm so the report includes the capability rejection. For the CPU micro-batch and context ablations, adjust accumulation or micro-batch size so all arms retain 64 nominal scored targets per update before padding or token-budget truncation. The SwiGLU ablation uses width 85 to match GELU projection FLOPs approximately. The depth ablation changes only the layer count. Record each exact configuration difference with the paired validation deltas.

All four final protocol plans opt in before training. Each selects its winner by development validation with full seed coverage. Apply final held-out scoring to its last checkpoint per seed on CPU in FP32. Retain the frozen checkpoint digests. The optimizer screen and confirmation use development validation only. [Scoring and report design](docs/decisions/0010-experiment-analysis-and-heldout.md)

### Fixed peak CUDA memory results

The RTX 3050 Ti Laptop GPU ran nine configurations over seeds 42 and 43. Each accepted trial scored 8,192 training targets and 2,508 development targets with a common validation context of 128. The table gives mean development cross-entropy and the highest measured peak over the two trials for each arm. [Run evidence](PROGRESS.md#m10-cuda-acceptance)

| Arm | Effective precision | Mean development CE | Peak allocated MiB | Peak reserved MiB |
| --- | --- | ---: | ---: | ---: |
| Conventional | FP32 | 5.358340 | 84.62 | 106 |
| Modern | FP32 | 5.414459 | 83.14 | 106 |
| System optimized | FP16 | 5.340734 | 64.27 | 86 |
| Combined | FP16 | 5.413568 | 55.77 | 84 |
| Two layers | FP32 | 5.380567 | 49.29 | 56 |
| FP16 | FP16 | 5.337729 | 78.25 | 88 |
| BF16 | BF16 | 5.329714 | 78.24 | 88 |
| SDPA | FP32 | 5.342055 | 66.59 | 86 |
| Activation checkpointing | FP32 | 5.358340 | 67.77 | 86 |

The memory Pareto frontier retained BF16, the system-optimized arm, and the two-layer arm. BF16 had the lowest mean development loss and was selected for held-out scoring. Its development loss was higher than the conventional arm on seed 42 and lower on seed 43. The combined arm used less allocated memory than the system-optimized arm and had higher mean development loss. These observations apply to the bounded two-seed workload on this device.

## Optimizer tuning budget

Screen the PyTorch Adam and AdamW arms under the same peak-rate grid `{0.0001, 0.0003, 0.001}` and weight-decay grid `{0, 0.01, 0.1}`. If including plain SGD, give it the same three-rate allowance using its predeclared grid `{0.01, 0.03, 0.1}` and the same decay grid. The grids cover the same number of values and let SGD use a separately chosen rate scale. Record each optimizer's coupled or decoupled decay rule.

Run each combination on paired seeds 42 and 43 with **16,384 scored training targets per run**. This is **18 runs and 294,912 training targets per optimizer** for a complete screen. Fix architecture, tokenizer, data order within seed, update batch size, validation cadence and scored targets, clipping, and the trainable parameter group. Use the same warmup fraction and a cosine floor equal to 10% of peak rate. Publish the chosen schedule horizon and warmup before starting the screen. Log failed trials and search cost with the final results.

Rank settings within each optimizer by mean validation cross-entropy, using the planner's FLOP, parameter, and candidate-name tie breaks. Repeat each selected configuration at the same token budget with model seeds 101, 102, and 103. The versioned screen uses 26 warmup attempts in a 257-attempt horizon, with a cosine floor 10% of the peak rate. Inspect training loss, gradient norms, failure counts, and learning-rate and decay sensitivity across recorded trials. Keep the screen and confirmation separate from the final CPU protocol selections. [Screen configuration](configs/m10-optimizer-screen.toml), [M10 evidence](PROGRESS.md#m10-controlled-runs-and-analysis)
