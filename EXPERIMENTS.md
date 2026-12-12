# Experiment protocols

The project has verified data preparation, CPU training and resume, and the configurable decoder components. Small CPU runs verify execution. The planned M9–M10 studies use larger budgets and repeated seeds to compare quality and resource use. [Progress and verification](PROGRESS.md)

| Protocol | Constraint | Report alongside validation cross-entropy |
| --- | --- | --- |
| Matched training tokens | Same number of valid next-token targets, tokenizer and source stream | Updates, actual data exposure, wall time and memory |
| Approximately matched parameters | Compare variants within a predeclared parameter tolerance and common training budget | Unique trainable parameter counts, exact mismatch and estimated compute |
| Fixed measured wall time | Same device, timing scope and budget; record compilation or setup separately | Actual elapsed time, valid tokens processed, memory and timing variation |
| Fixed peak allocated GPU memory | Feasibility probe with a complete training step under a declared cap, then check measured run peaks | Allocated and reserved peaks, available device memory, OOMs and rejected candidates |

## Reference model parameter counts

Counts use the smoke decoder with vocabulary 512, context 32, width 32, four query heads, two layers, FFN width 128, and tied embeddings. The per-block column includes the QKV and output projections with biases.

| Attention | KV heads | Attention per block | Model with learned positions | Model with RoPE |
| --- | ---: | ---: | ---: | ---: |
| MHA | 4 | 4,224 | 42,880 | 41,856 |
| GQA | 2 | 3,168 | 40,768 | 39,744 |
| MQA | 1 | 2,640 | 39,712 | 38,688 |

This matrix fixes widths and therefore varies the total parameter budget. Record both counts and budgets in ablations. The reference training implementation still materializes one score matrix per query head. M8 will measure latency and peak training memory, and M10 will compare validation performance. [Model and execution design](DESIGN.md#model-and-execution)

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

For precision and activation-checkpointing trials, report requested and effective precision, dropout and seed, accumulation group size, processed targets, and skipped optimizer steps. Keep FP32 validation and its target count fixed across precision arms. Count attempted updates and processed targets toward resource budgets and disclose update skips. An explicit FP32 fallback belongs to the effective FP32 arm. Measure CUDA memory and cost in M8. [Precision decision](docs/decisions/0007-mixed-precision-and-activation-checkpointing.md)

Produce training and validation loss curves, perplexity versus tokens and elapsed time, throughput versus context, peak GPU memory versus model size, ablation tables, and quality-compute and quality-memory Pareto frontiers. Use persisted metric logs, record seeds and hardware, and include the time spent on feasibility probes and search. Report single-run observations with their seed and limit comparative claims to the collected evidence.

## Planned optimizer tuning budget

Screen the PyTorch Adam and AdamW arms under the same peak-rate grid `{0.0001, 0.0003, 0.001}` and weight-decay grid `{0, 0.01, 0.1}`. If including plain SGD, give it the same three-rate allowance using its predeclared grid `{0.01, 0.03, 0.1}` and the same decay grid. The grids cover the same number of values and let SGD use a separately chosen rate scale. Record each optimizer's coupled or decoupled decay rule.

Run each combination on paired seeds 42 and 43 with **16,384 scored training targets per run**. This is **18 runs and 294,912 training targets per optimizer** for a complete screen. Fix architecture, tokenizer, data order within seed, update batch size, validation cadence and scored targets, clipping, and the trainable parameter group. Use the same warmup fraction and a cosine floor equal to 10% of peak rate. Publish the chosen schedule horizon and warmup before starting the screen. Log failed trials and search cost with the final results.

Rank settings using mean validation cross-entropy at the common budget. Repeat the selected settings under a separate, matched budget with model seeds 101, 102, and 103. Inspect training loss, gradient norms, failure counts, and learning-rate and decay sensitivity across the recorded trials. Freeze the selection before held-out scoring. The four-update M6 smoke used a common configuration to verify execution. [M6 evidence](PROGRESS.md#m6-optimizers-and-schedules)
