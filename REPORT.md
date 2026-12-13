# Resource trade-offs in small decoder-only Transformers

## Abstract

We built a training and evaluation engine to measure how decoder architecture and runtime choices affect next-token prediction under resource limits. We ran four paired-seed studies on a pinned TinyStories subset. The matched-token and matched-parameter protocols selected rotary positions, while the active-time protocol selected multi-query attention. On an RTX 3050 Ti Laptop GPU, the fixed-memory protocol selected the BF16 conventional architecture by development validation. Its peak allocated memory was 78.24 MiB and its mean held-out cross-entropy was 5.314921 nats per target. The memory frontier retained three alternatives at different loss levels. The observations describe this dataset, device, and budget range. [Protocol results](#results)

## Introduction

A smaller allocation, a faster update, and a better validation loss can favor different Transformer configurations. A token limit controls data exposure, a parameter band constrains model size, an active-time limit controls update time, and a memory ceiling determines which configurations can run. This project asks which configurations give the lowest development loss in each setting. The experiment planner preserves the rejected candidates and the cost of finding a feasible model, so the winning checkpoint can be evaluated in the context of the search. [Engine design](DESIGN.md#budgeted-candidate-studies)

## Related work

The Transformer supplies the attention stack, and TinyStories supplies a synthetic English story distribution for studying small models. Multi-query attention shares one key/value head, while grouped-query attention shares heads across groups of queries. The published MQA and GQA evidence concerns inference and, for GQA, uptraining existing checkpoints. Here, each architecture is trained from initialization. [Transformer](https://arxiv.org/abs/1706.03762), [TinyStories](https://arxiv.org/abs/2305.07759), [MQA](https://arxiv.org/abs/1911.02150), [GQA](https://arxiv.org/abs/2305.13245)

RoPE encodes position through rotations of queries and keys. RMSNorm changes the normalization operation, and SwiGLU introduces a gated feedforward block. FlashAttention motivates measuring memory and throughput alongside a framework's attention dispatch. Compute-optimal scaling work motivates tracking model size and tokens together. The bounded studies use measured resources and a dense matmul FLOP estimate in their own workload. [RoPE](https://arxiv.org/abs/2104.09864), [RMSNorm](https://arxiv.org/abs/1910.07467), [GLU variants](https://arxiv.org/abs/2002.05202), [FlashAttention](https://arxiv.org/abs/2205.14135), [Compute-optimal training](https://arxiv.org/abs/2203.15556)

## Methodology

Fit byte-level BPE on official training documents. Split official validation into development and test by a seeded content hash, exclude normalized exact duplicates, and pack token streams with end-of-document markers. The shifted streams score each valid adjacent transition once. For valid targets $y_i$, the loss is $-\sum_i \log p(y_i)/N$, and perplexity is its exponential. Accumulate summed gradients and divide by the total number of valid targets in the update so a short tail batch gets its proper weight. [Split decision](docs/decisions/0001-evaluation-split.md), [Training design](DESIGN.md#training-and-resume)

The conventional decoder uses multi-head attention, learned positions, LayerNorm, and GELU. The modern decoder uses grouped-query attention, RoPE, RMSNorm, and SwiGLU. The system-optimized arm applies SDPA and activation checkpointing to the conventional model, with FP16 in the CUDA matrix. The combined arm applies the same system changes to the modern model. Individual ablations share the conventional reference within each protocol. [CPU matrix](configs/m10-cpu.toml), [CUDA matrix](configs/m10-local-cuda.toml)

Feasibility probes and training share the declared hardware and target order. The token clock counts scored targets even when FP16 loss scaling skips an update. The wall-time clock measures active updates, with probe, validation, and checkpoint time accounted for separately. The memory protocol admits candidates under a cap on measured peak allocated bytes and also records reserved bytes. For each protocol, the engine ranks feasible candidates by mean final development loss across both seeds. It freezes the selected checkpoints before scoring held-out data in CPU FP32. A point is Pareto optimal when no feasible alternative improves either axis without worsening the other. [Budgeting decision](docs/decisions/0009-compute-budget-planning.md), [Scoring and analysis decision](docs/decisions/0010-experiment-analysis-and-heldout.md)

## Experimental setup

The same pinned TinyStories cache supplied 32 train, eight development, and eight test documents. Its vocabulary had 512 tokens. Each accepted trial scored 2,508 development targets. Final evaluation scored 2,085 held-out targets per seed. Model seeds were 42 and 43 for the four main studies. [Dataset manifest](docs/evidence/m10/tinystories-manifest.json), [Run and artifact index](docs/evidence/m10/README.md)

The CPU studies used PyTorch 2.15.0+cpu with one CPU thread, two layers of width 32 in the conventional arm, and evaluation context 16. The CUDA study used PyTorch 2.15.0+cu132 on a 4 GiB RTX 3050 Ti Laptop GPU. Its conventional arm used four layers of width 256, training context 256, and evaluation context 128. The engine keeps validation context fixed within each protocol. [CPU results](docs/evidence/m10/tokens.json), [CUDA results](docs/evidence/m10/peak-memory.json), [Hardware record](docs/evidence/m10/cuda-hardware.csv)

## Results

| Protocol | Budget per trial | Accepted / rejected | Selected arm | Mean development CE | Mean held-out CE |
| --- | --- | ---: | --- | ---: | ---: |
| [Matched tokens](docs/evidence/m10/tokens.json) | 2,048 targets | 32 / 2 | `rope` | 5.915681 | 5.912691 |
| [Matched parameters](docs/evidence/m10/parameters.json) | 42,880 ±9%, 2,048 targets | 30 / 4 | `rope` | 5.915681 | 5.912691 |
| [Fixed active time](docs/evidence/m10/wall-time.json) | 0.45 s | 32 / 2 | `mqa` | 5.869684 | 5.866341 |
| [Fixed CUDA memory](docs/evidence/m10/peak-memory.json) | 1 GiB allocated, 8,192 targets | 18 / 0 | `bf16` | 5.329714 | 5.314921 |

Mean losses are in nats per target. The budgets, model sizes, and evaluation contexts determine each row's comparison group.

| Study | Probe targets | Probe seconds | Training targets | Trial training wall seconds |
| --- | ---: | ---: | ---: | ---: |
| [Matched tokens](docs/evidence/m10/tokens.json) | 6,144 | 4.318 | 65,536 | 16.339 |
| [Matched parameters](docs/evidence/m10/parameters.json) | 5,760 | 3.425 | 61,440 | 15.464 |
| [Fixed active time](docs/evidence/m10/wall-time.json) | 6,144 | 3.523 | 96,064 | 23.688 |
| [Fixed CUDA memory](docs/evidence/m10/peak-memory.json) | 23,040 | 13.572 | 147,456 | 60.260 |

The recorded probe and training costs include work across all attempts. The controlled failures occurred during setup and consumed zero probe or training targets. CPU studies rejected BF16 requests. The parameter study also rejected the smaller arm outside its band. The separate unavailable-device attempt recorded 18 setup rejections before the CUDA run. The CUDA study recorded no OOM or budget rejection. [Failure records](docs/evidence/m10/cuda-unavailable.json), [CUDA trial details](docs/evidence/m10/peak-memory.json)

![Matched-token development loss against estimated training matmul FLOPs](docs/evidence/m10/tokens-pareto-compute.svg)

The CPU matched-token compute frontier retained RoPE, MQA, and the one-layer arm. The estimator counts dense matmul work, including the modeled recomputation cost of checkpointing. [Plotted values](docs/evidence/m10/tokens.json)

![Fixed-memory development loss against measured peak CUDA allocation](docs/evidence/m10/peak-memory-pareto.svg)

The CUDA memory frontier retained BF16, the system-optimized arm, and the two-layer arm. The horizontal axis uses the highest allocated peak across each candidate's accepted seeds. [Plotted values](docs/evidence/m10/peak-memory.json)

## Ablation studies

The deltas below are candidate minus conventional development cross-entropy on the CPU matched-token protocol. Negative values indicate lower loss. The 64-context and smaller micro-batch arms adjust batch grouping to retain the baseline's nominal targets per update. The SwiGLU branch width is chosen to approximately match GELU projection compute. [CPU ablation records](docs/evidence/m10/tokens.json), [Controls](EXPERIMENTS.md#controlled-m10-settings)

| CPU arm | Seed 42 delta | Seed 43 delta | Mean delta |
| --- | ---: | ---: | ---: |
| `mqa` | -0.030110 | -0.004280 | -0.017195 |
| `gqa` | -0.015101 | -0.008894 | -0.011998 |
| `rope` | -0.024278 | -0.013526 | -0.018902 |
| `rmsnorm` | +0.000842 | +0.003264 | +0.002053 |
| `swiglu` | -0.006907 | +0.001582 | -0.002663 |
| `adam` | +0.024319 | +0.021142 | +0.022730 |
| `microbatch_one` | -0.005725 | +0.002619 | -0.001553 |
| `context_64` | -0.014972 | -0.013673 | -0.014322 |
| `depth_one` | +0.025485 | +0.101074 | +0.063279 |

| CUDA arm | Mean development CE | Peak allocated MiB | Peak reserved MiB |
| --- | ---: | ---: | ---: |
| `conventional` | 5.358340 | 84.62 | 106 |
| `modern` | 5.414459 | 83.14 | 106 |
| `system_optimized` | 5.340734 | 64.27 | 86 |
| `combined` | 5.413568 | 55.77 | 84 |
| `depth_two` | 5.380567 | 49.29 | 56 |
| `fp16` | 5.337729 | 78.25 | 88 |
| `bf16` | 5.329714 | 78.24 | 88 |
| `sdpa` | 5.342055 | 66.59 | 86 |
| `checkpointing` | 5.358340 | 67.77 | 86 |

CUDA SDPA and checkpointing each reduced allocated peak versus the conventional arm. The combined arm had a lower allocation and higher loss than the system-optimized arm. BF16's loss delta changed sign across seeds. The accepted trials logged two skipped optimizer updates in the FP16 arm and one in the system-optimized arm. [CUDA ablation and per-trial records](docs/evidence/m10/peak-memory.json)

A separate matched optimizer screen ran 36 Adam and AdamW trials, followed by six trials on confirmation seeds 101, 102, and 103. Each optimizer selected learning rate 0.001 and zero weight decay. Mean confirmation development cross-entropy was 5.193771 for both. At zero weight decay, the coupled and decoupled decay terms vanish. This confirmation used development data. [Optimizer screen](docs/evidence/m10/optimizer-screen.json), [Optimizer confirmation](docs/evidence/m10/optimizer-confirmation.json)

## Discussion

The budget changed which configuration the planner selected. The one-layer model on CPU and the two-layer model on CUDA reduced the measured or estimated resource cost, with higher development loss than each protocol's winner. BF16 offered the lowest mean development loss among the CUDA candidates, while the two-layer and system-optimized alternatives remained on the memory frontier. These results show why a single quality rank is insufficient when deployment has a resource ceiling. [Matched-token evidence](docs/evidence/m10/tokens.json), [Fixed-memory evidence](docs/evidence/m10/peak-memory.json)

Search cost also changes the accounting. Each selected configuration inherits the expense of screening multiple candidates, even when rejected candidates consume no training targets. Published plots retain their precise axes and units. Active update time measures one aspect of throughput, and the study-level wall totals include the wider training workflow. [Cost table](#results)

## Limitations

The subset is small, synthetic, English-only, and selected in source order. The split procedure removes normalized exact duplicates, and broader semantic overlap remains possible. Two seeds expose some variation and provide limited precision for estimating effects. The GPU findings describe one laptop device, one runtime, and bounded execution. The 1 GiB allocation cap admitted every CUDA trial in the measured matrix, so the observed frontier shows trade-offs among feasible candidates. A tighter allocation limit may change the feasible set. [CUDA trial records](docs/evidence/m10/peak-memory.json)

CPU and GPU studies differ in model size, training budgets, and evaluation context. GPU allocator statistics cover PyTorch allocations and reservations. They provide a narrower measure than overall device memory usage. FLOPs are estimated dense matrix operations, and measured time can vary with host load and kernel dispatch. Held-out next-token loss measures prediction on this TinyStories subset. Story quality and deployment behavior require additional evidence. [Profiler scope](DESIGN.md#bounded-training-profiling)

## Conclusion

The engine reproduces controlled decoder comparisons from immutable data and plans, records search costs and failures, and traces selection to frozen held-out receipts. RoPE, MQA, and BF16 were selected under different protocols. The measured Pareto frontiers preserve cheaper feasible alternatives for deployments with different resource constraints. The portfolio handoff includes both source evidence and a fresh-environment reproduction path. [Evidence bundle](docs/evidence/m10/README.md), [Quickstart](QUICKSTART.md)

## References

- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Eldan and Li (2023). [TinyStories](https://arxiv.org/abs/2305.07759)
- Shazeer (2019). [Fast Transformer Decoding](https://arxiv.org/abs/1911.02150)
- Ainslie et al. (2023). [GQA](https://arxiv.org/abs/2305.13245)
- Su et al. (2021). [RoFormer](https://arxiv.org/abs/2104.09864)
- Zhang and Sennrich (2019). [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- Shazeer (2020). [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- Dao et al. (2022). [FlashAttention](https://arxiv.org/abs/2205.14135)
- Hoffmann et al. (2022). [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
- Loshchilov and Hutter (2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
