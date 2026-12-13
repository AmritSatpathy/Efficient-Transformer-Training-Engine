# Research notes

**Research question.** Under a fixed peak GPU memory limit and training budget, which decoder architecture and training settings minimize validation cross-entropy on TinyStories? The project implements selected ideas from the sources below. Its small models, dataset, and hardware define a separate experiment from those in the papers.

## Attention and position

Scaled dot-product attention is `softmax(Q Kᵀ / √d_head + M) V`, where the causal mask `M[i,j]` is zero for `j ≤ i` and negative infinity otherwise. Vaswani et al. demonstrated attention-only encoder-decoder models on machine translation. This project uses the causal attention rule in a decoder-only, pre-LayerNorm baseline with learned absolute positions. [Vaswani et al., Attention Is All You Need, §3](https://arxiv.org/abs/1706.03762)

With `Hq` query heads and `Hkv` key/value heads, each KV head is shared by `Hq / Hkv` consecutive query heads. MHA uses `Hkv = Hq`, MQA uses `Hkv = 1`, and GQA uses an intermediate divisor. Shazeer reduced incremental decoding bandwidth by sharing keys and values. Ainslie et al. reported near-MHA quality and decoding speed close to MQA in their uptrained T5 experiments. The proposed ablation trains from scratch and measures training activation memory directly. A backend that expands K/V can retain much of the activation cost of MHA. For a compact inference cache, KV storage alone is `2 × layers × batch × cached_tokens × Hkv × d_head × bytes_per_element`. [Shazeer, Fast Transformer Decoding, §§2–3](https://arxiv.org/abs/1911.02150), [Ainslie et al., GQA, §§2–4](https://arxiv.org/abs/2305.13245)

RoPE rotates each adjacent coordinate pair of Q and K by position-dependent angles. Within each pair, `R(m)ᵀ R(n) = R(n − m)`, so their dot product contains a relative position term. The paper evaluates RoPE in several language tasks. Its results motivate a learned-position versus RoPE ablation at a fixed training context. [Su et al., RoFormer, §§3–4](https://arxiv.org/abs/2104.09864)

The reference decoder supports the three head-sharing layouts and either learned positions or RoPE. Its grouped matrix products use compact projected K and V while retaining one score matrix per query head. The correctness tests use PyTorch SDPA with repeated K/V as an independent reference for forward and backward comparisons. The smaller projected K/V size is also relevant to a future inference cache, whose memory depends on the cache implementation and length. [Attention design and test scope](docs/decisions/0004-grouped-attention-and-rotary.md)

FlashAttention computes exact softmax attention in tiles with online softmax statistics, reducing transfers between GPU high-bandwidth memory and on-chip SRAM. Its benchmark results depend on workload and device. Project probes compare explicit attention with PyTorch SDPA and record the operators for a representative training batch. CPU and CUDA dispatch have separate labels. [Dao et al., FlashAttention, §§3–4](https://arxiv.org/abs/2205.14135), [PyTorch SDPA](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)

## Normalization and feedforward layers

LayerNorm centers features and rescales them by `1 / √(variance + ε)`, then applies learned scale and bias. RMSNorm uses `x ⊙ γ / √(mean(x²) + ε)`. Zhang and Sennrich found comparable quality and lower runtime in several of their workloads. A tiny decoder can have a different kernel mix, so normalization latency and end-to-end throughput are measured separately. [Zhang and Sennrich, RMSNorm, §§3–4](https://arxiv.org/abs/1910.07467)

The GELU block is `GELU(x W_up) W_down`, with `GELU(z) = z Φ(z)`. The bias-free SwiGLU block is `(SiLU(x W_gate) ⊙ (x W_up)) W_down`, with `SiLU(z) = z sigmoid(z)`. Shazeer compared variants at roughly matched matrix parameter and compute budgets by using two-thirds the hidden width for the three-matrix blocks. Several gated variants improved quality in those T5 experiments. Use that width ratio as a starting point and disclose changes from alignment and biases. [Shazeer, GLU Variants Improve Transformer, §§2–3](https://arxiv.org/abs/2002.05202)

The decoder exposes RMSNorm independently of feedforward choice. It uses the baseline epsilon for both normalizers and retains affine projections in both feedforwards. Use the documented width pair for the smoke comparison and report the exact parameter and matrix compute budgets when selecting aligned widths for later experiments. [Normalization and feedforward costs](EXPERIMENTS.md#normalization-and-feedforward-costs)

## Optimization

SGD applies `θ ← θ − ηg`. Adam maintains `m_t = β₁ m_(t−1) + (1−β₁)g_t` and `v_t = β₂ v_(t−1) + (1−β₂)g_t²`, divides these by `1−β₁ᵗ` and `1−β₂ᵗ` respectively, and updates with `θ ← θ − η m̂_t / (√v̂_t + ε)`. Kingma and Ba reported favorable empirical results on their tasks. Compare update equations first, then measure learning-rate sensitivity under matched seed and tuning budgets. [Kingma and Ba, Adam, Algorithm 1 and §6](https://arxiv.org/abs/1412.6980)

With coupled L2, Adam feeds `g + λθ` into both moment estimates. AdamW applies decay separately as `θ ← (1−ηλ)θ − η m̂_t / (√v̂_t + ε)` using loss gradients for the moments. Loshchilov and Hutter showed why coupling differs with adaptive preconditioning and reported improved generalization on their image classification benchmarks. Compare decay and learning-rate sweeps on TinyStories before drawing conclusions. [Loshchilov and Hutter, Decoupled Weight Decay Regularization, §§2–4](https://arxiv.org/abs/1711.05101)

The reference optimizers implement plain SGD with coupled L2, Adam with coupled L2, and AdamW with decoupled decay. Adam and AdamW count updates per parameter. An absent gradient leaves both the parameter and its state unchanged, while a zero tensor participates in the update. The trainer uses the corresponding PyTorch optimizers. Hold the loss-gradient clipping policy and decay parameter groups constant when comparing them, and report the decay rule for each optimizer. [PyTorch SGD](https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html), [PyTorch Adam](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Adam.html), [PyTorch AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html)

## Data and compute

TinyStories consists of synthetic English stories with restricted vocabulary. Eldan and Li showed that small language models could produce coherent examples in this setting. Validation perplexity on this distribution measures next-token prediction on similar stories. It provides limited evidence about general language modeling or story quality outside this dataset. Generated samples will be supplementary, with prompts and decoding settings recorded. [Eldan and Li, TinyStories, §§2–4](https://arxiv.org/abs/2305.07759), [Official TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories)

Hoffmann et al. varied model size and data quantity at fixed compute and estimated that compute-optimal parameter and token counts scaled roughly together in their study regime. Here, matched token budgets isolate one comparison, while measured wall time and memory constraints answer deployment-specific questions. The published scaling coefficients have no calibration on this workload. [Hoffmann et al., Training Compute-Optimal Large Language Models, §§2–3](https://arxiv.org/abs/2203.15556)

## PyTorch implementation references

- AMP chooses precision per operation. The FP16 path uses autocast and dynamic scaling, unscales once after accumulation, and records skipped updates. The BF16 path checks native support and uses autocast without scaling. FP32 validation gives the precision arms a common scoring path. [PyTorch AMP](https://docs.pytorch.org/docs/2.15/amp.html), [AMP examples](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html)
- SDPA selects from eligible implementations based on inputs and environment. Evaluation must explicitly pass zero attention dropout. Keep an independent reference path and compare outputs and gradients at declared tolerances. [PyTorch SDPA](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)
- Activation checkpointing trades recomputation for lower activation retention. The decoder uses the non-reentrant path with RNG preservation for dropout. Tests compare the ordinary and checkpointed forward and backward passes before measuring resource effects. [PyTorch checkpointing](https://docs.pytorch.org/docs/2.15/checkpoint.html)
- Use CPU and CUDA profiler activities to identify operator and kernel dispatch in separate trace runs. Use synchronized timings and CUDA allocator statistics for the primary measurements to limit profiler overhead. [PyTorch profiler](https://docs.pytorch.org/docs/2.15/profiler.html), [PyTorch profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)

All eleven requested papers, all four requested PyTorch documentation topics, and the official TinyStories dataset page were verified. The MQA paper is indexed as *Fast Transformer Decoding: One Write-Head is All You Need*. No experimental findings in this file come from this repository.

## Questions for controlled experiments

1. How do shared KV heads affect validation cross-entropy and measured training memory at fixed query width and training tokens?
2. At a comparable parameter budget, how much do RoPE, RMSNorm, and SwiGLU contribute individually and together?
3. At fixed peak allocated memory, does the throughput gained with SDPA and mixed precision offset the recomputation cost of activation checkpointing?
4. What validation trade-offs emerge under a fixed active training budget, and how does that comparison change when feasibility and search costs are included?

The planner ranks candidates on development validation under independently specified resource constraints. Its Pareto frontiers summarize quality versus estimated dense matmul FLOPs, active wall time, or peak allocated CUDA memory. Compare configuration search costs separately with the cost of the selected trial. [Budgeted candidate studies](DESIGN.md#budgeted-candidate-studies)

The controlled evidence comes from two-seed CPU and CUDA studies on a small TinyStories subset, with development-only optimizer confirmation on three new seeds. The fixed-memory study measured FP32, FP16, and BF16 on a single RTX 3050 Ti Laptop GPU. Paired ablations characterize variation on this workload. The CPU and CUDA studies use different models, validation contexts, and training budgets. [Research report and limitations](REPORT.md), [Portable evidence](docs/evidence/m10/README.md)
