# 0005. Keep normalization and feedforward choices independent

Apply the selected normalization to both pre-residual sites in each decoder block and to the final decoder output. LayerNorm and RMSNorm share epsilon `1e-5` and initialize gain to one. LayerNorm centers each feature vector and includes a bias. RMSNorm divides each feature by the vector's root mean square with epsilon inside the square root and learns gain only. Its reference implementation promotes FP16 and BF16 inputs to FP32 before squaring and retains FP64 when requested.

Keep biased up and down projections in GELU and SwiGLU. SwiGLU adds a biased gate projection, applies SiLU to its output and multiplies it elementwise with the unactivated up projection. Treat the configured FFN width as the width of either expanded branch. The selectable width lets experiment configs expose the rounded value directly. The smoke comparison uses widths 128 and 85. [Parameter and FLOP breakdown](../../EXPERIMENTS.md#normalization-and-feedforward-costs)

Preserve LayerNorm and GELU defaults and their existing state-dict keys and parameter order. When older checkpoints omit the architecture options, the configuration constructor supplies those defaults. The normalization and feedforward options otherwise participate in resume compatibility checks.
