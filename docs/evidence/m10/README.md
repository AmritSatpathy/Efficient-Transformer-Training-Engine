# M10 report evidence

The [research report](../../../REPORT.md) uses the following preserved exports. The reports contain budget and environment settings, per-seed trial measurements, search and failure costs, paired ablations, candidate scores, and held-out summaries where available.

| Evidence | Scope |
| --- | --- |
| [tokens.json](tokens.json) | CPU matched-token comparison |
| [parameters.json](parameters.json) | CPU matched-parameter comparison |
| [wall-time.json](wall-time.json) | CPU fixed active-time comparison |
| [peak-memory.json](peak-memory.json) | RTX 3050 Ti Laptop GPU fixed allocation comparison |
| [cuda-unavailable.json](cuda-unavailable.json) | Setup rejections before the CUDA driver was available |
| [optimizer-screen.json](optimizer-screen.json) and [optimizer-confirmation.json](optimizer-confirmation.json) | Development-only optimizer comparisons |
| [tinystories-manifest.json](tinystories-manifest.json) and [cuda-hardware.csv](cuda-hardware.csv) | Prepared-data identity and recorded CUDA device |

[sources.json](sources.json) indexes original paths and SHA-256 digests. JSON snapshots preserve the original report fields and use a repository-relative `study_directory`. Each report's trial and receipt paths resolve within that study when its local run directory is retained. The source SVGs were copied byte-for-byte from the analysis directories. Their recorded coordinates use the `candidate_scores` fields and unit conversions in the [plotting code](../../../src/efficient_transformer_training_engine/experiments/reporting.py). The loss axis uses mean development cross-entropy for both plots. The compute axis divides estimated matmul FLOPs by a million, and the memory axis divides peak allocated bytes by 2²⁰.

You can read the snapshots and view the figures from a fresh checkout. To regenerate the complete tables and figures from retained local runs, pass the original study directory to `report --study` as documented in the [Quickstart](../../../QUICKSTART.md#analyze-and-finalize-a-study). To reproduce measurements, use the [protocol settings](../../../EXPERIMENTS.md#controlled-m10-settings) and new run directories. Dataset payloads, checkpoint weights, and full training logs stay in ignored local directories.
