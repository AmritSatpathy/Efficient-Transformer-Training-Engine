# Efficient Transformer Training Engine

A research project on the trade-offs between language-model quality, training throughput, and GPU memory on compute-constrained hardware. The controlled studies evaluate small decoder-only Transformers on TinyStories under matched token and parameter budgets, fixed training time, and fixed GPU memory.

The pinned TinyStories pipeline feeds a configurable decoder with reference or PyTorch SDPA attention. Training supports token-weighted accumulation, checkpoints, validation, CPU FP32, and CUDA FP16 and BF16 on supported hardware. The bounded profiler records phase timings, resource metrics, and attention dispatch. The planner records failed trials and search costs and selects candidates from development validation.

The `report` command exports figures and paired ablations from study artifacts. The `finalize` command scores predeclared studies on held-out data after freezing the validation winner. CPU and CUDA studies cover all four protocols. The CUDA comparison ran FP32, FP16, and BF16 on a 4 GiB RTX 3050 Ti Laptop GPU. [Research report](REPORT.md), [Portable evidence](docs/evidence/m10/README.md)

The portfolio handoff includes a fresh-environment reproduction check and final CPU and CUDA test results. [Milestone verification](PROGRESS.md#m11-research-report-and-portfolio-handoff)

```bash
uv sync --locked --group analysis
uv run --locked --group analysis pytest
uv run --locked efficient-transformer-training-engine prepare-data \
  --train-documents 32 --validation-documents 8 --test-documents 8 --vocab-size 512
```

The tests use local fixtures. The first TinyStories preparation requires Hub access and saves its manifest and token files under the Git-ignored `artifacts/data/` directory. Repeat preparation with the same options to reuse that cache.

- [Quickstart](QUICKSTART.md) for training, profiling, budget studies, analysis, and final evaluation.
- [Design](DESIGN.md) and [research notes](RESEARCH.md) for the architecture, literature, and limitations.
- [Experiment protocols](EXPERIMENTS.md), [milestone acceptance criteria](PLANS.md), and [progress](PROGRESS.md) for planned and verified work.
