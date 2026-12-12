# Efficient Transformer Training Engine

A research project on the trade-offs between language-model quality, training throughput, and GPU memory on compute-constrained hardware. The planned comparison will evaluate small decoder-only Transformers on TinyStories under matched token and parameter budgets, fixed training time, and fixed GPU memory.

**M0–M7 are implemented.** The pinned TinyStories pipeline feeds a configurable decoder and trainer with token-weighted accumulation, checkpoints, and validation. Training supports FP32, CUDA FP16 or native BF16 when available, and optional activation checkpointing. PyTorch SGD, Adam, and AdamW are selectable, with educational optimizer references for equation checks. CPU correctness is verified. CUDA execution and GPU profiling require a compatible environment.

```bash
uv sync --locked
uv run --locked pytest
uv run --locked efficient-transformer-training-engine prepare-data \
  --train-documents 32 --validation-documents 8 --test-documents 8 --vocab-size 512
```

The tests use local fixtures. The first TinyStories preparation requires Hub access and saves its manifest and token files under the Git-ignored `artifacts/data/` directory. Repeat preparation with the same options to reuse that cache.

- [Quickstart](QUICKSTART.md) for the six-update CPU smoke run, resume, and text generation.
- [Design](DESIGN.md) and [research notes](RESEARCH.md) for the architecture, literature, and limitations.
- [Experiment protocols](EXPERIMENTS.md), [milestone acceptance criteria](PLANS.md), and [progress](PROGRESS.md) for planned and verified work.
