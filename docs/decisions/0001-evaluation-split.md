# 0001. Derive held-out test from official validation

Maintain the official TinyStories train/validation boundary. Use official train data for both BPE fitting and language model training. Assign official validation documents to development validation or held-out test by seeded content hash, then apply per-split caps. Exclude normalized exact matches against the entire official validation split from training, including documents outside the selected evaluation subsets. This keeps training exclusion stable across tuning and subset size changes.

Use the selected development validation subset for early stopping and configuration selection. Freeze the winning configuration and checkpoint before scoring the reserved test subset. Keep the TinyStories revision, split seed, evaluation subsets, tokenizer and scoring context fixed within comparable groups. Content hashes catch normalized exact duplicates. Paraphrase detection and cross-dataset contamination audits remain out of scope for M1.
