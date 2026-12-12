# 0003. Checkpoint at completed optimizer updates

Finalize each update after computing the total valid-target count across its micro-batches. Each backward pass divides its summed token loss by this same count. Clip the accumulated gradient once and use a single AdamW update. End-of-epoch groups can contain fewer micro-batches. For an exact token budget, mask excess targets in the last contributing micro-batch before calculating its loss.

Use deterministic epoch permutations and save the epoch and next micro-batch index. M3 uses in-process batch loading with deterministic packed samples, so restoring the cursor avoids replaying consumed batches or tracking prefetched workers. Recreate the learning rate from the update count and the saved warmup and cosine settings. Restore RNG after constructing and loading the model and optimizer so construction does not alter the next training draw.

Write checkpoints to temporary files in the run directory and replace the published file after saving succeeds. A file lock prevents concurrent writers in one run directory. The latest checkpoint records the committed byte offset in the metrics log. On resume, discard rows or partial output beyond that offset and replay from the committed update. This protects recovery from process interruption. Best decoder snapshots are named by update and are loadable for generation. The latest resumable checkpoint determines which best snapshot is current.

Exact resume is verified on CPU with the same PyTorch setup, configuration and data. Checkpoint load validates the model configuration, training configuration and dataset manifest before resuming. CUDA determinism and cross-environment replay require separate validation.
