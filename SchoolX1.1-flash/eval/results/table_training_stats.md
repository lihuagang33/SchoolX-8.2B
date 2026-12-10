# Training Statistics

| Metric | Value |
|--------|-------|
| **Base Model** | Qwen3-4B-Instruct-2507 |
| **Total Parameters** | 4,022,468,096 |
| **Trainable Parameters** | 33,030,144 (0.82%) |
| **LoRA Rank** | 16 |
| **LoRA Alpha** | 32 |
| **Total Training Steps** | 4,096 |
| **Train Batches** | 5,462 |
| **Test Batches** | 607 |

### Training Loss

| Metric | Value |
|--------|-------|
| Initial | 6.3487 |
| Final | 2.2198 |
| Minimum | 1.3323 |
| Mean ± Std | 2.7314 ± 0.5413 |
| Relative Drop | 65.0% |

### Validation Loss

| Metric | Value |
|--------|-------|
| Initial | 3.3621 |
| Final | 2.6753 |
| **Best** | **2.6740** |
| Best At Step | 3700 |
| Relative Drop | 20.5% |

### Perplexity (↓ lower is better)

| Metric | Value |
|--------|-------|
| Initial | 28.85 |
| Final | 14.52 |
| **Best** | **14.50** |
| Relative Drop | 49.7% |

### Convergence Speed

| Metric | Value |
|--------|-------|
| Step to Best | 3700 |
| Step to Best+5% | 1000 |
| Total Eval Points | 40 |
