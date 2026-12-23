# Full Zero-Shot Downstream Eval (630M-Token 124M `nanochat` Checkpoints)

Standard errors: HellaSwag (10,042 ex) ≈ ±0.45%, ARC-Easy (2,376 ex) ≈ ±1.0%, LAMBADA (5,153 ex) ≈ ±0.6%.

| Mode | HellaSwag (10,042) | ARC-Easy (2,376) | LAMBADA Acc (5,153) | LAMBADA PPL |
| :--- | :---: | :---: | :---: | :---: |
| `ntp_8192` | **26.88%** | **37.84%** | **16.38%** | 538.1 |
| `tile_grid2d_patch` | **27.00%** | **38.64%** | **17.56%** | 466.2 |
| `mem_tail_M128` | **27.46%** | **41.16%** | **17.91%** | 398.5 |
