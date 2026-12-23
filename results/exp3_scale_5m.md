# Experiment 3: 4.7M-Param Strict 1-Epoch Convergence Curves (`text8`, `K=4, L=64 -> 4L=256`)

## Final Checkpoint Summary (Step 1200 — 4.92M Unique Tokens, ZERO Repetition)

| Run | Params | Attn FLOPs (M) | ms/step | Train NTP | Val@L (C) | Val@2L (C) | Val@4L (C) | Val@4L (G) | CrossAttn | FIM Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ntp_L` | 4.73M | 817.9 | 113.6 | 1.6930 | 1.7431 | 1.9353 | 2.3123 | 2.1490 | 37.5% | n/a |
| `grid2d (f=0.0)` | 4.73M | 2044.7 | 131.8 | 1.7044 | 1.7474 | 1.7326 | 1.7257 | 1.7462 | 5.9% | n/a |
| `grid2d (f=0.05)` | 4.79M | 2044.7 | 136.8 | 1.7093 | 1.7613 | 1.7485 | 1.7423 | 1.7611 | 6.8% | 16.8% |
| `ntp_4L` | 4.73M | 3233.8 | 132.6 | 1.6948 | 1.7728 | 1.7539 | 1.7441 | 1.7735 | 8.7% | n/a |

## Val@4L (Causal) Convergence Trajectory Across Steps

| Step (Unique Tokens) | `ntp_L` | `grid2d (f=0.0)` | `grid2d (f=0.05)` | `ntp_4L` |
| :--- | :---: | :---: | :---: | :---: |
| 300 (1.23M) | 2.3208 | 2.0984 | 2.0932 | 2.0966 |
| 600 (2.46M) | 2.2764 | 1.8957 | 1.9048 | 1.9158 |
| 900 (3.69M) | 2.3365 | 1.7911 | 1.8070 | 1.8144 |
| 1200 (4.92M) | 2.3123 | 1.7257 | 1.7423 | 1.7441 |
