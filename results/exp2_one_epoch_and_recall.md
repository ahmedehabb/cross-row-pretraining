# Experiment 2: Strict 1-Epoch Wikipedia (`text8`) + Cross-Row Associative Recall

## Part A: Strict 1-Epoch Pretraining (`K=4, L=64 -> 4L=256`, 4.1M Unique Tokens, ZERO Repetition)

| Run | Attn FLOPs (M) | ms/step | Train NTP | Val@L (C) | Val@2L (C) | Val@4L (C) | Val@4L (G) | CrossAttn | FIM Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ntp_L` | 272.6 | 40.2 | 1.8012 | 1.8472 | 1.9637 | 2.1959 | 2.1100 | 44.9% | n/a |
| `grid2d (f=0.0)` | 681.6 | 43.4 | 1.8238 | 1.8657 | 1.8526 | 1.8478 | 1.8637 | 16.2% | n/a |
| `grid2d (f=0.05)` | 681.6 | 47.0 | 1.8407 | 1.8887 | 1.8766 | 1.8723 | 1.8873 | 14.9% | 16.7% |
| `grid2d (f=0.10)` | 681.6 | 50.8 | 1.8375 | 1.8775 | 1.8651 | 1.8611 | 1.8761 | 16.1% | 16.7% |
| `ntp_4L` | 1077.9 | 46.6 | 1.8301 | 1.8910 | 1.8737 | 1.8652 | 1.8892 | 18.2% | n/a |

## Part B: Cross-Row Associative Recall Probe (6 KV Pairs in Row 0, 8 Queries in Row 1, Distance >= L)

| Model | Cross-Row Recall Acc |
| :--- | :---: |
| `ntp_L (blind)` | **6.3%** |
| `grid2d_ntp` | **6.3%** |
| `grid2d_ntp_fim` | **6.3%** |
| `ntp_2L (oracle)` | **7.5%** |
