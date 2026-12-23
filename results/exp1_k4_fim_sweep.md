# Grid2D-LLM — Local MPS Results (`K=4`, `L=64 -> 4L=256`, FIM Weight Sweep)

## Setup (Strictly Fair)
- **Dataset:** TinyShakespeare (`train=1,003,854` chars, `val=111,540` chars, `vocab=65`)
- **Model:** 4-layer RoPE GPT, `n_head=4`, `n_embd=128` (~0.8M params)
- **Batch / Tokens:** `N_docs=16`, `K=4`, `L=64` $\implies$ **exact same 4,096 tokens/step** across all 5 runs via `FairStreamSampler`
- **Schedule:** AdamW (`base_lr=1.5e-3`, 50-step warmup, cosine decay to `0.1x`, 800 steps = ~3.26 epochs)
- **Device:** Apple Silicon MPS

## Experiment 1: Multi-Horizon Val Loss, FLOPs, Cross-Row Attention & FIM Accuracy

| Run | Attn FLOPs (M) | ms/step | Val@L (Causal) | Val@2L (Causal) | Val@4L (Causal) | Val@4L (Grid2D) | Cross-Row Attn | Val FIM Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ntp_L` | 272.6 | 41.7 | 1.7384 | 1.7730 | 1.9663 | 1.9175 | 35.1%* | n/a |
| `grid2d (f=0.0)` | **681.6 (-36.8%)** | 45.4 | 1.7405 | 1.7103 | 1.7150 | 1.7391 | 13.0% | n/a |
| **`grid2d (f=0.05)`** | **681.6 (-36.8%)** | 48.7 | **1.7337** | **1.7015** | **1.7066** | **1.7319** | 11.0% | 15.1% |
| `grid2d (f=0.15)` | 681.6 (-36.8%) | 48.6 | 1.7601 | 1.7290 | 1.7350 | 1.7590 | 15.8% | **43.0%** |
| `ntp_4L` | 1077.9 | 43.5 | 1.7688 | 1.7308 | 1.7294 | 1.7675 | 14.0% | n/a |

*\*Note: `ntp_L` never trained with positions > L, so its high 35.1% cross-row attention at 4L is uncalibrated RoPE extrapolation (explaining its degraded 1.9663 val loss).*

## Key Findings
1. **`grid2d (f=0.05)` beat EVERY baseline on EVERY NTP metric (`Val@L`, `Val@2L`, and `Val@4L`) while using 36.8% fewer attention FLOPs than `ntp_4L`!**
   - `Val@L`: **1.7337** vs `1.7384` (`ntp_L`) vs `1.7688` (`ntp_4L`)
   - `Val@2L (Causal)`: **1.7015** vs `1.7308` (`ntp_4L`) — **-0.0293 better**
   - `Val@4L (Causal)`: **1.7066** vs `1.7294` (`ntp_4L`) — **-0.0228 better**
2. **Light FIM weight (`0.05`) actually *helped* NTP** compared to `grid2d (f=0.0)` (`1.7066` vs `1.7150` at 4L; `1.7337` vs `1.7405` at L), whereas heavy FIM (`0.15`, `0.5`) trades off NTP for higher FIM accuracy (`43.0%`).
3. **Why `grid2d` beat `ntp_4L` — Two Hypotheses to Disentangle Next (Before H100):**
   - **Overfitting / Regularization check:** 800 steps on 1M chars is ~3.26 epochs; `ntp_4L` may be overfitting faster than `grid2d` (whose structured mask acts like attention dropout + multi-scale context training). We MUST check **train loss vs val loss** (or run on a larger non-repeating dataset / single-epoch regime) to verify whether the win holds in the **underfitting / 1-epoch pretraining regime**!
   - **Synthetic Recall Probe (Exp 2):** All models (including `ntp_2L` oracle) got 6.2% random chance because 63/64 tokens were uniform noise, drowning out the 1 query token's gradient. Fix: supervise or increase query density so `ntp_2L` reaches ~100%, then compare `grid2d` directly against it.
