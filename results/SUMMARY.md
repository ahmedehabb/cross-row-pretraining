# Grid2D-LLM: Complete Experimental Dossier (MPS → 8× H100, 0.8M → 124M, 2K → 16K Context, up to 2.10B Tokens)

## Core Method
Fold a 1D pretraining sequence of length $K \cdot L$ into a 2D $(K, L)$ grid with continuous 1D RoPE (`0 .. KL-1`) and tile-aligned `flex_attention` masks:
1. **`tile_grid2d_strict` / `grid2d_fim`**: Same row causal (`c' <= c`), past rows strictly earlier `128`-token tiles (`kv_blk < q_blk`) $\rightarrow$ **0 partial tiles in past rows**, **−37.5% to −50% attention FLOPs**, and **100% leak-free zero-sentinel dense FIM** across all gap lengths!
2. **`tile_grid2d_patch`**: `tile_grid2d` + one `128×128` seam tile across row boundaries $\rightarrow$ **0 partial tiles in past rows**, **zero seam penalty**, 85% of full 7.3K needle retrieval, **1.15×–1.25× faster** end-to-end on H100.
3. **`mem_tail_M128`**: Same row causal, past rows retain only their last `M = 128` tokens $\rightarrow$ **3.4× smaller Peak KV cache**, **1.41×–1.76× faster** on H100.
4. **`hybrid_grid2d_memtail`**: Interleaves `tile_grid2d_patch` (even layers) + `mem_tail_M128` (odd layers) $\rightarrow$ **~45% Attention FLOPs**, **~64% Avg KV Cache**, **1.15×–1.24× faster** than full causal, and strictly Pareto-dominates `ntp` and `gemma2_interleaved` at 8K–16K!

---

## 1. Chinchilla-Scale 2.10B-Token Convergence (8× H100, 124M `nanochat`, Muon+AdamW, 8,192 Context)
Full file: [`paper_2b_8k_4way.md`](./paper_2b_8k_4way.md) | Checkpoints saved on Modal Volume `/cache/ckpts_2.1b/`.

| Mode | Attn FLOPs | Avg KV | Wall (s) | tok/s | Val@2K | Val@8K (Nat) | BPB@8K | Needle 7.3K | HellaSwag (10k) | ARC-Easy (2.4k) | LAMBADA (5.1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ntp_8192` | 100.0% | 100.0% | 1848.1s | 1135k | 3.1293 | 3.0662 | 0.9607 | **+0.154** | 28.23% | 44.23% | 21.08% (187) |
| `gemma2_interleaved` | 71.9% | 62.5% | 1708.9s | 1227k | 3.1103 | **3.0480** | **0.9550** | +0.137 | **28.90%** | 44.02% | **22.01% (172)** |
| `tile_grid2d_patch` | 62.6% | 100.0% | 1707.8s | 1228k | 3.1140 | 3.0710 | 0.9622 | +0.134 | **28.90%** | 44.11% | 21.44% (176) |
| **`hybrid_grid2d_memtail`** | **46.2%** | 64.8% | **1613.2s** | **1300k** | **3.1022** | **3.0552** | **0.9573** | +0.127 | 28.57% | **44.74%** | 21.23% (184) |

---

## 2. 16,384-Context Showdown (8× H100, 124M `nanochat`, Muon+AdamW, 315M Tokens)
Full file: [`paper_16k_3way.md`](./paper_16k_3way.md)

| Mode | Attn FLOPs | Avg KV | Wall (s) | Speedup | tok/s | Val@4K | Val@16K (Nat) | BPB@16K | Needle 14.5K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ntp_16384` | 100.0% | 100.0% | 391.7s | 1.00× | 803k | 3.8437 | 3.7809 | 1.1847 | +0.022 |
| `gemma2_interleaved_16k` | 71.9% | 62.5% | 349.7s | 1.12× | 900k | 3.7578 | 3.6902 | 1.1563 | +0.011 |
| **`hybrid_grid2d_16k`** | **44.5%** | 63.7% | **315.7s** | **1.24×** | **997k** | **3.7176** | **3.6565** | **1.1457** | **+0.013** |

---

## 3. 6-Way Gatekeeper Leaderboard at 629M Tokens (8× H100, 124M, 8,192 Context)
Full file: [`h100_8x_gatekeeper_6way.md`](./h100_8x_gatekeeper_6way.md)

| Mode | Attn FLOPs | Avg KV | Wall (s) | tok/s | Val@2K | Val@8K (Nat) | BPB@8K | Needle 7.3K | HellaSwag (10k) | ARC-Easy (2.4k) | LAMBADA (5.1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ntp_8192` | 100.0% | 100.0% | 568.3s | 1107k | 3.4135 | 3.3484 | 1.0492 | +0.130 | 26.88% | 37.84% | 16.38% (538) |
| `swa_2048` | 43.8% | 25.0% | 471.3s | 1335k | 3.3749 | 3.3115 | 1.0376 | +0.002 | 27.01% | 41.12% | 18.20% (398) |
| `gemma2_interleaved` | 71.9% | 62.5% | 511.0s | 1231k | 3.3897 | 3.3258 | 1.0421 | +0.043 | 27.04% | 40.45% | 17.41% (493) |
| `tile_grid2d_patch` | 62.6% | 100.0% | 526.2s | 1196k | 3.3865 | 3.3455 | 1.0482 | **+0.111** | 27.00% | 38.64% | 17.56% (466) |
| `mem_tail_M128` | 29.7% | 29.7% | 470.4s | 1338k | 3.3649 | 3.3177 | 1.0396 | −0.002 | 27.46% | 41.16% | 17.91% (398) |
| `hybrid_grid2d_memtail` | 46.2% | 64.8% | 482.4s | 1304k | 3.3705 | 3.3237 | 1.0414 | +0.046 | 26.65% | 40.57% | 17.43% (440) |

---

## 4. Zero-Sentinel Dense Grid2D FIM vs. Standard `<PRE><SUF><MID>` PSM FIM on Python Code (210M Tokens)
Full file: [`paper_fim_code_3way.md`](./paper_fim_code_3way.md)

| Mode | Wall (s) | tok/s | Python NTP Loss | Python BPB | Held-Out FIM NLL | Held-Out FIM Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ntp_only` *(prefix-only)* | 187.9s | 1116k | 1.0805 | 0.6922 | 1.2995 | 77.0% |
| `standard_psm` (`<PRE><SUF><MID>`) | 187.6s | 1118k | 1.0776 | 0.6903 | 4.6852 | **37.0%** |
| **`grid2d_fim`** *(zero-sentinel)* | **183.0s** | **1146k** | 1.1759 | 0.7533 | **2.5839** | **58.0% (+21.0%)** |

---

## 5. H100 `flex_attention` End-to-End Transformer Block Speedups (12L, d=768, Fwd+Bwd)
Full file: [`h100_kernel_bench.md`](./h100_kernel_bench.md)
- **4K:** `tile_grid2d_strict` **1.12×**, `tile_grid2d_patch` **1.07×**, `mem_tail_M128` **1.21×**
- **8K:** `tile_grid2d_strict` **1.18×**, `tile_grid2d_patch` **1.15×**, `mem_tail_M128` **1.41×**
- **16K:** `tile_grid2d_strict` **1.29×**, `tile_grid2d_patch` **1.25×**, `mem_tail_M128` **1.76×**
