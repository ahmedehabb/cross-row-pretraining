# Reviewer Diagnostics (1x H100)

## A. 4x4 2D Needle Heatmap on 2.10B Checkpoints

| Model (2.10B) | Visible Triangle (`nc <= qc`) | Blind Triangle (`nc > qc`) | Overall |
| :--- | :---: | :---: | :---: |
| `ntp_8192` | +0.0645 | +0.1904 | +0.1117 |
| `gemma2_interleaved` | +0.0505 | +0.0942 | +0.0669 |
| `tile_grid2d_patch` | +0.1289 | +0.0069 | +0.0832 |
| `hybrid_grid2d_memtail` | +0.0717 | -0.0035 | +0.0435 |

## B. 124M 8K Mask Geometry Ablation (65.5M Tokens, Muon+AdamW)

| Model | Attn FLOPs | KV Cache | Throughput | Val@2K | Val@8K (Nat) | BPB@8K | Val@8K (Causal) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tile_grid2d_patch` | 62.6% | 100.0% | 138.3k tok/s | 4.2959 | 4.2690 | 1.3376 | 4.3165 |
| `prefix_tail_128` | 34.4% | 34.4% | 150.8k tok/s | 4.2491 | 4.2134 | 1.3202 | 4.3373 |
| `random_block_63` | 62.6% | 100.0% | 140.1k tok/s | 4.3204 | 4.2901 | 1.3442 | 4.3091 |
| `hybrid_grid2d_memtail` | 46.2% | 64.8% | 145.5k tok/s | 4.2459 | 4.2094 | 1.3190 | 4.3835 |
