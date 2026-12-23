# Run 3: 16,384-Context Showdown (124M `nanochat`, Muon+AdamW, 315M Unique FineWeb-Edu Tokens, 8× H100)

| Mode | Attn FLOPs | Avg KV | Wall (s) | Speedup | tok/s | Val@4K | Val@16K (Nat) | BPB@16K | Needle 14.5K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ntp_16384` | 100.0% | 100.0% | 391.7s | **1.00×** | 803k | 3.8437 | **3.7809** | **1.1847** | +0.022 |
| `gemma2_interleaved_16k` | 71.9% | 62.5% | 349.7s | **1.12×** | 900k | 3.7578 | **3.6902** | **1.1563** | +0.011 |
| `hybrid_grid2d_16k` | 44.5% | 63.7% | 315.7s | **1.24×** | 997k | 3.7176 | **3.6565** | **1.1457** | +0.013 |
