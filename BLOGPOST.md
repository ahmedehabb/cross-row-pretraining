# Cross-Row Pretraining: Reusing Keys and Values Across the Batch

*Interactive version with live 2D batch grid explorer: [ahmedehabb.github.io/blog/2026/cross-row-pretraining](https://ahmedehabb.github.io/blog/2026/cross-row-pretraining/)*

## Summary

In language model pretraining, documents are split into chunks, shuffled apart, and placed on independent rows of a batch. We ask a simple question: if we keep shuffling across documents, can we stack consecutive pages of the same long document onto consecutive batch rows so later rows reuse keys and values already computed by earlier rows?

On 124M models trained up to 2.10B tokens and 16K context on 8× H100 GPUs, alternating two cross-row masks (**Cross-Row Hybrid**) cuts attention compute by 54%, reduces average KV cache by 35% (**2D-Causal** alone keeps 100% KV), and speeds up training by 1.15× at 8K and 1.24× at 16K while matching Full Causal attention on validation loss and zero-shot benchmarks.

---

## Cross-row pretraining

Standard pretraining cuts documents into fixed-length chunks, shuffles them, and treats each batch row as an independent sequence. There is a good reason to shuffle: placing correlated chunks in the same batch reduces gradient diversity and can hurt optimization. To train on long contexts (8K or 16K) without losing shuffling, standard pipelines shuffle whole long windows and flatten each window into one long row, paying the full quadratic cost of dense causal attention.

We keep document-level shuffling across the batch, and fold each $KL$-token document into $K$ consecutive rows $0, 1, \dots, K-1$ of length $L$ with continuous positions $0 \dots KL - 1$. Every long-context method uses the exact same `[B_doc, KL, d]` tensor and total token budget as full causal attention over length $KL$; the $K \times L$ grid simply defines the 2D coordinates `(row = pos // L, col = pos % L)` used by the mask. In training, all $K \times L$ keys and values are computed in parallel inside the same forward pass. Because every token on row $r$ strictly follows every token on earlier rows, later rows can attend to earlier rows directly, with full gradients rather than the detached recurrence of Transformer-XL (Dai et al., 2019).

Two extremes bound this setup. If each row attends to none of the earlier rows, we get standard independent batch rows with context length $L$. If each row attends to all tokens of every earlier row, we recover standard full causal attention over length $KL$ (100% FLOPs and 100% KV). Between the two, we choose which subset of earlier rows to reuse:

- **2D-Causal (upper-left rectangle):** causal along both rows and columns (`row' <= row` and `col' <= col`). This skips half of cross-row attention without choosing a window size.
- **Row-Tail (past row tails):** each token attends to its own row plus only the last $M$ tokens of each earlier row. During training this skips most cross-row memory reads; at inference it allows each finished page to evict the rest of its KV cache.

![Figure 1: Standard shuffled batch vs 2D-Causal vs Row-Tail](./figures/fig1_concept.png)

---

## Finding the right mask

### Experiment 1: What breaks at a page boundary, and how do we fix it?

In pure **2D-Causal**, a token at column $c$ on Page 2 attends only to columns $0 \dots c$ of Page 1, skipping the right side of every earlier page. This creates a blind spot at the page break: the first word of Page 2 can see the start of Page 1, but not the end of Page 1 immediately before it. On a 4.7M-parameter 1-epoch `text8` run, overall validation loss barely revealed the problem, while loss on the first 8 tokens of each new page spiked sharply.

![Figure 2: Row-boundary blind spot in 2D-Causal vs 2D-Causal + Bridge and Row-Tail](./figures/fig1b_exp1_seam.png)

Bridging the boundary with a small local window (**2D-Causal + Bridge**) removes the spike completely. Keeping only the last $M$ tokens of each earlier page (**Row-Tail**) fixes the boundary as well, while reducing both attention FLOPs and KV cache by roughly two-thirds.

### Experiment 2: Does this run faster on an H100?

Our first 8K H100 run of exact token-level **2D-Causal** was slower than Full Causal attention despite doing 37.5% fewer FLOPs. Two GPU details caused the slowdown: switching sequence shapes triggered PyTorch's compile-cache fallback, and exact diagonal cuts left partially filled `128×128` GPU blocks along every past row.

Resetting the compiler cleanly (`dynamic=False`) and snapping past-row boundaries to `128`-token tiles fixes both issues. Every past-row `128×128` tile is now either completely full or completely skipped, with a single `128×128` tile forming the boundary bridge.

![Figure 3: H100 forward+backward speedup across 4K, 8K, and 16K context](./figures/fig2_speed_scaling.png)

At short contexts (`T <= 2K` for 124M, or `<= 4K` for 7B), MLP layers dominate runtime and sparse attention saves little wall-clock time. These speedups apply to long-context pretraining.

---

## Scaling to 2B tokens and 16K context

### Experiment 3: Does it hold up over 2.10B tokens?

Short runs can favor sparse masks during early optimization, so we trained 124M `nanochat`-style models (12 layers, `d = 768`, RoPE `theta = 100k`, QK-Norm, ReLU², Muon + fused AdamW) to 2.10B unique FineWeb-Edu tokens at 8,192 context on 8× H100 GPUs.

A 629M-token screen first exposed a clear limitation of bounded memory: standalone **Row-Tail** and **Sliding Window (2K)** (Jiang et al., 2023) both matched perplexity, yet both failed completely on 7.3K-token needle retrieval. Alternating **2D-Causal + Bridge** on even layers with **Row-Tail** on odd layers (**Cross-Row Hybrid**) restored retrieval. We therefore trained four models to 2.10B tokens against **Full Causal (8K)** and **Gemma-2 Interleaved** (Gemma Team, 2024).

![Figure 4: 2.10B-token convergence curve and speed-quality tradeoff](./figures/fig3_chinchilla_2b.png)

| Model (2.10B tokens, 8K ctx) | Attn FLOPs | Avg KV | Throughput | Val@2K | Val@8K (Nat) | BPB@8K | Needle 7.3K | HellaSwag (10k) | ARC-Easy (2.4k) | LAMBADA (5.1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Causal (8K)** | 100.0% | 100.0% | 1,135k tok/s | 3.1293 | 3.0662 | 0.9607 | **+0.154** | 28.23% | 44.23% | 21.08% (187) |
| **Gemma-2 Interleaved** | 71.9% | 62.5% | 1,227k tok/s | 3.1103 | **3.0480** | **0.9550** | +0.137 | **28.90%** | 44.02% | **22.01% (172)** |
| **2D-Causal + Bridge** | 62.6% | 100.0% | 1,228k tok/s | 3.1140 | 3.0710 | 0.9622 | +0.134 | **28.90%** | 44.11% | 21.44% (176) |
| **Cross-Row Hybrid** | **46.2%** | 64.8% | **1,300k tok/s** | **3.1022** | 3.0552 | 0.9573 | +0.127 | 28.57% | **44.74%** | 21.23% (184) |

**Cross-Row Hybrid** is the fastest model in the table and matches Full Causal (8K) across perplexity and zero-shot benchmarks, trailing slightly only on 7.3K needle NLL. Compared to **Gemma-2 Interleaved**, it is 5.9% faster with 36% fewer attention FLOPs, while Gemma-2 Interleaved is slightly better on `Val@8K` and LAMBADA. Because these are single-seed runs (`seed = 42`), a 0.01 nats difference is not statistically meaningful; the result is that halving attention FLOPs and reducing KV cache by a third preserves pretraining quality at 2.10B tokens.

### Experiment 4: What happens at 16,384 context?

Doubling the context to 16K ($4 \times 4096$, 315M tokens on 8× H100) increases the fraction of runtime spent in attention. **Cross-Row Hybrid** widens its throughput advantage over both Full Causal (16K) and Gemma-2 Interleaved while achieving the lowest validation loss, and scores `+0.013` on 14.5K needle retrieval (versus `+0.011` for Gemma-2 Interleaved and `+0.022` for Full Causal).

![Figure 5: 16K pretraining showdown and Python code infilling probe](./figures/fig4_16k_and_fim.png)

### Experiment 5: Can the skipped triangle do Fill-in-the-Middle without sentinel tokens?

Because strict **2D-Causal** hides the right side of Page 1 while Page 2 is processed, a lightweight head on Page 2 can predict those hidden tokens directly without `<PRE><SUF><MID>` sentinel tokens or sequence reordering (Bavarian et al., 2022).

On 210M Python tokens, **2D-Causal FIM** outperforms standard PSM on single-token gap accuracy, but pays a `+0.10` NTP loss tax. Moreover, the hatched `NTP-only` control scores highest because local left syntax strongly predicts the first token of a Python gap. Multi-token infilling (such as HumanEval-Infilling) is still needed before claiming general FIM gains.

---

## Fairness and experimental controls

- **Identical data stream and budget:** Every model in a comparison trains on the exact same shuffled FineWeb-Edu shards (same `<|endoftext|>` document stream, 524,288 tokens/step, same total steps, `seed = 42`).
- **Identical parameters and optimizer:** All models share the exact same 124M architecture, RoPE frequencies, Muon and AdamW hyperparameters, and learning-rate schedule. Neither **2D-Causal** nor **Row-Tail** adds any parameters or special tokens.
- **Identical compiled kernel path:** Full Causal (8K and 16K) runs through the exact same `torch.compile(flex_attention, dynamic=False)` pipeline on the same 8× H100 hardware.
- **Transparent evaluation:** We report full unfiltered zero-shot benchmarks (10,042 HellaSwag, 2,376 ARC-Easy, 5,153 LAMBADA), both native-mask and full-causal cross-evaluation losses, and explicit single-seed caveats.

---

## Limitations and compute

- **Single-seed 124M scale.** Multi-seed error bars and scaling to 1B–7B+ models remain open.
- **Native mask at inference.** Evaluating **2D-Causal + Bridge** or **Cross-Row Hybrid** under full causal attention degrades loss (`3.23` and `3.55` versus `3.07` and `3.06`), just as **Gemma-2 Interleaved** degrades (`3.91` versus `3.05`).
- **Matched-FLOP random block-sparse control.** Comparing against an arbitrary matched-FLOP block-sparse mask would separate the 2D geometry from general sparsity regularization.
- **Adaptive cross-row grids.** Learning which past rows retain full KV versus **Row-Tail** dynamically inside one `FlexAttention` pass is an open direction.

Total spend across all Modal H100 runs was **~$111** (local MPS prototypes $0).
