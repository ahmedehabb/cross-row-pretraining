<style>
a.cite { color: inherit; text-decoration: none; border-bottom: 1px dotted currentColor; }
a.cite:hover { color: #3b75af; }
.exp-kicker { font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #3b75af; margin-bottom: 2px; display: block; }
</style>

# Grid2D: Organizing Pretraining Batches as a 2D Causal Grid

## TL;DR

Standard language model pretraining treats a batch $X \in \mathbb{R}^{B \times T \times d}$ as $B$ independent sequences shuffled across documents. Instead, we fold $K$ consecutive chunks of a long document into consecutive rows of a 2D grid $X \in \mathbb{R}^{K \times L \times d}$ with continuous 1D rotary positions and hardware-aligned `128×128` sparse masks in PyTorch FlexAttention (<a class="cite" href="#ref-dong2024">Dong et al., 2024</a>). On 124M `nanochat`-style models trained with Muon (<a class="cite" href="#ref-jordan2024">Jordan et al., 2024</a>) up to 2.10B FineWeb-Edu tokens and 16,384 context on 8× H100 GPUs, alternating a seam-patched 2D grid mask (`tile_grid2d_patch`) with a bounded row-tail mask (`mem_tail_M128`) runs **1.15× faster at 8K** and **1.24× faster at 16K** than full causal attention, cuts attention FLOPs by 54% and average KV cache by 35%, and matches or improves validation loss and zero-shot downstream accuracy across 17,571 test questions.

---

## Why treat the batch dimension as a 2D causal grid?

When pretraining a Transformer, we normally pack documents into fixed-length chunks of length $L$, shuffle them, and place $B$ unrelated chunks into a batch. Even when we train at long contexts such as 8,192 or 16,384 tokens, every token attends densely to every earlier token in the window, paying the full quadratic cost of causal attention.

Notice a simple structural property of causal attention. If we instead place $K$ consecutive chunks of the *same* document on consecutive rows $0, 1, \dots, K-1$ of a grid $X \in \mathbb{R}^{K \times L \times d}$ with continuous 1D positions $0 \dots KL - 1$, then every token on row $r$ strictly follows every token on rows $0 \dots r - 1$. Later rows can therefore attend to earlier rows inside the same differentiable forward pass—without the detached sequential recurrence of Transformer-XL (<a class="cite" href="#ref-dai2019">Dai et al., 2019</a>)—while letting us restrict cross-row connectivity into structured, hardware-friendly sparse patterns.

![Figure 1: Standard shuffled batch vs. Grid2D folded batch and attention masks](./figures/fig1_concept.png)

Every variant we study keeps exact causal attention inside the current row (`r' == r and c' <= c`), and varies only the inter-row connectivity policy $\phi_\ell$ for earlier rows (`r' < r`):

$$M_\ell\big((r, c), (r', c')\big) = \big[(r' = r) \wedge (c' \le c)\big] \;\vee\; \big[(r' < r) \wedge \phi_\ell(r, c, r', c')\big].$$

In this post, we walk through five progressive experiments—from local Apple Silicon prototypes up to 2.10B tokens and 16K context on 8× H100—documenting both the wins and the failure modes we hit along the way.

---

## Finding the right 2D mask

<span class="exp-kicker">Experiment 1</span>

### What breaks when you drop the upper-right triangle, and how do you fix it?

The simplest 2D causal constraint is the product-order mask $\phi = (c' \le c)$: column $c$ on row $r$ attends only to columns $0 \dots c$ of rows $0 \dots r$, dropping the upper-right triangle (`c' > c`) of every past row. At $K = 4$, this cuts active attention pairs to $\frac{K+1}{2K} = 62.5\%$ of full causal attention (approaching 50% as $K$ grows).

On 0.8M and 4.7M RoPE GPT prototypes trained on strict 1-epoch shuffled Wikipedia (`text8`, $K = 4, L = 64 \rightarrow 256$), pure `grid2d` slightly beat full causal `ntp_4L` on overall validation loss (`1.4614` vs. `1.4629`). However, auditing validation loss specifically on the **first 8 tokens of rows $1 \dots 3$** exposed a clear failure mode: under its native mask, pure `grid2d` spiked to **1.7585** at the row seam (compared to `1.4531` for full causal), because `(r, 0)` cannot see the immediately preceding tokens at the end of row $r - 1$.

Adding a narrow local causal window across each row boundary (`patched_grid2d`) eliminated the seam spike (`1.7585` $\rightarrow$ `1.4485`, beating full causal) for only +1.1% extra attention FLOPs. On the same local audit, we also tested `mem_tail` ($\phi = (c' \ge L - M)$, keeping only the final $M$ tokens of each past row), which cut both attention FLOPs and peak KV cache to 34.4% while reaching the lowest native validation loss (`1.4491`).

<span class="exp-kicker">Experiment 2</span>

### Does tile-aligned sparsity actually run faster on an H100?

On an initial 8K H100 run, exact token-level `grid2d` (`(kv % L) <= (q % L)`) was actually *slower* than full causal attention despite doing 37.5% fewer FLOPs. Profiling revealed two causes: (1) switching sequence shapes across modes hit PyTorch Dynamo's `cache_size_limit`, silently falling back to uncompiled execution; and (2) exact token-level `c' <= c` introduces partial `128×128` tiles along every past-row diagonal (2.5 partial tiles/row vs. 1.0 for standard causal).

We fixed both by resetting Dynamo cleanly (`dynamic=False`) and **quantizing past-row boundaries to `128`-token tiles**—so every `128×128` tile in past rows is either 100% full or 100% skipped, leaving exactly 1.0 partial tile/row. For `tile_grid2d_patch`, the seam bridge is a single `128×128` tile (`r' == r - 1`, `c < 128`, `c' >= L - 128`).

![Figure 2: H100 forward+backward speedup across 4K, 8K, and 16K context](./figures/fig2_speed_scaling.png)

Across all 12 Transformer layers (`d = 768`, forward + backward, 16,384 tokens/iter) on H100, the real wall-clock speedup scales monotonically with context length:
- **4K context:** 1.07× (`tile_grid2d_patch`), 1.12× (`tile_grid2d_strict`), 1.21× (`mem_tail_M128`).
- **8K context:** 1.15× (`tile_grid2d_patch`), 1.18× (`tile_grid2d_strict`), 1.41× (`mem_tail_M128`).
- **16K context:** 1.25× (`tile_grid2d_patch`), 1.29× (`tile_grid2d_strict`), 1.76× (`mem_tail_M128`).

At short contexts (`T <= 2,048` for 124M, or `T <= 4,096` for 7B), linear and MLP layers dominate total FLOPs and wall-clock gains are small; the speedups above belong specifically to long-context pretraining.

---

## Scaling to 2.10B tokens and 16K context on 8× H100

<span class="exp-kicker">Experiment 3</span>

### Does it survive 2.10B tokens against Full Causal and Gemma-2 Interleaved?

Short runs can favor sparser masks because lower softmax entropy accelerates early optimization. To test whether the gains hold at Chinchilla scale, we trained 124M `nanochat`-style models (<a class="cite" href="#ref-karpathy2025">Karpathy, 2025</a>)—12 layers, `d = 768`, RoPE `theta = 100k`, RMSNorm, QK-Norm, ReLU², weight tying—using Muon (<a class="cite" href="#ref-jordan2024">Jordan et al., 2024</a>) on 2D hidden weights and fused AdamW on embeddings (`524,288` tokens/step, 4,000 steps = 2.10B unique shuffled FineWeb-Edu tokens) at 8,192 context on 8× H100.

First, a 6-way 629M-token gatekeeper showed that standalone `mem_tail_M128` (29.7% FLOPs, 29.7% KV) matched Mistral-style `swa_2048` (<a class="cite" href="#ref-jiang2023">Jiang et al., 2023</a>) on perplexity and downstream accuracy, but both were completely blind to 7.3K-token needles (`-0.002` and `+0.002` $\Delta\text{NLL}$). Interleaving `tile_grid2d_patch` on even layers and `mem_tail_M128` on odd layers (`hybrid_grid2d_memtail`) restored 7.3K retrieval while keeping average attention FLOPs at 46.2% and average KV cache at 64.8%. We therefore took four models to 2.10B tokens: `ntp_8192`, `gemma2_interleaved` (<a class="cite" href="#ref-gemma2024">Gemma Team, 2024</a>), `tile_grid2d_patch`, and `hybrid_grid2d_memtail`.

![Figure 3: 2.10B-token convergence curve and speed-quality tradeoff](./figures/fig3_chinchilla_2b.png)

| Model (2.10B tokens, 8K ctx) | Attn FLOPs | Avg KV | Throughput | Val@2K | Val@8K (Nat) | BPB@8K | Needle 7.3K | HellaSwag (10k) | ARC-Easy (2.4k) | LAMBADA (5.1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ntp_8192` (Full causal) | 100.0% | 100.0% | 1,135k tok/s | 3.1293 | 3.0662 | 0.9607 | **+0.154** | 28.23% | 44.23% | 21.08% (187) |
| `gemma2_interleaved` | 71.9% | 62.5% | 1,227k tok/s | 3.1103 | **3.0480** | **0.9550** | +0.137 | **28.90%** | 44.02% | **22.01% (172)** |
| `tile_grid2d_patch` | 62.6% | 100.0% | 1,228k tok/s | 3.1140 | 3.0710 | 0.9622 | +0.134 | **28.90%** | 44.11% | 21.44% (176) |
| `hybrid_grid2d_memtail` | **46.2%** | 64.8% | **1,300k tok/s** | **3.1022** | 3.0552 | 0.9573 | +0.127 | 28.57% | **44.74%** | 21.23% (184) |

Across all 2.10B tokens, `hybrid_grid2d_memtail` trains **14.5% faster** than full causal `ntp_8192` (1,613s vs. 1,848s) with 54% fewer attention FLOPs and 35% less KV cache, while matching or slightly improving on `Val@8K` (`3.0552` vs. `3.0662`), `Val@2K` (`3.1022` vs. `3.1293`), HellaSwag, ARC-Easy, and LAMBADA. Compared to `gemma2_interleaved`, it is **5.9% faster** (36% fewer attention FLOPs) and higher on `Val@2K` and ARC-Easy, while `gemma2_interleaved` edges it out on `Val@8K` (`3.0480` vs. `3.0552`), HellaSwag, and LAMBADA. Because these are single-seed runs (`seed = 42`, downstream SEs ≈ `±0.45%`–`±1.0%`), a 0.011 nats gap is not proof of intrinsic quality superiority; the clean takeaway is that cutting attention FLOPs in half and KV cache by a third preserves language modeling quality at Chinchilla scale.

<span class="exp-kicker">Experiment 4</span>

### What happens at 16,384 context?

At $L = 4096, K = 4$ (315M tokens on 8× H100), attention accounts for a much larger share of total compute. As shown in Figure 4(a), `hybrid_grid2d_16k` (44.5% attention FLOPs, 63.7% KV) runs **1.24× faster** than `ntp_16384` (997k vs. 803k tok/s) and **1.11× faster** than `gemma2_interleaved_16k` (900k tok/s), while reaching lower native `Val@16K` (`3.6565` vs. `3.7809` and `3.6902`) and slightly higher 14.5K needle $\Delta\text{NLL}$ than Gemma 2 (`+0.013` vs. `+0.011`; full causal `+0.022`).

![Figure 4: 16K pretraining showdown and Python code infilling probe](./figures/fig4_16k_and_fim.png)

<span class="exp-kicker">Experiment 5</span>

### Does the skipped triangle actually support zero-sentinel Fill-in-the-Middle?

Under `tile_grid2d_strict`, row $r \ge 1$ at the end of tile $b$ has seen row $r - 1$ tiles $0 \dots b - 1$ and row $r$ tiles $0 \dots b$, and has never seen token $b \cdot 128$ of row $r - 1$. A lightweight projection head can therefore predict the start of the unseen gap in parallel without `<PRE><SUF><MID>` sentinel tokens or sequence permutation (<a class="cite" href="#ref-bavarian2022">Bavarian et al., 2022</a>).

On 210M `codeparrot-clean` Python tokens (Figure 4(b)), `grid2d_fim` (`fim_weight = 0.15`) reached **58.0%** held-out single-token FIM accuracy (NLL `2.58`) vs. **37.0%** (NLL `4.69`) for 50% standard PSM FIM, while running slightly faster (`183.0s` vs. `187.6s`). Two caveats are essential here: `grid2d_fim` paid a `+0.098` Python NTP loss tax (`1.1759` vs. `1.0776` for PSM), and a prefix-only `ntp_only` baseline scored `77.0%` on single-token gap-start prediction because local left-token syntax heavily constrains the first token of a Python gap. This probe therefore does not establish general FIM superiority; multi-token span infilling across varied gap lengths (e.g., HumanEval-Infilling) remains necessary.

---

## Implementation and zero-leakage verification

The masks take a few lines in PyTorch `FlexAttention` (<a class="cite" href="#ref-dong2024">Dong et al., 2024</a>):

```python
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

# KL = 8192 folded into K = 4 rows of L = 2048 (logL = 11, maskL = 2047)
def tile_grid2d_patch(b, h, q, kv):
    rq, rkv = q >> 11, kv >> 11
    cq, ckv = q & 2047, kv & 2047
    same_row  = (rkv == rq) & (kv <= q)
    past_row  = (rkv < rq) & ((ckv >> 7) <= (cq >> 7))
    seam_tile = (rkv == rq - 1) & (cq < 128) & (ckv >= 2048 - 128)
    return same_row | past_row | seam_tile

def mem_tail_128(b, h, q, kv):
    rq, rkv = q >> 11, kv >> 11
    return ((rkv == rq) & (kv <= q)) | ((rkv < rq) & ((kv & 2047) >= 2048 - 128))
```

Before running FIM training on H100, we verify multi-layer zero leakage by corrupting every token in the unseen gap (`Row 0[100..L-1]`) and checking that the final-layer output at `(Row 1, 99)` changes by `0.000000`:

```python
out_base = model(x, block_mask=bm_grid2d)
x_corrupt = x.clone()
x_corrupt[:, 100:L] = (x_corrupt[:, 100:L] + 7) % vocab_size
out_corrupt = model(x_corrupt, block_mask=bm_grid2d)
assert (out_base[:, L + 99] - out_corrupt[:, L + 99]).abs().max() == 0.0
```

This test caught a real bug during development: adding a cross-seam window `W = 128` lets `Row 1[0]` attend to `Row 0[L - 1]`, which already attended to all of Row 0 in Layer 0. Multi-layer FIM is therefore strictly leak-free only on pure `grid2d` / `tile_grid2d_strict`, not on `tile_grid2d_patch`.

For variable-length documents in production pretraining, cross-document attention across row boundaries can be prevented by intersecting with `& (doc_id[b, q] == doc_id[b, kv])`. All experiments above used the exact same `<|endoftext|>`-packed stream across baselines.

---

## Background and related work

Grid2D sits at the intersection of several established lines of work, and it is important to state precisely what already exists versus what is new here.

**2D product-order causal masks.** *Think-at-Hard* (<a class="cite" href="#ref-tah2025">Think-at-Hard, 2025</a>) introduces Duo-Causal Attention, `(i, d)` attends to `(j, k)` iff `j <= i and k <= d`, over `(token_position, loop_iteration_depth)` in looped reasoning transformers. Grid2D uses the exact same 2D partial-order constraint, applied instead over `(chunk/page, offset_within_chunk)` for sparse long-context pretraining. The 2D partial-order math itself is therefore not novel; the contribution is its chunk-grid application, seam repair, and hardware-aligned tiling.

**Sentinel-free infilling.** *CogView2 / CogLM* (<a class="cite" href="#ref-ding2022">Ding et al., 2022</a>) already demonstrated sentinel-free infilling via custom attention masks over arbitrary masked spans, avoiding GLM-style sentinel tokens. Our narrower hypothesis is repurposing the sparsity blind spot of a 2D chunk-position mask to obtain parallel gap-prediction targets without rearranging the sequence.

**Document packing, recurrence, and sparse/hybrid attention.** Best-Fit Packing (<a class="cite" href="#ref-ding2024">Ding et al., 2024</a>) reduces unnecessary truncation by bin-packing whole documents; Grid2D is complementary, handling documents longer than a chunk via structured cross-row attention. Unlike Transformer-XL (<a class="cite" href="#ref-dai2019">Dai et al., 2019</a>), Grid2D keeps consecutive chunks in one differentiable forward pass (like full causal attention) and restricts cross-chunk connectivity into `128×128` tiles. `MemTail` is closely related to Landmark Attention (<a class="cite" href="#ref-mohtashami2023">Mohtashami & Jaggi, 2023</a>) and the compressed branch of DeepSeek NSA (<a class="cite" href="#ref-yuan2025">Yuan et al., 2025</a>), with zero extra parameters or special tokens, and our hybrid layer interleaving follows Mistral SWA (<a class="cite" href="#ref-jiang2023">Jiang et al., 2023</a>) and Gemma 2 (<a class="cite" href="#ref-gemma2024">Gemma Team, 2024</a>).

---

## Limitations and what comes next

1. **Single-seed 124M scale.** Multi-seed confidence intervals and scaling to 1B–7B+ models (where attention's share of total compute shifts with hidden dimension $d$) remain open.
2. **Native mask at inference.** Switching `tile_grid2d_patch` (`3.231`) or `hybrid_grid2d_memtail` (`3.550`) to full causal at inference degrades loss relative to their native masks (`3.071` and `3.055`), just as `gemma2_interleaved` degrades (`3.913` vs. `3.048`).
3. **Random block-sparse control.** Comparing `tile_grid2d_patch` against an arbitrary matched-FLOP block-sparse causal mask would isolate how much of the gain comes from the 2D geometry versus structured sparsity regularization.
4. **Adaptive 2D grids.** Viewing $X \in \mathbb{R}^{K \times L \times d}$ as a structured causal domain opens up learning *which* past rows keep full KV versus compressed `MemTail` dynamically, and combining local, medium-range, and global chunk scales inside one hardware-aligned `FlexAttention` pass.

---

## Compute, logs, and AI use

All experiments ran on Apple Silicon MPS (local prototypes, \$0) and Modal H100s (\$3.95 / GPU-hr; \$31.60 / hr for 8× H100): data caching (~\$0.25), kernel benchmarks (~\$0.15), 1× H100 ablations (~\$8.70), 6-way 629M gatekeeper + 17.5k evals (~\$27.50), 2.10B 4-way run + 17.5k evals (~\$60.40), Python FIM probe (~\$5.00), and 16K 3-way showdown (~\$9.30), totaling **~\$111**. All scripts, unit tests, and raw JSON logs are available at [github.com/ahmedehabb/grid2d-llm](https://github.com/ahmedehabb/grid2d-llm).

**AI use.** Coding assistants were used to help scaffold the PyTorch/Modal experiment scripts, generate the matplotlib figures from raw JSON logs, and edit prose; all ideas, experimental decisions, ablations, and claims were directed and verified by the author.

---

## References

<ol>
<li id="ref-bavarian2022">Bavarian, M., Jun, H., Tezak, N., Schulman, J., McLeavey, C., Tworek, J., and Chen, M. (2022). Efficient Training of Language Models to Fill in the Middle. <a href="https://arxiv.org/abs/2207.14255">https://arxiv.org/abs/2207.14255</a></li>
<li id="ref-dai2019">Dai, Z., Yang, Z., Yang, Y., Carbonell, J., Le, Q. V., and Salakhutdinov, R. (2019). Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context. ACL 2019. <a href="https://arxiv.org/abs/1901.02860">https://arxiv.org/abs/1901.02860</a></li>
<li id="ref-ding2022">Ding, M., Zheng, W., Hong, W., and Tang, J. (2022). CogView2: Faster and Better Text-to-Image Generation via Hierarchical Transformers. NeurIPS 2022. <a href="https://arxiv.org/abs/2204.14217">https://arxiv.org/abs/2204.14217</a></li>
<li id="ref-ding2024">Ding, H., Wang, Z., Paolini, G., Kumar, V., Deoras, A., Roth, D., and Soatto, S. (2024). Fewer Truncations Improve Language Modeling. ICML 2024. <a href="https://arxiv.org/abs/2404.10830">https://arxiv.org/abs/2404.10830</a></li>
<li id="ref-dong2024">Dong, J., Feng, B., Guessous, D., Liang, Y., and He, H. (2024). FlexAttention: A Programming Model for Generating Optimized Attention Kits. <a href="https://arxiv.org/abs/2412.05496">https://arxiv.org/abs/2412.05496</a></li>
<li id="ref-gemma2024">Gemma Team (2024). Gemma 2: Improving Open Language Models at a Practical Size. <a href="https://arxiv.org/abs/2408.00118">https://arxiv.org/abs/2408.00118</a></li>
<li id="ref-jiang2023">Jiang, A. Q., Sablayrolles, A., Mensch, A., Bamford, C., Chaplot, D. S., et al. (2023). Mistral 7B. <a href="https://arxiv.org/abs/2310.06825">https://arxiv.org/abs/2310.06825</a></li>
<li id="ref-jordan2024">Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. (2024). Muon: An optimizer for hidden layers in neural networks / modded-nanogpt. <a href="https://github.com/KellerJordan/modded-nanogpt">https://github.com/KellerJordan/modded-nanogpt</a></li>
<li id="ref-karpathy2025">Karpathy, A. (2025). nanochat. <a href="https://github.com/karpathy/nanochat">https://github.com/karpathy/nanochat</a></li>
<li id="ref-mohtashami2023">Mohtashami, A., and Jaggi, M. (2023). Landmark Attention: Random-Access Infinite Context Length for Transformers. NeurIPS 2023. <a href="https://arxiv.org/abs/2305.16300">https://arxiv.org/abs/2305.16300</a></li>
<li id="ref-tah2025">Think-at-Hard (2025). Think-at-Hard: Dynamic Looped Transformers for Improved Reasoning. <a href="https://arxiv.org/abs/2511.08577">https://arxiv.org/abs/2511.08577</a></li>
<li id="ref-yuan2025">Yuan, J., Gao, H., Dai, D., Luo, J., Zhao, L., et al. (2025). Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention. <a href="https://arxiv.org/abs/2502.11089">https://arxiv.org/abs/2502.11089</a></li>
</ol>

---

## Citation

```bibtex
@misc{bahloul2026grid2d,
  author       = {Ahmed Bahloul},
  title        = {Grid2D: Organizing Pretraining Batches as a 2D Causal Grid},
  year         = {2026},
  howpublished = {\url{https://ahmedehabb.github.io/blog/2026/grid2d-llm/}},
  note         = {Code: \url{https://github.com/ahmedehabb/grid2d-llm}}
}
```
