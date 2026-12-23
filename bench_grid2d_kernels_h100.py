"""
Fast 60-second H100 Kernel Benchmark (~$0.05 Modal):
Measures REAL H100 forward+backward ms/step and tok/s across T = 4096, 8192, 16384 (K=4)
for optimized Grid2D flex_attention formulations:
  1. ntp_causal         : Full causal baseline
  2. grid2d_divmod      : Original (// L, % L) — 10 partial diagonals
  3. grid2d_bitshift    : Bitwise (>> logL, & (L-1)) — exact token Grid2D
  4. tile_grid2d_strict : Block-quantized past rows (kv_blk < q_blk) — ZERO partial tiles in past rows!
  5. tile_grid2d_patch  : Block-quantized past rows (kv_blk <= q_blk) + 1-tile seam patch — ZERO partial tiles!
  6. mem_tail_M128      : Row-tail KV eviction (reference)

Auto-saves results to ./results/h100_kernel_bench.md and .json.
"""

import json
import math
import os
import time
import modal

app = modal.App("grid2d-h100-kernel-bench")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "tiktoken", "datasets", "numpy")
)


@app.function(image=image, gpu="H100", timeout=600)
def benchmark_kernels():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 64  # prevent recompilation cache thrashing!
    device = torch.device("cuda")
    print(f"H100 Kernel Bench on: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

    n_layer, n_head, head_dim = 12, 12, 64
    n_embd = n_head * head_dim  # 768 (124M scale)
    K = 4

    # Minimal 12-layer attention+MLP stack (no 50k LM head so we isolate Transformer block speed cleanly,
    # AND we also time attention-only!)
    class FastBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
            self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
            self.fc1 = nn.Linear(n_embd, 4 * n_embd, bias=False)
            self.fc2 = nn.Linear(4 * n_embd, n_embd, bias=False)

        def forward(self, x, bm):
            B, T, C = x.shape
            h = F.rms_norm(x, (C,))
            q, k, v = self.c_attn(h).split(C, dim=-1)
            q = q.view(B, T, n_head, head_dim).transpose(1, 2)
            k = k.view(B, T, n_head, head_dim).transpose(1, 2)
            v = v.view(B, T, n_head, head_dim).transpose(1, 2)
            y = compiled_flex(q, k, v, block_mask=bm)
            x = x + self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))
            x = x + self.fc2(F.relu(self.fc1(F.rms_norm(x, (C,)))).square())
            return x

    blocks = nn.ModuleList([FastBlock() for _ in range(n_layer)]).to(device=device, dtype=torch.bfloat16)

    all_rows = []
    for KL, B in [(4096, 4), (8192, 2), (16384, 1)]:
        torch._dynamo.reset()
        compiled_flex = torch.compile(flex_attention, dynamic=False)
        L = KL // K
        logL = int(math.log2(L))
        maskL = L - 1
        assert (1 << logL) == L

        def causal_mod(b, h, q, kv):
            return q >= kv

        def divmod_g2d(b, h, q, kv):
            return ((kv // L) <= (q // L)) & ((kv % L) <= (q % L))

        def bitshift_g2d(b, h, q, kv):
            return ((kv >> logL) <= (q >> logL)) & ((kv & maskL) <= (q & maskL))

        def tile_strict_g2d(b, h, q, kv):
            rq, rkv = q >> logL, kv >> logL
            same_row = (rkv == rq) & (kv <= q)
            # Tile-aligned (128-token blocks) strictly earlier tile -> ZERO partial tiles in past rows!
            past_row = (rkv < rq) & (((kv & maskL) >> 7) < ((q & maskL) >> 7))
            return same_row | past_row

        def tile_patch_g2d(b, h, q, kv):
            rq, rkv = q >> logL, kv >> logL
            cq, ckv = q & maskL, kv & maskL
            same_row = (rkv == rq) & (kv <= q)
            # Inclusive 128-token tile + 1-tile seam patch at (rkv == rq-1, cq < 128, ckv >= L-128) -> ZERO partial tiles!
            past_row = (rkv < rq) & ((ckv >> 7) <= (cq >> 7))
            seam_tile = (rkv == rq - 1) & (cq < 128) & (ckv >= (L - 128))
            return same_row | past_row | seam_tile

        def mem_tail_128(b, h, q, kv):
            rq, rkv = q >> logL, kv >> logL
            return ((rkv == rq) & (kv <= q)) | ((rkv < rq) & ((kv & maskL) >= (L - 128)))

        variants = [
            ("ntp_causal",         causal_mod),
            ("grid2d_divmod",      divmod_g2d),
            ("grid2d_bitshift",    bitshift_g2d),
            ("tile_grid2d_strict", tile_strict_g2d),
            ("tile_grid2d_patch",  tile_patch_g2d),
            ("mem_tail_M128",      mem_tail_128),
        ]

        x = torch.randn((B, KL, n_embd), device=device, dtype=torch.bfloat16, requires_grad=True)
        print(f"\n=== T = {KL} (B={B}, L={L}, K={K}, {B*KL} tokens/iter) ===")

        causal_ms = None
        for name, mod in variants:
            bm = create_block_mask(mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
            # Sparsity stats from BlockMask
            kv_num_blocks = bm.kv_num_blocks.float().mean().item()
            full_kv_num_blocks = bm.full_kv_num_blocks.float().mean().item() if bm.full_kv_num_blocks is not None else 0.0
            total_tiles = (KL // 128)

            # Warmup 3 iters
            for _ in range(3):
                h = x
                for blk in blocks:
                    h = blk(h, bm)
                h.sum().backward()
                x.grad = None
                for p in blocks.parameters():
                    p.grad = None
            torch.cuda.synchronize()

            # Timed 15 iters
            iters = 15
            t0 = time.perf_counter()
            for _ in range(iters):
                h = x
                for blk in blocks:
                    h = blk(h, bm)
                h.sum().backward()
                x.grad = None
                for p in blocks.parameters():
                    p.grad = None
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / iters * 1000.0
            if name == "ntp_causal":
                causal_ms = ms
            speedup = causal_ms / ms
            tok_s = (B * KL) / (ms / 1000.0)
            row = {
                "T": KL,
                "variant": name,
                "ms_fwd_bwd": ms,
                "speedup_vs_causal": speedup,
                "tok_s_k": tok_s / 1e3,
                "avg_partial_tiles": kv_num_blocks,
                "avg_full_tiles": full_kv_num_blocks,
            }
            all_rows.append(row)
            print(
                f"  {name:<20} | {ms:6.2f} ms | {speedup:5.2f}x | {tok_s/1e3:6.1f}k tok/s | "
                f"partial_tiles/row={kv_num_blocks:4.1f}, full_tiles/row={full_kv_num_blocks:4.1f} (of {total_tiles})"
            )

    return all_rows


@app.local_entrypoint()
def main():
    rows = benchmark_kernels.remote()
    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "h100_kernel_bench.json"), "w") as f:
        json.dump(rows, f, indent=2)

    lines = [
        "# H100 `flex_attention` Kernel Benchmark (12L, d=768, 16,384 tok/iter, Fwd+Bwd)",
        "",
        "| Context `T` | Variant | Fwd+Bwd (ms) | Speedup vs Causal | tok/s | Partial Tiles/Row | Full Tiles/Row |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['T']} | `{r['variant']}` | {r['ms_fwd_bwd']:.2f} | **{r['speedup_vs_causal']:.2f}×** | "
            f"{r['tok_s_k']:.1f}k | {r['avg_partial_tiles']:.1f} | {r['avg_full_tiles']:.1f} |"
        )
    md_text = "\n".join(lines) + "\n"
    md_path = os.path.join(out_dir, "h100_kernel_bench.md")
    with open(md_path, "w") as f:
        f.write(md_text)
    print("\n" + md_text)
    print(f"Saved to {md_path}")
