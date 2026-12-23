"""
Reviewer Follow-Up Diagnostics on 1x H100 (~$0.65 total, well within $2.47 budget):
  A. 4x4 2D Needle Retrieval Heatmap (needle_col vs query_col) on ALL FOUR saved 2.10B checkpoints
     (/cache/ckpts_2.1b/*.pt): directly tests whether Cross-Row Hybrid / 2D-Causal + Bridge
     collapses in the needle_col > query_col blind triangle or survives via multi-hop Row-Tail relay.
  B. 124M 8K-context Mask Geometry Ablation (65.5M unique FineWeb-Edu tokens, Muon + AdamW):
     1. tile_grid2d_patch     (2D-Causal + Bridge, 62.6% attn, 100% KV)
     2. prefix_tail_128       (Prefix-128 + Tail-128 of past pages, 34.4% attn, 34.4% KV, NO decode cliff)
     3. random_block_63       (Matched-FLOP ~62.6% random 128x128 past-row tiles + boundary bridge)
     4. hybrid_grid2d_memtail (Cross-Row Hybrid, 46.2% attn, 64.8% KV)
"""

import json
import math
import os
import time
import modal

app = modal.App("cross-row-reviewer-diagnostics")
vol = modal.Volume.from_name("grid2d-fineweb-cache", create_if_missing=False)
CACHE_DIR = "/cache"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "numpy>=1.26",
        "tiktoken>=0.7.0",
    )
)


@app.function(image=image, gpu="H100", volumes={CACHE_DIR: vol}, timeout=3600)
def run_all_diagnostics():
    import numpy as np
    import tiktoken
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")

    depth, L, K = 12, 2048, 4
    KL = K * L  # 8192
    logL = int(math.log2(L))
    maskL = L - 1

    with open(os.path.join(CACHE_DIR, "fineweb_2b_meta.json"), "r") as f:
        meta = json.load(f)
    train_tokens = np.memmap(os.path.join(CACHE_DIR, "fineweb_2b_train.bin"), dtype=np.uint16, mode="r")
    val_tokens = np.memmap(os.path.join(CACHE_DIR, "fineweb_2b_val.bin"), dtype=np.uint16, mode="r")
    bytes_per_tok = meta["val_bytes_per_token"]
    vocab_size = meta["vocab_size"]

    n_embd = depth * 64
    n_head = max(4, n_embd // 64)
    head_dim = n_embd // n_head

    def rms_norm(x):
        return F.rms_norm(x, (x.size(-1),))

    def build_rope(T, hd, theta=100000.0):
        inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
        t = torch.arange(T, device=device).float()
        freqs = torch.outer(t, inv_freq)
        return torch.cos(freqs)[None, None, :, :].to(torch.bfloat16), torch.sin(freqs)[None, None, :, :].to(torch.bfloat16)

    def apply_rope(x, cos, sin):
        d = x.shape[-1] // 2
        x1, x2 = x[..., :d], x[..., d:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
            self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
            self.fc1 = nn.Linear(n_embd, 4 * n_embd, bias=False)
            self.fc2 = nn.Linear(4 * n_embd, n_embd, bias=False)

        def forward(self, x, cos, sin, bm, attn_fn):
            B, T, C = x.shape
            q, k, v = self.c_attn(rms_norm(x)).split(C, dim=-1)
            q = apply_rope(rms_norm(q.view(B, T, n_head, head_dim).transpose(1, 2)), cos, sin)
            k = apply_rope(rms_norm(k.view(B, T, n_head, head_dim).transpose(1, 2)), cos, sin)
            v = v.view(B, T, n_head, head_dim).transpose(1, 2)
            y = attn_fn(q, k, v, block_mask=bm)
            x = x + self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))
            x = x + self.fc2(F.relu(self.fc1(rms_norm(x))).square())
            return x

    class Nanochat8K(nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = nn.Embedding(vocab_size, n_embd)
            self.blocks = nn.ModuleList([Block() for _ in range(depth)])
            self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
            self.lm_head.weight = self.wte.weight
            for m in self.modules():
                if isinstance(m, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(m.weight, std=0.02)

        def forward(self, idx, targets, bm_e, bm_o, fn_e, fn_o, return_per_token=False):
            B, T = idx.shape
            cos, sin = build_rope(T, head_dim)
            x = rms_norm(self.wte(idx))
            for i, blk in enumerate(self.blocks):
                x = blk(x, cos, sin, bm_e if i % 2 == 0 else bm_o, fn_e if i % 2 == 0 else fn_o)
            logits = self.lm_head(rms_norm(x))
            if return_per_token:
                return F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1), reduction="none").view(B, T)
            return F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))

    # Masks
    def causal_mod(b, h, q, kv):
        return q >= kv

    def swa_2048_mod(b, h, q, kv):
        return (q >= kv) & ((q - kv) < 2048)

    def tile_patch_mod(b, h, q, kv):
        rq, rkv = q >> logL, kv >> logL
        cq, ckv = q & maskL, kv & maskL
        same_row = (rkv == rq) & (kv <= q)
        past_row = (rkv < rq) & ((ckv >> 7) <= (cq >> 7))
        seam_tile = (rkv == rq - 1) & (cq < 128) & (ckv >= (L - 128))
        return same_row | past_row | seam_tile

    def mem_tail_mod(b, h, q, kv):
        rq, rkv = q >> logL, kv >> logL
        return ((rkv == rq) & (kv <= q)) | ((rkv < rq) & ((kv & maskL) >= (L - 128)))

    def prefix_tail_mod(b, h, q, kv):
        rq, rkv = q >> logL, kv >> logL
        ckv = kv & maskL
        same_row = (rkv == rq) & (kv <= q)
        past_row = (rkv < rq) & ((ckv < 128) | (ckv >= (L - 128)))
        return same_row | past_row

    # Deterministic 50% random 128x128 past-row tiles (matched FLOPs to 2D-Causal + Bridge = 62.6%)
    # Hash on (q_tile, kv_tile) -> bit == 0 gives exact 50% of past-row tiles + 100% same-row + boundary bridge!
    def random_block_mod(b, h, q, kv):
        rq, rkv = q >> logL, kv >> logL
        cq, ckv = q & maskL, kv & maskL
        same_row = (rkv == rq) & (kv <= q)
        qt, kt = q >> 7, kv >> 7
        # Simple fast integer hash in Triton/Inductor: keeps ~50% of past-row 128x128 tiles
        hval = ((qt * 2654435761) ^ (kt * 2246822519)) & 255
        past_rand = (rkv < rq) & (hval < 128)
        seam_tile = (rkv == rq - 1) & (cq < 128) & (ckv >= (L - 128))
        return same_row | past_rand | seam_tile

    # =========================================================================
    # DIAGNOSTIC A: 4x4 2D Needle Heatmap on ALL FOUR 2.10B Checkpoints
    # =========================================================================
    print("=== DIAGNOSTIC A: 4x4 2D Needle Heatmap on 2.10B Checkpoints ===", flush=True)
    enc = tiktoken.get_encoding("gpt2")
    cols = [200, 700, 1200, 1700]
    n_samples = 8  # 8 passkeys per (needle_col, query_col) cell = 128 probes per model

    # Pre-build haystacks & passkeys identically for all 4 checkpoints
    rng_np = np.random.default_rng(1234)
    haystacks = []
    for s in range(n_samples):
        start = int(rng_np.integers(0, len(val_tokens) - KL - 10))
        haystacks.append(val_tokens[start : start + KL + 1].astype(np.int64))

    ckpt_specs = {
        "ntp_8192":              (causal_mod,     causal_mod),
        "gemma2_interleaved":    (causal_mod,     swa_2048_mod),
        "tile_grid2d_patch":     (tile_patch_mod, tile_patch_mod),
        "hybrid_grid2d_memtail": (tile_patch_mod, mem_tail_mod),
    }

    @torch.no_grad()
    def eval_2d_heatmap(model, bm_e, bm_o, fn_e, fn_o):
        model.eval()
        grid = [[0.0 for _ in cols] for _ in cols]
        vis_vals, blind_vals = [], []
        for ni, nc in enumerate(cols):
            for qi, qc in enumerate(cols):
                deltas = []
                for s in range(n_samples):
                    code = f"{100000 + ((ni * 4 + qi) * 37 + s * 7919) % 899999}"
                    needle_ids = enc.encode(f"\nThe secret passkey is {code}.\n")
                    query_ids = enc.encode("\nRecall: the secret passkey is ")
                    ans_ids = enc.encode(code)

                    base = haystacks[s].copy()
                    # Put query at Page 3, col = qc (global pos = 3*2048 + qc)
                    q_pos = 3 * L + qc
                    if q_pos + len(query_ids) + len(ans_ids) >= KL:
                        q_pos = KL - len(query_ids) - len(ans_ids) - 2
                    base[q_pos : q_pos + len(query_ids)] = query_ids
                    base[q_pos + len(query_ids) : q_pos + len(query_ids) + len(ans_ids)] = ans_ids

                    with_n = base.copy()
                    with_n[nc : nc + len(needle_ids)] = needle_ids

                    batch = torch.tensor(np.stack([base, with_n]), dtype=torch.long, device=device)
                    x_b, y_b = batch[:, :-1], batch[:, 1:]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        losses = model(x_b, y_b, bm_e, bm_o, fn_e, fn_o, return_per_token=True)
                    a0 = q_pos + len(query_ids) - 1
                    a1 = a0 + len(ans_ids)
                    delta = float((losses[0, a0:a1].mean() - losses[1, a0:a1].mean()).item())
                    deltas.append(delta)
                m_delta = float(np.mean(deltas))
                grid[ni][qi] = m_delta
                if nc <= qc:
                    vis_vals.append(m_delta)
                else:
                    blind_vals.append(m_delta)
        return {
            "cols": cols,
            "grid": grid,
            "visible_mean": float(np.mean(vis_vals)),
            "blind_mean": float(np.mean(blind_vals)),
            "overall_mean": float(np.mean(vis_vals + blind_vals)),
        }

    heatmap_results = {}
    for mname, (emod, omod) in ckpt_specs.items():
        t0 = time.time()
        torch._dynamo.reset()
        bm_e = create_block_mask(emod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
        bm_o = bm_e if (emod is omod) else create_block_mask(omod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
        fn_e = torch.compile(flex_attention, dynamic=False)
        fn_o = fn_e if (emod is omod) else torch.compile(flex_attention, dynamic=False)

        model = Nanochat8K().to(device)
        sd = torch.load(os.path.join(CACHE_DIR, "ckpts_2.1b", f"{mname}.pt"), map_location=device, weights_only=True)
        model.load_state_dict(sd)
        res = eval_2d_heatmap(model, bm_e, bm_o, fn_e, fn_o)
        heatmap_results[mname] = res
        print(
            f"  [2D Needle {mname}] visible(nc<=qc)={res['visible_mean']:+.3f} | "
            f"blind(nc>qc)={res['blind_mean']:+.3f} | overall={res['overall_mean']:+.3f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # =========================================================================
    # DIAGNOSTIC B: 124M 8K Mask Geometry Ablation (65.5M tokens, 1x H100)
    # =========================================================================
    print("\n=== DIAGNOSTIC B: 124M 8K Mask Geometry Ablation (65.5M tokens, 1x H100) ===", flush=True)

    @torch.no_grad()
    def zeropower_ns5(G, ns_steps=5):
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G.bfloat16()
        transposed = G.size(0) > G.size(1)
        if transposed:
            X = X.T
        X = X / (X.norm() + 1e-7)
        for _ in range(ns_steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        return (X * max(1.0, G.size(0) / G.size(1)) ** 0.5).to(G.dtype)

    class Muon(torch.optim.Optimizer):
        def __init__(self, params, lr=0.02, momentum=0.95):
            super().__init__(params, dict(lr=lr, momentum=momentum))

        @torch.no_grad()
        def step(self):
            for group in self.param_groups:
                lr, mu = group["lr"], group["momentum"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    buf = st["buf"]
                    buf.mul_(mu).add_(g)
                    p.add_(zeropower_ns5(g.add(buf, alpha=mu)), alpha=-lr)

    # Exact 65.5M unique tokens: 500 steps x 131,072 tok/step (16 docs of 8192 = micro_docs=2 x grad_accum=8)
    steps = 500
    micro_docs = 2
    grad_accum = 8
    toks_per_step = micro_docs * grad_accum * KL  # 131,072

    ablation_specs = [
        ("tile_grid2d_patch",     tile_patch_mod,  tile_patch_mod,  62.6, 100.0),
        ("prefix_tail_128",       prefix_tail_mod, prefix_tail_mod, 34.4,  34.4),
        ("random_block_63",       random_block_mod, random_block_mod, 62.6, 100.0),
        ("hybrid_grid2d_memtail", tile_patch_mod,  mem_tail_mod,    46.2,  64.8),
    ]

    val_starts = np.linspace(0, len(val_tokens) - KL - 10, 24, dtype=np.int64)
    val_8k_chunks = [torch.tensor(val_tokens[s : s + KL + 1].astype(np.int64), dtype=torch.long) for s in val_starts]
    val_2k_chunks = [torch.tensor(val_tokens[s : s + L + 1].astype(np.int64), dtype=torch.long) for s in val_starts[:16]]

    ablation_results = []
    for mname, emod, omod, attn_pct, kv_pct in ablation_specs:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch._dynamo.reset()

        bm_e = create_block_mask(emod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
        bm_o = bm_e if (emod is omod) else create_block_mask(omod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
        bm_c8k = create_block_mask(causal_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
        bm_c2k = create_block_mask(causal_mod, B=None, H=None, Q_LEN=L, KV_LEN=L, device=device)

        fn_e = torch.compile(flex_attention, dynamic=False)
        fn_o = fn_e if (emod is omod) else torch.compile(flex_attention, dynamic=False)
        fn_c8k = torch.compile(flex_attention, dynamic=False)
        fn_c2k = torch.compile(flex_attention, dynamic=False)

        model = Nanochat8K().to(device)
        muon_params = [p for n, p in model.named_parameters() if p.ndim >= 2 and "wte" not in n and "lm_head" not in n]
        adam_params = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "wte" not in n and "lm_head" not in n)]
        opt_muon = Muon(muon_params, lr=0.02, momentum=0.95)
        opt_adam = torch.optim.AdamW(adam_params, lr=0.003, betas=(0.8, 0.95), weight_decay=0.0, fused=True)

        # Warmup compile
        dummy = torch.randint(0, vocab_size, (micro_docs, KL + 1), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(dummy[:, :-1], dummy[:, 1:], bm_e, bm_o, fn_e, fn_o)
        loss.backward()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

        t_train = time.time()
        pos = 0
        for step in range(1, steps + 1):
            # Linear warmup 50 steps + linear decay to 0.1
            if step <= 50:
                mult = step / 50.0
            else:
                mult = 0.1 + 0.9 * (steps - step) / max(1, steps - 50)
            for g in opt_muon.param_groups:
                g["lr"] = 0.02 * mult
            for g in opt_adam.param_groups:
                g["lr"] = 0.003 * mult

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                batch_np = np.stack([train_tokens[pos + i * (KL + 1) : pos + (i + 1) * (KL + 1)].astype(np.int64) for i in range(micro_docs)])
                pos += micro_docs * (KL + 1)
                xb = torch.from_numpy(batch_np).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(xb[:, :-1], xb[:, 1:], bm_e, bm_o, fn_e, fn_o) / grad_accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_muon.step()
            opt_adam.step()

        torch.cuda.synchronize()
        wall_s = time.time() - t_train
        tok_s_k = (steps * toks_per_step) / wall_s / 1000.0

        # Evaluate Val@8K (Nat), Val@8K (Causal), Val@2K (Causal)
        model.eval()
        with torch.no_grad():
            l8_nat, l8_c, l2_c = [], [], []
            for ch in val_8k_chunks:
                ch = ch.unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    l8_nat.append(float(model(ch[:, :-1], ch[:, 1:], bm_e, bm_o, fn_e, fn_o).item()))
                    l8_c.append(float(model(ch[:, :-1], ch[:, 1:], bm_c8k, bm_c8k, fn_c8k, fn_c8k).item()))
            for ch in val_2k_chunks:
                ch = ch.unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    l2_c.append(float(model(ch[:, :-1], ch[:, 1:], bm_c2k, bm_c2k, fn_c2k, fn_c2k).item()))

        v8_nat = float(np.mean(l8_nat))
        v8_c = float(np.mean(l8_c))
        v2_c = float(np.mean(l2_c))
        bpb_nat = v8_nat / (math.log(2) * bytes_per_tok)
        rec = {
            "mode": mname,
            "attn_pct": attn_pct,
            "kv_pct": kv_pct,
            "wall_s": wall_s,
            "tok_s_k": tok_s_k,
            "val_2k_c": v2_c,
            "val_8k_nat": v8_nat,
            "val_8k_c": v8_c,
            "bpb_8k_nat": bpb_nat,
        }
        ablation_results.append(rec)
        print(
            f"  [Ablation {mname}] {tok_s_k:.1f}k tok/s ({wall_s:.1f}s) | "
            f"Val@2K={v2_c:.4f} | Val@8K(Nat)={v8_nat:.4f} (BPB={bpb_nat:.4f}) | Val@8K(C)={v8_c:.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    return {"heatmap": heatmap_results, "ablation": ablation_results}


@app.local_entrypoint()
def main():
    out = run_all_diagnostics.remote()
    res_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(res_dir, exist_ok=True)
    with open(os.path.join(res_dir, "h100_reviewer_diagnostics.json"), "w") as f:
        json.dump(out, f, indent=2)

    lines = ["# Reviewer Diagnostics (1x H100)\n", "## A. 4x4 2D Needle Heatmap on 2.10B Checkpoints\n"]
    lines.append("| Model (2.10B) | Visible Triangle (`nc <= qc`) | Blind Triangle (`nc > qc`) | Overall |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for m, r in out["heatmap"].items():
        lines.append(f"| `{m}` | {r['visible_mean']:+.4f} | {r['blind_mean']:+.4f} | {r['overall_mean']:+.4f} |")

    lines.append("\n## B. 124M 8K Mask Geometry Ablation (65.5M Tokens, Muon+AdamW)\n")
    lines.append("| Model | Attn FLOPs | KV Cache | Throughput | Val@2K | Val@8K (Nat) | BPB@8K | Val@8K (Causal) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in out["ablation"]:
        lines.append(
            f"| `{r['mode']}` | {r['attn_pct']:.1f}% | {r['kv_pct']:.1f}% | {r['tok_s_k']:.1f}k tok/s | "
            f"{r['val_2k_c']:.4f} | {r['val_8k_nat']:.4f} | {r['bpb_8k_nat']:.4f} | {r['val_8k_c']:.4f} |"
        )
    md = "\n".join(lines) + "\n"
    with open(os.path.join(res_dir, "h100_reviewer_diagnostics.md"), "w") as f:
        f.write(md)
    print("\n" + md)
