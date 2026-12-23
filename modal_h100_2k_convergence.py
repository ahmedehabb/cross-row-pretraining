"""
Modal H100 2,000-Step (131M-Token) 8,192-Context Convergence + Needle-Recall Benchmark:
Compares our verified fast tile-aligned Grid2D winners against full causal 8,192 NTP:
  1. ntp_8192           : Full causal 8,192 (1.00x baseline)
  2. tile_grid2d_strict : Tile-aligned Grid2D (1.18x faster, 0 partial tiles in past rows)
  3. tile_grid2d_patch  : Tile-aligned Grid2D + 1-tile seam patch (1.15x faster, zero seam)
  4. mem_tail_M128      : Row-tail KV eviction (1.41x faster, 3.4x smaller Peak KV cache)

Tracks:
  - Iso-token AND iso-wall-clock Val@8K (Causal & Native) + BPB curves at steps 500, 1000, 1500, 2000
  - Seam Audit (first 32 tokens of Rows 1..3) + Row0->Row3 progression
  - Zero-shot 8K Needle-in-a-Haystack Retrieval (Delta-NLL when a rare phrase in Row 0 is queried in Row 3!)

Auto-saves full tables & curves to ./results/h100_2k_8k_convergence.md and .json.
"""

import json
import math
import os
import time
import modal

app = modal.App("grid2d-h100-2k-8k-convergence")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "tiktoken", "datasets", "numpy")
)

vol = modal.Volume.from_name("grid2d-fineweb-cache", create_if_missing=True)
CACHE_DIR = "/cache"


@app.function(image=image, volumes={CACHE_DIR: vol}, timeout=1800, cpu=4, memory=16384)
def ensure_fineweb_140m(target_train_tokens: int = 140_000_000, target_val_tokens: int = 2_000_000):
    import numpy as np
    import tiktoken
    from datasets import load_dataset

    meta_path = os.path.join(CACHE_DIR, "fineweb_meta.json")
    train_path = os.path.join(CACHE_DIR, "fineweb_train.bin")
    val_path = os.path.join(CACHE_DIR, "fineweb_val.bin")

    if os.path.exists(meta_path) and os.path.exists(train_path) and os.path.exists(val_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        if meta.get("train_tokens", 0) >= target_train_tokens:
            print(f"[Cache Hit] Using existing {meta['train_tokens']/1e6:.1f}M FineWeb-Edu shard.")
            return meta

    print(f"Building {target_train_tokens/1e6:.1f}M train + {target_val_tokens/1e6:.1f}M val FineWeb-Edu BPE shard on CPU...")
    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    total_needed = target_train_tokens + target_val_tokens
    tokens = []
    val_bytes, val_tok_count = 0, 0
    t0 = time.time()
    for row in ds:
        text = row["text"]
        toks = enc.encode_ordinary(text)
        toks.append(eot)
        if len(tokens) < target_val_tokens:
            val_bytes += len(text.encode("utf-8"))
            val_tok_count += len(toks)
        tokens.extend(toks)
        if len(tokens) >= total_needed:
            break

    arr = np.array(tokens[:total_needed], dtype=np.uint16)
    arr[:target_val_tokens].tofile(val_path)
    arr[target_val_tokens:total_needed].tofile(train_path)

    meta = {
        "vocab_size": 50304,
        "train_tokens": int(target_train_tokens),
        "val_tokens": int(target_val_tokens),
        "val_bytes_per_token": float(val_bytes / max(1, val_tok_count)),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    vol.commit()
    print(f"Cached {target_train_tokens/1e6:.1f}M FineWeb-Edu tokens in {time.time()-t0:.1f}s.")
    return meta


@app.function(image=image, gpu="H100", volumes={CACHE_DIR: vol}, timeout=5400)
def run_2k_convergence(depth: int = 12, L: int = 2048, K: int = 4, steps: int = 2000, eval_every: int = 500, tokens_per_step: int = 65536):
    import numpy as np
    import tiktoken
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    print(f"Running 2K-Step 8K Convergence on {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

    with open(os.path.join(CACHE_DIR, "fineweb_meta.json"), "r") as f:
        meta = json.load(f)
    train_tokens = np.memmap(os.path.join(CACHE_DIR, "fineweb_train.bin"), dtype=np.uint16, mode="r")
    val_tokens = np.memmap(os.path.join(CACHE_DIR, "fineweb_val.bin"), dtype=np.uint16, mode="r")
    bytes_per_tok = meta["val_bytes_per_token"]

    n_embd = depth * 64
    n_head = max(4, n_embd // 64)
    head_dim = n_embd // n_head
    vocab_size = meta["vocab_size"]
    KL = K * L  # 8192
    logL = int(math.log2(L))
    maskL = L - 1
    assert (1 << logL) == L

    N_docs_total = tokens_per_step // KL
    micro_docs = min(N_docs_total, max(1, 16384 // KL))  # 2 seqs of 8192
    grad_accum = N_docs_total // micro_docs
    assert micro_docs * grad_accum == N_docs_total

    def causal_mod(b, h, q, kv):
        return q >= kv

    def tile_strict_mod(b, h, q, kv):
        rq, rkv = q >> logL, kv >> logL
        return ((rkv == rq) & (kv <= q)) | ((rkv < rq) & (((kv & maskL) >> 7) < ((q & maskL) >> 7)))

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

    def rms_norm(x):
        return F.rms_norm(x, (x.size(-1),))

    def build_rope(T, hd, theta=10000.0):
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

        def forward(self, idx, targets, bm, attn_fn, return_per_token=False):
            B, T = idx.shape
            cos, sin = build_rope(T, head_dim)
            x = rms_norm(self.wte(idx))
            for blk in self.blocks:
                x = blk(x, cos, sin, bm, attn_fn)
            logits = self.lm_head(rms_norm(x))
            if return_per_token:
                return F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1), reduction="none").view(B, T)
            return F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))

    # Shuffled strict 1-epoch spans
    max_train_spans = (len(train_tokens) - 1) // KL
    rng = np.random.default_rng(42)
    train_order = rng.permutation(max_train_spans)
    val_order = np.arange((len(val_tokens) - 1) // KL)

    def get_batch(arr, order, off, n_spans):
        ids = order[off : off + n_spans]
        buf = np.stack([arr[s * KL : s * KL + KL + 1] for s in ids]).astype(np.int64)
        return (
            torch.from_numpy(buf[:, :-1]).to(device, non_blocking=True),
            torch.from_numpy(buf[:, 1:]).to(device, non_blocking=True),
        )

    # Zero-shot 8K Needle-in-a-Haystack (Completion Delta-NLL across ~6,000 tokens!)
    enc = tiktoken.get_encoding("gpt2")
    needles = [
        (" The archive password is ", "948271."),
        (" The secret project codename is ", "ZephyrNine."),
        (" Remember the vault key ", "482910."),
        (" The hidden reference number is ", "773402."),
        (" Note that the station code is ", "KestrelFive."),
        (" The exact serial identifier is ", "619384."),
        (" Please record the beacon ID ", "OrionSeven."),
        (" The backup access pin is ", "350912."),
    ]

    @torch.no_grad()
    def eval_needle_delta_nll(model, bm_eval, attn_fn):
        """
        Places needle (prefix + answer) in Row 0 at col ~300, and queries `prefix` in Row 3 at col ~1500
        (distance ~7,300 tokens!). Computes Delta-NLL = NLL(without needle) - NLL(with needle).
        Higher Delta-NLL = stronger genuine long-range retrieval across 7K+ tokens!
        """
        model.eval()
        deltas = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i, (prefix_str, ans_str) in enumerate(needles):
                p_toks = enc.encode_ordinary(prefix_str)
                a_toks = enc.encode_ordinary(ans_str)
                full_needle = p_toks + a_toks

                # Use 2 real val documents (micro_docs=2) so shape stays fixed (no Dynamo recompile!)
                x_base, y_base = get_batch(val_tokens, val_order, i * micro_docs, micro_docs)
                q_start = 3 * L + 1500  # Row 3, col 1500 (note: col 1500 > col 300, so Grid2D CAN see it!)
                n_start = 300           # Row 0, col 300

                # Without needle: only place query + answer at Row 3
                x_no = x_base.clone()
                for k_i, tok in enumerate(full_needle):
                    x_no[:, q_start + k_i] = tok
                y_no = torch.roll(x_no, shifts=-1, dims=1)
                pt_no = model(x_no, y_no, bm_eval, attn_fn, return_per_token=True)
                ans_pos = slice(q_start + len(p_toks) - 1, q_start + len(p_toks) + len(a_toks) - 1)
                nll_no = pt_no[:, ans_pos].mean().item()

                # With needle: place full_needle in Row 0 at col 300 AND query in Row 3
                x_yes = x_no.clone()
                for k_i, tok in enumerate(full_needle):
                    x_yes[:, n_start + k_i] = tok
                y_yes = torch.roll(x_yes, shifts=-1, dims=1)
                pt_yes = model(x_yes, y_yes, bm_eval, attn_fn, return_per_token=True)
                nll_yes = pt_yes[:, ans_pos].mean().item()

                deltas.append(nll_no - nll_yes)
        model.train()
        return sum(deltas) / len(deltas)

    @torch.no_grad()
    def eval_checkpoint(model, bm_causal, bm_native, attn_fn, eval_batches=16):
        model.eval()
        vc, vn, sc, sn, r0c, r3c, r3n = ([] for _ in range(7))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for b in range(eval_batches):
                x, y = get_batch(val_tokens, val_order, b * micro_docs, micro_docs)
                pt_c = model(x, y, bm_causal, attn_fn, return_per_token=True).view(-1, K, L)
                vc.append(pt_c.mean().item())
                sc.append(pt_c[:, 1:, :32].mean().item())
                r0c.append(pt_c[:, 0, :].mean().item())
                r3c.append(pt_c[:, K - 1, :].mean().item())

                pt_n = model(x, y, bm_native, attn_fn, return_per_token=True).view(-1, K, L)
                vn.append(pt_n.mean().item())
                sn.append(pt_n[:, 1:, :32].mean().item())
                r3n.append(pt_n[:, K - 1, :].mean().item())

        model.train()
        avg = lambda z: sum(z) / len(z)
        v_c, v_n = avg(vc), avg(vn)
        return {
            "val_8k_c": v_c,
            "val_8k_nat": v_n,
            "bpb_8k_c": v_c / (math.log(2) * bytes_per_tok),
            "bpb_8k_nat": v_n / (math.log(2) * bytes_per_tok),
            "seam_c": avg(sc),
            "seam_nat": avg(sn),
            "row0_c": avg(r0c),
            "row3_c": avg(r3c),
            "row3_nat": avg(r3n),
        }

    modes = [
        ("ntp_8192",           causal_mod,      100.0),
        ("tile_grid2d_strict", tile_strict_mod, 100.0),
        ("tile_grid2d_patch",  tile_patch_mod,  100.0),
        ("mem_tail_M128",      mem_tail_mod,    29.7),
    ]

    all_results = []
    base_lr = 6e-4

    for name, mask_mod, peak_kv_pct in modes:
        # Reset Dynamo cleanly per mode so ZERO cache thrashing or eager fallback!
        torch._dynamo.reset()
        compiled_flex = torch.compile(flex_attention, dynamic=False)
        bm_causal = create_block_mask(causal_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
        bm_native = create_block_mask(mask_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)

        torch.manual_seed(42)
        model = Nanochat8K().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
        print(f"\n=== [{name}] 124M | 8192 ctx | PeakKV={peak_kv_pct:.1f}% | {steps} steps (131.1M tok) ===")

        # Warmup 2 steps
        for ws in range(2):
            opt.zero_grad(set_to_none=True)
            x, y = get_batch(train_tokens, train_order, ws * micro_docs, micro_docs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, y, bm_native, compiled_flex)
            loss.backward()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

        curve = []
        recent = []
        cursor = 2 * N_docs_total
        train_time_s = 0.0
        t_seg = time.perf_counter()

        for step in range(1, steps + 1):
            lr = base_lr * step / 60.0 if step <= 60 else base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 60) / (steps - 60))))
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            s_loss = 0.0
            for _ in range(grad_accum):
                x, y = get_batch(train_tokens, train_order, cursor, micro_docs)
                cursor += micro_docs
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(x, y, bm_native, compiled_flex)
                    (loss / grad_accum).backward()
                s_loss += loss.item() / grad_accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            recent.append(s_loss)
            if len(recent) > 25:
                recent.pop(0)

            if step % eval_every == 0:
                torch.cuda.synchronize()
                train_time_s += time.perf_counter() - t_seg
                ms_st = (train_time_s / step) * 1000.0
                tok_s = tokens_per_step / (ms_st / 1000.0)
                ev = eval_checkpoint(model, bm_causal, bm_native, compiled_flex, eval_batches=16)
                pt = {
                    "step": step,
                    "tokens_M": step * tokens_per_step / 1e6,
                    "wall_s": train_time_s,
                    "ms_per_step": ms_st,
                    "tok_s_k": tok_s / 1e3,
                    "train_ntp": sum(recent) / len(recent),
                    **ev,
                }
                curve.append(pt)
                print(
                    f"  step {step:4d} ({pt['wall_s']:5.1f}s | {ms_st:5.1f}ms | {tok_s/1e3:5.1f}k tok/s) | "
                    f"Val@8K C={ev['val_8k_c']:.4f} Nat={ev['val_8k_nat']:.4f} | "
                    f"BPB C={ev['bpb_8k_c']:.4f} Nat={ev['bpb_8k_nat']:.4f} | Seam(Nat)={ev['seam_nat']:.4f}"
                )
                t_seg = time.perf_counter()

        # Final 8K Needle-in-a-Haystack Retrieval Probe (distance ~7,300 tokens!)
        needle_c = eval_needle_delta_nll(model, bm_causal, compiled_flex)
        needle_nat = eval_needle_delta_nll(model, bm_native, compiled_flex)
        print(f"  [Needle 7.3K Delta-NLL] Causal={needle_c:+.3f} | Native={needle_nat:+.3f} (higher = stronger retrieval!)")

        all_results.append({
            "mode": name,
            "peak_kv_pct": peak_kv_pct,
            "curve": curve,
            "final": curve[-1],
            "needle_delta_c": needle_c,
            "needle_delta_nat": needle_nat,
        })
        del model, opt
        torch.cuda.empty_cache()

    return all_results


@app.local_entrypoint()
def main(depth: int = 12, l_len: int = 2048, k_rows: int = 4, steps: int = 2000):
    print(f"Launching 2,000-step 8K Convergence + Needle Probe: depth={depth}, L={l_len}, K={k_rows}, steps={steps}")
    ensure_fineweb_140m.remote(target_train_tokens=140_000_000, target_val_tokens=2_000_000)
    results = run_2k_convergence.remote(depth=depth, L=l_len, K=k_rows, steps=steps)

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"h100_2k_8k_convergence"
    with open(os.path.join(out_dir, f"{tag}.json"), "w") as f:
        json.dump(results, f, indent=2)

    lines = [
        "# H100 2,000-Step (131M-Token) 8,192-Context Convergence + 7.3K Needle Retrieval",
        "",
        "## Final Checkpoint Summary (Step 2000 — 131.1M Unique Shuffled FineWeb-Edu BPE Tokens)",
        "",
        "| Mode | Peak KV | Wall Time (s) | ms/st | tok/s | Val@8K (C) | Val@8K (Nat) | BPB@8K (C/Nat) | Seam (Nat) | Needle ΔNLL (C/Nat) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        f = r["final"]
        lines.append(
            f"| `{r['mode']}` | {r['peak_kv_pct']:.1f}% | {f['wall_s']:.1f}s | {f['ms_per_step']:.1f} | "
            f"{f['tok_s_k']:.1f}k | {f['val_8k_c']:.4f} | {f['val_8k_nat']:.4f} | "
            f"{f['bpb_8k_c']:.4f}/{f['bpb_8k_nat']:.4f} | {f['seam_nat']:.4f} | "
            f"{r['needle_delta_c']:+.3f}/{r['needle_delta_nat']:+.3f} |"
        )

    lines += [
        "",
        "## BPB@8K Convergence Trajectory (Causal / Native) Across Steps",
        "",
        "| Step (Tokens) | `ntp_8192` | `tile_grid2d_strict` | `tile_grid2d_patch` | `mem_tail_M128` |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for i in range(len(results[0]["curve"])):
        st = results[0]["curve"][i]["step"]
        tm = results[0]["curve"][i]["tokens_M"]
        cells = [f"{r['curve'][i]['bpb_8k_c']:.4f}/{r['curve'][i]['bpb_8k_nat']:.4f}" for r in results]
        lines.append(f"| {st} ({tm:.1f}M) | " + " | ".join(cells) + " |")

    md_text = "\n".join(lines) + "\n"
    md_path = os.path.join(out_dir, f"{tag}.md")
    with open(md_path, "w") as f:
        f.write(md_text)
    print("\n" + md_text)
    print(f"Saved to:\n  - {md_path}")
