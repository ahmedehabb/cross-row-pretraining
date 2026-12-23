"""
Modal H100 Pretraining Benchmark: Grid2D (NTP & FIM variants) vs Standard NTP
on karpathy/nanochat-style GPT (RoPE + RMSNorm + QK-Norm + ReLU^2 + flex_attention)
trained on shuffled FineWeb-Edu BPE tokens (strict 1-epoch, ZERO repetition).

Usage:
  # Fast 124M (d12) 5-way comparison (~10-15 min total on 1x H100, ~$1 Modal credit):
  modal run modal_nanochat_grid2d.py

  # Longer context (L=1024, K=4 -> 4096 ctx, 37.5% attn FLOP savings, real flex_attention speedup):
  modal run modal_nanochat_grid2d.py --l-len 1024 --k-rows 4 --steps 500

  # Quick 3-min smoke test (d6, 200 steps):
  modal run modal_nanochat_grid2d.py --depth 6 --steps 200
"""

from dataclasses import dataclass
import json
import math
import os
import time
import modal

app = modal.App("grid2d-nanochat-h100")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "tiktoken",
        "datasets",
        "numpy",
    )
)

vol = modal.Volume.from_name("grid2d-fineweb-cache", create_if_missing=True)
CACHE_DIR = "/cache"


@app.function(image=image, volumes={CACHE_DIR: vol}, timeout=1800, cpu=4, memory=16384)
def prepare_fineweb_shard(target_train_tokens: int = 60_000_000, target_val_tokens: int = 2_000_000):
    """
    Streams FineWeb-Edu (sample-10BT), tokenizes with GPT-2 BPE (tiktoken),
    and caches shuffled document-packed uint16 binary shards on the Modal Volume.
    """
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
            print(f"[Cache Hit] Using existing FineWeb-Edu shard: {meta}")
            return meta

    print(f"Streaming FineWeb-Edu to build {target_train_tokens/1e6:.1f}M train + {target_val_tokens/1e6:.1f}M val BPE tokens...")
    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    total_needed = target_train_tokens + target_val_tokens
    tokens = []
    val_bytes = 0
    val_tok_count = 0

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
    val_arr = arr[:target_val_tokens]
    train_arr = arr[target_val_tokens:total_needed]

    val_arr.tofile(val_path)
    train_arr.tofile(train_path)

    meta = {
        "vocab_size": 50304,  # padded multiple of 64 for Tensor Cores
        "train_tokens": int(len(train_arr)),
        "val_tokens": int(len(val_arr)),
        "val_bytes_per_token": float(val_bytes / max(1, val_tok_count)),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    vol.commit()
    print(f"Prepared FineWeb-Edu shards in {time.time()-t0:.1f}s: {meta}")
    return meta


@app.function(
    image=image,
    gpu="H100",
    volumes={CACHE_DIR: vol},
    timeout=3600,
)
def run_h100_benchmark(
    depth: int = 12,
    L: int = 512,
    K: int = 4,
    steps: int = 500,
    tokens_per_step: int = 65536,
    modes: list[str] = None,
):
    """
    Runs fair 1-epoch nanochat-style pretraining on H100 with PyTorch flex_attention
    (real 128x128 tile skipping!) across all requested modes on the EXACT same FineWeb-Edu stream.
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    print(f"Running on GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

    if modes is None:
        modes = ["ntp_L", "grid2d_f0", "grid2d_f005", "grid2d_f015", "ntp_KL"]

    with open(os.path.join(CACHE_DIR, "fineweb_meta.json"), "r") as f:
        meta = json.load(f)
    train_tokens = np.memmap(os.path.join(CACHE_DIR, "fineweb_train.bin"), dtype=np.uint16, mode="r")
    val_tokens = np.memmap(os.path.join(CACHE_DIR, "fineweb_val.bin"), dtype=np.uint16, mode="r")
    bytes_per_tok = meta["val_bytes_per_token"]

    # Nanochat-style scaling: d_model = depth * 64 (d12 -> 768, 124M params; d6 -> 384, ~30M params)
    n_embd = depth * 64
    n_head = max(4, n_embd // 64)
    head_dim = n_embd // n_head
    vocab_size = meta["vocab_size"]
    KL = K * L
    assert tokens_per_step % KL == 0, f"tokens_per_step ({tokens_per_step}) must divide by K*L ({KL})"
    N_docs_total = tokens_per_step // KL

    # Micro-batching to keep peak VRAM comfortable on 80GB H100
    micro_docs = min(N_docs_total, max(1, 32768 // KL))
    grad_accum = N_docs_total // micro_docs
    assert micro_docs * grad_accum == N_docs_total

    # Pre-compile flex_attention + BlockMasks ONCE (real 128x128 FlashAttention tile skipping!)
    compiled_flex_attn = torch.compile(flex_attention)

    def causal_mod(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx

    def grid2d_mod(b, h, q_idx, kv_idx):
        return ((kv_idx // L) <= (q_idx // L)) & ((kv_idx % L) <= (q_idx % L))

    bm_causal_L = create_block_mask(causal_mod, B=None, H=None, Q_LEN=L, KV_LEN=L, device=device)
    bm_causal_2L = create_block_mask(causal_mod, B=None, H=None, Q_LEN=2 * L, KV_LEN=2 * L, device=device)
    bm_causal_KL = create_block_mask(causal_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
    bm_grid2d_KL = create_block_mask(grid2d_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)

    # --- Nanochat-style GPT (RoPE + RMSNorm + QK-Norm + ReLU^2 MLP + flex_attention) ---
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

    class CausalSelfAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
            self.c_proj = nn.Linear(n_embd, n_embd, bias=False)

        def forward(self, x, cos, sin, block_mask):
            B, T, C = x.shape
            q, k, v = self.c_attn(x).split(C, dim=-1)
            q = q.view(B, T, n_head, head_dim).transpose(1, 2)
            k = k.view(B, T, n_head, head_dim).transpose(1, 2)
            v = v.view(B, T, n_head, head_dim).transpose(1, 2)
            # QK-Norm (nanochat / modded-nanogpt standard for stability)
            q, k = rms_norm(q), rms_norm(k)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            y = compiled_flex_attn(q, k, v, block_mask=block_mask)
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            return self.c_proj(y)

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(n_embd, 4 * n_embd, bias=False)
            self.fc2 = nn.Linear(4 * n_embd, n_embd, bias=False)

        def forward(self, x):
            # ReLU^2 (nanochat / modded-nanogpt)
            return self.fc2(F.relu(self.fc1(x)).square())

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = CausalSelfAttention()
            self.mlp = MLP()

        def forward(self, x, cos, sin, block_mask):
            x = x + self.attn(rms_norm(x), cos, sin, block_mask)
            x = x + self.mlp(rms_norm(x))
            return x

    class NanochatGrid2D(nn.Module):
        def __init__(self, use_fim: bool = False):
            super().__init__()
            self.use_fim = use_fim
            self.wte = nn.Embedding(vocab_size, n_embd)
            self.blocks = nn.ModuleList([Block() for _ in range(depth)])
            self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
            self.lm_head.weight = self.wte.weight
            self.fim_proj = nn.Sequential(nn.Linear(n_embd, n_embd, bias=False), nn.GELU()) if use_fim else None

            for m in self.modules():
                if isinstance(m, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(m.weight, std=0.02)

        def forward(self, idx, targets=None, block_mask=None, fim_weight: float = 0.0):
            B, T = idx.shape
            cos, sin = build_rope(T, head_dim)
            x = rms_norm(self.wte(idx))
            for blk in self.blocks:
                x = blk(x, cos, sin, block_mask)
            h = rms_norm(x)
            logits = self.lm_head(h)
            if targets is None:
                return logits, {}

            ntp_loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
            total_loss = ntp_loss
            metrics = {"ntp_loss": ntp_loss.item()}

            if fim_weight > 0.0 and self.fim_proj is not None:
                h_grid = h.view(B, K, L, -1)
                idx_grid = idx.view(B, K, L)
                h_fim = rms_norm(self.fim_proj(h_grid[:, 1:, :-1, :]))
                fim_targets = idx_grid[:, :-1, 1:]
                fim_logits = self.lm_head(h_fim)
                fim_loss = F.cross_entropy(fim_logits.reshape(-1, vocab_size), fim_targets.reshape(-1))
                total_loss = ntp_loss + fim_weight * fim_loss
                metrics["fim_loss"] = fim_loss.item()
                with torch.no_grad():
                    metrics["fim_acc"] = (fim_logits.argmax(dim=-1) == fim_targets).float().mean().item()

            return total_loss, metrics

    # --- Quick zero-leakage sanity check on H100 flex_attention before spending compute ---
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        test_m = NanochatGrid2D(use_fim=False).to(device).eval()
        tx = torch.randint(0, 1000, (1, KL), device=device)
        t_base, _ = test_m(tx, block_mask=bm_grid2d_KL)
        tx_p = tx.clone()
        tx_p[:, 10:L] = (tx_p[:, 10:L] + 7) % 1000  # corrupt gap Row 0[10..L-1]
        t_pert, _ = test_m(tx_p, block_mask=bm_grid2d_KL)
        max_diff = (t_base[:, L + 9] - t_pert[:, L + 9]).abs().max().item()
        assert max_diff < 1e-2, f"flex_attention leakage detected: {max_diff}"
        print(f"[PASS] H100 flex_attention Grid2D zero-leakage verified (max_diff={max_diff:.6f})")
        del test_m
        torch.cuda.empty_cache()

    # Pre-shuffle non-overlapping KL-length span indices (strict 1-epoch, shuffled documents!)
    max_train_spans = (len(train_tokens) - 1) // KL
    rng = np.random.default_rng(42)
    train_span_order = rng.permutation(max_train_spans)
    val_span_order = np.arange((len(val_tokens) - 1) // KL)

    def get_micro_batch(tokens_arr, span_order, span_offset, n_spans, mode_name):
        ids = span_order[span_offset : span_offset + n_spans]
        starts = ids * KL
        buf = np.stack([tokens_arr[s : s + KL + 1] for s in starts]).astype(np.int64)
        x = torch.from_numpy(buf[:, :-1])
        y = torch.from_numpy(buf[:, 1:])
        if mode_name == "ntp_L":
            x = x.reshape(n_spans * K, L)
            y = y.reshape(n_spans * K, L)
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)

    @torch.no_grad()
    def eval_model(model, eval_batches: int = 16):
        model.eval()
        res = {"L": [], "2L": [], "KL_c": [], "KL_g": [], "fim_loss": [], "fim_acc": []}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for b in range(eval_batches):
                off = b * micro_docs
                xL, yL = get_micro_batch(val_tokens, val_span_order, off, micro_docs, "ntp_L")
                lL, _ = model(xL, yL, block_mask=bm_causal_L)
                res["L"].append(lL.item())

                xKL, yKL = get_micro_batch(val_tokens, val_span_order, off, micro_docs, "ntp_KL")
                x2L, y2L = xKL.reshape(-1, 2 * L), yKL.reshape(-1, 2 * L)
                l2L, _ = model(x2L, y2L, block_mask=bm_causal_2L)
                res["2L"].append(l2L.item())

                lKLc, _ = model(xKL, yKL, block_mask=bm_causal_KL)
                res["KL_c"].append(lKLc.item())

                _, mg = model(xKL, yKL, block_mask=bm_grid2d_KL, fim_weight=(1.0 if model.use_fim else 0.0))
                res["KL_g"].append(mg["ntp_loss"])
                if "fim_loss" in mg:
                    res["fim_loss"].append(mg["fim_loss"])
                    res["fim_acc"].append(mg["fim_acc"])

        model.train()
        avg = lambda lst: sum(lst) / len(lst)
        v_L, v_2L, v_KLc, v_KLg = avg(res["L"]), avg(res["2L"]), avg(res["KL_c"]), avg(res["KL_g"])
        return {
            "val_L": v_L,
            "val_2L_c": v_2L,
            "val_KL_c": v_KLc,
            "val_KL_g": v_KLg,
            "bpb_KL_c": v_KLc / (math.log(2) * bytes_per_tok),
            "fim_loss": avg(res["fim_loss"]) if res["fim_loss"] else None,
            "fim_acc": avg(res["fim_acc"]) if res["fim_acc"] else None,
        }

    mode_configs = {
        "ntp_L":       ("ntp_L",  bm_causal_L,  0.0),
        "grid2d_f0":   ("grid2d", bm_grid2d_KL, 0.0),
        "grid2d_f005": ("grid2d", bm_grid2d_KL, 0.05),
        "grid2d_f015": ("grid2d", bm_grid2d_KL, 0.15),
        "ntp_KL":      ("ntp_KL", bm_causal_KL, 0.0),
    }

    results = []
    base_lr = 6e-4

    for mode_name in modes:
        data_mode, bm_train, fim_w = mode_configs[mode_name]
        use_fim = fim_w > 0.0
        torch.manual_seed(42)
        model = NanochatGrid2D(use_fim=use_fim).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)

        print(f"\n=== [{mode_name}] depth={depth}, d={n_embd}, params={n_params/1e6:.1f}M, K={K}, L={L} (KL={KL}), fim_w={fim_w} ===")

        # Warmup 2 steps for torch.compile kernel caching
        for ws in range(2):
            opt.zero_grad(set_to_none=True)
            x, y = get_micro_batch(train_tokens, train_span_order, ws * micro_docs, micro_docs, data_mode)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = model(x, y, block_mask=bm_train, fim_weight=fim_w)
            loss.backward()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        span_cursor = 2 * N_docs_total  # start strictly after warmup spans
        recent_train = []

        for step in range(1, steps + 1):
            if step <= 30:
                lr = base_lr * step / 30.0
            else:
                prog = (step - 30) / max(1, steps - 30)
                lr = base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            step_ntp = 0.0
            for ga in range(grad_accum):
                x, y = get_micro_batch(train_tokens, train_span_order, span_cursor, micro_docs, data_mode)
                span_cursor += micro_docs
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, metrics = model(x, y, block_mask=bm_train, fim_weight=fim_w)
                    (loss / grad_accum).backward()
                step_ntp += metrics["ntp_loss"] / grad_accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            recent_train.append(step_ntp)
            if len(recent_train) > 25:
                recent_train.pop(0)

            if step % 100 == 0 or step == steps:
                torch.cuda.synchronize()
                ms_st = (time.perf_counter() - t0) / step * 1000.0
                tok_s = tokens_per_step / (ms_st / 1000.0)
                print(f"  step {step:4d}/{steps} | train_ntp={sum(recent_train)/len(recent_train):.4f} | {ms_st:6.1f} ms/st | {tok_s/1e3:6.1f}k tok/s")

        torch.cuda.synchronize()
        total_s = time.perf_counter() - t0
        ms_step = total_s / steps * 1000.0
        ev = eval_model(model)

        # Analytical active attention pairs per layer per step
        if mode_name == "ntp_L":
            attn_ratio = 1.0 / K
        elif mode_name == "ntp_KL":
            attn_ratio = 1.0
        else:
            attn_ratio = (K + 1) / (2.0 * K)

        results.append({
            "mode": mode_name,
            "depth": depth,
            "params_M": n_params / 1e6,
            "L": L,
            "K": K,
            "KL": KL,
            "fim_weight": fim_w,
            "attn_flop_ratio_vs_KL": attn_ratio,
            "ms_per_step": ms_step,
            "tok_per_sec": tokens_per_step / (ms_step / 1000.0),
            "train_ntp": sum(recent_train) / len(recent_train),
            **ev,
        })
        del model, opt
        torch.cuda.empty_cache()

    return results


@app.local_entrypoint()
def main(
    depth: int = 12,
    l_len: int = 512,
    k_rows: int = 4,
    steps: int = 500,
    tokens_per_step: int = 65536,
):
    print(f"Launching Modal H100 Nanochat-Grid2D benchmark: depth={depth}, L={l_len}, K={k_rows} (KL={k_rows*l_len}), steps={steps}")
    needed_train = (steps + 10) * tokens_per_step
    prepare_fineweb_shard.remote(target_train_tokens=max(40_000_000, needed_train), target_val_tokens=2_000_000)

    results = run_h100_benchmark.remote(
        depth=depth,
        L=l_len,
        K=k_rows,
        steps=steps,
        tokens_per_step=tokens_per_step,
    )

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"h100_d{depth}_L{l_len}_K{k_rows}_s{steps}"
    json_path = os.path.join(out_dir, f"{tag}.json")
    md_path = os.path.join(out_dir, f"{tag}.md")

    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    KL = k_rows * l_len
    lines = [
        f"# Modal H100 Nanochat-Grid2D Benchmark (`depth={depth}, L={l_len}, K={k_rows} -> KL={KL}, {steps} steps`)",
        "",
        f"Exact same shuffled FineWeb-Edu BPE stream ({steps * tokens_per_step / 1e6:.1f}M unique tokens, strict 1-epoch, `flex_attention`).",
        "",
        f"| Mode | Attn FLOPs vs {KL} | ms/st | tok/s | Train NTP | Val@{l_len} (C) | Val@{2*l_len} (C) | Val@{KL} (C) | BPB@{KL} | Val@{KL} (G) | FIM Acc |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        fim_s = f"{r['fim_acc']*100:.1f}%" if r["fim_acc"] is not None else "n/a"
        lines.append(
            f"| `{r['mode']}` | {r['attn_flop_ratio_vs_KL']*100:.1f}% | {r['ms_per_step']:.1f} | "
            f"{r['tok_per_sec']/1e3:.1f}k | {r['train_ntp']:.4f} | {r['val_L']:.4f} | {r['val_2L_c']:.4f} | "
            f"{r['val_KL_c']:.4f} | {r['bpb_KL_c']:.4f} | {r['val_KL_g']:.4f} | {fim_s} |"
        )

    md_text = "\n".join(lines) + "\n"
    with open(md_path, "w") as f:
        f.write(md_text)

    print("\n" + md_text)
    print(f"Saved results locally to:\n  - {md_path}\n  - {json_path}")
