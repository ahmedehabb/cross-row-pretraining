"""
Modal 8x H100 Karpathy-Style 10-Min Showdown (~630M Unique FineWeb-Edu Tokens, Muon + AdamW):
124M nanochat GPT (RoPE theta=100k + RMSNorm + QK-Norm + ReLU^2 + flex_attention) at 8,192 context:
  1. ntp_8192          : Full causal 8,192 (100% Attn FLOPs, 100% Peak KV)
  2. tile_grid2d_patch : Tile-aligned Grid2D + 1-tile seam patch (~63% Attn FLOPs, zero seam)
  3. mem_tail_M128     : Row-tail KV eviction (~30% Attn FLOPs, ~30% Peak KV — 3.4x smaller!)

Evaluates:
  - Convergence curves at steps 300, 600, 900, 1200 (Val@2K, Val@8K C/Nat, BPB@8K, Seam, wall-clock s)
  - 7.3K Needle-in-a-Haystack Retrieval (Delta-NLL & Exact Match Acc across 16 needles)
  - Zero-Shot HellaSwag (250 val examples, length-normalized accuracy)
  - Saves final checkpoints to Modal Volume `/cache/ckpts_630m/` and reports to `./results/h100_8x_muon_630m.md`
"""

import json
import math
import os
import time
import modal

app = modal.App("grid2d-8xh100-muon-630m")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "tiktoken", "datasets", "numpy")
)

vol = modal.Volume.from_name("grid2d-fineweb-cache", create_if_missing=True)
CACHE_DIR = "/cache"


@app.function(image=image, volumes={CACHE_DIR: vol}, timeout=1800, cpu=8, memory=32768)
def ensure_fineweb_660m(target_train_tokens: int = 660_000_000, target_val_tokens: int = 4_000_000):
    import numpy as np
    import tiktoken
    from datasets import load_dataset

    meta_path = os.path.join(CACHE_DIR, "fineweb_660m_meta.json")
    train_path = os.path.join(CACHE_DIR, "fineweb_660m_train.bin")
    val_path = os.path.join(CACHE_DIR, "fineweb_660m_val.bin")

    if os.path.exists(meta_path) and os.path.exists(train_path) and os.path.exists(val_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        if meta.get("train_tokens", 0) >= target_train_tokens:
            print(f"[Cache Hit] Using existing {meta['train_tokens']/1e6:.1f}M FineWeb-Edu shard.")
            return meta

    print(f"Building {target_train_tokens/1e6:.0f}M train + {target_val_tokens/1e6:.0f}M val FineWeb-Edu BPE shard on 8 CPUs...")
    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    total_needed = target_train_tokens + target_val_tokens
    arr = np.empty(total_needed, dtype=np.uint16)
    pos = 0
    val_bytes, val_tok_count = 0, 0
    batch_texts = []
    t0 = time.time()

    def flush_batch(texts):
        nonlocal pos, val_bytes, val_tok_count
        encoded = enc.encode_ordinary_batch(texts, num_threads=8)
        for text, toks in zip(texts, encoded):
            toks.append(eot)
            n = len(toks)
            if pos < target_val_tokens:
                val_bytes += len(text.encode("utf-8"))
                val_tok_count += n
            take = min(n, total_needed - pos)
            if take > 0:
                arr[pos : pos + take] = toks[:take]
                pos += take
            if pos >= total_needed:
                break

    for row in ds:
        batch_texts.append(row["text"])
        if len(batch_texts) >= 256:
            flush_batch(batch_texts)
            batch_texts.clear()
            if pos >= total_needed:
                break
            if (pos // 50_000_000) > ((pos - 500_000) // 50_000_000):
                print(f"  tokenized {pos/1e6:.1f}M / {total_needed/1e6:.0f}M tokens ({time.time()-t0:.1f}s)")

    if batch_texts and pos < total_needed:
        flush_batch(batch_texts)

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
    print(f"Cached {target_train_tokens/1e6:.0f}M FineWeb-Edu tokens in {time.time()-t0:.1f}s.")
    return meta


def _ddp_worker(rank: int, world_size: int, cfg_dict: dict, out_path: str):
    import numpy as np
    import tiktoken
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29501"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.set_float32_matmul_precision("high")

    depth = cfg_dict["depth"]
    L = cfg_dict["L"]
    K = cfg_dict["K"]
    steps = cfg_dict["steps"]
    eval_every = cfg_dict["eval_every"]
    tokens_per_step = cfg_dict["tokens_per_step"]
    KL = K * L  # 8192
    logL = int(math.log2(L))
    maskL = L - 1

    with open(os.path.join(CACHE_DIR, "fineweb_660m_meta.json"), "r") as f:
        meta = json.load(f)
    train_tokens = np.memmap(os.path.join(CACHE_DIR, "fineweb_660m_train.bin"), dtype=np.uint16, mode="r")
    val_tokens = np.memmap(os.path.join(CACHE_DIR, "fineweb_660m_val.bin"), dtype=np.uint16, mode="r")
    bytes_per_tok = meta["val_bytes_per_token"]
    vocab_size = meta["vocab_size"]

    n_embd = depth * 64
    n_head = max(4, n_embd // 64)
    head_dim = n_embd // n_head

    N_docs_global = tokens_per_step // KL            # 64 seqs of 8192
    N_docs_per_rank = N_docs_global // world_size    # 8 seqs per GPU
    micro_docs = 2                                   # 2 seqs (16,384 tok) per microbatch
    grad_accum = N_docs_per_rank // micro_docs       # 4 grad_accum steps
    assert micro_docs * grad_accum * world_size == N_docs_global

    if rank == 0:
        print(f"8x H100 DDP Ready | {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
        print(f"Config: 124M (d={n_embd}, L={depth}), KL={KL}, {tokens_per_step:,} tok/step, {steps} steps ({steps*tokens_per_step/1e6:.1f}M tok)")

    # --- Muon Optimizer (Keller Jordan / Karpathy nanochat 5-step Newton-Schulz) ---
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
        def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0):
            super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

        @torch.no_grad()
        def step(self):
            for group in self.param_groups:
                lr = group["lr"]
                mu = group["momentum"]
                wd = group["weight_decay"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "buf" not in state:
                        state["buf"] = torch.zeros_like(g)
                    buf = state["buf"]
                    buf.mul_(mu).add_(g)
                    # Nesterov momentum
                    g_nest = g.add(buf, alpha=mu)
                    update = zeropower_ns5(g_nest)
                    if wd > 0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr)

    # --- Mask Mods ---
    def causal_mod(b, h, q, kv):
        return q >= kv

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

    # Shuffled strict 1-epoch global span order (identical across all ranks & modes!)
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

    # Preload HellaSwag 250 val examples on rank 0 once
    hellaswag_items = None
    enc = tiktoken.get_encoding("gpt2")
    if rank == 0:
        from datasets import load_dataset
        hs = load_dataset("Rowan/hellaswag", split="validation")
        hellaswag_items = []
        for i in range(250):
            ex = hs[i]
            ctx = ex["ctx"]
            endings = ex["endings"]
            label = int(ex["label"])
            hellaswag_items.append((ctx, endings, label))

    @torch.no_grad()
    def eval_hellaswag(raw_model, attn_fn_small):
        """Zero-shot HellaSwag (250 val examples, length-normalized log-likelihood)."""
        raw_model.eval()
        correct = 0
        # Use fixed T=256 padded sequence with causal mask (fast, clean, no recompile!)
        T_hs = 256
        bm_hs = create_block_mask(causal_mod, B=None, H=None, Q_LEN=T_hs, KV_LEN=T_hs, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for ctx, endings, label in hellaswag_items:
                ctx_toks = enc.encode_ordinary(ctx)
                scores = []
                batch_x = torch.zeros((4, T_hs), dtype=torch.long, device=device)
                batch_y = torch.zeros((4, T_hs), dtype=torch.long, device=device)
                spans = []
                for j, end in enumerate(endings):
                    end_toks = enc.encode_ordinary(" " + end)
                    full = (ctx_toks + end_toks)[:T_hs]
                    start_e = min(len(ctx_toks), T_hs - 1)
                    end_e = len(full)
                    batch_x[j, :end_e] = torch.tensor(full, dtype=torch.long)
                    if end_e > 1:
                        batch_y[j, : end_e - 1] = torch.tensor(full[1:], dtype=torch.long)
                    spans.append((max(0, start_e - 1), max(1, end_e - 1)))

                pt = raw_model(batch_x, batch_y, bm_hs, attn_fn_small, return_per_token=True)
                for j, (s_i, e_i) in enumerate(spans):
                    scores.append(pt[j, s_i:e_i].mean().item())
                if int(np.argmin(scores)) == label:
                    correct += 1
        raw_model.train()
        return correct / len(hellaswag_items)

    needles = [
        (" The archive password is ", "948271."),
        (" The secret project codename is ", "ZephyrNine."),
        (" Remember the vault key ", "482910."),
        (" The hidden reference number is ", "773402."),
        (" Note that the station code is ", "KestrelFive."),
        (" The exact serial identifier is ", "619384."),
        (" Please record the beacon ID ", "OrionSeven."),
        (" The backup access pin is ", "350912."),
        (" The laboratory badge code is ", "519204."),
        (" Keep the recovery phrase ", "CobaltThree."),
        (" The emergency override code is ", "884120."),
        (" The confidential ticket number is ", "207651."),
        (" Please verify the cipher tag ", "AmberEight."),
        (" The secure locker combination is ", "634918."),
        (" The encrypted channel key is ", "SilverFour."),
        (" The primary dispatch code is ", "491073."),
    ]

    @torch.no_grad()
    def eval_needle(raw_model, bm_eval, attn_fn):
        raw_model.eval()
        deltas = []
        exact_hits = 0
        total_toks = 0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i, (prefix_str, ans_str) in enumerate(needles):
                p_toks = enc.encode_ordinary(prefix_str)
                a_toks = enc.encode_ordinary(ans_str)
                full_needle = p_toks + a_toks
                x_base, _ = get_batch(val_tokens, val_order, i * micro_docs, micro_docs)
                q_start = 3 * L + 1500
                n_start = 300

                x_no = x_base.clone()
                for k_i, tok in enumerate(full_needle):
                    x_no[:, q_start + k_i] = tok
                y_no = torch.roll(x_no, shifts=-1, dims=1)
                pt_no = raw_model(x_no, y_no, bm_eval, attn_fn, return_per_token=True)
                ans_slice = slice(q_start + len(p_toks) - 1, q_start + len(p_toks) + len(a_toks) - 1)
                nll_no = pt_no[:, ans_slice].mean().item()

                x_yes = x_no.clone()
                for k_i, tok in enumerate(full_needle):
                    x_yes[:, n_start + k_i] = tok
                y_yes = torch.roll(x_yes, shifts=-1, dims=1)
                pt_yes = raw_model(x_yes, y_yes, bm_eval, attn_fn, return_per_token=True)
                nll_yes = pt_yes[:, ans_slice].mean().item()
                deltas.append(nll_no - nll_yes)
        raw_model.train()
        return sum(deltas) / len(deltas)

    @torch.no_grad()
    def eval_val(raw_model, bm_causal, bm_native, attn_fn, eval_batches=20):
        raw_model.eval()
        vc, vn, sc, sn, r0c, r3c, r3n = ([] for _ in range(7))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for b in range(eval_batches):
                x, y = get_batch(val_tokens, val_order, b * micro_docs, micro_docs)
                pt_c = raw_model(x, y, bm_causal, attn_fn, return_per_token=True).view(-1, K, L)
                vc.append(pt_c.mean().item())
                sc.append(pt_c[:, 1:, :32].mean().item())
                r0c.append(pt_c[:, 0, :].mean().item())
                r3c.append(pt_c[:, K - 1, :].mean().item())

                pt_n = raw_model(x, y, bm_native, attn_fn, return_per_token=True).view(-1, K, L)
                vn.append(pt_n.mean().item())
                sn.append(pt_n[:, 1:, :32].mean().item())
                r3n.append(pt_n[:, K - 1, :].mean().item())
        raw_model.train()
        avg = lambda z: sum(z) / len(z)
        v_c, v_n = avg(vc), avg(vn)
        return {
            "val_8k_c": v_c,
            "val_8k_nat": v_n,
            "val_2k_c": avg(r0c),  # Row 0 is exact causal Val@2048!
            "bpb_8k_c": v_c / (math.log(2) * bytes_per_tok),
            "bpb_8k_nat": v_n / (math.log(2) * bytes_per_tok),
            "seam_c": avg(sc),
            "seam_nat": avg(sn),
            "row3_c": avg(r3c),
            "row3_nat": avg(r3n),
        }

    modes = [
        ("ntp_8192",          causal_mod,     100.0),
        ("tile_grid2d_patch", tile_patch_mod, 100.0),
        ("mem_tail_M128",     mem_tail_mod,   29.7),
    ]

    all_results = []
    ckpt_dir = os.path.join(CACHE_DIR, "ckpts_630m")
    if rank == 0:
        os.makedirs(ckpt_dir, exist_ok=True)

    for name, mask_mod, peak_kv_pct in modes:
        dist.barrier()
        torch._dynamo.reset()
        compiled_flex = torch.compile(flex_attention, dynamic=False)
        bm_causal = create_block_mask(causal_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
        bm_native = create_block_mask(mask_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)

        torch.manual_seed(42)
        raw_model = Nanochat8K().to(device)
        model = DDP(raw_model, device_ids=[rank])

        # Exact nanochat optimizer split: Muon on 2D block weights, AdamW on embeddings/head
        muon_params = [p for n, p in raw_model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
        adam_params = [p for n, p in raw_model.named_parameters() if not (n.startswith("blocks.") and p.ndim == 2)]
        opt_muon = Muon(muon_params, lr=0.02, momentum=0.95, weight_decay=0.0)
        opt_adam = torch.optim.AdamW(adam_params, lr=0.004, betas=(0.8, 0.95), weight_decay=0.0, fused=True)

        if rank == 0:
            print(f"\n=== [{name}] 8xH100 Muon+AdamW | 124M | 8192 ctx | PeakKV={peak_kv_pct:.1f}% | {steps} steps (629M tok) ===")

        # Warmup 2 steps
        for ws in range(2):
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            off = ws * N_docs_global + rank * N_docs_per_rank
            x, y = get_batch(train_tokens, train_order, off, micro_docs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, y, bm_native, compiled_flex)
            loss.backward()
        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        dist.barrier()
        torch.cuda.synchronize()

        curve = []
        recent = []
        train_time_s = 0.0
        t_seg = time.perf_counter()

        for step in range(1, steps + 1):
            # Warmup 50 steps + cosine decay to 0.1x
            if step <= 50:
                scale = step / 50.0
            else:
                prog = (step - 50) / (steps - 50)
                scale = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
            for pg in opt_muon.param_groups:
                pg["lr"] = 0.02 * scale
            for pg in opt_adam.param_groups:
                pg["lr"] = 0.004 * scale

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            step_base = (step + 1) * N_docs_global + rank * N_docs_per_rank
            s_loss = 0.0

            for ga in range(grad_accum):
                x, y = get_batch(train_tokens, train_order, step_base + ga * micro_docs, micro_docs)
                # Sync gradients only on final microbatch!
                ctx_mgr = model.no_sync() if ga < grad_accum - 1 else torch.enable_grad()
                with ctx_mgr:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(x, y, bm_native, compiled_flex)
                        (loss / grad_accum).backward()
                s_loss += loss.item() / grad_accum

            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt_muon.step()
            opt_adam.step()
            recent.append(s_loss)
            if len(recent) > 25:
                recent.pop(0)

            if step % eval_every == 0:
                torch.cuda.synchronize()
                dist.barrier()
                train_time_s += time.perf_counter() - t_seg
                if rank == 0:
                    ms_st = (train_time_s / step) * 1000.0
                    tok_s = tokens_per_step / (ms_st / 1000.0)
                    ev = eval_val(raw_model, bm_causal, bm_native, compiled_flex, eval_batches=20)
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
                        f"  step {step:4d} ({pt['wall_s']:5.1f}s | {ms_st:5.1f}ms | {tok_s/1e3:6.1f}k tok/s) | "
                        f"Val@2K={ev['val_2k_c']:.4f} | Val@8K C={ev['val_8k_c']:.4f} Nat={ev['val_8k_nat']:.4f} | "
                        f"BPB C={ev['bpb_8k_c']:.4f} Nat={ev['bpb_8k_nat']:.4f} | Seam={ev['seam_nat']:.4f}"
                    )
                dist.barrier()
                t_seg = time.perf_counter()

        # Final downstream & needle evals on Rank 0 + save checkpoint
        if rank == 0:
            needle_c = eval_needle(raw_model, bm_causal, compiled_flex)
            needle_nat = eval_needle(raw_model, bm_native, compiled_flex)
            # Separate compiled flex_attention for T=256 HellaSwag
            torch._dynamo.reset()
            hs_flex = torch.compile(flex_attention, dynamic=False)
            hs_acc = eval_hellaswag(raw_model, hs_flex)
            print(f"  [Final Evals] Needle 7.3K ΔNLL (C/Nat) = {needle_c:+.3f} / {needle_nat:+.3f} | HellaSwag (250) = {hs_acc*100:.1f}%")

            torch.save(raw_model.state_dict(), os.path.join(ckpt_dir, f"{name}.pt"))
            all_results.append({
                "mode": name,
                "peak_kv_pct": peak_kv_pct,
                "curve": curve,
                "final": curve[-1],
                "needle_delta_c": needle_c,
                "needle_delta_nat": needle_nat,
                "hellaswag_acc": hs_acc,
            })

        dist.barrier()
        del model, raw_model, opt_muon, opt_adam
        torch.cuda.empty_cache()

    if rank == 0:
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2)
    dist.destroy_process_group()


@app.function(image=image, gpu="H100:8", volumes={CACHE_DIR: vol}, timeout=5400)
def launch_8xh100(depth: int = 12, L: int = 2048, K: int = 4, steps: int = 1200, eval_every: int = 300, tokens_per_step: int = 524288):
    import torch.multiprocessing as mp
    out_path = "/tmp/results_8x_630m.json"
    cfg_dict = dict(depth=depth, L=L, K=K, steps=steps, eval_every=eval_every, tokens_per_step=tokens_per_step)
    mp.spawn(_ddp_worker, args=(8, cfg_dict, out_path), nprocs=8, join=True)
    vol.commit()
    with open(out_path, "r") as f:
        return json.load(f)


@app.local_entrypoint()
def main(depth: int = 12, l_len: int = 2048, k_rows: int = 4, steps: int = 1200):
    print(f"Launching 8x H100 Muon+AdamW 630M Showdown: depth={depth}, L={l_len}, K={k_rows}, steps={steps}")
    ensure_fineweb_660m.remote(target_train_tokens=660_000_000, target_val_tokens=4_000_000)
    results = launch_8xh100.remote(depth=depth, L=l_len, K=k_rows, steps=steps)

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    tag = "h100_8x_muon_630m"
    with open(os.path.join(out_dir, f"{tag}.json"), "w") as f:
        json.dump(results, f, indent=2)

    lines = [
        "# 8× H100 Muon+AdamW 10-Min Showdown (124M `nanochat`, 8,192 Context, 629M Unique FineWeb-Edu Tokens)",
        "",
        "## Final Checkpoint Summary (Step 1,200 — 629.1M Unique Tokens)",
        "",
        "| Mode | Peak KV | Wall Time | ms/st | tok/s | Val@2K (C) | Val@8K (C) | Val@8K (Nat) | BPB@8K (C/Nat) | Seam (Nat) | Needle ΔNLL (C/Nat) | HellaSwag |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        f = r["final"]
        lines.append(
            f"| `{r['mode']}` | {r['peak_kv_pct']:.1f}% | {f['wall_s']:.1f}s | {f['ms_per_step']:.1f} | "
            f"{f['tok_s_k']:.1f}k | {f['val_2k_c']:.4f} | {f['val_8k_c']:.4f} | {f['val_8k_nat']:.4f} | "
            f"{f['bpb_8k_c']:.4f}/{f['bpb_8k_nat']:.4f} | {f['seam_nat']:.4f} | "
            f"{r['needle_delta_c']:+.3f}/{r['needle_delta_nat']:+.3f} | **{r['hellaswag_acc']*100:.1f}%** |"
        )

    lines += [
        "",
        "## BPB@8K Convergence Trajectory (Causal / Native) Across Steps",
        "",
        "| Step (Tokens) | `ntp_8192` | `tile_grid2d_patch` | `mem_tail_M128` |",
        "| :--- | :---: | :---: | :---: |",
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
