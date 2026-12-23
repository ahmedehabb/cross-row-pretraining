"""
Run 2 (Angle B): Zero-Sentinel Dense Grid2D FIM vs. Standard <PRE><SUF><MID> PSM FIM vs. Pure NTP
on Real Python Code (210M Unique BPE Tokens, 124M nanochat, Muon+AdamW, 8x H100, ~$6 total!):

  1. ntp_only       : Standard causal NTP on T=4096 (baseline)
  2. standard_psm   : Industry-standard 50% PSM FIM (<PRE> pre <SUF> suf <MID> mid) on T=4096
  3. grid2d_fim     : Pure Grid2D (r'<=r & c'<=c, 37.5% fewer attn FLOPs!) + dense zero-sentinel FIM head

Fair Head-to-Head Evaluation on Held-Out Python Files:
  - Standard Left-to-Right Python NTP Loss & BPB (does FIM hurt normal coding?)
  - Exact Middle-Gap Next-Token Infilling Accuracy & NLL on the EXACT same held-out Python gaps:
      * standard_psm evaluated via `<PRE> prefix <SUF> suffix <MID>` -> predict first gap token
      * grid2d_fim   evaluated via native 2D Row0=prefix, Row1=suffix -> FIM head predicts first gap token
      * ntp_only     evaluated via prefix-only (lower bound, blind to suffix!)

Auto-saves to ./results/paper_fim_code_3way.md and .json.
"""

import json
import math
import os
import time
import modal

app = modal.App("grid2d-fim-code-8xh100")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "tiktoken", "datasets", "numpy")
)

vol = modal.Volume.from_name("grid2d-fineweb-cache", create_if_missing=True)
CACHE_DIR = "/cache"

# Special sentinel IDs in padded vocab (50257..50303 are unused padding slots in GPT-2 50304 vocab!)
TOK_PRE = 50257
TOK_SUF = 50258
TOK_MID = 50259


@app.function(image=image, volumes={CACHE_DIR: vol}, timeout=1800, cpu=8, memory=16384)
def ensure_python_code_shard(target_train_tokens: int = 220_000_000, target_val_tokens: int = 2_000_000):
    import numpy as np
    import tiktoken
    from datasets import load_dataset

    meta_path = os.path.join(CACHE_DIR, "python_220m_meta.json")
    train_path = os.path.join(CACHE_DIR, "python_220m_train.bin")
    val_path = os.path.join(CACHE_DIR, "python_220m_val.bin")

    if os.path.exists(meta_path) and os.path.exists(train_path) and os.path.exists(val_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        if meta.get("train_tokens", 0) >= target_train_tokens:
            print(f"[Cache Hit] Using existing {meta['train_tokens']/1e6:.1f}M Python code shard.")
            return meta

    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]

    # Try ungated clean Python datasets in priority order
    ds = None
    col = "content"
    for ds_name, ds_kwargs, c_name in [
        ("codeparrot/codeparrot-clean", {"split": "train", "streaming": True}, "content"),
        ("HuggingFaceTB/smollm-corpus", {"name": "python-edu", "split": "train", "streaming": True}, "text"),
        ("bigcode/the-stack-smol", {"data_dir": "data/python", "split": "train", "streaming": True}, "content"),
    ]:
        try:
            cand = load_dataset(ds_name, **ds_kwargs)
            first = next(iter(cand))
            if c_name in first and isinstance(first[c_name], str) and len(first[c_name]) > 20:
                print(f"Streaming Python code from {ds_name} (col={c_name})...")
                ds = load_dataset(ds_name, **ds_kwargs)
                col = c_name
                break
        except Exception as e:
            print(f"Skipping {ds_name}: {e}")

    assert ds is not None, "Could not load any public Python code dataset!"

    total_needed = target_train_tokens + target_val_tokens
    val_mm = np.memmap(val_path, dtype=np.uint16, mode="w+", shape=(target_val_tokens,))
    train_mm = np.memmap(train_path, dtype=np.uint16, mode="w+", shape=(target_train_tokens,))

    pos = 0
    val_bytes, val_tok_count = 0, 0
    batch_texts = []
    t0 = time.time()

    def flush(texts):
        nonlocal pos, val_bytes, val_tok_count
        encoded = enc.encode_ordinary_batch(texts, num_threads=8)
        for text, toks in zip(texts, encoded):
            toks.append(eot)
            n = len(toks)
            if pos < target_val_tokens:
                val_bytes += len(text.encode("utf-8"))
                val_tok_count += n
                take_v = min(n, target_val_tokens - pos)
                val_mm[pos : pos + take_v] = toks[:take_v]
                pos += take_v
                rem = n - take_v
                if rem > 0 and pos < total_needed:
                    take_t = min(rem, total_needed - pos)
                    t_off = pos - target_val_tokens
                    train_mm[t_off : t_off + take_t] = toks[take_v : take_v + take_t]
                    pos += take_t
            else:
                take_t = min(n, total_needed - pos)
                if take_t > 0:
                    t_off = pos - target_val_tokens
                    train_mm[t_off : t_off + take_t] = toks[:take_t]
                    pos += take_t
            if pos >= total_needed:
                break

    for row in ds:
        txt = row.get(col, "")
        if txt:
            batch_texts.append(txt)
        if len(batch_texts) >= 256:
            flush(batch_texts)
            batch_texts.clear()
            if pos >= total_needed:
                break
    if batch_texts and pos < total_needed:
        flush(batch_texts)

    val_mm.flush()
    train_mm.flush()
    del val_mm, train_mm

    meta = {
        "vocab_size": 50304,
        "train_tokens": int(min(target_train_tokens, max(0, pos - target_val_tokens))),
        "val_tokens": int(target_val_tokens),
        "val_bytes_per_token": float(val_bytes / max(1, val_tok_count)),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    vol.commit()
    print(f"Cached {meta['train_tokens']/1e6:.1f}M Python code tokens in {time.time()-t0:.1f}s.")
    return meta


def _ddp_fim_worker(rank: int, world_size: int, cfg_dict: dict, out_path: str):
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29509"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.set_float32_matmul_precision("high")

    depth, L, K, steps, tokens_per_step = cfg_dict["depth"], cfg_dict["L"], cfg_dict["K"], cfg_dict["steps"], cfg_dict["tokens_per_step"]
    KL = K * L  # 4096 (L=1024, K=4)
    logL = int(math.log2(L))
    maskL = L - 1

    with open(os.path.join(CACHE_DIR, "python_220m_meta.json"), "r") as f:
        meta = json.load(f)
    train_tokens = np.memmap(os.path.join(CACHE_DIR, "python_220m_train.bin"), dtype=np.uint16, mode="r")
    val_tokens = np.memmap(os.path.join(CACHE_DIR, "python_220m_val.bin"), dtype=np.uint16, mode="r")
    bytes_per_tok = meta["val_bytes_per_token"]
    vocab_size = meta["vocab_size"]

    n_embd = depth * 64
    n_head = max(4, n_embd // 64)
    head_dim = n_embd // n_head

    N_docs_global = tokens_per_step // KL      # 128 seqs of 4096
    N_docs_per_rank = N_docs_global // world_size  # 16 seqs/GPU
    micro_docs = 4                             # 4 seqs = 16,384 tok/microbatch
    grad_accum = N_docs_per_rank // micro_docs

    @torch.no_grad()
    def zeropower_ns5(G, ns_steps=5):
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G.bfloat16()
        tr = G.size(0) > G.size(1)
        if tr:
            X = X.T
        X = X / (X.norm() + 1e-7)
        for _ in range(ns_steps):
            A = X @ X.T
            X = a * X + (b * A + c * (A @ A)) @ X
        if tr:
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

    def causal_mod(b, h, q, kv):
        return q >= kv

    def tile_strict_mod(b, h, q, kv):
        # Strictly zero-leakage AND zero partial tiles in past rows -> fast + exact FIM!
        rq, rkv = q >> logL, kv >> logL
        return ((rkv == rq) & (kv <= q)) | ((rkv < rq) & (((kv & maskL) >> 7) < ((q & maskL) >> 7)))

    def rms_norm(x):
        return F.rms_norm(x, (x.size(-1),))

    def build_rope(T, hd, theta=100000.0):
        inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
        t = torch.arange(T, device=device).float()
        freqs = torch.outer(t, inv_freq)
        return torch.cos(freqs)[None, None, :, :].to(torch.bfloat16), torch.sin(freqs)[None, None, :, :].to(torch.bfloat16)

    def apply_rope(x, cos, sin):
        d = x.shape[-1] // 2
        return torch.cat([x[..., :d] * cos - x[..., d:] * sin, x[..., :d] * sin + x[..., d:] * cos], dim=-1)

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

    class CodeFIMGPT(nn.Module):
        def __init__(self, use_fim_head=False):
            super().__init__()
            self.use_fim_head = use_fim_head
            self.wte = nn.Embedding(vocab_size, n_embd)
            self.blocks = nn.ModuleList([Block() for _ in range(depth)])
            self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
            self.lm_head.weight = self.wte.weight
            self.fim_proj = nn.Sequential(nn.Linear(n_embd, n_embd, bias=False), nn.GELU()) if use_fim_head else None
            for m in self.modules():
                if isinstance(m, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(m.weight, std=0.02)

        def forward_h(self, idx, bm, attn_fn):
            B, T = idx.shape
            cos, sin = build_rope(T, head_dim)
            x = rms_norm(self.wte(idx))
            for blk in self.blocks:
                x = blk(x, cos, sin, bm, attn_fn)
            return rms_norm(x)

        def forward(self, idx, targets, bm, attn_fn, fim_weight=0.0):
            h = self.forward_h(idx, bm, attn_fn)
            logits = self.lm_head(h)
            ntp_loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
            if fim_weight > 0.0 and self.fim_proj is not None:
                # For tile_strict_mod: row r>=1 at col c in tile b (c = b*128..b*128+127, b>=1)
                # has seen row r-1 tiles 0..b-1 (tokens 0..b*128-1) and NEVER sees row r-1 token b*128!
                # Supervise EVERY tile boundary col (b=1..7 -> 7 dense FIM points per row, 100% leak-free, ultra-fast!)
                B = idx.shape[0]
                h_grid = h.view(B, K, L, -1)
                idx_grid = idx.view(B, K, L)
                # Use end-of-tile positions c = b*128 + 127 (b=1..7) -> predicts row r-1 token b*128!
                q_cols = [b * 128 + 127 for b in range(1, L // 128)]
                t_cols = [b * 128 for b in range(1, L // 128)]
                h_fim = rms_norm(self.fim_proj(h_grid[:, 1:, q_cols, :]))
                fim_t = idx_grid[:, :-1, t_cols]
                fim_logits = self.lm_head(h_fim)
                fim_loss = F.cross_entropy(fim_logits.reshape(-1, vocab_size), fim_t.reshape(-1))
                return ntp_loss + fim_weight * fim_loss
            return ntp_loss

    max_train_spans = (len(train_tokens) - 1) // KL
    rng = np.random.default_rng(42)
    train_order = rng.permutation(max_train_spans)
    val_order = np.arange((len(val_tokens) - 1) // KL)

    def apply_psm_fim(buf_np, seed_val):
        """Standard 50% PSM FIM transformation: <PRE> prefix <SUF> suffix <MID> middle."""
        r = np.random.default_rng(seed_val)
        out = buf_np.copy()
        for i in range(len(out)):
            if r.random() < 0.5:
                seq = out[i]
                # Split into prefix, middle, suffix (keep exact length KL + 1)
                s1 = int(r.integers(128, KL // 2))
                s2 = int(r.integers(s1 + 64, KL - 128))
                pre = seq[:s1]
                mid = seq[s1:s2]
                suf = seq[s2 : KL - 2]  # leave room for 3 sentinel tokens
                psm = np.concatenate([[TOK_PRE], pre, [TOK_SUF], suf, [TOK_MID], mid])
                out[i, : len(psm)] = psm[: KL + 1]
        return out

    def get_batch(arr, order, off, n_spans, psm_seed=None):
        ids = order[off : off + n_spans]
        buf = np.stack([arr[s * KL : s * KL + KL + 1] for s in ids]).astype(np.int64)
        if psm_seed is not None:
            buf = apply_psm_fim(buf, psm_seed)
        return (
            torch.from_numpy(buf[:, :-1]).to(device, non_blocking=True),
            torch.from_numpy(buf[:, 1:]).to(device, non_blocking=True),
        )

    @torch.no_grad()
    def eval_code_ntp_and_fim(raw_model, mode_name, bm_c, bm_g, fn_c, fn_g, eval_batches=20):
        """
        Fair head-to-head eval on the EXACT same held-out Python gaps:
          - Prefix = Row 0[0 : split]  (split = 512)
          - Gap target = Row 0[512]    (first unseen token of the missing middle!)
          - Suffix = Row 1[0 : 640]    (future code after the 512-token gap!)
        """
        raw_model.eval()
        ntp_losses = []
        fim_nlls = []
        fim_hits = []
        split = 512  # exact tile boundary b=4 (4*128 = 512)!

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for b in range(eval_batches):
                x, y = get_batch(val_tokens, val_order, b * micro_docs, micro_docs, psm_seed=None)
                # 1) Standard Left-to-Right NTP loss (causal 4096)
                h_c = raw_model.forward_h(x, bm_c, fn_c)
                logits_c = raw_model.lm_head(h_c)
                ntp_losses.append(F.cross_entropy(logits_c.view(-1, vocab_size), y.view(-1)).item())

                # 2) Held-out Python FIM eval on the EXACT same target x[:, split]
                tgt = x[:, split]  # (B,) exact first token of the gap!
                if mode_name == "ntp_only":
                    # Prefix-only lower bound: predict x[:, split] from x[:, split - 1]
                    pred_logits = logits_c[:, split - 1, :]
                elif mode_name == "standard_psm":
                    # Format as <PRE> x[:, :split] <SUF> x[:, L : L + 640] <MID> -> predict tgt!
                    B_sz = x.shape[0]
                    psm_x = torch.zeros_like(x)
                    mid_pos = split + 640 + 2
                    for i in range(B_sz):
                        pre = x[i, :split]
                        suf = x[i, L : L + 640]
                        seq = torch.cat([
                            torch.tensor([TOK_PRE], device=device),
                            pre,
                            torch.tensor([TOK_SUF], device=device),
                            suf,
                            torch.tensor([TOK_MID], device=device),
                        ])
                        psm_x[i, : len(seq)] = seq
                    h_p = raw_model.forward_h(psm_x, bm_c, fn_c)
                    pred_logits = raw_model.lm_head(h_p[:, mid_pos, :])
                elif mode_name == "grid2d_fim":
                    # Native 2D Grid2D FIM: Row 1 at col 639 (tile 4 end) sees Row 0[0..511] + Row 1[0..639], NEVER sees Row 0[512]!
                    h_g = raw_model.forward_h(x, bm_g, fn_g)
                    h_fim = rms_norm(raw_model.fim_proj(h_g[:, L + 639, :]))
                    pred_logits = raw_model.lm_head(h_fim)

                fim_nlls.append(F.cross_entropy(pred_logits, tgt).item())
                fim_hits.append((pred_logits.argmax(dim=-1) == tgt).float().mean().item())

        raw_model.train()
        avg = lambda z: sum(z) / len(z)
        ntp_l = avg(ntp_losses)
        return {
            "val_ntp_loss": ntp_l,
            "val_ntp_bpb": ntp_l / (math.log(2) * bytes_per_tok),
            "fim_nll": avg(fim_nlls),
            "fim_acc": avg(fim_hits) * 100.0,
        }

    modes = [
        ("ntp_only",     False, False, 0.0),
        ("standard_psm", True,  False, 0.0),
        ("grid2d_fim",   False, True,  0.15),
    ]

    results = []
    for name, use_psm, use_g2d, fim_w in modes:
        dist.barrier()
        torch._dynamo.reset()
        fn_c = torch.compile(flex_attention, dynamic=False)
        fn_g = torch.compile(flex_attention, dynamic=False)
        bm_c = create_block_mask(causal_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
        bm_g = create_block_mask(tile_strict_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)

        torch.manual_seed(42)
        raw_model = CodeFIMGPT(use_fim_head=use_g2d).to(device)
        model = DDP(raw_model, device_ids=[rank])

        muon_params = [p for n, p in raw_model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
        adam_params = [p for n, p in raw_model.named_parameters() if not (n.startswith("blocks.") and p.ndim == 2)]
        opt_muon = Muon(muon_params, lr=0.02, momentum=0.95)
        opt_adam = torch.optim.AdamW(adam_params, lr=0.004, betas=(0.8, 0.95), weight_decay=0.0, fused=True)

        bm_train = bm_g if use_g2d else bm_c
        fn_train = fn_g if use_g2d else fn_c

        if rank == 0:
            print(f"\n=== [{name}] 8xH100 Python Code FIM | {steps} steps ({steps*tokens_per_step/1e6:.0f}M tok) ===")

        for ws in range(2):
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            x, y = get_batch(train_tokens, train_order, ws * N_docs_global + rank * N_docs_per_rank, micro_docs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model(x, y, bm_train, fn_train, fim_weight=fim_w).backward()
        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        dist.barrier()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            scale = step / 30.0 if step <= 30 else 0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 30) / (steps - 30)))
            for pg in opt_muon.param_groups:
                pg["lr"] = 0.02 * scale
            for pg in opt_adam.param_groups:
                pg["lr"] = 0.004 * scale

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            step_base = (step + 1) * N_docs_global + rank * N_docs_per_rank
            for ga in range(grad_accum):
                p_seed = (step * 1000 + rank * 10 + ga) if use_psm else None
                x, y = get_batch(train_tokens, train_order, step_base + ga * micro_docs, micro_docs, psm_seed=p_seed)
                ctx_mgr = model.no_sync() if ga < grad_accum - 1 else torch.enable_grad()
                with ctx_mgr:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        (model(x, y, bm_train, fn_train, fim_weight=fim_w) / grad_accum).backward()

            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt_muon.step()
            opt_adam.step()

        torch.cuda.synchronize()
        dist.barrier()
        wall_s = time.perf_counter() - t0

        if rank == 0:
            ev = eval_code_ntp_and_fim(raw_model, name, bm_c, bm_g, fn_c, fn_g, eval_batches=25)
            tok_s = (steps * tokens_per_step) / wall_s
            print(
                f"  Done [{name}] | wall={wall_s:.1f}s ({tok_s/1e3:.0f}k tok/s) | "
                f"Python NTP={ev['val_ntp_loss']:.4f} (BPB={ev['val_ntp_bpb']:.4f}) | "
                f"FIM NLL={ev['fim_nll']:.4f} | FIM Acc={ev['fim_acc']:.1f}%"
            )
            results.append({"mode": name, "wall_s": wall_s, "tok_s_k": tok_s / 1e3, **ev})

        dist.barrier()
        del model, raw_model, opt_muon, opt_adam
        torch.cuda.empty_cache()

    if rank == 0:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
    dist.destroy_process_group()


@app.function(image=image, gpu="H100:8", volumes={CACHE_DIR: vol}, timeout=1800)
def run_fim_code_8x(steps: int = 400):
    import torch.multiprocessing as mp
    out_path = "/tmp/fim_code_res.json"
    cfg_dict = dict(depth=12, L=1024, K=4, steps=steps, tokens_per_step=524288)
    mp.spawn(_ddp_fim_worker, args=(8, cfg_dict, out_path), nprocs=8, join=True)
    with open(out_path, "r") as f:
        return json.load(f)


@app.local_entrypoint()
def main(steps: int = 400):
    ensure_python_code_shard.remote(target_train_tokens=220_000_000, target_val_tokens=2_000_000)
    results = run_fim_code_8x.remote(steps=steps)

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "paper_fim_code_3way.json"), "w") as f:
        json.dump(results, f, indent=2)

    lines = [
        "# Run 2: Zero-Sentinel Dense Grid2D FIM vs. Standard `<PRE><SUF><MID>` PSM FIM on Real Python Code (210M Tokens, 8× H100)",
        "",
        "| Mode | Wall (s) | tok/s | Python NTP Loss | Python BPB | Held-Out FIM NLL | Held-Out FIM Top-1 Acc |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['mode']}` | {r['wall_s']:.1f}s | {r['tok_s_k']:.0f}k | {r['val_ntp_loss']:.4f} | "
            f"{r['val_ntp_bpb']:.4f} | **{r['fim_nll']:.4f}** | **{r['fim_acc']:.1f}%** |"
        )
    md_text = "\n".join(lines) + "\n"
    md_path = os.path.join(out_dir, "paper_fim_code_3way.md")
    with open(md_path, "w") as f:
        f.write(md_text)
    print("\n" + md_text)
    print(f"Saved to {md_path}")
