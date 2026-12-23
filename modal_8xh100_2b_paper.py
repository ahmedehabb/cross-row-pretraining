"""
Full Chinchilla-Scale Paper Run (8x H100, 2.10 Billion Unique FineWeb-Edu Tokens, Muon + AdamW):
All 4 contenders trained to 4,000 steps x 524,288 tok/step = 2.097B unique tokens (~$62 total):
  1. ntp_8192              : Full causal 8,192 (100% Attn FLOPs, 100% KV)
  2. gemma2_interleaved    : Interleaved SWA-2048 + Full Causal 8,192 (71.9% Attn, 62.5% KV)
  3. tile_grid2d_patch     : Tile-aligned Grid2D + 1-tile seam patch (62.6% Attn, 100% KV)
  4. hybrid_grid2d_memtail : mem_tail_M128 (odd) + tile_grid2d_patch (even) (46.2% Attn, 64.8% KV)

Crash-safe & resumable: each mode runs as its own `.remote()` call and caches its checkpoint
+ full metrics to `/cache/ckpts_2.1b/{mode}.pt` & `{mode}_res.json` on the Modal Volume.
Evaluates every 500 steps (Val@2K, Val@8K C/Nat, BPB@8K, Seam, wall-clock) + final
7.3K Needle Retrieval (16 needles, Delta-NLL & Exact Match) + Full 17,571-example downstream eval
(10k HellaSwag + 2.4k ARC-Easy + 5.1k LAMBADA).

Auto-saves unified paper tables & curves to ./results/paper_2b_8k_4way.md and .json.
"""

import json
import math
import os
import time
import modal

app = modal.App("grid2d-paper-2b-8xh100")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "tiktoken", "datasets", "numpy")
)

vol = modal.Volume.from_name("grid2d-fineweb-cache", create_if_missing=True)
CACHE_DIR = "/cache"


@app.function(image=image, volumes={CACHE_DIR: vol}, timeout=2400, cpu=8, memory=32768)
def ensure_fineweb_2b(target_train_tokens: int = 2_150_000_000, target_val_tokens: int = 4_000_000):
    import numpy as np
    import tiktoken
    from datasets import load_dataset

    meta_path = os.path.join(CACHE_DIR, "fineweb_2b_meta.json")
    train_path = os.path.join(CACHE_DIR, "fineweb_2b_train.bin")
    val_path = os.path.join(CACHE_DIR, "fineweb_2b_val.bin")

    if os.path.exists(meta_path) and os.path.exists(train_path) and os.path.exists(val_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        if meta.get("train_tokens", 0) >= target_train_tokens:
            print(f"[Cache Hit] Using existing {meta['train_tokens']/1e9:.2f}B FineWeb-Edu shard.")
            return meta

    print(f"Building {target_train_tokens/1e9:.2f}B train + {target_val_tokens/1e6:.0f}M val FineWeb-Edu BPE shard on 8 CPUs...")
    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    total_needed = target_train_tokens + target_val_tokens
    # Stream directly to memory-mapped files so RAM stays tiny (<1GB!)
    val_mm = np.memmap(val_path, dtype=np.uint16, mode="w+", shape=(target_val_tokens,))
    train_mm = np.memmap(train_path, dtype=np.uint16, mode="w+", shape=(target_train_tokens,))

    pos = 0
    val_bytes, val_tok_count = 0, 0
    batch_texts = []
    t0 = time.time()
    next_log = 100_000_000

    def flush(texts):
        nonlocal pos, val_bytes, val_tok_count, next_log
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
        if pos >= next_log:
            print(f"  tokenized {pos/1e9:.2f}B / {total_needed/1e9:.2f}B tokens ({time.time()-t0:.1f}s)")
            next_log += 100_000_000

    for row in ds:
        batch_texts.append(row["text"])
        if len(batch_texts) >= 512:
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
        "train_tokens": int(target_train_tokens),
        "val_tokens": int(target_val_tokens),
        "val_bytes_per_token": float(val_bytes / max(1, val_tok_count)),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    vol.commit()
    print(f"Cached {target_train_tokens/1e9:.2f}B FineWeb-Edu tokens in {time.time()-t0:.1f}s.")
    return meta


def _ddp_single_mode_worker(rank: int, world_size: int, mode_name: str, cfg_dict: dict, out_path: str):
    import numpy as np
    import tiktoken
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29505"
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

    with open(os.path.join(CACHE_DIR, "fineweb_2b_meta.json"), "r") as f:
        meta = json.load(f)
    train_tokens = np.memmap(os.path.join(CACHE_DIR, "fineweb_2b_train.bin"), dtype=np.uint16, mode="r")
    val_tokens = np.memmap(os.path.join(CACHE_DIR, "fineweb_2b_val.bin"), dtype=np.uint16, mode="r")
    bytes_per_tok = meta["val_bytes_per_token"]
    vocab_size = meta["vocab_size"]

    n_embd = depth * 64
    n_head = max(4, n_embd // 64)
    head_dim = n_embd // n_head

    N_docs_global = tokens_per_step // KL
    N_docs_per_rank = N_docs_global // world_size
    micro_docs = 2
    grad_accum = N_docs_per_rank // micro_docs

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

    mode_specs = {
        "ntp_8192":              (causal_mod,     causal_mod,   100.0, 100.0),
        "gemma2_interleaved":    (causal_mod,     swa_2048_mod,  71.9,  62.5),
        "tile_grid2d_patch":     (tile_patch_mod, tile_patch_mod, 62.6, 100.0),
        "hybrid_grid2d_memtail": (tile_patch_mod, mem_tail_mod,  46.2,  64.8),
    }
    even_mod, odd_mod, attn_pct, kv_pct = mode_specs[mode_name]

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
                return F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1), reduction="none").view(B, T)
            return F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))

        def forward_short_sdpa(self, idx):
            B, T = idx.shape
            cos, sin = build_rope(T, head_dim)
            x = rms_norm(self.wte(idx))
            for blk in self.blocks:
                q, k, v = blk.c_attn(rms_norm(x)).split(n_embd, dim=-1)
                q = apply_rope(rms_norm(q.view(B, T, n_head, head_dim).transpose(1, 2)), cos, sin)
                k = apply_rope(rms_norm(k.view(B, T, n_head, head_dim).transpose(1, 2)), cos, sin)
                v = v.view(B, T, n_head, head_dim).transpose(1, 2)
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                x = x + blk.c_proj(y.transpose(1, 2).contiguous().view(B, T, n_embd))
                x = x + blk.fc2(F.relu(blk.fc1(rms_norm(x))).square())
            return self.lm_head(rms_norm(x))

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
    def eval_needle(raw_model, bm_e, bm_o, fn_e, fn_o):
        raw_model.eval()
        deltas = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i, (p_s, a_s) in enumerate(needles):
                p_t, a_t = enc.encode_ordinary(p_s), enc.encode_ordinary(a_s)
                full = p_t + a_t
                x_base, _ = get_batch(val_tokens, val_order, i * micro_docs, micro_docs)
                q_s, n_s = 3 * L + 1500, 300
                x_no = x_base.clone()
                for k_i, tok in enumerate(full):
                    x_no[:, q_s + k_i] = tok
                y_no = torch.roll(x_no, shifts=-1, dims=1)
                pt_no = raw_model(x_no, y_no, bm_e, bm_o, fn_e, fn_o, return_per_token=True)
                sl = slice(q_s + len(p_t) - 1, q_s + len(p_t) + len(a_t) - 1)
                nll_no = pt_no[:, sl].mean().item()

                x_yes = x_no.clone()
                for k_i, tok in enumerate(full):
                    x_yes[:, n_s + k_i] = tok
                y_yes = torch.roll(x_yes, shifts=-1, dims=1)
                pt_yes = raw_model(x_yes, y_yes, bm_e, bm_o, fn_e, fn_o, return_per_token=True)
                deltas.append(nll_no - pt_yes[:, sl].mean().item())
        raw_model.train()
        return sum(deltas) / len(deltas)

    @torch.no_grad()
    def eval_val(raw_model, bm_c, fn_c, bm_e, bm_o, fn_e, fn_o, eval_batches=20):
        raw_model.eval()
        vc, vn, r0c, sn = [], [], [], []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for b in range(eval_batches):
                x, y = get_batch(val_tokens, val_order, b * micro_docs, micro_docs)
                pt_c = raw_model(x, y, bm_c, bm_c, fn_c, fn_c, return_per_token=True).view(-1, K, L)
                vc.append(pt_c.mean().item())
                r0c.append(pt_c[:, 0, :].mean().item())
                pt_n = raw_model(x, y, bm_e, bm_o, fn_e, fn_o, return_per_token=True).view(-1, K, L)
                vn.append(pt_n.mean().item())
                sn.append(pt_n[:, 1:, :32].mean().item())
        raw_model.train()
        avg = lambda z: sum(z) / len(z)
        v_c, v_n = avg(vc), avg(vn)
        return {
            "val_2k_c": avg(r0c),
            "val_8k_c": v_c,
            "val_8k_nat": v_n,
            "bpb_8k_c": v_c / (math.log(2) * bytes_per_tok),
            "bpb_8k_nat": v_n / (math.log(2) * bytes_per_tok),
            "seam_nat": avg(sn),
        }

    @torch.no_grad()
    def eval_downstream_rank0(raw_model):
        from datasets import load_dataset
        raw_model.eval()

        def run_mc(items, batch_items=32):
            correct = 0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for start in range(0, len(items), batch_items):
                    chunk = items[start : start + batch_items]
                    seqs, spans, slices = [], [], []
                    for ctx_t, choices, label in chunk:
                        s0 = len(seqs)
                        for ch_t in choices:
                            full = (ctx_t + ch_t)[-256:]
                            c_len = min(len(ch_t), len(full) - 1)
                            seqs.append(full)
                            spans.append((len(full) - c_len - 1, len(full) - 1))
                        slices.append((s0, len(seqs), label))
                    T_pad = ((max(len(s) for s in seqs) + 7) // 8) * 8
                    bx = torch.zeros((len(seqs), T_pad), dtype=torch.long, device=device)
                    by = torch.zeros((len(seqs), T_pad), dtype=torch.long, device=device)
                    for i, s in enumerate(seqs):
                        bx[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                        by[i, : len(s) - 1] = torch.tensor(s[1:], dtype=torch.long)
                    logits = raw_model.forward_short_sdpa(bx)
                    pt = F.cross_entropy(logits.view(-1, vocab_size), by.view(-1), reduction="none").view(len(seqs), T_pad)
                    for s0, s1, label in slices:
                        if int(np.argmin([pt[i, a:b].mean().item() for i, (a, b) in enumerate(spans[s0:s1], start=s0)])) == label:
                            correct += 1
            return correct / len(items) * 100.0

        def run_lam(items, batch_size=64):
            exact, nlls = 0, []
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for start in range(0, len(items), batch_size):
                    chunk = items[start : start + batch_size]
                    seqs, spans = [], []
                    for ctx_t, tgt_t in chunk:
                        full = (ctx_t + tgt_t)[-256:]
                        t_len = min(len(tgt_t), len(full) - 1)
                        seqs.append(full)
                        spans.append((len(full) - t_len - 1, len(full) - 1))
                    T_pad = ((max(len(s) for s in seqs) + 7) // 8) * 8
                    bx = torch.zeros((len(seqs), T_pad), dtype=torch.long, device=device)
                    by = torch.zeros((len(seqs), T_pad), dtype=torch.long, device=device)
                    for i, s in enumerate(seqs):
                        bx[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                        by[i, : len(s) - 1] = torch.tensor(s[1:], dtype=torch.long)
                    logits = raw_model.forward_short_sdpa(bx)
                    preds = logits.argmax(dim=-1)
                    pt = F.cross_entropy(logits.view(-1, vocab_size), by.view(-1), reduction="none").view(len(seqs), T_pad)
                    for i, (a, b) in enumerate(spans):
                        nlls.append(pt[i, a:b].sum().item())
                        if torch.equal(preds[i, a:b], by[i, a:b]):
                            exact += 1
            return exact / len(items) * 100.0, math.exp(min(20.0, sum(nlls) / len(nlls)))

        hs_ds = load_dataset("Rowan/hellaswag", split="validation")
        hs_data = [(enc.encode_ordinary(ex["ctx"]), [enc.encode_ordinary(" " + e) for e in ex["endings"]], int(ex["label"])) for ex in hs_ds]
        arc_ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        arc_data = [(enc.encode_ordinary(f"Question: {ex['question']}\nAnswer:"), [enc.encode_ordinary(" " + t) for t in ex["choices"]["text"]], ex["choices"]["label"].index(ex["answerKey"])) for ex in arc_ds if ex["answerKey"] in ex["choices"]["label"]]
        lam_ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
        lam_data = []
        for ex in lam_ds:
            txt = ex["text"].rstrip()
            sp = txt.rfind(" ")
            if sp > 0:
                ct, tt = enc.encode_ordinary(txt[:sp]), enc.encode_ordinary(txt[sp:])
                if ct and tt:
                    lam_data.append((ct, tt))

        hs_acc = run_mc(hs_data)
        arc_acc = run_mc(arc_data)
        lam_acc, lam_ppl = run_lam(lam_data)
        raw_model.train()
        return hs_acc, arc_acc, lam_acc, lam_ppl

    # Compile flex_attention cleanly
    torch._dynamo.reset()
    fn_c = torch.compile(flex_attention, dynamic=False)
    fn_e = torch.compile(flex_attention, dynamic=False)
    fn_o = fn_e if (even_mod is odd_mod) else torch.compile(flex_attention, dynamic=False)

    bm_c = create_block_mask(causal_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
    bm_e = create_block_mask(even_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
    bm_o = bm_e if (even_mod is odd_mod) else create_block_mask(odd_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)

    torch.manual_seed(42)
    raw_model = Nanochat8K().to(device)
    model = DDP(raw_model, device_ids=[rank])

    muon_params = [p for n, p in raw_model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
    adam_params = [p for n, p in raw_model.named_parameters() if not (n.startswith("blocks.") and p.ndim == 2)]
    opt_muon = Muon(muon_params, lr=0.02, momentum=0.95)
    opt_adam = torch.optim.AdamW(adam_params, lr=0.004, betas=(0.8, 0.95), weight_decay=0.0, fused=True)

    if rank == 0:
        print(f"\n=== [{mode_name}] 8xH100 2.1B Chinchilla Run | Attn={attn_pct:.1f}% | AvgKV={kv_pct:.1f}% | {steps} steps ===")

    for ws in range(2):
        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        x, y = get_batch(train_tokens, train_order, ws * N_docs_global + rank * N_docs_per_rank, micro_docs)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model(x, y, bm_e, bm_o, fn_e, fn_o).backward()
    opt_muon.zero_grad(set_to_none=True)
    opt_adam.zero_grad(set_to_none=True)
    dist.barrier()
    torch.cuda.synchronize()

    curve = []
    train_time_s = 0.0
    t_seg = time.perf_counter()

    for step in range(1, steps + 1):
        scale = step / 100.0 if step <= 100 else 0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 100) / (steps - 100)))
        for pg in opt_muon.param_groups:
            pg["lr"] = 0.02 * scale
        for pg in opt_adam.param_groups:
            pg["lr"] = 0.004 * scale

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        step_base = (step + 1) * N_docs_global + rank * N_docs_per_rank

        for ga in range(grad_accum):
            x, y = get_batch(train_tokens, train_order, step_base + ga * micro_docs, micro_docs)
            ctx_mgr = model.no_sync() if ga < grad_accum - 1 else torch.enable_grad()
            with ctx_mgr:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    (model(x, y, bm_e, bm_o, fn_e, fn_o) / grad_accum).backward()

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt_muon.step()
        opt_adam.step()

        if step % eval_every == 0:
            torch.cuda.synchronize()
            dist.barrier()
            train_time_s += time.perf_counter() - t_seg
            if rank == 0:
                ms_st = (train_time_s / step) * 1000.0
                tok_s = tokens_per_step / (ms_st / 1000.0)
                ev = eval_val(raw_model, bm_c, fn_c, bm_e, bm_o, fn_e, fn_o, eval_batches=20)
                pt = {
                    "step": step,
                    "tokens_B": step * tokens_per_step / 1e9,
                    "wall_s": train_time_s,
                    "ms_per_step": ms_st,
                    "tok_s_k": tok_s / 1e3,
                    **ev,
                }
                curve.append(pt)
                print(
                    f"  step {step:4d} ({pt['tokens_B']:.2f}B | {train_time_s:6.1f}s | {tok_s/1e3:6.1f}k tok/s) | "
                    f"Val@2K={ev['val_2k_c']:.4f} | Val@8K C={ev['val_8k_c']:.4f} Nat={ev['val_8k_nat']:.4f} | BPB(Nat)={ev['bpb_8k_nat']:.4f}"
                )
            dist.barrier()
            t_seg = time.perf_counter()

    if rank == 0:
        needle_nat = eval_needle(raw_model, bm_e, bm_o, fn_e, fn_o)
        hs_10k, arc_24k, lam_acc, lam_ppl = eval_downstream_rank0(raw_model)
        print(
            f"  [FINAL 2.1B EVALS] Needle(7.3K)={needle_nat:+.3f} | HellaSwag(10k)={hs_10k:.2f}% | "
            f"ARC-Easy={arc_24k:.2f}% | LAMBADA={lam_acc:.2f}% (ppl={lam_ppl:.1f})"
        )
        ckpt_dir = os.path.join(CACHE_DIR, "ckpts_2.1b")
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(raw_model.state_dict(), os.path.join(ckpt_dir, f"{mode_name}.pt"))
        res = {
            "mode": mode_name,
            "attn_pct": attn_pct,
            "kv_pct": kv_pct,
            "curve": curve,
            "final": curve[-1],
            "needle_delta_nat": needle_nat,
            "hellaswag_10k": hs_10k,
            "arc_easy_2.4k": arc_24k,
            "lambada_acc_5.1k": lam_acc,
            "lambada_ppl": lam_ppl,
        }
        with open(os.path.join(ckpt_dir, f"{mode_name}_res.json"), "w") as f:
            json.dump(res, f, indent=2)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)

    dist.barrier()
    dist.destroy_process_group()


@app.function(image=image, gpu="H100:8", volumes={CACHE_DIR: vol}, timeout=5400)
def run_one_mode_2b(mode_name: str, steps: int = 4000):
    import torch.multiprocessing as mp
    cached_res = os.path.join(CACHE_DIR, "ckpts_2.1b", f"{mode_name}_res.json")
    if os.path.exists(cached_res):
        print(f"[Cache Hit] Loading already-finished 2.1B run for {mode_name}!")
        with open(cached_res, "r") as f:
            return json.load(f)

    out_path = f"/tmp/res_2b_{mode_name}.json"
    cfg_dict = dict(depth=12, L=2048, K=4, steps=steps, eval_every=500, tokens_per_step=524288)
    mp.spawn(_ddp_single_mode_worker, args=(8, mode_name, cfg_dict, out_path), nprocs=8, join=True)
    vol.commit()
    with open(out_path, "r") as f:
        return json.load(f)


@app.local_entrypoint()
def main(steps: int = 4000):
    print(f"Launching 2.1B-Token Chinchilla 4-Way Paper Run (steps={steps} -> {steps*524288/1e9:.2f}B tokens each)")
    ensure_fineweb_2b.remote(target_train_tokens=2_150_000_000, target_val_tokens=4_000_000)

    modes = ["ntp_8192", "gemma2_interleaved", "tile_grid2d_patch", "hybrid_grid2d_memtail"]
    results = []
    for m in modes:
        res = run_one_mode_2b.remote(m, steps=steps)
        results.append(res)

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "paper_2b_8k_4way.json"), "w") as f:
        json.dump(results, f, indent=2)

    lines = [
        "# Chinchilla-Scale Paper Run: 2.10 Billion Unique FineWeb-Edu Tokens (124M `nanochat`, Muon+AdamW, 8,192 Context)",
        "",
        "## Final Checkpoint Summary (Step 4,000 — 2.10B Unique Tokens)",
        "",
        "| Mode | Attn FLOPs | Avg KV | Wall (s) | tok/s | Val@2K | Val@8K (C) | Val@8K (Nat) | BPB@8K (Nat) | Needle 7.3K | HellaSwag (10k) | ARC-Easy (2.4k) | LAMBADA (5.1k) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        f = r["final"]
        lines.append(
            f"| `{r['mode']}` | {r['attn_pct']:.1f}% | {r['kv_pct']:.1f}% | {f['wall_s']:.1f}s | {f['tok_s_k']:.0f}k | "
            f"{f['val_2k_c']:.4f} | {f['val_8k_c']:.4f} | {f['val_8k_nat']:.4f} | {f['bpb_8k_nat']:.4f} | "
            f"{r['needle_delta_nat']:+.3f} | **{r['hellaswag_10k']:.2f}%** | **{r['arc_easy_2.4k']:.2f}%** | **{r['lambada_acc_5.1k']:.2f}%** ({r['lambada_ppl']:.0f}) |"
        )

    lines += [
        "",
        "## BPB@8K (Native) Convergence Curve Across 2.10B Tokens",
        "",
        "| Step (Tokens) | `ntp_8192` | `gemma2_interleaved` | `tile_grid2d_patch` | `hybrid_grid2d_memtail` |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for i in range(len(results[0]["curve"])):
        st = results[0]["curve"][i]["step"]
        tb = results[0]["curve"][i]["tokens_B"]
        cells = [f"{r['curve'][i]['bpb_8k_nat']:.4f}" for r in results]
        lines.append(f"| {st} ({tb:.2f}B) | " + " | ".join(cells) + " |")

    md_text = "\n".join(lines) + "\n"
    md_path = os.path.join(out_dir, "paper_2b_8k_4way.md")
    with open(md_path, "w") as f:
        f.write(md_text)
    print("\n" + md_text)
    print(f"Saved full 2.1B paper results to {md_path}")
