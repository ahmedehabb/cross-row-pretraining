"""
Stage 1 Gatekeeper Benchmark (8x H100, 629M Unique FineWeb-Edu Tokens, Muon + AdamW):
Uses the EXACT same cached 660M shard, seed, train_order, and hyperparameters as
`modal_8xh100_muon_showdown.py` to test 3 crucial new models head-to-head against
our already-completed `ntp_8192`, `tile_grid2d_patch`, and `mem_tail_M128`:

  1. swa_2048              : Sliding Window Attention (W=2048) — Mistral baseline (~43.8% Attn, 25% KV)
  2. gemma2_interleaved    : Interleaved SWA-2048 (odd) + Full Causal 8192 (even) — Gemma-2 baseline (~71.9% Attn, 62.5% KV)
  3. hybrid_grid2d_memtail : OUR HYBRID — mem_tail_M128 (odd) + tile_grid2d_patch (even) (~46.2% Attn, 64.8% KV)

Runs full 17,571-example zero-shot downstream eval (10k HellaSwag + 2.4k ARC-Easy + 5.1k LAMBADA)
+ 7.3K Needle Retrieval, saves checkpoints to `/cache/ckpts_630m/`, and builds a unified
6-way leaderboard in `./results/h100_8x_gatekeeper_6way.md`!
"""

import json
import math
import os
import time
import modal

app = modal.App("grid2d-8xh100-gatekeeper-swa")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "tiktoken", "datasets", "numpy")
)

vol = modal.Volume.from_name("grid2d-fineweb-cache", create_if_missing=True)
CACHE_DIR = "/cache"


def _ddp_gatekeeper_worker(rank: int, world_size: int, cfg_dict: dict, out_path: str):
    import numpy as np
    import tiktoken
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29502"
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

    N_docs_global = tokens_per_step // KL
    N_docs_per_rank = N_docs_global // world_size
    micro_docs = 2
    grad_accum = N_docs_per_rank // micro_docs

    if rank == 0:
        print(f"8x H100 Gatekeeper DDP Ready | {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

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
                lr, mu, wd = group["lr"], group["momentum"], group["weight_decay"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    buf = st["buf"]
                    buf.mul_(mu).add_(g)
                    update = zeropower_ns5(g.add(buf, alpha=mu))
                    if wd > 0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr)

    # --- Mask Mods ---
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

    class Nanochat8KHybrid(nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = nn.Embedding(vocab_size, n_embd)
            self.blocks = nn.ModuleList([Block() for _ in range(depth)])
            self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
            self.lm_head.weight = self.wte.weight
            for m in self.modules():
                if isinstance(m, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(m.weight, std=0.02)

        def forward(self, idx, targets, bm_even, bm_odd, attn_even, attn_odd, return_per_token=False):
            B, T = idx.shape
            cos, sin = build_rope(T, head_dim)
            x = rms_norm(self.wte(idx))
            for i, blk in enumerate(self.blocks):
                if i % 2 == 0:
                    x = blk(x, cos, sin, bm_even, attn_even)
                else:
                    x = blk(x, cos, sin, bm_odd, attn_odd)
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

    # EXACT same shuffled global order as modal_8xh100_muon_showdown.py!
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

    # Preload full downstream eval datasets on rank 0 once
    enc = tiktoken.get_encoding("gpt2")
    hs_data, arc_data, lam_data = None, None, None
    if rank == 0:
        from datasets import load_dataset
        hs_ds = load_dataset("Rowan/hellaswag", split="validation")
        hs_data = [(enc.encode_ordinary(ex["ctx"]), [enc.encode_ordinary(" " + e) for e in ex["endings"]], int(ex["label"])) for ex in hs_ds]
        arc_ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        arc_data = []
        for ex in arc_ds:
            if ex["answerKey"] in ex["choices"]["label"]:
                arc_data.append((enc.encode_ordinary(f"Question: {ex['question']}\nAnswer:"), [enc.encode_ordinary(" " + t) for t in ex["choices"]["text"]], ex["choices"]["label"].index(ex["answerKey"])))
        lam_ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
        lam_data = []
        for ex in lam_ds:
            txt = ex["text"].rstrip()
            sp = txt.rfind(" ")
            if sp > 0:
                ct, tt = enc.encode_ordinary(txt[:sp]), enc.encode_ordinary(txt[sp:])
                if ct and tt:
                    lam_data.append((ct, tt))

    @torch.no_grad()
    def eval_mc(raw_model, items, batch_items=32):
        raw_model.eval()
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
        raw_model.train()
        return correct / len(items) * 100.0

    @torch.no_grad()
    def eval_lambada(raw_model, items, batch_size=64):
        raw_model.eval()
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
        raw_model.train()
        return exact / len(items) * 100.0, math.exp(min(20.0, sum(nlls) / len(nlls)))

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

    # (name, even_mod, odd_mod, avg_attn_pct, avg_kv_pct)
    modes = [
        ("swa_2048",              swa_2048_mod,   swa_2048_mod, 43.8, 25.0),
        ("gemma2_interleaved",    causal_mod,     swa_2048_mod, 71.9, 62.5),
        ("hybrid_grid2d_memtail", tile_patch_mod, mem_tail_mod, 46.2, 64.8),
    ]

    all_results = []
    ckpt_dir = os.path.join(CACHE_DIR, "ckpts_630m")

    for name, even_mod, odd_mod, attn_pct, kv_pct in modes:
        dist.barrier()
        torch._dynamo.reset()
        fn_c = torch.compile(flex_attention, dynamic=False)
        fn_e = torch.compile(flex_attention, dynamic=False)
        fn_o = fn_e if (even_mod is odd_mod) else torch.compile(flex_attention, dynamic=False)

        bm_c = create_block_mask(causal_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
        bm_e = create_block_mask(even_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
        bm_o = bm_e if (even_mod is odd_mod) else create_block_mask(odd_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)

        torch.manual_seed(42)
        raw_model = Nanochat8KHybrid().to(device)
        model = DDP(raw_model, device_ids=[rank])

        muon_params = [p for n, p in raw_model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
        adam_params = [p for n, p in raw_model.named_parameters() if not (n.startswith("blocks.") and p.ndim == 2)]
        opt_muon = Muon(muon_params, lr=0.02, momentum=0.95)
        opt_adam = torch.optim.AdamW(adam_params, lr=0.004, betas=(0.8, 0.95), weight_decay=0.0, fused=True)

        if rank == 0:
            print(f"\n=== [{name}] 8xH100 Muon+AdamW | Attn={attn_pct:.1f}% | AvgKV={kv_pct:.1f}% | {steps} steps ===")

        # Warmup 2 steps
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
            scale = step / 50.0 if step <= 50 else 0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 50) / (steps - 50)))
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
                    pt = {"step": step, "wall_s": train_time_s, "ms_per_step": ms_st, "tok_s_k": tok_s / 1e3, **ev}
                    curve.append(pt)
                    print(
                        f"  step {step:4d} ({train_time_s:5.1f}s | {tok_s/1e3:6.1f}k tok/s) | "
                        f"Val@2K={ev['val_2k_c']:.4f} | Val@8K C={ev['val_8k_c']:.4f} Nat={ev['val_8k_nat']:.4f} | BPB(Nat)={ev['bpb_8k_nat']:.4f}"
                    )
                dist.barrier()
                t_seg = time.perf_counter()

        if rank == 0:
            needle_nat = eval_needle(raw_model, bm_e, bm_o, fn_e, fn_o)
            hs_10k = eval_mc(raw_model, hs_data)
            arc_24k = eval_mc(raw_model, arc_data)
            lam_acc, lam_ppl = eval_lambada(raw_model, lam_data)
            print(
                f"  [Full Evals] Needle(Nat)={needle_nat:+.3f} | HellaSwag(10k)={hs_10k:.2f}% | "
                f"ARC-Easy={arc_24k:.2f}% | LAMBADA={lam_acc:.2f}% (ppl={lam_ppl:.1f})"
            )
            torch.save(raw_model.state_dict(), os.path.join(ckpt_dir, f"{name}.pt"))
            all_results.append({
                "mode": name,
                "attn_pct": attn_pct,
                "kv_pct": kv_pct,
                "final": curve[-1],
                "curve": curve,
                "needle_delta_nat": needle_nat,
                "hellaswag_10k": hs_10k,
                "arc_easy_2.4k": arc_24k,
                "lambada_acc_5.1k": lam_acc,
                "lambada_ppl": lam_ppl,
            })

        dist.barrier()
        del model, raw_model, opt_muon, opt_adam
        torch.cuda.empty_cache()

    if rank == 0:
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2)
    dist.destroy_process_group()


@app.function(image=image, gpu="H100:8", volumes={CACHE_DIR: vol}, timeout=5400)
def run_gatekeeper():
    import torch.multiprocessing as mp
    out_path = "/tmp/gatekeeper_3new.json"
    cfg_dict = dict(depth=12, L=2048, K=4, steps=1200, eval_every=300, tokens_per_step=524288)
    mp.spawn(_ddp_gatekeeper_worker, args=(8, cfg_dict, out_path), nprocs=8, join=True)
    vol.commit()
    with open(out_path, "r") as f:
        return json.load(f)


@app.local_entrypoint()
def main():
    new_res = run_gatekeeper.remote()
    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "h100_8x_gatekeeper_3new.json"), "w") as f:
        json.dump(new_res, f, indent=2)

    # Merge with our previous 3 runs + their full 17.5k downstream evals into ONE unified 6-way leaderboard!
    with open(os.path.join(out_dir, "h100_8x_muon_630m.json")) as f:
        prev_train = {r["mode"]: r for r in json.load(f)}
    with open(os.path.join(out_dir, "eval_630m_full.json")) as f:
        prev_eval = {r["mode"]: r for r in json.load(f)}

    attn_map = {"ntp_8192": 100.0, "tile_grid2d_patch": 62.6, "mem_tail_M128": 29.7}
    unified = []
    for m in ["ntp_8192", "swa_2048", "gemma2_interleaved", "tile_grid2d_patch", "mem_tail_M128", "hybrid_grid2d_memtail"]:
        if m in prev_train:
            t, e = prev_train[m], prev_eval[m]
            unified.append({
                "mode": m,
                "attn_pct": attn_map[m],
                "kv_pct": t["peak_kv_pct"],
                "wall_s": t["final"]["wall_s"],
                "tok_s_k": t["final"]["tok_s_k"],
                "val_2k": t["final"]["val_2k_c"],
                "val_8k_nat": t["final"]["val_8k_nat"],
                "bpb_8k_nat": t["final"]["bpb_8k_nat"],
                "needle_nat": t["needle_delta_nat"],
                "hs_10k": e["hellaswag_10k"],
                "arc_24k": e["arc_easy_2.4k"],
                "lam_acc": e["lambada_acc_5.1k"],
                "lam_ppl": e["lambada_ppl"],
            })
        else:
            r = next(x for x in new_res if x["mode"] == m)
            unified.append({
                "mode": m,
                "attn_pct": r["attn_pct"],
                "kv_pct": r["kv_pct"],
                "wall_s": r["final"]["wall_s"],
                "tok_s_k": r["final"]["tok_s_k"],
                "val_2k": r["final"]["val_2k_c"],
                "val_8k_nat": r["final"]["val_8k_nat"],
                "bpb_8k_nat": r["final"]["bpb_8k_nat"],
                "needle_nat": r["needle_delta_nat"],
                "hs_10k": r["hellaswag_10k"],
                "arc_24k": r["arc_easy_2.4k"],
                "lam_acc": r["lambada_acc_5.1k"],
                "lam_ppl": r["lambada_ppl"],
            })

    lines = [
        "# 6-Way 8× H100 Gatekeeper Leaderboard (124M `nanochat`, Muon+AdamW, 629M FineWeb-Edu Tokens, 8,192 Context)",
        "",
        "| Mode | Attn FLOPs | Avg KV | Wall (s) | tok/s | Val@2K | Val@8K (Nat) | BPB@8K | Needle 7.3K | HellaSwag (10k) | ARC-Easy (2.4k) | LAMBADA (5.1k) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for u in unified:
        lines.append(
            f"| `{u['mode']}` | {u['attn_pct']:.1f}% | {u['kv_pct']:.1f}% | {u['wall_s']:.1f}s | {u['tok_s_k']:.0f}k | "
            f"{u['val_2k']:.4f} | {u['val_8k_nat']:.4f} | {u['bpb_8k_nat']:.4f} | {u['needle_nat']:+.3f} | "
            f"{u['hs_10k']:.2f}% | {u['arc_24k']:.2f}% | {u['lam_acc']:.2f}% ({u['lam_ppl']:.0f}) |"
        )

    md_text = "\n".join(lines) + "\n"
    md_path = os.path.join(out_dir, "h100_8x_gatekeeper_6way.md")
    with open(md_path, "w") as f:
        f.write(md_text)
    with open(os.path.join(out_dir, "h100_8x_gatekeeper_6way.json"), "w") as f:
        json.dump(unified, f, indent=2)
    print("\n" + md_text)
    print(f"Saved unified 6-way leaderboard to {md_path}")
