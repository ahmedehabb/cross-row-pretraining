"""
Run 3 (Crowning 16,384-Context Showdown on 8x H100, ~$8-10 total):
Tests scaling to 16,384 context (L=4096, K=4) on our already-cached 2.15B FineWeb-Edu shard:
  1. ntp_16384             : Full causal 16K (100% Attn FLOPs, 100% KV)
  2. gemma2_interleaved_16k: SWA-4096 (odd) + Full Causal 16K (even) (71.9% Attn, 62.5% KV)
  3. hybrid_grid2d_16k     : mem_tail_M128 (odd) + tile_grid2d_patch (even) (44.5% Attn, 63.7% KV)

600 steps x 524,288 tok/step = 314.6M unique tokens (~15 min total on 8x H100).
Measures:
  - REAL 16K H100 wall-clock speedup (tok/s & s/run)
  - Val@4K, Val@16K (Native), BPB@16K
  - 14.5K-Token Needle-in-a-Haystack Retrieval (Delta-NLL across 16 needles!)

Auto-saves to ./results/paper_16k_3way.md and .json.
"""

import json
import math
import os
import time
import modal

app = modal.App("grid2d-paper-16k-8xh100")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "tiktoken", "datasets", "numpy")
)

vol = modal.Volume.from_name("grid2d-fineweb-cache", create_if_missing=True)
CACHE_DIR = "/cache"


def _ddp_16k_worker(rank: int, world_size: int, cfg_dict: dict, out_path: str):
    import numpy as np
    import tiktoken
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29512"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.set_float32_matmul_precision("high")

    depth, L, K, steps, tokens_per_step = cfg_dict["depth"], cfg_dict["L"], cfg_dict["K"], cfg_dict["steps"], cfg_dict["tokens_per_step"]
    KL = K * L  # 16384 (L=4096, K=4)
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

    N_docs_global = tokens_per_step // KL      # 32 seqs of 16,384
    N_docs_per_rank = N_docs_global // world_size  # 4 seqs/GPU
    micro_docs = 1                             # 1 seq (16,384 tok) per microbatch -> ~27GB VRAM!
    grad_accum = N_docs_per_rank // micro_docs # 4 grad_accum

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

    def swa_4096_mod(b, h, q, kv):
        return (q >= kv) & ((q - kv) < 4096)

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

    def build_rope(T, hd, theta=500000.0):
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

    class Nanochat16K(nn.Module):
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
    ]

    @torch.no_grad()
    def eval_16k(raw_model, bm_e, bm_o, fn_e, fn_o):
        raw_model.eval()
        v4k, v16k = [], []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for b in range(24):
                x, y = get_batch(val_tokens, val_order, b, 1)
                pt = raw_model(x, y, bm_e, bm_o, fn_e, fn_o, return_per_token=True).view(1, K, L)
                v4k.append(pt[:, 0, :].mean().item())
                v16k.append(pt.mean().item())

            # 14.5K Needle Retrieval (Row 0 col 300 -> Row 3 col 2500, distance = 14,488 tokens!)
            deltas = []
            for i, (p_s, a_s) in enumerate(needles):
                p_t, a_t = enc.encode_ordinary(p_s), enc.encode_ordinary(a_s)
                full = p_t + a_t
                x_base, _ = get_batch(val_tokens, val_order, i, 1)
                q_s, n_s = 3 * L + 2500, 300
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
        avg = lambda z: sum(z) / len(z)
        v16 = avg(v16k)
        return {
            "val_4k": avg(v4k),
            "val_16k_nat": v16,
            "bpb_16k_nat": v16 / (math.log(2) * bytes_per_tok),
            "needle_14k": avg(deltas),
        }

    modes = [
        ("ntp_16384",              causal_mod,     causal_mod,   100.0, 100.0),
        ("gemma2_interleaved_16k", causal_mod,     swa_4096_mod,  71.9,  62.5),
        ("hybrid_grid2d_16k",      tile_patch_mod, mem_tail_mod,  44.5,  63.7),
    ]

    results = []
    for name, even_mod, odd_mod, attn_pct, kv_pct in modes:
        dist.barrier()
        torch._dynamo.reset()
        fn_e = torch.compile(flex_attention, dynamic=False)
        fn_o = fn_e if (even_mod is odd_mod) else torch.compile(flex_attention, dynamic=False)
        bm_e = create_block_mask(even_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)
        bm_o = bm_e if (even_mod is odd_mod) else create_block_mask(odd_mod, B=None, H=None, Q_LEN=KL, KV_LEN=KL, device=device)

        torch.manual_seed(42)
        raw_model = Nanochat16K().to(device)
        model = DDP(raw_model, device_ids=[rank])

        muon_params = [p for n, p in raw_model.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
        adam_params = [p for n, p in raw_model.named_parameters() if not (n.startswith("blocks.") and p.ndim == 2)]
        opt_muon = Muon(muon_params, lr=0.02, momentum=0.95)
        opt_adam = torch.optim.AdamW(adam_params, lr=0.004, betas=(0.8, 0.95), weight_decay=0.0, fused=True)

        if rank == 0:
            print(f"\n=== [{name}] 8xH100 16,384 Context | Attn={attn_pct:.1f}% | AvgKV={kv_pct:.1f}% | {steps} steps ===")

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

        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            scale = step / 40.0 if step <= 40 else 0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 40) / (steps - 40)))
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

        torch.cuda.synchronize()
        dist.barrier()
        wall_s = time.perf_counter() - t0

        if rank == 0:
            ev = eval_16k(raw_model, bm_e, bm_o, fn_e, fn_o)
            tok_s = (steps * tokens_per_step) / wall_s
            print(
                f"  Done [{name}] | wall={wall_s:.1f}s ({tok_s/1e3:.0f}k tok/s) | "
                f"Val@4K={ev['val_4k']:.4f} | Val@16K(Nat)={ev['val_16k_nat']:.4f} (BPB={ev['bpb_16k_nat']:.4f}) | Needle14.5K={ev['needle_14k']:+.3f}"
            )
            results.append({"mode": name, "attn_pct": attn_pct, "kv_pct": kv_pct, "wall_s": wall_s, "tok_s_k": tok_s / 1e3, **ev})

        dist.barrier()
        del model, raw_model, opt_muon, opt_adam
        torch.cuda.empty_cache()

    if rank == 0:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
    dist.destroy_process_group()


@app.function(image=image, gpu="H100:8", volumes={CACHE_DIR: vol}, timeout=2400)
def run_16k_crown(steps: int = 600):
    import torch.multiprocessing as mp
    out_path = "/tmp/res_16k_crown.json"
    cfg_dict = dict(depth=12, L=4096, K=4, steps=steps, tokens_per_step=524288)
    mp.spawn(_ddp_16k_worker, args=(8, cfg_dict, out_path), nprocs=8, join=True)
    with open(out_path, "r") as f:
        return json.load(f)


@app.local_entrypoint()
def main(steps: int = 600):
    results = run_16k_crown.remote(steps=steps)
    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "paper_16k_3way.json"), "w") as f:
        json.dump(results, f, indent=2)

    base_wall = results[0]["wall_s"]
    lines = [
        "# Run 3: 16,384-Context Showdown (124M `nanochat`, Muon+AdamW, 315M Unique FineWeb-Edu Tokens, 8× H100)",
        "",
        "| Mode | Attn FLOPs | Avg KV | Wall (s) | Speedup | tok/s | Val@4K | Val@16K (Nat) | BPB@16K | Needle 14.5K |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        sp = base_wall / r["wall_s"]
        lines.append(
            f"| `{r['mode']}` | {r['attn_pct']:.1f}% | {r['kv_pct']:.1f}% | {r['wall_s']:.1f}s | **{sp:.2f}×** | "
            f"{r['tok_s_k']:.0f}k | {r['val_4k']:.4f} | **{r['val_16k_nat']:.4f}** | **{r['bpb_16k_nat']:.4f}** | {r['needle_14k']:+.3f} |"
        )
    md_text = "\n".join(lines) + "\n"
    md_path = os.path.join(out_dir, "paper_16k_3way.md")
    with open(md_path, "w") as f:
        f.write(md_text)
    print("\n" + md_text)
    print(f"Saved to {md_path}")
