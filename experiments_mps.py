"""
Local MPS Research Suite to nail the Grid2D scaling recipe before H100/Modal:

Experiment 1: K=4 (L=64 -> 4L=256, 37.5% attn FLOP savings) + FIM weight sweep
  - Modes: ntp_L, grid2d (fim=0.0), grid2d (fim=0.05), grid2d (fim=0.15), ntp_4L
  - Cosine LR schedule, 800 steps, exact same tokens/step (N_docs=16 -> 4,096 tok/step)
  - Evaluates Val@L, Val@2L(Causal), Val@4L(Causal), Val@4L(Grid2D), Val FIM Acc
  - Measures ACTUAL cross-row attention mass (does Row r>=1 genuinely attend to Row r'<r?)

Experiment 2: Synthetic Cross-Row Associative Recall Probe (Distance > L)
  - Key-value pairs placed in Row 0[0..l], queried in Row 1[l] (distance >= L!)
  - ntp_L is mathematically blind (random chance); tests if grid2d actually retrieves across rows!
"""

import math
import os
import time
import torch
import torch.nn.functional as F

from model import GPTConfig, Grid2DGPT, analyze_flops_and_kv, build_grid2d_mask, build_rope_cache, apply_rope
from data import load_tiny_shakespeare, FairStreamSampler


@torch.no_grad()
def measure_cross_row_attn(model: Grid2DGPT, x: torch.Tensor) -> float:
    """Returns average fraction of attention weight that rows r>=1 place on earlier rows r'<r."""
    model.eval()
    cfg = model.cfg
    B, T = x.shape
    K, L = cfg.K, cfg.L
    device = x.device
    cos, sin = build_rope_cache(T, cfg.n_embd // cfg.n_head, cfg.rope_theta, device=device)
    mask = build_grid2d_mask(K, L, device=device)
    float_mask = torch.zeros((T, T), dtype=torch.float32, device=device).masked_fill(~mask, float("-inf"))

    rows = torch.arange(T, device=device) // L
    # Cross-row indicator: query row > key row
    is_cross = (rows.unsqueeze(1) > rows.unsqueeze(0)).float()  # (T, T)
    q_mask = (rows >= 1).float()  # only average over queries in rows r >= 1

    h = model.wte(x)
    cross_fracs = []
    for blk in model.blocks:
        hn = blk.ln1(h)
        qkv = blk.attn.c_attn(hn)
        q, k, v = qkv.split(cfg.n_embd, dim=-1)
        q = q.view(B, T, cfg.n_head, -1).transpose(1, 2)
        k = k.view(B, T, cfg.n_head, -1).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1]) + float_mask
        probs = F.softmax(scores, dim=-1)  # (B, H, T, T)
        # Sum of attention weight going to earlier rows per query token
        cross_sum = (probs * is_cross).sum(dim=-1)  # (B, H, T)
        avg_cross = (cross_sum * q_mask).sum() / (B * cfg.n_head * q_mask.sum())
        cross_fracs.append(avg_cross.item())

        # Advance h through block
        h = blk(h, cos, sin, mask)

    model.train()
    return sum(cross_fracs) / len(cross_fracs)


@torch.no_grad()
def eval_multi_horizon(model: Grid2DGPT, val_data: torch.Tensor, cfg: GPTConfig, N_docs: int, device: torch.device, eval_steps: int = 20):
    model.eval()
    # Samplers at L, 2L, and 4L (K*L)
    s_KL = FairStreamSampler(val_data, N_docs=N_docs, K=cfg.K, L=cfg.L, seed=9999)
    s_2L = FairStreamSampler(val_data, N_docs=N_docs * 2, K=2, L=cfg.L, seed=8888)

    res = {"L": [], "2L_c": [], "4L_c": [], "4L_g": [], "fim_acc": []}
    for step in range(eval_steps):
        # Val @ L (causal)
        xL, yL = s_KL.get_batch(step, "ntp_L", device)
        lL, _ = model(xL, yL, mask_type="causal", compute_fim=False)
        res["L"].append(lL.item())

        # Val @ 2L (causal)
        x2, y2 = s_2L.get_batch(step, "ntp_2L", device)
        l2, _ = model(x2, y2, mask_type="causal", compute_fim=False)
        res["2L_c"].append(l2.item())

        # Val @ 4L (causal & grid2d)
        x4, y4 = s_KL.get_batch(step, "ntp_2L", device)
        l4c, _ = model(x4, y4, mask_type="causal", compute_fim=False)
        res["4L_c"].append(l4c.item())

        _, mg = model(x4, y4, mask_type="grid2d", compute_fim=(model.fim_proj is not None))
        res["4L_g"].append(mg["ntp_loss"])
        if "fim_acc" in mg:
            res["fim_acc"].append(mg["fim_acc"])

    x_probe, _ = s_KL.get_batch(0, "ntp_2L", device)
    cross_attn = measure_cross_row_attn(model, x_probe)
    model.train()

    return {
        "val_L": sum(res["L"]) / len(res["L"]),
        "val_2L_c": sum(res["2L_c"]) / len(res["2L_c"]),
        "val_4L_c": sum(res["4L_c"]) / len(res["4L_c"]),
        "val_4L_g": sum(res["4L_g"]) / len(res["4L_g"]),
        "fim_acc": sum(res["fim_acc"]) / len(res["fim_acc"]) if res["fim_acc"] else float("nan"),
        "cross_attn": cross_attn,
    }


def run_exp1_k4_and_fim_sweep(device: torch.device):
    print("\n" + "#" * 100)
    print("EXPERIMENT 1: K=4 LONG-HORIZON SCALING (L=64 -> 4L=256) + FIM WEIGHT SWEEP (Cosine LR, 800 steps)")
    print("#" * 100)

    data_dir = os.path.join(os.path.dirname(__file__), "data_cache")
    train_data, val_data, vocab_size = load_tiny_shakespeare(data_dir)

    N_docs = 16  # 16 * 4 * 64 = 4,096 tokens/step across ALL runs!
    steps = 800
    base_lr = 1.5e-3

    runs = [
        ("ntp_L",          "ntp_L",          0.0),
        ("grid2d (f=0.0)", "grid2d_ntp",     0.0),
        ("grid2d (f=0.05)","grid2d_ntp_fim", 0.05),
        ("grid2d (f=0.15)","grid2d_ntp_fim", 0.15),
        ("ntp_4L",         "ntp_2L",         0.0),  # ntp_2L mode uses full K*L = 4L causal mask
    ]

    summary = []
    for label, mode, fim_w in runs:
        cfg = GPTConfig(vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=128, L=64, K=4, fim_weight=fim_w)
        torch.manual_seed(42)
        use_fim = (mode == "grid2d_ntp_fim")
        model = Grid2DGPT(cfg, use_fim_head=use_fim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)

        train_sampler = FairStreamSampler(train_data, N_docs=N_docs, K=cfg.K, L=cfg.L, seed=100)
        mask_type = "grid2d" if mode.startswith("grid2d") else "causal"
        stats = analyze_flops_and_kv(cfg, mode, N_docs)

        # Warmup
        x0, y0 = train_sampler.get_batch(0, mode, device)
        l0, _ = model(x0, y0, mask_type=mask_type, compute_fim=use_fim)
        l0.backward()
        opt.zero_grad()
        if device.type == "mps":
            torch.mps.synchronize()

        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            # Cosine decay with 50-step linear warmup
            if step <= 50:
                lr = base_lr * step / 50.0
            else:
                prog = (step - 50) / (steps - 50)
                lr = base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            x, y = train_sampler.get_batch(step, mode, device)
            opt.zero_grad(set_to_none=True)
            loss, _ = model(x, y, mask_type=mask_type, compute_fim=use_fim)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if device.type == "mps":
            torch.mps.synchronize()
        ms_step = (time.perf_counter() - t0) / steps * 1000.0
        ev = eval_multi_horizon(model, val_data, cfg, N_docs=N_docs, device=device, eval_steps=20)
        summary.append((label, stats, ms_step, ev))
        print(f"Done {label:<16} | ms/st={ms_step:5.1f} | Val@L={ev['val_L']:.4f} | Val@4L(C)={ev['val_4L_c']:.4f} | CrossAttn={ev['cross_attn']*100:4.1f}%")

    print("\n" + "=" * 124)
    header = (
        f"{'Run':<16} | {'AttnFLOP(M)':>11} | {'ms/st':>5} | {'Val@L':>7} | {'Val@2L(C)':>9} | "
        f"{'Val@4L(C)':>9} | {'Val@4L(G)':>9} | {'CrossAttn':>9} | {'FIM Acc':>7}"
    )
    print(header)
    print("-" * len(header))
    for label, stats, ms_step, ev in summary:
        fim_s = f"{ev['fim_acc']*100:6.1f}%" if ev["fim_acc"] == ev["fim_acc"] else "    n/a"
        print(
            f"{label:<16} | {stats['attn_flops_M']:11.1f} | {ms_step:5.1f} | {ev['val_L']:7.4f} | "
            f"{ev['val_2L_c']:9.4f} | {ev['val_4L_c']:9.4f} | {ev['val_4L_g']:9.4f} | "
            f"{ev['cross_attn']*100:8.1f}% | {fim_s}"
        )


def make_cross_row_recall_batch(batch_size: int, L: int, vocab_size: int, seed: int, device: torch.device):
    """
    Synthetic associative recall across rows (distance >= L!):
      - Vocab: 0 = PAD/NOISE, 1 = SEP, 2..17 = KEYS (16 keys), 18..33 = VALUES (16 values)
      - Row 0: 4 random (KEY, VALUE) pairs placed in early positions [0..L//2], rest noise.
      - Row 1: at positions >= L//2, query one of those exact KEYS -> target is its VALUE from Row 0!
      - Because query col >= key col, Grid2D (r'<=r & c'<=c) CAN see the pair in Row 0!
      - ntp_L CANNOT see Row 0 -> mathematically capped at 1/16 = 6.25% accuracy!
    """
    g = torch.Generator()
    g.manual_seed(seed)
    seq = torch.randint(34, vocab_size, (batch_size, 2 * L), generator=g)  # background noise tokens
    query_positions = []

    for b in range(batch_size):
        # Pick 4 distinct keys and 4 random values
        keys = torch.randperm(16, generator=g)[:4] + 2
        vals = torch.randint(0, 16, (4,), generator=g) + 18
        # Place pairs in Row 0 at cols 2, 6, 10, 14 (all < L//2 = 16)
        for i in range(4):
            pos = 2 + i * 4
            seq[b, pos] = keys[i]
            seq[b, pos + 1] = vals[i]

        # Query a random one of the 4 keys in Row 1 at col q_col in [L//2, L-3]
        q_idx = int(torch.randint(0, 4, (1,), generator=g).item())
        q_col = int(torch.randint(L // 2, L - 2, (1,), generator=g).item())
        seq[b, L + q_col] = keys[q_idx]
        seq[b, L + q_col + 1] = vals[q_idx]
        query_positions.append(L + q_col)

    x = seq[:, :-1]
    y = seq[:, 1:]
    # Pad to 2*L by appending one noise token to y (only query_positions matter for accuracy)
    x_full = seq.clone()
    y_full = torch.roll(seq, shifts=-1, dims=1)
    q_pos = torch.tensor(query_positions, dtype=torch.long)
    return x_full.to(device), y_full.to(device), q_pos.to(device)


def run_exp2_cross_row_recall(device: torch.device):
    print("\n" + "#" * 100)
    print("EXPERIMENT 2: SYNTHETIC CROSS-ROW ASSOCIATIVE RECALL (Key-Value in Row 0, Query in Row 1, Distance > L)")
    print("#" * 100)

    L = 32
    K = 2
    vocab_size = 64
    cfg = GPTConfig(vocab_size=vocab_size, n_layer=3, n_head=4, n_embd=128, L=L, K=K, fim_weight=0.05)

    for label, mode in [("ntp_L (blind)", "ntp_L"), ("grid2d_ntp", "grid2d_ntp"), ("grid2d_ntp_fim", "grid2d_ntp_fim"), ("ntp_2L (oracle)", "ntp_2L")]:
        torch.manual_seed(42)
        use_fim = (mode == "grid2d_ntp_fim")
        model = Grid2DGPT(cfg, use_fim_head=use_fim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
        mask_type = "grid2d" if mode.startswith("grid2d") else "causal"

        for step in range(1, 301):
            x, y, q_pos = make_cross_row_recall_batch(32, L, vocab_size, seed=step, device=device)
            if mode == "ntp_L":
                x_in, y_in = x.view(64, L), y.view(64, L)
            else:
                x_in, y_in = x, y
            opt.zero_grad(set_to_none=True)
            loss, _ = model(x_in, y_in, mask_type=mask_type, compute_fim=use_fim)
            loss.backward()
            opt.step()

        # Evaluate exact recall accuracy at the query positions on 10 unseen batches
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for es in range(10):
                x, y, q_pos = make_cross_row_recall_batch(32, L, vocab_size, seed=10000 + es, device=device)
                if mode == "ntp_L":
                    logits, _ = model(x.view(64, L), mask_type="causal")
                    logits = logits.view(32, 2 * L, -1)
                else:
                    logits, _ = model(x, mask_type=mask_type)
                preds = logits[torch.arange(32, device=device), q_pos].argmax(dim=-1)
                truth = y[torch.arange(32, device=device), q_pos]
                correct += (preds == truth).sum().item()
                total += 32
        print(f"  {label:<18} | Cross-Row Recall Acc = {correct/total*100:5.1f}%  (random chance = 6.2%)")


if __name__ == "__main__":
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running MPS Research Suite on: {dev}")
    run_exp1_k4_and_fim_sweep(dev)
    run_exp2_cross_row_recall(dev)
