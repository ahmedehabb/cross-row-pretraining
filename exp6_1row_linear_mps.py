"""
Experiment 6 (Local MPS): Testing Linear O(K * L^2) 1-Row-Back Grid2D (r' in {r-1, r})
vs All-Past-Rows Grid2D (r' <= r) vs Mem-Tail vs Full Causal at K=4 (256) AND K=8 (512)!

Strict 1-epoch SHUFFLED Wikipedia (text8), exact same 4,096 tokens/step across all variants:
  1. ntp_KL              : Full causal K*L (100% Attn FLOPs, 100% Peak KV)
  2. patched_grid2d_all  : All past rows (r' <= r) + W=16 seam patch
  3. grid2d_1row         : ONLY 1 row back (r-1 <= r' <= r, c' <= c) — O(K*L^2) linear, 2/K Peak KV!
  4. patched_grid2d_1row : 1 row back + W=16 seam patch — O(K*L^2) linear, 2/K Peak KV, zero seam!
  5. mem_tail_M8         : Last M=8 tokens of ALL past rows

Auto-saves to ./results/exp6_1row_linear_mps.md and .json.
"""

import json
import math
import os
import time
import torch
import torch.nn.functional as F

from model import GPTConfig, build_causal_mask
from exp2_one_epoch_and_recall import load_text8
from exp4_variants_mps import VariantGPT, build_patched_grid2d_mask, build_mem_tail_mask
from exp5_audit_5m_mps import ShuffledOneEpochLoader


def build_grid2d_1row_mask(K: int, L: int, window: int = 0, device=None) -> torch.Tensor:
    """
    Linear-in-K 2D mask: Row r attends ONLY to Row r (c' <= c) and Row r-1 (c' <= c),
    optionally unioned with a local causal window of width `window` across the row seam.
    Peak KV memory at inference = 2*L (only current + 1 previous row!).
    """
    T = K * L
    idx = torch.arange(T, device=device)
    rows = idx // L
    cols = idx % L
    r_q, r_k = rows.unsqueeze(1), rows.unsqueeze(0)
    c_q, c_k = cols.unsqueeze(1), cols.unsqueeze(0)

    mask = (r_k >= r_q - 1) & (r_k <= r_q) & (c_k <= c_q)
    if window > 0:
        q_i, k_j = idx.unsqueeze(1), idx.unsqueeze(0)
        local = (k_j <= q_i) & ((q_i - k_j) < window)
        mask = mask | local
    return mask


@torch.no_grad()
def eval_1row(model, val_data, cfg, N_docs, native_mask, device, eval_steps=20):
    model.eval()
    K, L = cfg.K, cfg.L
    loader = ShuffledOneEpochLoader(val_data, N_docs=N_docs, K=K, L=L, seed=9999)
    m_KL = build_causal_mask(K * L, device)

    v_c, v_n, seam_n, r0_n, rlast_n, rlast_c = ([] for _ in range(6))
    for s in range(eval_steps):
        x, y = loader.get_batch(s, device)
        lc = model(x, None, m_KL)
        pt_c = F.cross_entropy(lc.view(-1, lc.size(-1)), y.view(-1), reduction="none").view(-1, K, L)
        v_c.append(pt_c.mean().item())
        rlast_c.append(pt_c[:, K - 1, :].mean().item())

        ln = model(x, None, native_mask)
        pt_n = F.cross_entropy(ln.view(-1, ln.size(-1)), y.view(-1), reduction="none").view(-1, K, L)
        v_n.append(pt_n.mean().item())
        seam_n.append(pt_n[:, 1:, :8].mean().item())
        r0_n.append(pt_n[:, 0, :].mean().item())
        rlast_n.append(pt_n[:, K - 1, :].mean().item())

    model.train()
    avg = lambda z: sum(z) / len(z)
    return {
        "val_KL_c": avg(v_c),
        "val_KL_nat": avg(v_n),
        "seam_nat": avg(seam_n),
        "row0_nat": avg(r0_n),
        "rowLast_nat": avg(rlast_n),
        "rowLast_c": avg(rlast_c),
    }


def run_for_K(K: int, L: int, train_data, val_data, vocab_size: int, device: torch.device):
    KL = K * L
    N_docs = 4096 // KL  # always 4,096 tokens/step!
    steps = 800          # 3.28M unique shuffled tokens
    base_lr = 1.5e-3
    full_pairs = KL * (KL + 1) / 2.0

    # Verify strict causality
    m_full = build_causal_mask(KL, device)
    variant_defs = [
        ("ntp_KL",              m_full,                                            100.0),
        ("patched_grid2d_all",  build_patched_grid2d_mask(K, L, 16, device),       100.0),
        ("grid2d_1row",         build_grid2d_1row_mask(K, L, 0, device),           (2.0 / K) * 100.0),
        ("patched_grid2d_1row", build_grid2d_1row_mask(K, L, 16, device),          (2.0 / K) * 100.0),
        ("mem_tail_M8",         build_mem_tail_mask(K, L, 8, device),              (((K - 1) * 8 + L) / KL) * 100.0),
    ]
    for name, m, _ in variant_defs:
        assert (m & ~m_full).sum().item() == 0, f"Causality leak in {name}"

    print(f"\n=== K={K}, L={L} -> KL={KL} (N_docs={N_docs}, 4,096 tok/step, 800 steps) ===")
    rows = []
    for name, mask, kv_pct in variant_defs:
        cfg = GPTConfig(vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=128, L=L, K=K)
        torch.manual_seed(42)
        model = VariantGPT(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
        loader = ShuffledOneEpochLoader(train_data, N_docs=N_docs, K=K, L=L, seed=42)
        attn_pct = (mask.float().sum().item() / full_pairs) * 100.0

        # Warmup
        x0, y0 = loader.get_batch(0, device)
        model(x0, y0, mask).backward()
        opt.zero_grad()
        if device.type == "mps":
            torch.mps.synchronize()

        recent = []
        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            lr = base_lr * step / 50.0 if step <= 50 else base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 50) / (steps - 50))))
            for pg in opt.param_groups:
                pg["lr"] = lr
            x, y = loader.get_batch(step, device)
            opt.zero_grad(set_to_none=True)
            loss = model(x, y, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step > steps - 50:
                recent.append(loss.item())

        if device.type == "mps":
            torch.mps.synchronize()
        ms_st = (time.perf_counter() - t0) / steps * 1000.0
        ev = eval_1row(model, val_data, cfg, N_docs, mask, device, eval_steps=20)
        row = {
            "K": K,
            "KL": KL,
            "variant": name,
            "attn_flops_pct": attn_pct,
            "peak_kv_pct": kv_pct,
            "ms_per_step": ms_st,
            "train_ntp": sum(recent) / len(recent),
            **ev,
        }
        rows.append(row)
        print(
            f"  {name:<20} | Attn={attn_pct:5.1f}% | KV={kv_pct:5.1f}% | "
            f"Val@{KL}(C)={ev['val_KL_c']:.4f} | Val@{KL}(Nat)={ev['val_KL_nat']:.4f} | "
            f"Seam(Nat)={ev['seam_nat']:.4f} | Row0->Last(Nat)={ev['row0_nat']:.4f}->{ev['rowLast_nat']:.4f}"
        )
    return rows


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running Experiment 6 (Linear 1-Row-Back Grid2D at K=4 & K=8) on: {device}")
    data_dir = os.path.join(os.path.dirname(__file__), "data_cache")
    train_data, val_data, vocab_size = load_text8(data_dir)

    all_rows = []
    all_rows.extend(run_for_K(4, 64, train_data, val_data, vocab_size, device))
    all_rows.extend(run_for_K(8, 64, train_data, val_data, vocab_size, device))

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "exp6_1row_linear_mps.json"), "w") as f:
        json.dump(all_rows, f, indent=2)

    lines = [
        "# Experiment 6: Linear $O(K L^2)$ 1-Row-Back Grid2D (`K=4 -> 256` & `K=8 -> 512`, Shuffled 1-Epoch `text8`)",
        "",
        "| `K` (`KL`) | Variant | Attn FLOPs | Peak KV | ms/st | Train | Val@KL (C) | Val@KL (Nat) | Seam (Nat) | Row0→Last (Nat) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in all_rows:
        lines.append(
            f"| K={r['K']} ({r['KL']}) | `{r['variant']}` | {r['attn_flops_pct']:.1f}% | {r['peak_kv_pct']:.1f}% | "
            f"{r['ms_per_step']:.1f} | {r['train_ntp']:.4f} | {r['val_KL_c']:.4f} | {r['val_KL_nat']:.4f} | "
            f"{r['seam_nat']:.4f} | {r['row0_nat']:.4f}→{r['rowLast_nat']:.4f} |"
        )
    md_path = os.path.join(out_dir, "exp6_1row_linear_mps.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nSaved to:\n  - {md_path}")


if __name__ == "__main__":
    main()
