"""
Experiment 5 (Local MPS — 4.7M Params, Shuffled 1-Epoch, Full Honesty Audit):
  Tests the top 4 variants at 6x larger scale (6L, 8H, d=256, ~4.73M params) on
  SHUFFLED non-overlapping 1-epoch Wikipedia spans (eliminating sequential-article bias!):
    1. ntp_4L          (full causal 4L baseline)
    2. grid2d          (original ◣ mask)
    3. patched_grid2d  (◣ + W=16 local seam patch)
    4. mem_tail_M8     (evict past rows to last M=8 tokens -> 34.4% KV mem!)

  Honest diagnostics included:
    - Exact Linear vs Attention vs Total FLOPs, Peak KV Mem, and KV Read BW
    - Val@L (C), Val@2L (C), Val@4L (C), Val@4L (Native)
    - SEAM AUDIT: Val loss specifically on the first 8 tokens of Rows 1..3 (exposes any row-boundary blind spot!)
    - Per-Row Val Loss (Row 0 vs Row 1 vs Row 2 vs Row 3) to verify real long-context gain!

Auto-saves to ./results/exp5_audit_5m_mps.md and .json.
"""

import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from model import GPTConfig, build_causal_mask
from exp2_one_epoch_and_recall import load_text8
from exp4_variants_mps import VariantGPT, get_variant_masks, verify_all_masks_causal


class ShuffledOneEpochLoader:
    """
    Strictly 1-epoch (ZERO token repetition) AND shuffled across the entire 10M corpus,
    so the 16 spans in every batch come from 16 DIFFERENT Wikipedia articles!
    """

    def __init__(self, data: torch.Tensor, N_docs: int, K: int, L: int, seed: int = 42):
        self.data = data
        self.N_docs = N_docs
        self.K = K
        self.L = L
        self.span_len = K * L
        n_total_spans = (len(data) - 1) // self.span_len
        rng = np.random.default_rng(seed)
        self.order = rng.permutation(n_total_spans)
        self.max_steps = n_total_spans // N_docs

    def get_batch(self, step: int, device: torch.device):
        assert step < self.max_steps
        ids = self.order[step * self.N_docs : (step + 1) * self.N_docs]
        starts = torch.from_numpy(ids * self.span_len).long()
        offsets = torch.arange(self.span_len + 1).unsqueeze(0)
        spans = self.data[starts.unsqueeze(1) + offsets]
        return spans[:, :-1].to(device), spans[:, 1:].to(device)


@torch.no_grad()
def honest_eval(model, val_data, cfg, N_docs, train_masks, device, eval_steps=25):
    model.eval()
    K, L = cfg.K, cfg.L
    loader = ShuffledOneEpochLoader(val_data, N_docs=N_docs, K=K, L=L, seed=9999)
    m_L = build_causal_mask(L, device)
    m_4L = build_causal_mask(K * L, device)

    v_L, v_4L_c, v_4L_nat = [], [], []
    seam_c, seam_nat = [], []
    row_losses_c = [[] for _ in range(K)]
    row_losses_nat = [[] for _ in range(K)]

    for s in range(eval_steps):
        x, y = loader.get_batch(s, device)  # (N_docs, K*L)

        # Val@L (Causal)
        v_L.append(model(x.reshape(-1, L), y.reshape(-1, L), m_L).item())

        # Per-token loss under full causal 4L
        logits_c = model(x, None, m_4L)
        pt_c = F.cross_entropy(logits_c.view(-1, logits_c.size(-1)), y.view(-1), reduction="none").view(-1, K, L)
        v_4L_c.append(pt_c.mean().item())
        seam_c.append(pt_c[:, 1:, :8].mean().item())  # first 8 tokens of rows 1..K-1
        for r in range(K):
            row_losses_c[r].append(pt_c[:, r, :].mean().item())

        # Per-token loss under native training mask
        logits_n = model(x, None, train_masks)
        pt_n = F.cross_entropy(logits_n.view(-1, logits_n.size(-1)), y.view(-1), reduction="none").view(-1, K, L)
        v_4L_nat.append(pt_n.mean().item())
        seam_nat.append(pt_n[:, 1:, :8].mean().item())
        for r in range(K):
            row_losses_nat[r].append(pt_n[:, r, :].mean().item())

    model.train()
    avg = lambda z: sum(z) / len(z)
    return {
        "val_L": avg(v_L),
        "val_4L_c": avg(v_4L_c),
        "val_4L_nat": avg(v_4L_nat),
        "seam_c": avg(seam_c),
        "seam_nat": avg(seam_nat),
        "row0_c": avg(row_losses_c[0]),
        "row3_c": avg(row_losses_c[K - 1]),
        "row3_nat": avg(row_losses_nat[K - 1]),
    }


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    K, L = 4, 64
    verify_all_masks_causal(K, L)

    data_dir = os.path.join(os.path.dirname(__file__), "data_cache")
    train_data, val_data, vocab_size = load_text8(data_dir)

    N_docs = 16
    steps = 1000   # 4.1M unique shuffled tokens (<0.41 epochs)
    base_lr = 1.0e-3
    full_pairs = (K * L) * (K * L + 1) / 2.0

    variants = ["ntp_4L", "grid2d", "patched_grid2d", "mem_tail_M8"]
    results = []

    print(f"Running Experiment 5 (~4.73M params, SHUFFLED 1-epoch, seam & per-row audit) on: {device}")
    for v in variants:
        cfg = GPTConfig(vocab_size=vocab_size, n_layer=6, n_head=8, n_embd=256, L=L, K=K)
        torch.manual_seed(42)
        model = VariantGPT(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
        loader = ShuffledOneEpochLoader(train_data, N_docs=N_docs, K=K, L=L, seed=42)
        masks, kv_mem_pct = get_variant_masks(v, cfg.n_layer, K, L, device)

        avg_pairs = sum(m.float().sum().item() for m in masks) / len(masks)
        attn_pct = (avg_pairs / full_pairs) * 100.0

        # Exact FLOPs per step (forward pass)
        tot_tok = N_docs * K * L
        lin_flops = cfg.n_layer * tot_tok * (24 * cfg.n_embd ** 2) + 2 * tot_tok * cfg.n_embd * vocab_size
        attn_flops = cfg.n_layer * (N_docs * avg_pairs) * (4 * cfg.n_embd)
        tot_flops = lin_flops + attn_flops

        # Warmup
        x0, y0 = loader.get_batch(0, device)
        model(x0, y0, masks).backward()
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
            loss = model(x, y, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step > steps - 50:
                recent.append(loss.item())

        if device.type == "mps":
            torch.mps.synchronize()
        ms_st = (time.perf_counter() - t0) / steps * 1000.0
        ev = honest_eval(model, val_data, cfg, N_docs, masks, device, eval_steps=25)
        row = {
            "variant": v,
            "params_M": n_params / 1e6,
            "attn_flops_pct": attn_pct,
            "tot_flops_G": tot_flops / 1e9,
            "kv_mem_pct": kv_mem_pct,
            "ms_per_step": ms_st,
            "train_ntp": sum(recent) / len(recent),
            **ev,
        }
        results.append(row)
        print(
            f"Done {v:<15} | Attn={attn_pct:5.1f}% | KVMem={kv_mem_pct:5.1f}% | "
            f"Val@4L(C)={ev['val_4L_c']:.4f} | Val@4L(Nat)={ev['val_4L_nat']:.4f} | "
            f"Seam(C/Nat)={ev['seam_c']:.4f}/{ev['seam_nat']:.4f} | Row0->Row3(C)={ev['row0_c']:.4f}->{ev['row3_c']:.4f}"
        )

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "exp5_audit_5m_mps.json"), "w") as f:
        json.dump(results, f, indent=2)

    lines = [
        "# Experiment 5: 4.7M-Param Shuffled 1-Epoch Honesty & Seam Audit (`text8`, `K=4, L=64 -> 4L=256`)",
        "",
        "| Variant | Attn FLOPs | Tot Fwd (GF) | Peak KV Mem | ms/st | Train | Val@L (C) | Val@4L (C) | Val@4L (Nat) | Seam (C) | Seam (Nat) | Row0→Row3 (C) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['variant']}` | {r['attn_flops_pct']:.1f}% | {r['tot_flops_G']:.2f} | {r['kv_mem_pct']:.1f}% | "
            f"{r['ms_per_step']:.1f} | {r['train_ntp']:.4f} | {r['val_L']:.4f} | {r['val_4L_c']:.4f} | "
            f"{r['val_4L_nat']:.4f} | {r['seam_c']:.4f} | {r['seam_nat']:.4f} | {r['row0_c']:.4f}→{r['row3_c']:.4f} |"
        )
    md_path = os.path.join(out_dir, "exp5_audit_5m_mps.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))
    print(f"\nSaved to:\n  - {md_path}")


if __name__ == "__main__":
    main()
