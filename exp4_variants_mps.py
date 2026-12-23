"""
Experiment 4 (Local MPS): Comparing All 5 Grid2D / KV-Efficient Variants Side-by-Side
on Strict 1-Epoch Wikipedia (text8, K=4, L=64 -> 4L=256, 4,096 tok/step, 1,000 steps):

  1. ntp_4L            : Full causal 4L (100% attn FLOPs, 100% KV mem, 100% KV read BW)
  2. grid2d            : Original ◣ (r'<=r & c'<=c) (62.5% attn FLOPs, 100% KV mem, 62.5% KV read BW)
  3. alt_grid2d        : Alternating ◣ (even layers) / ◥ (odd layers, past rows) — ZERO blind spot, 62.5% attn FLOPs & KV read BW!
  4. patched_grid2d    : ◣ + local causal window W=16 across row boundaries (~70% attn FLOPs)
  5. mem_grid2d (M=8)  : End-of-row compressed memory tokens (past rows ONLY expose last M=8 tokens -> 8x smaller past KV cache!)

Auto-saves full comparison (FLOPs, KV Memory, KV Read BW, Val@L, Val@2L, Val@4L) to:
  ./results/exp4_variants_mps.md and .json
"""

import json
import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import GPTConfig, RMSNorm, Attention, MLP, build_rope_cache, build_causal_mask, build_grid2d_mask
from exp2_one_epoch_and_recall import load_text8, StrictOneEpochLoader


def build_alt_upper_mask(K: int, L: int, device=None) -> torch.Tensor:
    """
    Odd-layer mask for Alternating-Triangle Grid2D:
      - Same row (r' == r): standard causal (c' <= c)
      - Past rows (r' < r): upper-right triangle (c' >= c)
    100% causally valid for NTP (all of row r'<r precedes row r!).
    """
    T = K * L
    idx = torch.arange(T, device=device)
    rows = idx // L
    cols = idx % L
    r_q, r_k = rows.unsqueeze(1), rows.unsqueeze(0)
    c_q, c_k = cols.unsqueeze(1), cols.unsqueeze(0)
    same_row = (r_k == r_q) & (c_k <= c_q)
    past_row = (r_k < r_q) & (c_k >= c_q)
    return same_row | past_row


def build_patched_grid2d_mask(K: int, L: int, window: int = 16, device=None) -> torch.Tensor:
    """Grid2D (r'<=r & c'<=c) UNION local causal sliding window of width `window`."""
    T = K * L
    idx = torch.arange(T, device=device)
    g2d = build_grid2d_mask(K, L, device=device)
    q_i, k_j = idx.unsqueeze(1), idx.unsqueeze(0)
    local_win = (k_j <= q_i) & ((q_i - k_j) < window)
    return g2d | local_win


def build_mem_tail_mask(K: int, L: int, M: int = 8, device=None) -> torch.Tensor:
    """
    KV-Compressed Row-Tail Mask:
      - Same row (r' == r): standard causal (c' <= c)
      - Past rows (r' < r): ONLY the last M tokens of each past row (c' >= L - M) are kept in KV cache!
    Cuts past-row KV cache memory by L / M (here 64 / 8 = 8x smaller past KV cache!).
    """
    T = K * L
    idx = torch.arange(T, device=device)
    rows = idx // L
    cols = idx % L
    r_q, r_k = rows.unsqueeze(1), rows.unsqueeze(0)
    c_q, c_k = cols.unsqueeze(1), cols.unsqueeze(0)
    same_row = (r_k == r_q) & (c_k <= c_q)
    past_tail = (r_k < r_q) & (c_k >= (L - M))
    return same_row | past_tail


class VariantBlock(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = Attention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, mask):
        x = x + self.attn(self.ln1(x), cos, sin, mask)
        x = x + self.mlp(self.ln2(x))
        return x


class VariantGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([VariantBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None, masks_per_layer=None):
        B, T = idx.shape
        cos, sin = build_rope_cache(T, self.cfg.n_embd // self.cfg.n_head, self.cfg.rope_theta, device=idx.device)
        x = self.wte(idx)
        for i, blk in enumerate(self.blocks):
            m = masks_per_layer[i] if isinstance(masks_per_layer, list) else masks_per_layer
            x = blk(x, cos, sin, m)
        logits = self.lm_head(self.ln_f(x))
        if targets is None:
            return logits
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))


def get_variant_masks(variant: str, n_layer: int, K: int, L: int, device: torch.device):
    T = K * L
    if variant == "ntp_4L":
        m = build_causal_mask(T, device)
        return [m] * n_layer, 100.0
    elif variant == "grid2d":
        m = build_grid2d_mask(K, L, device)
        return [m] * n_layer, 100.0
    elif variant == "alt_grid2d":
        m_even = build_grid2d_mask(K, L, device)
        m_odd = build_alt_upper_mask(K, L, device)
        return [m_even if i % 2 == 0 else m_odd for i in range(n_layer)], 100.0
    elif variant == "patched_grid2d":
        m = build_patched_grid2d_mask(K, L, window=16, device=device)
        return [m] * n_layer, 100.0
    elif variant == "mem_tail_M8":
        m = build_mem_tail_mask(K, L, M=8, device=device)
        # Active KV cache needed at inference on Row K-1: (K-1)*M + L instead of K*L
        kv_mem_pct = (((K - 1) * 8 + L) / (K * L)) * 100.0
        return [m] * n_layer, kv_mem_pct
    else:
        raise ValueError(variant)


def verify_all_masks_causal(K: int, L: int):
    """Sanity-check that EVERY variant mask is a strict subset of 1D causal attention (zero future leakage!)."""
    full_causal = build_causal_mask(K * L)
    for v in ["ntp_4L", "grid2d", "alt_grid2d", "patched_grid2d", "mem_tail_M8"]:
        masks, _ = get_variant_masks(v, 4, K, L, torch.device("cpu"))
        for i, m in enumerate(masks):
            # Any True in m MUST also be True in full_causal!
            leaks = (m & ~full_causal).sum().item()
            assert leaks == 0, f"CAUSALITY LEAK in {v} layer {i}: {leaks} leaked pairs!"
    print("[PASS] All 5 variant masks verified 100% strictly causal (zero future leakage)!")


@torch.no_grad()
def eval_variant(model, val_data, cfg, N_docs, train_masks, device, eval_steps=20):
    model.eval()
    v_4L = StrictOneEpochLoader(val_data, N_docs=N_docs, K=cfg.K, L=cfg.L)
    v_2L = StrictOneEpochLoader(val_data, N_docs=N_docs * 2, K=2, L=cfg.L)
    m_L = build_causal_mask(cfg.L, device)
    m_2L = build_causal_mask(2 * cfg.L, device)
    m_4L = build_causal_mask(cfg.K * cfg.L, device)

    res = {"L": [], "2L_c": [], "4L_c": [], "4L_native": []}
    for s in range(eval_steps):
        xL, yL = v_4L.get_batch(s, "ntp_L", device)
        res["L"].append(model(xL, yL, m_L).item())

        x2, y2 = v_2L.get_batch(s, "ntp_2L", device)
        res["2L_c"].append(model(x2, y2, m_2L).item())

        x4, y4 = v_4L.get_batch(s, "ntp_2L", device)
        res["4L_c"].append(model(x4, y4, m_4L).item())
        res["4L_native"].append(model(x4, y4, train_masks).item())

    model.train()
    return {k: sum(v) / len(v) for k, v in res.items()}


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    K, L = 4, 64
    verify_all_masks_causal(K, L)

    data_dir = os.path.join(os.path.dirname(__file__), "data_cache")
    train_data, val_data, vocab_size = load_text8(data_dir)

    N_docs = 16
    steps = 1000
    base_lr = 1.5e-3
    full_causal_pairs = (K * L) * (K * L + 1) / 2.0

    variants = ["ntp_4L", "grid2d", "alt_grid2d", "patched_grid2d", "mem_tail_M8"]
    results = []

    for v in variants:
        cfg = GPTConfig(vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=128, L=L, K=K)
        torch.manual_seed(42)
        model = VariantGPT(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
        loader = StrictOneEpochLoader(train_data, N_docs=N_docs, K=K, L=L)
        masks, kv_mem_pct = get_variant_masks(v, cfg.n_layer, K, L, device)

        avg_active_pairs = sum(m.float().sum().item() for m in masks) / len(masks)
        attn_pct = (avg_active_pairs / full_causal_pairs) * 100.0

        # Warmup
        x0, y0 = loader.get_batch(0, "ntp_2L", device)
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
            x, y = loader.get_batch(step, "ntp_2L", device)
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
        ev = eval_variant(model, val_data, cfg, N_docs, masks, device, eval_steps=25)
        row = {
            "variant": v,
            "attn_flops_pct": attn_pct,
            "kv_read_bw_pct": attn_pct,
            "kv_mem_pct": kv_mem_pct,
            "ms_per_step": ms_st,
            "train_ntp": sum(recent) / len(recent),
            **ev,
        }
        results.append(row)
        print(
            f"Done {v:<15} | Attn/KV-BW={attn_pct:5.1f}% | KV-Mem={kv_mem_pct:5.1f}% | "
            f"train={row['train_ntp']:.4f} | Val@L={ev['L']:.4f} | Val@4L(C)={ev['4L_c']:.4f} | Val@4L(Nat)={ev['4L_native']:.4f}"
        )

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "exp4_variants_mps.json"), "w") as f:
        json.dump(results, f, indent=2)

    lines = [
        "# Experiment 4: All 5 Grid2D & KV-Efficient Variants (`text8`, Strict 1-Epoch, `K=4, L=64 -> 4L=256`)",
        "",
        "| Variant | Attn FLOPs | KV Read BW | Peak KV Mem | ms/st | Train NTP | Val@L (C) | Val@2L (C) | Val@4L (C) | Val@4L (Native) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['variant']}` | {r['attn_flops_pct']:.1f}% | {r['kv_read_bw_pct']:.1f}% | {r['kv_mem_pct']:.1f}% | "
            f"{r['ms_per_step']:.1f} | {r['train_ntp']:.4f} | {r['L']:.4f} | {r['2L_c']:.4f} | {r['4L_c']:.4f} | {r['4L_native']:.4f} |"
        )
    md_path = os.path.join(out_dir, "exp4_variants_mps.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))
    print(f"\nSaved to:\n  - {md_path}")


if __name__ == "__main__":
    main()
