"""
Experiment 3 (Local MPS — 4.7M Params, Strict 1-Epoch Convergence Curves):
  - Model: 6-layer, 8-head, d=256 RoPE GPT (~4.74M params — 6x larger than Exp 1-2!)
  - Data: Strict 1-epoch Wikipedia (text8), K=4, L=64 -> 4L=256, 4,096 tokens/step
  - Steps: 1,200 steps (4.92M unique tokens, ZERO repetition!)
  - Checkpoints every 300 steps (300, 600, 900, 1200) to track whether ntp_4L
    catches up to grid2d as training converges, or if grid2d holds its lead!
  - Auto-saves full learning curves + summary table to ./results/exp3_scale_5m.md & .json.
"""

import json
import math
import os
import time
import torch

from model import GPTConfig, Grid2DGPT, analyze_flops_and_kv
from exp2_one_epoch_and_recall import load_text8, StrictOneEpochLoader, eval_one_epoch


def run_exp3():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running Experiment 3 (~4.7M params, strict 1-epoch convergence) on: {device}")

    data_dir = os.path.join(os.path.dirname(__file__), "data_cache")
    train_data, val_data, vocab_size = load_text8(data_dir)

    N_docs = 16       # 16 * 4 * 64 = 4,096 tokens/step
    steps = 1200      # 4,915,200 unique tokens (< 0.5 epochs, ZERO repetition)
    eval_every = 300
    base_lr = 1.0e-3

    runs = [
        ("ntp_L",          "ntp_L",          0.0),
        ("grid2d (f=0.0)", "grid2d_ntp",     0.0),
        ("grid2d (f=0.05)","grid2d_ntp_fim", 0.05),
        ("ntp_4L",         "ntp_2L",         0.0),
    ]

    all_results = []
    for label, mode, fim_w in runs:
        cfg = GPTConfig(vocab_size=vocab_size, n_layer=6, n_head=8, n_embd=256, L=64, K=4, fim_weight=fim_w)
        torch.manual_seed(42)
        use_fim = (mode == "grid2d_ntp_fim")
        model = Grid2DGPT(cfg, use_fim_head=use_fim).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)

        loader = StrictOneEpochLoader(train_data, N_docs=N_docs, K=cfg.K, L=cfg.L)
        mask_type = "grid2d" if mode.startswith("grid2d") else "causal"
        stats = analyze_flops_and_kv(cfg, mode, N_docs)

        print(f"\n=== [{label}] params={n_params:,} | attn_MFLOPs={stats['attn_flops_M']:.1f} | tot_MFLOPs={stats['total_fwd_flops_M']:.1f} ===")

        # Warmup
        x0, y0 = loader.get_batch(0, mode, device)
        l0, _ = model(x0, y0, mask_type=mask_type, compute_fim=use_fim)
        l0.backward()
        opt.zero_grad()
        if device.type == "mps":
            torch.mps.synchronize()

        curve = []
        recent_train = []
        t_train_total = 0.0
        t_seg = time.perf_counter()

        for step in range(1, steps + 1):
            if step <= 60:
                lr = base_lr * step / 60.0
            else:
                prog = (step - 60) / (steps - 60)
                lr = base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            x, y = loader.get_batch(step, mode, device)
            opt.zero_grad(set_to_none=True)
            loss, metrics = model(x, y, mask_type=mask_type, compute_fim=use_fim)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            recent_train.append(metrics["ntp_loss"])
            if len(recent_train) > 50:
                recent_train.pop(0)

            if step % eval_every == 0:
                if device.type == "mps":
                    torch.mps.synchronize()
                t_train_total += time.perf_counter() - t_seg
                ms_st = (t_train_total / step) * 1000.0
                train_avg = sum(recent_train) / len(recent_train)

                ev = eval_one_epoch(model, val_data, cfg, N_docs=N_docs, device=device, eval_steps=20)
                pt = {
                    "step": step,
                    "tokens_M": step * N_docs * cfg.K * cfg.L / 1e6,
                    "ms_per_step": ms_st,
                    "train_ntp": train_avg,
                    **ev,
                }
                curve.append(pt)
                fim_s = f" | FIM={ev['fim_acc']*100:.1f}%" if ev["fim_acc"] is not None else ""
                print(
                    f"  step {step:4d} ({pt['tokens_M']:.2f}M tok) | {ms_st:5.1f} ms/st | "
                    f"train={train_avg:.4f} | Val@L={ev['val_L']:.4f} | Val@2L(C)={ev['val_2L_c']:.4f} | "
                    f"Val@4L(C)={ev['val_4L_c']:.4f}{fim_s}"
                )
                t_seg = time.perf_counter()

        all_results.append({
            "label": label,
            "mode": mode,
            "params": n_params,
            "fim_weight": fim_w,
            "attn_flops_M": stats["attn_flops_M"],
            "total_fwd_flops_M": stats["total_fwd_flops_M"],
            "curve": curve,
            "final": curve[-1],
        })

    # Save results to ./results/exp3_scale_5m.md & .json
    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "exp3_scale_5m.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    lines = [
        "# Experiment 3: 4.7M-Param Strict 1-Epoch Convergence Curves (`text8`, `K=4, L=64 -> 4L=256`)",
        "",
        "## Final Checkpoint Summary (Step 1200 — 4.92M Unique Tokens, ZERO Repetition)",
        "",
        "| Run | Params | Attn FLOPs (M) | ms/step | Train NTP | Val@L (C) | Val@2L (C) | Val@4L (C) | Val@4L (G) | CrossAttn | FIM Acc |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in all_results:
        fn = r["final"]
        fim_s = f"{fn['fim_acc']*100:.1f}%" if fn["fim_acc"] is not None else "n/a"
        lines.append(
            f"| `{r['label']}` | {r['params']/1e6:.2f}M | {r['attn_flops_M']:.1f} | {fn['ms_per_step']:.1f} | "
            f"{fn['train_ntp']:.4f} | {fn['val_L']:.4f} | {fn['val_2L_c']:.4f} | {fn['val_4L_c']:.4f} | "
            f"{fn['val_4L_g']:.4f} | {fn['cross_attn']*100:.1f}% | {fim_s} |"
        )

    lines += [
        "",
        "## Val@4L (Causal) Convergence Trajectory Across Steps",
        "",
        "| Step (Unique Tokens) | `ntp_L` | `grid2d (f=0.0)` | `grid2d (f=0.05)` | `ntp_4L` |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    n_pts = len(all_results[0]["curve"])
    for i in range(n_pts):
        step = all_results[0]["curve"][i]["step"]
        tok_m = all_results[0]["curve"][i]["tokens_M"]
        vals = [f"{r['curve'][i]['val_4L_c']:.4f}" for r in all_results]
        lines.append(f"| {step} ({tok_m:.2f}M) | " + " | ".join(vals) + " |")

    md_path = os.path.join(out_dir, "exp3_scale_5m.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))
    print(f"\nSaved to:\n  - {md_path}\n  - {json_path}")


if __name__ == "__main__":
    run_exp3()
