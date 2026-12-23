"""
Fair Toy Benchmark: NTP-L vs Grid2D-NTP vs Grid2D-NTP+FIM vs NTP-2L
on TinyShakespeare (exact same token stream, exact same model size, exact same steps).

Measures:
  - Analytical FLOPs (total & attention-only) and KV-cache per sequence
  - Wall-clock ms/step
  - Val NTP loss @ L (standard causal inference)
  - Val NTP loss @ 2L (standard causal inference — tests long-context generalization!)
  - Val NTP loss @ 2L under Grid2D mask
  - Val FIM loss & accuracy (middle-gap prediction on Row 1)
"""

import os
import time
import torch
from model import GPTConfig, Grid2DGPT, analyze_flops_and_kv
from data import load_tiny_shakespeare, FairStreamSampler


@torch.no_grad()
def evaluate(model: Grid2DGPT, val_sampler: FairStreamSampler, mode: str, device: torch.device, eval_steps: int = 20):
    model.eval()
    ntp_L_losses = []
    ntp_2L_causal_losses = []
    ntp_2L_grid_losses = []
    fim_losses = []
    fim_accs = []

    for step in range(eval_steps):
        # 1) Standard causal inference at context L
        x_L, y_L = val_sampler.get_batch(step, "ntp_L", device)
        loss_L, _ = model(x_L, y_L, mask_type="causal", compute_fim=False)
        ntp_L_losses.append(loss_L.item())

        # 2) Standard causal inference at context 2L (tests long-context generalization!)
        x_2L, y_2L = val_sampler.get_batch(step, "ntp_2L", device)
        loss_2L_c, _ = model(x_2L, y_2L, mask_type="causal", compute_fim=False)
        ntp_2L_causal_losses.append(loss_2L_c.item())

        # 3) Grid2D inference at context 2L + FIM eval (if model has fim_proj)
        _, metrics_g = model(x_2L, y_2L, mask_type="grid2d", compute_fim=(model.fim_proj is not None))
        ntp_2L_grid_losses.append(metrics_g["ntp_loss"])
        if "fim_loss" in metrics_g:
            fim_losses.append(metrics_g["fim_loss"])
            fim_accs.append(metrics_g["fim_acc"])

    model.train()
    return {
        "val_ntp_L": sum(ntp_L_losses) / len(ntp_L_losses),
        "val_ntp_2L_causal": sum(ntp_2L_causal_losses) / len(ntp_2L_causal_losses),
        "val_ntp_2L_grid": sum(ntp_2L_grid_losses) / len(ntp_2L_grid_losses),
        "val_fim_loss": sum(fim_losses) / len(fim_losses) if fim_losses else float("nan"),
        "val_fim_acc": sum(fim_accs) / len(fim_accs) if fim_accs else float("nan"),
    }


def train_one(mode: str, cfg: GPTConfig, train_data: torch.Tensor, val_data: torch.Tensor,
              N_docs: int, steps: int, lr: float, device: torch.device):
    torch.manual_seed(42)
    use_fim = (mode == "grid2d_ntp_fim")
    model = Grid2DGPT(cfg, use_fim_head=use_fim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    train_sampler = FairStreamSampler(train_data, N_docs=N_docs, K=cfg.K, L=cfg.L, seed=100)
    val_sampler = FairStreamSampler(val_data, N_docs=N_docs, K=cfg.K, L=cfg.L, seed=9999)

    mask_type = "grid2d" if mode.startswith("grid2d") else "causal"
    n_params = sum(p.numel() for p in model.parameters())
    stats = analyze_flops_and_kv(cfg, mode, N_docs)

    print(f"\n=== Training [{mode}] | params={n_params:,} | attn_pairs={stats['active_attn_pairs']:,} | fwd_MFLOPs={stats['total_fwd_flops_M']:.1f} ===")

    # Warmup step for accurate timing on MPS
    x0, y0 = train_sampler.get_batch(0, mode, device)
    loss0, _ = model(x0, y0, mask_type=mask_type, compute_fim=use_fim)
    loss0.backward()
    optimizer.zero_grad()
    if device.type == "mps":
        torch.mps.synchronize()

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        x, y = train_sampler.get_batch(step, mode, device)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = model(x, y, mask_type=mask_type, compute_fim=use_fim)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 100 == 0 or step == steps:
            if device.type == "mps":
                torch.mps.synchronize()
            elapsed = time.perf_counter() - t0
            fim_str = f" | fim={metrics['fim_loss']:.3f} (acc={metrics['fim_acc']*100:.1f}%)" if use_fim else ""
            print(f"  step {step:4d}/{steps} | ntp={metrics['ntp_loss']:.3f}{fim_str} | {elapsed/step*1000:.1f} ms/step")

    if device.type == "mps":
        torch.mps.synchronize()
    total_time = time.perf_counter() - t0
    eval_res = evaluate(model, val_sampler, mode, device, eval_steps=25)

    return {
        **stats,
        "params": n_params,
        "ms_per_step": total_time / steps * 1000.0,
        **eval_res,
    }


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Running fair toy benchmark on device: {device}")

    data_dir = os.path.join(os.path.dirname(__file__), "data_cache")
    train_data, val_data, vocab_size = load_tiny_shakespeare(data_dir)
    print(f"TinyShakespeare loaded: train={len(train_data):,} chars, val={len(val_data):,} chars, vocab={vocab_size}")

    cfg = GPTConfig(
        vocab_size=vocab_size,
        n_layer=4,
        n_head=4,
        n_embd=128,
        L=64,
        K=2,          # 2L = 128
        fim_weight=0.5,
    )
    N_docs = 32       # 32 * 2 * 64 = 4,096 tokens/step across ALL 4 modes!
    steps = 400
    lr = 1e-3

    modes = ["ntp_L", "grid2d_ntp", "grid2d_ntp_fim", "ntp_2L"]
    results = []
    for mode in modes:
        res = train_one(mode, cfg, train_data, val_data, N_docs=N_docs, steps=steps, lr=lr, device=device)
        results.append(res)

    print("\n" + "=" * 115)
    print(f"FAIR COMPARISON SUMMARY (L={cfg.L}, K={cfg.K} -> 2L={cfg.K*cfg.L}, {N_docs*cfg.K*cfg.L} tokens/step, {steps} steps)")
    print("=" * 115)
    header = (
        f"{'Mode':<16} | {'AttnFLOP(M)':>11} | {'TotFLOP(M)':>10} | {'KV(KB)':>6} | {'ms/st':>6} | "
        f"{'Val@L':>7} | {'Val@2L(C)':>9} | {'Val@2L(G)':>9} | {'FIM Acc':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        fim_s = f"{r['val_fim_acc']*100:6.1f}%" if r["val_fim_acc"] == r["val_fim_acc"] else "    n/a"
        print(
            f"{r['mode']:<16} | {r['attn_flops_M']:11.1f} | {r['total_fwd_flops_M']:10.1f} | "
            f"{r['kv_kb_per_seq_fp16']:6.1f} | {r['ms_per_step']:6.1f} | "
            f"{r['val_ntp_L']:7.4f} | {r['val_ntp_2L_causal']:9.4f} | {r['val_ntp_2L_grid']:9.4f} | {fim_s}"
        )


if __name__ == "__main__":
    main()
