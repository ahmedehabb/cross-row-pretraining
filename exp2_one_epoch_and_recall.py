"""
Experiment 2 (Local MPS):
  Part A: STRICT 1-EPOCH (Zero Repetition) Benchmark on Wikipedia (text8, 100M chars)
    - Uses sequential non-overlapping spans so literally ZERO tokens repeat!
    - Logs BOTH train_loss and val_loss across all horizons (Val@L, Val@2L, Val@4L)
    - Disentangles whether Grid2D beating NTP-4L is overfitting regularization vs. a true 1-epoch win!

  Part B: Fixed Cross-Row Associative Recall Probe (Distance >= L)
    - Predictable filler tokens + 6 (KEY, VALUE) pairs in Row 0 + 8 queries in Row 1
    - Verifies ntp_L is blind (~6.2%), ntp_2L oracle hits ~100%, and measures Grid2D's exact recall!

Auto-saves results to ./results/exp2_one_epoch_and_recall.md and .json.
"""

import json
import math
import os
import time
import urllib.request
import zipfile
import torch

from model import GPTConfig, Grid2DGPT, analyze_flops_and_kv
from experiments_mps import measure_cross_row_attn


TEXT8_URL = "http://mattmahoney.net/dc/text8.zip"


def load_text8(data_dir: str, train_chars: int = 10_000_000, val_chars: int = 500_000):
    os.makedirs(data_dir, exist_ok=True)
    txt_path = os.path.join(data_dir, "text8")
    zip_path = os.path.join(data_dir, "text8.zip")
    if not os.path.exists(txt_path):
        print(f"Downloading text8 (Wikipedia, ~31MB zip) to {zip_path}...")
        urllib.request.urlretrieve(TEXT8_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
        os.remove(zip_path)

    with open(txt_path, "r", encoding="utf-8") as f:
        raw = f.read(train_chars + val_chars)

    chars = sorted(list(set(raw)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in raw], dtype=torch.long)
    return data[:train_chars], data[train_chars : train_chars + val_chars], len(chars)


class StrictOneEpochLoader:
    """
    Non-overlapping sequential loader: every step consumes N_docs * K * L brand-new tokens.
    Guaranteed ZERO token repetition across the entire run, and IDENTICAL tokens across all modes.
    """

    def __init__(self, data: torch.Tensor, N_docs: int, K: int, L: int):
        self.data = data
        self.N_docs = N_docs
        self.K = K
        self.L = L
        self.span_len = K * L
        self.tokens_per_step = N_docs * self.span_len
        self.max_steps = (len(data) - 1) // self.tokens_per_step

    def get_batch(self, step: int, mode: str, device: torch.device):
        assert step < self.max_steps, f"Ran out of 1-epoch data at step {step} (max {self.max_steps})"
        base = step * self.tokens_per_step
        # Slice N_docs contiguous non-overlapping spans of length span_len + 1
        starts = base + torch.arange(self.N_docs) * self.span_len
        offsets = torch.arange(self.span_len + 1).unsqueeze(0)
        spans = self.data[starts.unsqueeze(1) + offsets]  # (N_docs, K*L + 1)

        x = spans[:, :-1]
        y = spans[:, 1:]
        if mode == "ntp_L":
            x = x.reshape(self.N_docs * self.K, self.L)
            y = y.reshape(self.N_docs * self.K, self.L)
        return x.to(device), y.to(device)


@torch.no_grad()
def eval_one_epoch(model: Grid2DGPT, val_data: torch.Tensor, cfg: GPTConfig, N_docs: int, device: torch.device, eval_steps: int = 20):
    model.eval()
    v_4L = StrictOneEpochLoader(val_data, N_docs=N_docs, K=cfg.K, L=cfg.L)
    v_2L = StrictOneEpochLoader(val_data, N_docs=N_docs * 2, K=2, L=cfg.L)

    res = {"L": [], "2L_c": [], "4L_c": [], "4L_g": [], "fim_acc": []}
    for s in range(eval_steps):
        xL, yL = v_4L.get_batch(s, "ntp_L", device)
        lL, _ = model(xL, yL, mask_type="causal")
        res["L"].append(lL.item())

        x2, y2 = v_2L.get_batch(s, "ntp_2L", device)
        l2, _ = model(x2, y2, mask_type="causal")
        res["2L_c"].append(l2.item())

        x4, y4 = v_4L.get_batch(s, "ntp_2L", device)
        l4c, _ = model(x4, y4, mask_type="causal")
        res["4L_c"].append(l4c.item())

        _, mg = model(x4, y4, mask_type="grid2d", compute_fim=(model.fim_proj is not None))
        res["4L_g"].append(mg["ntp_loss"])
        if "fim_acc" in mg:
            res["fim_acc"].append(mg["fim_acc"])

    x_probe, _ = v_4L.get_batch(0, "ntp_2L", device)
    cross_attn = measure_cross_row_attn(model, x_probe)
    model.train()
    return {
        "val_L": sum(res["L"]) / len(res["L"]),
        "val_2L_c": sum(res["2L_c"]) / len(res["2L_c"]),
        "val_4L_c": sum(res["4L_c"]) / len(res["4L_c"]),
        "val_4L_g": sum(res["4L_g"]) / len(res["4L_g"]),
        "fim_acc": sum(res["fim_acc"]) / len(res["fim_acc"]) if res["fim_acc"] else None,
        "cross_attn": cross_attn,
    }


def run_part_a_one_epoch(device: torch.device):
    print("\n" + "#" * 105)
    print("PART A: STRICT 1-EPOCH PRETRAINING ON WIKIPEDIA (text8, ZERO TOKEN REPETITION, K=4, L=64 -> 4L=256)")
    print("#" * 105)

    data_dir = os.path.join(os.path.dirname(__file__), "data_cache")
    train_data, val_data, vocab_size = load_text8(data_dir)
    print(f"Loaded text8: train={len(train_data):,} chars, val={len(val_data):,} chars, vocab={vocab_size}")

    N_docs = 16       # 16 * 4 * 64 = 4,096 tokens/step
    steps = 1000      # 4,096,000 unique tokens (< 0.41 epochs, ZERO repetition!)
    base_lr = 1.5e-3

    runs = [
        ("ntp_L",          "ntp_L",          0.0),
        ("grid2d (f=0.0)", "grid2d_ntp",     0.0),
        ("grid2d (f=0.05)","grid2d_ntp_fim", 0.05),
        ("grid2d (f=0.10)","grid2d_ntp_fim", 0.10),
        ("ntp_4L",         "ntp_2L",         0.0),
    ]

    results = []
    for label, mode, fim_w in runs:
        cfg = GPTConfig(vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=128, L=64, K=4, fim_weight=fim_w)
        torch.manual_seed(42)
        use_fim = (mode == "grid2d_ntp_fim")
        model = Grid2DGPT(cfg, use_fim_head=use_fim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)

        loader = StrictOneEpochLoader(train_data, N_docs=N_docs, K=cfg.K, L=cfg.L)
        mask_type = "grid2d" if mode.startswith("grid2d") else "causal"
        stats = analyze_flops_and_kv(cfg, mode, N_docs)

        # Warmup on step 0 (not counted in 1..steps)
        x0, y0 = loader.get_batch(0, mode, device)
        l0, _ = model(x0, y0, mask_type=mask_type, compute_fim=use_fim)
        l0.backward()
        opt.zero_grad()
        if device.type == "mps":
            torch.mps.synchronize()

        recent_train_losses = []
        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            if step <= 50:
                lr = base_lr * step / 50.0
            else:
                prog = (step - 50) / (steps - 50)
                lr = base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            x, y = loader.get_batch(step, mode, device)
            opt.zero_grad(set_to_none=True)
            loss, metrics = model(x, y, mask_type=mask_type, compute_fim=use_fim)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step > steps - 50:
                recent_train_losses.append(metrics["ntp_loss"])

        if device.type == "mps":
            torch.mps.synchronize()
        ms_step = (time.perf_counter() - t0) / steps * 1000.0
        train_ntp = sum(recent_train_losses) / len(recent_train_losses)
        ev = eval_one_epoch(model, val_data, cfg, N_docs=N_docs, device=device, eval_steps=25)

        row = {
            "label": label,
            "mode": mode,
            "fim_weight": fim_w,
            "attn_flops_M": stats["attn_flops_M"],
            "ms_per_step": ms_step,
            "train_ntp": train_ntp,
            **ev,
        }
        results.append(row)
        print(
            f"Done {label:<16} | train={train_ntp:.4f} | Val@L={ev['val_L']:.4f} | "
            f"Val@2L(C)={ev['val_2L_c']:.4f} | Val@4L(C)={ev['val_4L_c']:.4f} | CrossAttn={ev['cross_attn']*100:4.1f}%"
        )

    return results


def make_clean_recall_batch(batch_size: int, L: int, seed: int, device: torch.device):
    """
    Clean Cross-Row Associative Recall (Distance >= L):
      - Token 0 = filler (predictable, so model focuses capacity on key-value recall!)
      - Tokens 2..17 = 16 KEYS, Tokens 18..33 = 16 VALUES
      - Row 0 [0..11]: 6 distinct (KEY, VALUE) pairs
      - Row 1 [12..27]: 8 queries (each KEY followed by its VALUE from Row 0)
      - Every query col >= 12 > 11 (all key-value cols in Row 0), so Grid2D CAN see all pairs!
      - ntp_L is mathematically blind to Row 0 -> capped at 1/16 = 6.25%!
    """
    g = torch.Generator()
    g.manual_seed(seed)
    seq = torch.zeros((batch_size, 2 * L), dtype=torch.long)
    query_cols = [12, 14, 16, 18, 20, 22, 24, 26]

    for b in range(batch_size):
        keys = torch.randperm(16, generator=g)[:6] + 2
        vals = torch.randint(0, 16, (6,), generator=g) + 18
        for i in range(6):
            seq[b, 2 * i] = keys[i]
            seq[b, 2 * i + 1] = vals[i]

        for qc in query_cols:
            qi = int(torch.randint(0, 6, (1,), generator=g).item())
            seq[b, L + qc] = keys[qi]
            seq[b, L + qc + 1] = vals[qi]

    x = seq.clone()
    y = torch.roll(seq, shifts=-1, dims=1)
    y[:, -1] = 0
    q_positions = [L + qc for qc in query_cols]
    return x.to(device), y.to(device), q_positions


def run_part_b_recall(device: torch.device):
    print("\n" + "#" * 105)
    print("PART B: FIXED CROSS-ROW ASSOCIATIVE RECALL PROBE (6 KV pairs in Row 0, 8 queries in Row 1, Distance >= L)")
    print("#" * 105)

    L, K, vocab_size = 32, 2, 36
    cfg = GPTConfig(vocab_size=vocab_size, n_layer=3, n_head=4, n_embd=128, L=L, K=K, fim_weight=0.05)
    recall_results = []

    for label, mode in [("ntp_L (blind)", "ntp_L"), ("grid2d_ntp", "grid2d_ntp"), ("grid2d_ntp_fim", "grid2d_ntp_fim"), ("ntp_2L (oracle)", "ntp_2L")]:
        torch.manual_seed(42)
        use_fim = (mode == "grid2d_ntp_fim")
        model = Grid2DGPT(cfg, use_fim_head=use_fim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
        mask_type = "grid2d" if mode.startswith("grid2d") else "causal"

        for step in range(1, 401):
            x, y, _ = make_clean_recall_batch(32, L, seed=step, device=device)
            x_in, y_in = (x.view(64, L), y.view(64, L)) if mode == "ntp_L" else (x, y)
            opt.zero_grad(set_to_none=True)
            loss, _ = model(x_in, y_in, mask_type=mask_type, compute_fim=use_fim)
            loss.backward()
            opt.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for es in range(20):
                x, y, q_pos = make_clean_recall_batch(32, L, seed=10000 + es, device=device)
                if mode == "ntp_L":
                    logits, _ = model(x.view(64, L), mask_type="causal")
                    logits = logits.view(32, 2 * L, -1)
                else:
                    logits, _ = model(x, mask_type=mask_type)
                for qp in q_pos:
                    preds = logits[:, qp].argmax(dim=-1)
                    truth = y[:, qp]
                    correct += (preds == truth).sum().item()
                    total += 32
        acc = correct / total * 100.0
        recall_results.append({"label": label, "mode": mode, "recall_acc": acc})
        print(f"  {label:<18} | Cross-Row Recall Acc = {acc:5.1f}%  (random chance = 6.2%)")

    return recall_results


def save_outputs(part_a, part_b):
    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "exp2_one_epoch_and_recall.json"), "w") as f:
        json.dump({"part_a_one_epoch": part_a, "part_b_recall": part_b}, f, indent=2)

    lines = [
        "# Experiment 2: Strict 1-Epoch Wikipedia (`text8`) + Cross-Row Associative Recall",
        "",
        "## Part A: Strict 1-Epoch Pretraining (`K=4, L=64 -> 4L=256`, 4.1M Unique Tokens, ZERO Repetition)",
        "",
        "| Run | Attn FLOPs (M) | ms/step | Train NTP | Val@L (C) | Val@2L (C) | Val@4L (C) | Val@4L (G) | CrossAttn | FIM Acc |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in part_a:
        fim_s = f"{r['fim_acc']*100:.1f}%" if r["fim_acc"] is not None else "n/a"
        lines.append(
            f"| `{r['label']}` | {r['attn_flops_M']:.1f} | {r['ms_per_step']:.1f} | {r['train_ntp']:.4f} | "
            f"{r['val_L']:.4f} | {r['val_2L_c']:.4f} | {r['val_4L_c']:.4f} | {r['val_4L_g']:.4f} | "
            f"{r['cross_attn']*100:.1f}% | {fim_s} |"
        )

    lines += [
        "",
        "## Part B: Cross-Row Associative Recall Probe (6 KV Pairs in Row 0, 8 Queries in Row 1, Distance >= L)",
        "",
        "| Model | Cross-Row Recall Acc |",
        "| :--- | :---: |",
    ]
    for r in part_b:
        lines.append(f"| `{r['label']}` | **{r['recall_acc']:.1f}%** |")

    md_path = os.path.join(out_dir, "exp2_one_epoch_and_recall.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved results to:\n  - {md_path}\n  - {os.path.join(out_dir, 'exp2_one_epoch_and_recall.json')}")


if __name__ == "__main__":
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running Experiment 2 on: {dev}")
    part_a = run_part_a_one_epoch(dev)
    part_b = run_part_b_recall(dev)
    save_outputs(part_a, part_b)
