"""
Fast (<2 min, ~$0.15) Full Downstream Eval of the 3 Saved 630M-Token 124M Checkpoints
on Modal 1x H100 (`/cache/ckpts_630m/{ntp_8192, tile_grid2d_patch, mem_tail_M128}.pt`):

  1. FULL HellaSwag Validation (all 10,042 examples, length-normalized acc)
  2. FULL ARC-Easy Test (all 2,376 examples, length-normalized acc)
  3. FULL LAMBADA OpenAI Test (all 5,153 examples, exact last-word acc + ppl)

Auto-saves full results to ./results/eval_630m_full.md and .json.
"""

import json
import math
import os
import time
import modal

app = modal.App("grid2d-eval-630m-full")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "tiktoken", "datasets", "numpy")
)

vol = modal.Volume.from_name("grid2d-fineweb-cache", create_if_missing=True)
CACHE_DIR = "/cache"


@app.function(image=image, gpu="H100", volumes={CACHE_DIR: vol}, timeout=900)
def eval_all_checkpoints():
    import numpy as np
    import tiktoken
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    print(f"Running Full Downstream Eval on {torch.cuda.get_device_name(0)}")

    depth, n_embd, n_head, head_dim, vocab_size = 12, 768, 12, 64, 50304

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

        def forward(self, x, cos, sin):
            B, T, C = x.shape
            q, k, v = self.c_attn(rms_norm(x)).split(C, dim=-1)
            q = apply_rope(rms_norm(q.view(B, T, n_head, head_dim).transpose(1, 2)), cos, sin)
            k = apply_rope(rms_norm(k.view(B, T, n_head, head_dim).transpose(1, 2)), cos, sin)
            v = v.view(B, T, n_head, head_dim).transpose(1, 2)
            # Standard FlashAttention SDPA for fast batched short-context downstream evals (T <= 512)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))
            x = x + self.fc2(F.relu(self.fc1(rms_norm(x))).square())
            return x

    class NanochatEval(nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = nn.Embedding(vocab_size, n_embd)
            self.blocks = nn.ModuleList([Block() for _ in range(depth)])
            self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
            self.lm_head.weight = self.wte.weight

        def forward_logits(self, idx):
            B, T = idx.shape
            cos, sin = build_rope(T, head_dim)
            x = rms_norm(self.wte(idx))
            for blk in self.blocks:
                x = blk(x, cos, sin)
            return self.lm_head(rms_norm(x))

    enc = tiktoken.get_encoding("gpt2")

    # 1) Pre-tokenize FULL HellaSwag (10,042 examples)
    print("Loading & tokenizing FULL HellaSwag (10,042 val examples)...")
    hs_ds = load_dataset("Rowan/hellaswag", split="validation")
    hs_data = []
    for ex in hs_ds:
        ctx_t = enc.encode_ordinary(ex["ctx"])
        choices = [enc.encode_ordinary(" " + e) for e in ex["endings"]]
        hs_data.append((ctx_t, choices, int(ex["label"])))

    # 2) Pre-tokenize FULL ARC-Easy (2,376 test examples)
    print("Loading & tokenizing FULL ARC-Easy (2,376 test examples)...")
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    arc_data = []
    for ex in arc_ds:
        q_t = enc.encode_ordinary(f"Question: {ex['question']}\nAnswer:")
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        if ex["answerKey"] not in labels:
            continue
        ans_idx = labels.index(ex["answerKey"])
        choices = [enc.encode_ordinary(" " + t) for t in texts]
        arc_data.append((q_t, choices, ans_idx))

    # 3) Pre-tokenize FULL LAMBADA OpenAI (5,153 test examples)
    print("Loading & tokenizing FULL LAMBADA OpenAI (5,153 test examples)...")
    lam_ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    lam_data = []
    for ex in lam_ds:
        text = ex["text"].rstrip()
        last_sp = text.rfind(" ")
        if last_sp <= 0:
            continue
        ctx_t = enc.encode_ordinary(text[:last_sp])
        tgt_t = enc.encode_ordinary(text[last_sp:])  # includes leading space
        if len(ctx_t) > 0 and len(tgt_t) > 0:
            lam_data.append((ctx_t, tgt_t))

    @torch.no_grad()
    def eval_mc_batched(model, items, max_len=256, batch_items=32):
        """Fast batched multiple-choice eval (length-normalized mean NLL over choice tokens)."""
        correct = 0
        total = len(items)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, total, batch_items):
                chunk = items[start : start + batch_items]
                # Flatten all choices in chunk into one padded batch
                seqs = []
                spans = []
                item_slices = []
                for ctx_t, choices, label in chunk:
                    s0 = len(seqs)
                    for ch_t in choices:
                        full = (ctx_t + ch_t)[-max_len:]
                        c_len = min(len(ch_t), len(full) - 1)
                        seqs.append(full)
                        spans.append((len(full) - c_len - 1, len(full) - 1))
                    item_slices.append((s0, len(seqs), label))

                T_pad = max(len(s) for s in seqs)
                # Pad to multiple of 8 for Tensor Cores
                T_pad = ((T_pad + 7) // 8) * 8
                bx = torch.zeros((len(seqs), T_pad), dtype=torch.long, device=device)
                by = torch.zeros((len(seqs), T_pad), dtype=torch.long, device=device)
                for i, s in enumerate(seqs):
                    bx[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                    by[i, : len(s) - 1] = torch.tensor(s[1:], dtype=torch.long)

                logits = model.forward_logits(bx)
                pt = F.cross_entropy(logits.view(-1, vocab_size), by.view(-1), reduction="none").view(len(seqs), T_pad)

                for s0, s1, label in item_slices:
                    scores = [pt[i, a:b].mean().item() for i, (a, b) in enumerate(spans[s0:s1], start=s0)]
                    if int(np.argmin(scores)) == label:
                        correct += 1
        return correct / total

    @torch.no_grad()
    def eval_lambada_batched(model, items, max_len=256, batch_size=64):
        """Exact last-word match accuracy + target NLL on LAMBADA."""
        exact = 0
        nlls = []
        total = len(items)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, total, batch_size):
                chunk = items[start : start + batch_size]
                seqs = []
                spans = []
                for ctx_t, tgt_t in chunk:
                    full = (ctx_t + tgt_t)[-max_len:]
                    t_len = min(len(tgt_t), len(full) - 1)
                    seqs.append(full)
                    spans.append((len(full) - t_len - 1, len(full) - 1))

                T_pad = ((max(len(s) for s in seqs) + 7) // 8) * 8
                bx = torch.zeros((len(seqs), T_pad), dtype=torch.long, device=device)
                by = torch.zeros((len(seqs), T_pad), dtype=torch.long, device=device)
                for i, s in enumerate(seqs):
                    bx[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                    by[i, : len(s) - 1] = torch.tensor(s[1:], dtype=torch.long)

                logits = model.forward_logits(bx)
                preds = logits.argmax(dim=-1)
                pt = F.cross_entropy(logits.view(-1, vocab_size), by.view(-1), reduction="none").view(len(seqs), T_pad)

                for i, (a, b) in enumerate(spans):
                    nlls.append(pt[i, a:b].sum().item())
                    if torch.equal(preds[i, a:b], by[i, a:b]):
                        exact += 1
        return exact / total, math.exp(min(20.0, sum(nlls) / len(nlls)))

    ckpt_dir = os.path.join(CACHE_DIR, "ckpts_630m")
    modes = ["ntp_8192", "tile_grid2d_patch", "mem_tail_M128"]
    results = []

    for mode in modes:
        t0 = time.perf_counter()
        model = NanochatEval().to(device).eval()
        sd = torch.load(os.path.join(ckpt_dir, f"{mode}.pt"), map_location=device, weights_only=True)
        model.load_state_dict(sd)

        hs_acc = eval_mc_batched(model, hs_data, max_len=256, batch_items=32)
        arc_acc = eval_mc_batched(model, arc_data, max_len=256, batch_items=32)
        lam_acc, lam_ppl = eval_lambada_batched(model, lam_data, max_len=256, batch_size=64)

        dt = time.perf_counter() - t0
        row = {
            "mode": mode,
            "hellaswag_10k": hs_acc * 100.0,
            "arc_easy_2.4k": arc_acc * 100.0,
            "lambada_acc_5.1k": lam_acc * 100.0,
            "lambada_ppl": lam_ppl,
            "eval_sec": dt,
        }
        results.append(row)
        print(
            f"  {mode:<20} | HellaSwag(10k)={hs_acc*100:5.2f}% | ARC-Easy(2.4k)={arc_acc*100:5.2f}% | "
            f"LAMBADA(5.1k)={lam_acc*100:5.2f}% (ppl={lam_ppl:6.1f}) | {dt:.1f}s"
        )
        del model
        torch.cuda.empty_cache()

    return results


@app.local_entrypoint()
def main():
    results = eval_all_checkpoints.remote()
    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "eval_630m_full.json"), "w") as f:
        json.dump(results, f, indent=2)

    lines = [
        "# Full Zero-Shot Downstream Eval (630M-Token 124M `nanochat` Checkpoints)",
        "",
        "Standard errors: HellaSwag (10,042 ex) ≈ ±0.45%, ARC-Easy (2,376 ex) ≈ ±1.0%, LAMBADA (5,153 ex) ≈ ±0.6%.",
        "",
        "| Mode | HellaSwag (10,042) | ARC-Easy (2,376) | LAMBADA Acc (5,153) | LAMBADA PPL |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['mode']}` | **{r['hellaswag_10k']:.2f}%** | **{r['arc_easy_2.4k']:.2f}%** | "
            f"**{r['lambada_acc_5.1k']:.2f}%** | {r['lambada_ppl']:.1f} |"
        )
    md_text = "\n".join(lines) + "\n"
    md_path = os.path.join(out_dir, "eval_630m_full.md")
    with open(md_path, "w") as f:
        f.write(md_text)
    print("\n" + md_text)
    print(f"Saved to {md_path}")
