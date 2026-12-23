"""
Generates 4 clean, academic-style figures matching the palette and restraint of MemSP (ICML):
  - Muted palette: slate gray (#9aa5b1), steel blue (#3b75af), terracotta (#d97742), sage (#4d9a6a)
  - Clean serif typography, minimal gridlines, top frameless legends, zero clutter.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(__file__)
RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "font.size": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#cbd5e1",
    "grid.alpha": 0.45,
    "grid.linewidth": 0.6,
    "figure.dpi": 220,
})

# Muted academic palette matching MemSP Figures 2-3
PAL = {
    "gray":   "#9aa5b1",   # baseline / full causal
    "blue":   "#3b75af",   # Grid2D
    "orange": "#d97742",   # Gemma-2 / Standard FIM
    "green":  "#4d9a6a",   # Hybrid Grid2D + MemTail
    "slate":  "#52606d",   # MemTail / dark accent
}


def make_fig1_concept():
    """Clean 3-panel 2D batch grid diagram: shows which cells in the (K x L) batch
    a query token at (Row 2, col c) attends to in Standard, Grid2D, and MemTail."""
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), gridspec_kw={"wspace": 0.16})

    K, L = 4, 12
    qr, qc = 2, 6  # highlighted query token at (Row 2, col 6)

    panels = [
        (
            "(a) Standard shuffled batch",
            "Rows are unrelated docs.\nQuery only sees its own row.",
            "standard",
        ),
        (
            "(b) 2D-Causal (consecutive pages)",
            "Rows are pages of one doc.\nQuery sees upper-left rectangle.",
            "grid2d",
        ),
        (
            "(c) Row-Tail (compact memory)",
            "Rows are pages of one doc.\nQuery sees own row + past tails.",
            "memtail",
        ),
    ]

    row_labels_std = ["Doc A", "Doc X", "Doc M", "Doc Q"]
    row_labels_g2d = ["Page 1", "Page 2", "Page 3", "Page 4"]

    for ax, (title, subtitle, mode) in zip(axes, panels):
        ax.set_xlim(-2.2, L + 0.4)
        ax.set_ylim(-1.1, K + 1.55)
        ax.axis("off")

        ax.text(L / 2, K + 1.25, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1e293b")
        ax.text(L / 2, K + 0.55, subtitle, ha="center", va="center", fontsize=8.5, color="#475569", linespacing=1.35)

        for r in range(K):
            y = K - 1 - r  # Row 0 at top, Row 3 at bottom
            rlab = row_labels_std[r] if mode == "standard" else row_labels_g2d[r]
            ax.text(-0.25, y + 0.42, rlab, ha="right", va="center", fontsize=8.6,
                    fontweight="bold" if r == qr else "normal",
                    color="#0f172a" if (mode != "standard" or r == qr) else "#94a3b8")

            for c in range(L):
                is_q = (r == qr and c == qc)
                if mode == "standard":
                    att = (r == qr and c <= qc)
                    unrelated = (r != qr)
                elif mode == "grid2d":
                    att = (r <= qr and c <= qc)
                    unrelated = False
                else:  # memtail
                    att = (r == qr and c <= qc) or (r < qr and c >= L - 2)
                    unrelated = False

                if is_q:
                    fc, ec, lw = "#d97742", "#9a3412", 1.6
                elif att:
                    fc = PAL["blue"] if mode != "memtail" else (PAL["blue"] if r == qr else PAL["green"])
                    ec, lw = "#ffffff", 0.8
                elif unrelated:
                    fc, ec, lw = "#f1f5f9", "#e2e8f0", 0.7
                else:
                    fc, ec, lw = "#f8fafc", "#cbd5e1", 0.7

                rect = FancyBboxPatch((c + 0.06, y + 0.08), 0.88, 0.72,
                                      boxstyle="round,pad=0.02",
                                      facecolor=fc, edgecolor=ec, lw=lw)
                ax.add_patch(rect)
                if is_q:
                    ax.text(c + 0.5, y + 0.44, "q", ha="center", va="center",
                            fontsize=9.2, fontweight="bold", color="#ffffff")

        # Column indicator under the grid
        ax.text(qc + 0.5, -0.35, "col c", ha="center", va="center", fontsize=8.2, color="#9a3412", fontweight="bold")
        ax.annotate("", xy=(qc + 0.5, 0.04), xytext=(qc + 0.5, -0.20),
                    arrowprops=dict(arrowstyle="->", color="#9a3412", lw=0.9))

        # Legend / note under each panel
        if mode == "standard":
            ax.text(L / 2, -0.88, "No cross-row KV reuse", ha="center", va="center", fontsize=8.3, color="#64748b")
        elif mode == "grid2d":
            ax.text(L / 2, -0.88, "Right side of past rows skipped (→ 63% attn)", ha="center", va="center", fontsize=8.3, color="#3b75af", fontweight="bold")
        else:
            ax.text(L / 2, -0.88, "Only past row tails kept (→ 30% attn, 30% KV)", ha="center", va="center", fontsize=8.3, color="#2f7a4d", fontweight="bold")

    plt.savefig(os.path.join(FIG_DIR, "fig1_concept.png"), bbox_inches="tight")
    plt.close()


def make_fig2_speed():
    with open(os.path.join(RES_DIR, "h100_kernel_bench.json")) as f:
        kdata = json.load(f)

    contexts = [4096, 8192, 16384]
    lookup = {(r["T"], r["variant"]): r["speedup_vs_causal"] for r in kdata}

    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    x = np.arange(len(contexts))
    w = 0.20

    series = [
        ("Full Causal", [1.0, 1.0, 1.0], PAL["gray"]),
        ("2D-Causal + Bridge", [lookup[(t, "tile_grid2d_patch")] for t in contexts], PAL["blue"]),
        ("2D-Causal", [lookup[(t, "tile_grid2d_strict")] for t in contexts], "#6baed6"),
        ("Row-Tail (M=128)", [lookup[(t, "mem_tail_M128")] for t in contexts], PAL["green"]),
    ]

    for i, (lbl, vals, col) in enumerate(series):
        offset = (i - 1.5) * w
        bars = ax.bar(x + offset, vals, w, label=lbl, color=col, edgecolor="#334155", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}×", ha="center", va="bottom", fontsize=8.8, color="#1e293b")

    ax.axhline(1.0, color="#64748b", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["4,096 (4K)", "8,192 (8K)", "16,384 (16K)"])
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("H100 forward+backward speedup")
    ax.set_ylim(0.8, 1.92)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=9.2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_speed_scaling.png"), bbox_inches="tight")
    plt.close()


def make_fig3_2b():
    with open(os.path.join(RES_DIR, "paper_2b_8k_4way.json")) as f:
        data = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    style = {
        "ntp_8192": ("Full Causal", PAL["gray"], "--", "o"),
        "gemma2_interleaved": ("Gemma-2 Interleaved", PAL["orange"], "-.", "s"),
        "tile_grid2d_patch": ("2D-Causal + Bridge", PAL["blue"], "-", "^"),
        "hybrid_grid2d_memtail": ("Cross-Row Hybrid", PAL["green"], "-", "D"),
    }

    for r in data:
        lbl, col, ls, mk = style[r["mode"]]
        xs = [p["tokens_B"] for p in r["curve"]]
        ys = [p["bpb_8k_nat"] for p in r["curve"]]
        ax1.plot(xs, ys, label=lbl, color=col, linestyle=ls, marker=mk, lw=1.9, markersize=5)

    ax1.set_xlabel("Unique FineWeb-Edu tokens (billions)")
    ax1.set_ylabel("Validation BPB at 8K (lower is better)")
    ax1.legend(frameon=False, fontsize=9.0, loc="upper right")

    for r in data:
        lbl, col, _, mk = style[r["mode"]]
        tok_s = r["final"]["tok_s_k"]
        arc = r["arc_easy_2.4k"]
        v2k = r["final"]["val_2k_c"]
        ax2.scatter(tok_s, arc, color=col, marker=mk, s=110, zorder=5, edgecolor="#1e293b", lw=0.7)
        dy = 0.13 if r["mode"] != "gemma2_interleaved" else -0.21
        ax2.annotate(
            f"{lbl}\n(Val@2K: {v2k:.3f})",
            (tok_s, arc),
            xytext=(tok_s, arc + dy),
            ha="center",
            fontsize=8.5,
            color="#1e293b",
        )

    ax2.set_xlabel("8× H100 throughput (k tokens/sec)")
    ax2.set_ylabel("ARC-Easy accuracy (%)")
    ax2.set_xlim(1090, 1345)
    ax2.set_ylim(43.65, 45.15)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_chinchilla_2b.png"), bbox_inches="tight")
    plt.close()


def make_fig4_16k_and_fim():
    with open(os.path.join(RES_DIR, "paper_16k_3way.json")) as f:
        d16 = json.load(f)
    with open(os.path.join(RES_DIR, "paper_fim_code_3way.json")) as f:
        dfim = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))

    names_16 = ["Full Causal\n(16K)", "Gemma-2\nInterleaved", "Cross-Row\nHybrid"]
    cols_16 = [PAL["gray"], PAL["orange"], PAL["green"]]
    toks = [r["tok_s_k"] for r in d16]
    losses = [r["val_16k_nat"] for r in d16]

    bars = ax1.bar(names_16, toks, color=cols_16, width=0.48, edgecolor="#334155", linewidth=0.6)
    for i, b in enumerate(bars):
        h = b.get_height()
        sp = d16[0]["wall_s"] / d16[i]["wall_s"]
        ax1.text(b.get_x() + b.get_width() / 2, h + 18,
                 f"{h:.0f}k tok/s ({sp:.2f}×)\nVal@16K: {losses[i]:.3f}",
                 ha="center", va="bottom", fontsize=9.0, color="#1e293b")
    ax1.set_ylim(0, 1180)
    ax1.set_ylabel("8× H100 throughput (k tokens/sec)")
    ax1.set_title("(a) 16,384-context pretraining (315M tokens)", fontsize=10.5, pad=8)

    psm = next(r for r in dfim if r["mode"] == "standard_psm")
    g2d = next(r for r in dfim if r["mode"] == "grid2d_fim")
    ntp = next(r for r in dfim if r["mode"] == "ntp_only")
    names_f = ["Standard PSM\n(<PRE><SUF><MID>)", "2D-Causal FIM\n(zero sentinels)", "NTP-only\n(prefix control)"]
    accs = [psm["fim_acc"], g2d["fim_acc"], ntp["fim_acc"]]
    ntps = [psm["val_ntp_loss"], g2d["val_ntp_loss"], ntp["val_ntp_loss"]]
    bars2 = ax2.bar(names_f, accs, color=[PAL["orange"], PAL["blue"], PAL["gray"]], width=0.46, edgecolor="#334155", linewidth=0.6)
    bars2[2].set_hatch("//")
    bars2[2].set_alpha(0.75)
    for i, b in enumerate(bars2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.8,
                 f"{h:.1f}% acc\n(NTP: {ntps[i]:.2f})",
                 ha="center", va="bottom", fontsize=9.0, color="#1e293b")
    ax2.set_ylim(0, 94)
    ax2.set_ylabel("Held-out single-token FIM accuracy (%)")
    ax2.set_title("(b) Python code infilling probe (210M tokens)", fontsize=10.5, pad=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_16k_and_fim.png"), bbox_inches="tight")
    plt.close()


def make_fig_exp1_seam():
    with open(os.path.join(RES_DIR, "exp5_audit_5m_mps.json")) as f:
        d = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel (a): Visual diagram of the row-seam blind spot vs seam bridge
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("(a) What breaks at a page boundary—and the fix", fontsize=10.5, pad=8)

    # Top block: Pure Grid2D
    ax1.text(0.15, 9.25, "2D-Causal (no boundary bridge)", fontsize=9.8, fontweight="bold", color="#991b1b")
    # Row 0
    ax1.add_patch(FancyBboxPatch((0.2, 7.6), 1.6, 0.95, boxstyle="round,pad=0.05", facecolor="#dbeafe", edgecolor="#2563eb", lw=1.0))
    ax1.text(1.0, 8.07, "start", ha="center", va="center", fontsize=8.5, color="#1e3a8a")
    ax1.add_patch(FancyBboxPatch((1.95, 7.6), 5.1, 0.95, boxstyle="round,pad=0.05", facecolor="#f1f5f9", edgecolor="#94a3b8", lw=0.8))
    ax1.text(4.5, 8.07, "Row 0: Page 1 (middle tokens)", ha="center", va="center", fontsize=8.5, color="#475569")
    ax1.add_patch(FancyBboxPatch((7.2, 7.6), 2.4, 0.95, boxstyle="round,pad=0.05", facecolor="#fee2e2", edgecolor="#dc2626", lw=1.1))
    ax1.text(8.4, 8.07, "end of Page 1", ha="center", va="center", fontsize=8.5, color="#991b1b", fontweight="bold")
    # Row 1
    ax1.add_patch(FancyBboxPatch((0.2, 5.7), 2.2, 0.95, boxstyle="round,pad=0.05", facecolor="#fef3c7", edgecolor="#d97706", lw=1.2))
    ax1.text(1.3, 6.17, "Row 1: start", ha="center", va="center", fontsize=8.5, color="#92400e", fontweight="bold")
    ax1.add_patch(FancyBboxPatch((2.55, 5.7), 7.05, 0.95, boxstyle="round,pad=0.05", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8))
    ax1.text(6.05, 6.17, "rest of Page 2 ...", ha="center", va="center", fontsize=8.5, color="#64748b")
    # Arrows
    ax1.annotate("", xy=(1.0, 6.72), xytext=(1.0, 7.52), arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.4))
    ax1.annotate("", xy=(2.45, 6.35), xytext=(7.2, 7.58), arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5, ls="--"))
    ax1.text(5.45, 6.95, "blocked! (blind to previous words)", ha="center", va="center", fontsize=8.3, color="#b91c1c", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none", alpha=0.88))

    # Divider
    ax1.plot([0.15, 9.65], [4.95, 4.95], color="#e2e8f0", lw=1.0)

    # Bottom block: Patched Grid2D
    ax1.text(0.15, 4.3, "2D-Causal + Bridge (+1% attention FLOPs)", fontsize=9.8, fontweight="bold", color="#166534")
    # Row 0
    ax1.add_patch(FancyBboxPatch((0.2, 2.65), 1.6, 0.95, boxstyle="round,pad=0.05", facecolor="#dbeafe", edgecolor="#2563eb", lw=1.0))
    ax1.text(1.0, 3.12, "start", ha="center", va="center", fontsize=8.5, color="#1e3a8a")
    ax1.add_patch(FancyBboxPatch((1.95, 2.65), 5.1, 0.95, boxstyle="round,pad=0.05", facecolor="#f1f5f9", edgecolor="#94a3b8", lw=0.8))
    ax1.text(4.5, 3.12, "Row 0: Page 1 (middle tokens)", ha="center", va="center", fontsize=8.5, color="#475569")
    ax1.add_patch(FancyBboxPatch((7.2, 2.65), 2.4, 0.95, boxstyle="round,pad=0.05", facecolor="#dcfce7", edgecolor="#16a34a", lw=1.1))
    ax1.text(8.4, 3.12, "end of Page 1", ha="center", va="center", fontsize=8.5, color="#166534", fontweight="bold")
    # Row 1
    ax1.add_patch(FancyBboxPatch((0.2, 0.75), 2.2, 0.95, boxstyle="round,pad=0.05", facecolor="#dcfce7", edgecolor="#16a34a", lw=1.2))
    ax1.text(1.3, 1.22, "Row 1: start", ha="center", va="center", fontsize=8.5, color="#166534", fontweight="bold")
    ax1.add_patch(FancyBboxPatch((2.55, 0.75), 7.05, 0.95, boxstyle="round,pad=0.05", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8))
    ax1.text(6.05, 1.22, "rest of Page 2 ...", ha="center", va="center", fontsize=8.5, color="#64748b")
    # Arrows
    ax1.annotate("", xy=(1.0, 1.77), xytext=(1.0, 2.57), arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.4))
    ax1.annotate("", xy=(2.45, 1.4), xytext=(7.2, 2.63), arrowprops=dict(arrowstyle="->", color="#16a34a", lw=1.8))
    ax1.text(5.55, 2.0, "1-tile boundary bridge restores context", ha="center", va="center", fontsize=8.3, color="#166534", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none", alpha=0.88))

    # Panel (b): Overall vs Seam Validation Loss (4.7M 1-epoch text8)
    order = ["ntp_4L", "grid2d", "patched_grid2d", "mem_tail_M8"]
    labels = ["Full Causal", "2D-Causal", "2D-Causal +\nBridge", "Row-Tail\n(34% KV)"]
    by_v = {r["variant"]: r for r in d}
    overall = [by_v[k]["val_4L_nat"] for k in order]
    seam = [by_v[k]["seam_nat"] for k in order]

    x = np.arange(len(order))
    w = 0.34
    b1 = ax2.bar(x - w / 2, overall, w, label="Overall val loss", color=PAL["gray"], edgecolor="#334155", linewidth=0.6)
    seam_cols = [PAL["blue"], "#c94c4c", PAL["green"], PAL["green"]]
    b2 = ax2.bar(x + w / 2, seam, w, label="Row-boundary loss (first 8 tok)", color=seam_cols, edgecolor="#334155", linewidth=0.6)

    for b in b1:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, color="#334155")
    for i, b in enumerate(b2):
        h = b.get_height()
        col = "#991b1b" if i == 1 else "#1e293b"
        fw = "bold" if i == 1 else "normal"
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, color=col, fontweight=fw)

    ax2.annotate("Boundary spike", xy=(1 + w / 2 - 0.12, seam[1] - 0.02), xytext=(-0.05, 1.76),
                 arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.1),
                 fontsize=8.5, color="#991b1b", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(1.35, 1.85)
    ax2.set_ylabel("Validation loss (nats, lower is better)")
    ax2.set_title("(b) 4.7M 1-epoch text8 audit: overall vs. boundary loss", fontsize=10.5, pad=8)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1b_exp1_seam.png"), bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    make_fig1_concept()
    make_fig_exp1_seam()
    make_fig2_speed()
    make_fig3_2b()
    make_fig4_16k_and_fim()
    print("Regenerated academic-style figures in:", FIG_DIR)
