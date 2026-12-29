# Required Notice: Copyright 2026 YerevaNN (https://yerevann.com)
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Regenerate README benchmark figures from results/*.json.

Intuitive visual encoding:
- Color = GPU hardware (Blue = A100, Orange-Red = B200)
- Line style / saturation = Simulator & precision:
  - Dashed + hollow circles = unmodified bluesv (FP32 / FP64 baseline)
  - Solid + filled circles  = flash-bluesv (exact FP32 / FP64)
  - Solid + deep crimson triangles = flash-bluesv (FP16 on B200)
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT_DIR, "results")
OUT_DIR = os.path.join(ROOT_DIR, "assets")
os.makedirs(OUT_DIR, exist_ok=True)


def load_map(name):
    with open(os.path.join(RES_DIR, name)) as f:
        data = json.load(f)
    return {(r["suite"], r["n"], r["depth"]): r for r in data}


a100_base_32  = load_map("a100_bluesv_fp32.json")
a100_flash_32 = load_map("a100_flash_fp32.json")
a100_qft_32   = load_map("a100_flash_qft_fp32.json")
a100_base_64  = load_map("a100_bluesv_fp64.json")
a100_flash_64 = load_map("a100_flash_fp64.json")
a100_qft_64   = load_map("a100_flash_qft_fp64.json")

b200_base_32  = load_map("b200_bluesv_fp32.json")
b200_flash_32 = load_map("b200_flash_fp32.json")
b200_flash_16 = load_map("b200_flash_fp16.json")
b200_qaoa_32  = load_map("b200_flash_qaoa_fp32.json")
b200_base_64  = load_map("b200_bluesv_fp64.json")
b200_flash_64 = load_map("b200_flash_fp64.json")
b200_qaoa_64  = load_map("b200_flash_qaoa_fp64.json")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
})

C_A100_BASE  = "#60A5FA"  # Light Blue (dashed)
C_A100_FLASH = "#1D4ED8"  # Deep Blue (solid)
C_B200_BASE  = "#FB923C"  # Light Orange (dashed)
C_B200_FP32  = "#EA580C"  # Bold Orange (solid)
C_B200_FP16  = "#E11D48"  # Vibrant Crimson/Rose (solid, FP16)

# =========================================================================
# Figure 1: 2x2 Grid Matching BlueQubit's Blog Post (FP32 & B200 FP16)
# =========================================================================
fig, axes = plt.subplots(2, 2, figsize=(11.4, 9.8), dpi=300, facecolor="white")
qs = [22, 26, 28, 30]
series_cfg = [
    ("A100 · bluesv (FP32)",       a100_base_32,  C_A100_BASE,  "--", "o", 2.0, "white"),
    ("A100 · flash-bluesv (FP32)", a100_flash_32, C_A100_FLASH, "-",  "o", 2.5, C_A100_FLASH),
    ("B200 · bluesv (FP32)",       b200_base_32,  C_B200_BASE,  "--", "o", 2.0, "white"),
    ("B200 · flash-bluesv (FP32)", b200_flash_32, C_B200_FP32,  "-",  "o", 2.5, C_B200_FP32),
    ("B200 · flash-bluesv (FP16)", b200_flash_16, C_B200_FP16,  "-",  "^", 2.6, C_B200_FP16),
]
panels = [
    (0, 0, 10,  False, "Simulation only · depth 10"),
    (0, 1, 100, False, "Simulation only · depth 100"),
    (1, 0, 10,  True,  "End to end (compile + sim) · depth 10"),
    (1, 1, 100, True,  "End to end (compile + sim) · depth 100"),
]

for r, c, depth, e2e, title in panels:
    ax = axes[r, c]
    ax.set_facecolor("white")
    vals = {}
    for label, mp, color, ls, mk, lw, mfc in series_cfg:
        y = [mp[("randcirc", n, depth)]["run_s"] + (mp[("randcirc", n, depth)]["compile_s"] if e2e else 0.0) for n in qs]
        vals[label] = y
        ax.plot(
            qs, y, label=label, color=color, linestyle=ls, marker=mk,
            linewidth=lw, markersize=6.8 if mk == "o" else 7.2,
            markerfacecolor=mfc,
            markeredgecolor=color if mfc == "white" else "white",
            markeredgewidth=1.4 if mfc == "white" else 0.9,
            zorder=6 if mk == "^" else (5 if ls == "-" else 4),
        )
    ax.set_yscale("log")
    ax.set_xticks(qs)
    ax.set_xlim(21.2, 31.0)
    if not e2e:
        ax.set_ylim(1.0e-4, 8.0)
    elif depth == 10:
        ax.set_ylim(2.5e-3, 10.0)
    else:
        ax.set_ylim(1.0e-2, 10.0)

    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}" if v >= 0.001 else f"{v:.4f}"))
    ax.grid(True, which="major", axis="y", color="#E2E8F0", linewidth=0.8, zorder=1)
    ax.grid(True, which="minor", axis="y", color="#F1F5F9", linewidth=0.5, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A", loc="left", pad=8)
    if c == 0:
        ax.set_ylabel("Time (s)", fontsize=11, color="#334155")
    if r == 1:
        ax.set_xlabel("Qubits", fontsize=11, color="#334155")

    a_b  = vals["A100 · bluesv (FP32)"][-1]
    a_f  = vals["A100 · flash-bluesv (FP32)"][-1]
    b_b  = vals["B200 · bluesv (FP32)"][-1]
    b_f  = vals["B200 · flash-bluesv (FP32)"][-1]
    b_16 = vals["B200 · flash-bluesv (FP16)"][-1]
    txt = (
        f"@ 30 qubits:\n"
        f"A100 FP32:  {a_b/a_f:.2f}× vs A100 bluesv\n"
        f"B200 FP32:  {b_b/b_f:.2f}× vs B200  ({a_b/b_f:.2f}× vs A100)\n"
        f"B200 FP16:  {b_b/b_16:.2f}× vs B200  ({a_b/b_16:.2f}× vs A100)"
    )
    ax.text(
        0.97, 0.04, txt, transform=ax.transAxes, ha="right", va="bottom",
        fontsize=8.3, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.9),
        zorder=7,
    )

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(
    handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.962),
    ncol=3, frameon=True, facecolor="white", edgecolor="#E2E8F0",
    fontsize=9.3, columnspacing=1.4, handlelength=2.4,
)
fig.suptitle(
    "flash-bluesv vs. bluesv — Single-GPU Random Brickwork Circuits (U3 + CZ)",
    fontsize=12.8, fontweight="bold", color="#0F172A", y=0.992,
)
fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.905])
fig.savefig(os.path.join(OUT_DIR, "fig1_blog_comparison_fp32.png"), dpi=300)
plt.close(fig)

# =========================================================================
# Figure 2: FP64 Scaling (depth 100) + Workload Speedup Summary
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4), dpi=300, facecolor="white",
                               gridspec_kw={"width_ratios": [1.05, 1.25]})
fp64_series = [
    ("A100 · bluesv (baseline)", a100_base_64,  C_A100_BASE,  "--", "o", 2.0, "white"),
    ("A100 · flash-bluesv",      a100_flash_64, C_A100_FLASH, "-",  "o", 2.6, C_A100_FLASH),
    ("B200 · bluesv (baseline)", b200_base_64,  C_B200_BASE,  "--", "o", 2.0, "white"),
    ("B200 · flash-bluesv",      b200_flash_64, C_B200_FP32,  "-",  "o", 2.6, C_B200_FP32),
]
vals64 = {}
for label, mp, color, ls, mk, lw, mfc in fp64_series:
    y = [mp[("randcirc", n, 100)]["run_s"] for n in qs]
    vals64[label] = y
    ax1.plot(qs, y, label=label, color=color, linestyle=ls, marker=mk, linewidth=lw, markersize=6.8,
             markerfacecolor=mfc, markeredgecolor=color if mfc == "white" else "white",
             markeredgewidth=1.4 if mfc == "white" else 1.0, zorder=5 if ls == "-" else 4)
ax1.set_yscale("log"); ax1.set_xticks(qs); ax1.set_xlim(21.2, 31.0); ax1.set_ylim(2e-3, 18.0)
ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax1.grid(True, which="major", axis="y", color="#E2E8F0", linewidth=0.8)
ax1.grid(True, which="minor", axis="y", color="#F1F5F9", linewidth=0.5)
ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
ax1.set_title("FP64 (IEEE-754 Exact DMMA) · depth 100", fontsize=11.5, fontweight="bold", color="#0F172A", loc="left", pad=8)
ax1.set_xlabel("Qubits", fontsize=11, color="#334155"); ax1.set_ylabel("Simulation Time (s)", fontsize=11, color="#334155")
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8)

sp64_a  = vals64["A100 · bluesv (baseline)"][-1] / vals64["A100 · flash-bluesv"][-1]
sp64_b  = vals64["B200 · bluesv (baseline)"][-1] / vals64["B200 · flash-bluesv"][-1]
sp64_ba = vals64["A100 · bluesv (baseline)"][-1] / vals64["B200 · flash-bluesv"][-1]
ax1.text(0.97, 0.05,
         f"@ 30 qubits (FP64):\nA100 flash-bluesv:  {sp64_a:.2f}× vs A100 bluesv\nB200 flash-bluesv:  {sp64_b:.2f}× vs B200 bluesv\nB200 flash-bluesv:  {sp64_ba:.2f}× vs A100 bluesv",
         transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.6, color="#0F172A",
         bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.9))

workloads = ["QFT (n=28)", "randcirc (n=30, d=100)", "randcirc (n=32, d=30)*", "QAOA p=5 (n=28)", "QV (n=28)"]
sp_a100_32 = [
    a100_base_32[("qft", 28, 0)]["run_s"] / a100_qft_32[("qft", 28, 0)]["run_s"],
    a100_base_32[("randcirc", 30, 100)]["run_s"] / a100_flash_32[("randcirc", 30, 100)]["run_s"],
    0.0,
    a100_base_32[("qaoa_p5", 28, 0)]["run_s"] / a100_qft_32[("qaoa_p5", 28, 0)]["run_s"],
    a100_base_32[("qv", 28, 0)]["run_s"] / a100_flash_32[("qv", 28, 0)]["run_s"],
]
sp_a100_64 = [
    a100_base_64[("qft", 28, 0)]["run_s"] / a100_qft_64[("qft", 28, 0)]["run_s"],
    a100_base_64[("randcirc", 30, 100)]["run_s"] / a100_flash_64[("randcirc", 30, 100)]["run_s"],
    0.0,
    a100_base_64[("qaoa_p5", 28, 0)]["run_s"] / a100_qft_64[("qaoa_p5", 28, 0)]["run_s"],
    a100_base_64[("qv", 28, 0)]["run_s"] / a100_flash_64[("qv", 28, 0)]["run_s"],
]
sp_b200_16 = [
    0.0,
    b200_base_32[("randcirc", 30, 100)]["run_s"] / b200_flash_16[("randcirc", 30, 100)]["run_s"],
    1.8459 / 0.4654,
    0.0,
    0.0,
]
sp_b200_32 = [
    b200_base_32[("qft", 28, 0)]["run_s"] / 0.0239,
    b200_base_32[("randcirc", 30, 100)]["run_s"] / b200_flash_32[("randcirc", 30, 100)]["run_s"],
    1.9192 / 1.0651,
    b200_base_32[("qaoa_p5", 28, 0)]["run_s"] / b200_qaoa_32[("qaoa_p5", 28, 0)]["run_s"],
    b200_base_32[("qv", 28, 0)]["run_s"] / b200_flash_32[("qv", 28, 0)]["run_s"],
]
sp_b200_64 = [
    b200_base_64[("qft", 28, 0)]["run_s"] / 0.0346,
    b200_base_64[("randcirc", 30, 100)]["run_s"] / b200_flash_64[("randcirc", 30, 100)]["run_s"],
    4.4695 / 2.0863,
    b200_base_64[("qaoa_p5", 28, 0)]["run_s"] / b200_qaoa_64[("qaoa_p5", 28, 0)]["run_s"],
    b200_base_64[("qv", 28, 0)]["run_s"] / b200_qaoa_64[("qv", 28, 0)]["run_s"],
]

y_pos = np.arange(len(workloads)); h = 0.155
for vals_b, off, col, lbl in [
    (sp_a100_32, -2.0*h, "#3B82F6", "A100 · FP32"),
    (sp_a100_64, -1.0*h, "#1E3A8A", "A100 · FP64"),
    (sp_b200_16,  0.0*h, "#E11D48", "B200 · FP16 (vs FP32)"),
    (sp_b200_32, +1.0*h, "#F97316", "B200 · FP32"),
    (sp_b200_64, +2.0*h, "#7C2D12", "B200 · FP64"),
]:
    rects = ax2.barh(y_pos + off, vals_b, height=h, color=col, label=lbl, edgecolor="white", linewidth=0.5, zorder=3)
    for rect, v in zip(rects, vals_b):
        if v > 0.01:
            ax2.text(v + 0.14, rect.get_y() + rect.get_height()/2, f"{v:.2f}×",
                     va="center", ha="left", fontsize=7.8, color="#1E293B", fontweight="bold")

ax2.axvline(1.0, color="#64748B", linestyle=":", linewidth=1.2, zorder=2)
ax2.set_yticks(y_pos); ax2.set_yticklabels(workloads, fontsize=9.8, color="#0F172A"); ax2.invert_yaxis()
ax2.set_xlim(0, 13.0)
ax2.set_xlabel("Speedup over unmodified bluesv on the same GPU (higher is better)", fontsize=10, color="#334155")
ax2.set_title("Same-GPU Speedup Across Circuit Families", fontsize=11.5, fontweight="bold", color="#0F172A", loc="left", pad=8)
ax2.grid(True, axis="x", color="#E2E8F0", linewidth=0.8, zorder=1)
ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.3)
ax2.text(0.01, -0.15, "*n=32 requires 16–64 GiB (OOM on A100-40GB); B200 FP16 scales to n=35 (128 GiB) in 4.83 s.",
         transform=ax2.transAxes, fontsize=7.9, color="#64748B")

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig2_fp64_and_workloads.png"), dpi=300)
plt.close(fig)
print("Regenerated figures in assets/")
