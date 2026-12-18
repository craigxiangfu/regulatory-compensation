#!/usr/bin/env python3
"""Generate five publication-grade vector PDF (+ 300-DPI PNG preview) figures for the Final Report.

Print-Legibility Design System (1:1 scale at 7.26 in LaTeX linewidth with 0.62 in margins):
- Zero downscaling in LaTeX (width=\linewidth) so every label renders at true 7.5-9.5 pt print size.
- Refined warm editorial palette harmonized across all panels.
- Explicit TF motif annotations on chr7:139.88M (upstream ETS activator CTTCCT + de novo GFI1/GFI1B
  repressor AATCACAG) and selectable vector text (fonttype 42) in Avenir Next + Menlo monospace.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Rectangle
import matplotlib.ticker as mticker
import numpy as np

PROJ = Path(__file__).resolve().parents[2]
CACHE = Path(os.path.expanduser("~/Library/Caches/coms-w4762-rescue"))
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

# === Refined Warm Editorial Palette ===
INK         = "#1E242B"
SLATE_700   = "#3D4852"
SLATE_600   = "#52606D"
SLATE_500   = "#7B8794"
SLATE_400   = "#9AA5B1"
SLATE_300   = "#CBD2D9"
SLATE_200   = "#E4E7EB"
SLATE_100   = "#F2F4F7"
SLATE_50    = "#FAFBFD"

COBALT_700  = "#2B5B84"
COBALT_600  = "#3A72A1"
COBALT_400  = "#74A4C9"
COBALT_100  = "#DCE9F3"
COBALT_50   = "#F1F6FA"

OCHRE_700   = "#B85D19"
OCHRE_600   = "#CE732E"
OCHRE_400   = "#E29B63"
OCHRE_100   = "#FBE9DA"

EMER_700    = "#2A7B5F"
EMER_600    = "#399173"
EMER_400    = "#74B89E"
EMER_100    = "#DCF0E8"
EMER_50     = "#F1F8F5"

TEAL_700    = "#1E6B7B"
TEAL_400    = "#6FAEB8"
TEAL_100    = "#DCEEEF"

PLUM_700    = "#6A4C93"
PLUM_400    = "#A68FC5"
PLUM_100    = "#EFEAF6"

CRIMSON_700 = "#B23A48"
CRIMSON_500 = "#C75160"
CRIMSON_400 = "#DE8893"
CRIMSON_100 = "#F8E1E4"
CRIMSON_50  = "#FCF4F5"

MONO = "Menlo"
FIG_W = 7.26  # Exact match to \linewidth under 0.62 in letterpaper margins (1:1 print scale!)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Avenir Next", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 8.6,
    "axes.labelsize": 8.6,
    "axes.labelcolor": SLATE_700,
    "axes.titlesize": 9.3,
    "axes.titleweight": "semibold",
    "axes.titlecolor": INK,
    "axes.facecolor": SLATE_50,
    "axes.edgecolor": SLATE_300,
    "axes.linewidth": 0.65,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "xtick.color": SLATE_600,
    "ytick.color": SLATE_600,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.60,
    "ytick.major.width": 0.60,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def fmt_signed(val: float, decimals: int = 2) -> str:
    s = f"{val:+.{decimals}f}"
    return s.replace("-", "\u2212")


def load_json(rel: str) -> dict:
    return json.loads((PROJ / rel).read_text())


def style_grid(ax, axis: str = "x") -> None:
    ax.grid(True, axis=axis, color="#E8ECF1", linewidth=0.55, alpha=0.90, zorder=0)
    ax.set_axisbelow(True)


def draw_ci_bar(ax, lo: float, hi: float, y: float, color: str,
                lw: float = 1.65, cap: float = 0.16, alpha: float = 1.0, zorder: int = 3) -> None:
    ax.plot([lo, hi], [y, y], color=color, lw=lw, alpha=alpha, solid_capstyle="round", zorder=zorder)
    ax.plot([lo, lo], [y - cap, y + cap], color=color, lw=lw * 0.65, alpha=alpha, zorder=zorder)
    ax.plot([hi, hi], [y - cap, y + cap], color=color, lw=lw * 0.65, alpha=alpha, zorder=zorder)


# =============================================================================
# FIGURE 1: Minimalist Genomics Mechanism Schematic + Sculptural 3-Stage Arc
# =============================================================================
def make_fig1_workflow() -> None:
    ng = load_json("results/clean-encoder-v2-2026-12-05/nested-gamma/nested-gamma-utility-results.json")
    v1_e2 = load_json("results/e2-k562-ranking-2026-11-29/results.json")
    abst = load_json("results/abstention-and-hepg2-2026-12-06/abstention-policy-v2.json")

    v1_act = v1_e2["arms"]["activity"]["policies"]["fixed"]["utility"]
    v2_lv = ng["fixed_gamma_1"]["utility"]["levels"]
    ab_gl = abst["dense_k562"]["slot"]["global_locked_outer_test"]["arms"]

    fig = plt.figure(figsize=(FIG_W, 2.18))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.36, 1.04], wspace=0.30)

    # ----- (a) Open-Canvas Genomics Schematic (Print-Legible >= 7.5 pt) -----
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_title("(a) Enhancer compensation vs. generic activation",
                 loc="left", fontsize=9.3, weight="semibold", color=INK, pad=13)

    ax.add_patch(FancyBboxPatch((0.055, 0.185), 0.395, 0.285,
                 boxstyle="round,pad=0.004,rounding_size=0.022",
                 facecolor=SLATE_50, edgecolor="none", zorder=0))
    ax.add_patch(FancyBboxPatch((0.540, 0.185), 0.395, 0.285,
                 boxstyle="round,pad=0.004,rounding_size=0.022",
                 facecolor=SLATE_50, edgecolor="none", zorder=0))

    # Top track: 200-bp enhancer DNA strand (terminates cleanly before right motif label)
    y_dna = 0.800
    ax.plot([0.02, 0.775], [y_dna, y_dna], color=SLATE_300, lw=1.8, solid_capstyle="round", zorder=1)
    ax.text(0.02, y_dna + 0.098, "200-bp enhancer", ha="left", va="center",
            fontsize=7.6, color=SLATE_500)

    ax.add_patch(FancyBboxPatch((0.06, y_dna - 0.042), 0.20, 0.084,
                 boxstyle="round,pad=0.004,rounding_size=0.028",
                 facecolor=SLATE_100, edgecolor=SLATE_400, linewidth=0.85, zorder=2))
    ax.text(0.16, y_dna, "distal site", ha="center", va="center",
            fontsize=7.6, color=SLATE_600, zorder=3)

    ax.add_patch(FancyBboxPatch((0.445, y_dna - 0.048), 0.320, 0.096,
                 boxstyle="round,pad=0.004,rounding_size=0.032",
                 facecolor=EMER_50, edgecolor=EMER_400, linewidth=0.95, zorder=2))

    seq_xs = [0.505, 0.555, 0.605, 0.655, 0.705]
    ax.text(0.425, y_dna + 0.105, "H", ha="right", va="center",
            fontsize=8.0, weight="semibold", color=COBALT_700)
    for idx, (cx, ch) in enumerate(zip(seq_xs, "AATTA")):
        ax.text(cx, y_dna + 0.105, ch, ha="center", va="center",
                fontsize=8.4, fontfamily=MONO,
                color=COBALT_700 if idx == 3 else SLATE_500,
                weight="bold" if idx == 3 else "normal")
    ax.text(0.425, y_dna, "L", ha="right", va="center",
            fontsize=8.0, weight="semibold", color=CRIMSON_700,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0), zorder=3)
    for idx, (cx, ch) in enumerate(zip(seq_xs, "AATCA")):
        ax.text(cx, y_dna, ch, ha="center", va="center",
                fontsize=8.5, fontfamily=MONO,
                color=CRIMSON_700 if idx == 3 else INK,
                weight="bold" if idx == 3 else "normal")
    ax.text(0.785, y_dna, "GFI1/GFI1B\nrepressor", ha="left", va="center",
            fontsize=7.4, color=CRIMSON_700, linespacing=1.12, zorder=3)

    # Curved edit arcs
    ax.scatter([0.16], [y_dna - 0.062], marker="v", s=24, color=CRIMSON_500, zorder=4)
    ax.annotate("", xy=(0.195, 0.562), xytext=(0.162, y_dna - 0.084),
                arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.20",
                                lw=0.95, color=CRIMSON_400, ls="--", connectionstyle="arc3,rad=0.12"))
    ax.text(0.215, 0.650, "distal edit (>10 bp)", ha="left", va="center",
            fontsize=7.5, color=CRIMSON_700)

    ax.scatter([0.580], [y_dna - 0.066], marker="v", s=24, color=EMER_700, zorder=4)
    ax.annotate("", xy=(0.640, 0.562), xytext=(0.585, y_dna - 0.088),
                arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.20",
                                lw=1.05, color=EMER_600, connectionstyle="arc3,rad=-0.12"))
    ax.text(0.652, 0.650, "2nd edit (98–99)", ha="left", va="center",
            fontsize=7.5, color=EMER_700, weight="semibold")

    def draw_response(x_left, x_right, title, subtitle, sub_col, h_after, l_after, l_col, show_gap_label):
        y_base = 0.195
        y_top = 0.460
        y_H0 = 0.335
        y_L0 = 0.232
        ax.plot([x_left, x_left], [y_base, y_top], color=SLATE_300, lw=0.8)
        ax.plot([x_left, x_right], [y_base, y_base], color=SLATE_300, lw=0.8)
        ax.plot([x_left, x_right], [y_H0, y_H0], color=COBALT_400, lw=0.85, ls=":", zorder=1)
        ax.text(x_right + 0.010, y_H0, r"$y_H$", ha="left", va="center", fontsize=7.6, color=COBALT_700)

        ax.text(x_left, y_top + 0.025, title, ha="left", va="bottom",
                fontsize=8.2, weight="semibold", color=INK)

        xh1, xh2 = x_left + 0.055, x_left + 0.140
        ax.plot([xh1, xh2], [y_H0, h_after], color=COBALT_600 if abs(h_after - y_H0) < 0.01 else CRIMSON_500,
                lw=1.6, zorder=2)
        ax.scatter([xh1], [y_H0], facecolor="white", edgecolor=COBALT_700, s=28, lw=1.15, zorder=3)
        ax.scatter([xh2], [h_after], facecolor=COBALT_600, edgecolor=COBALT_700, s=34, lw=1.0, zorder=4)
        ax.text(0.5 * (xh1 + xh2), y_base - 0.022, "H", ha="center", va="top",
                fontsize=7.8, weight="semibold", color=COBALT_700)

        xl1, xl2 = x_left + 0.235, x_left + 0.320
        ax.plot([xl1, xl2], [y_L0, l_after], color=l_col, lw=1.7, zorder=2)
        ax.scatter([xl1], [y_L0], facecolor="white", edgecolor=CRIMSON_700, s=28, lw=1.15, zorder=3)
        ax.scatter([xl2], [l_after], facecolor=l_col, edgecolor=l_col, s=34, lw=1.0, zorder=4)
        ax.text(0.5 * (xl1 + xl2), y_base - 0.022, "L", ha="center", va="top",
                fontsize=7.8, weight="semibold", color=l_col)

        if abs(h_after - y_H0) > 0.02:
            ax.annotate("", xy=(xh2 + 0.020, h_after), xytext=(xh2 + 0.020, y_H0),
                        arrowprops=dict(arrowstyle="<->", color=CRIMSON_700, lw=0.85, mutation_scale=6.5))
            ax.text(xh2 + 0.030, 0.5 * (h_after + y_H0), r"$|\Delta_H|$", ha="left", va="center",
                    fontsize=7.5, color=CRIMSON_700, weight="semibold")
        else:
            ax.text(0.5 * (xh1 + xh2), y_H0 + 0.036, r"$\Delta_H \!\approx\! 0$", ha="center", va="bottom",
                    fontsize=7.5, color=COBALT_700)

        if show_gap_label:
            ax.annotate("", xy=(xl1 - 0.018, y_H0), xytext=(xl1 - 0.018, y_L0),
                        arrowprops=dict(arrowstyle="<->", color=EMER_700, lw=0.85, mutation_scale=6.5))
            ax.text(xl1 - 0.028, 0.5 * (y_H0 + y_L0), r"$D$", ha="right", va="center",
                    fontsize=7.5, color=EMER_700, weight="semibold")

        ax.text(0.5 * (x_left + x_right), 0.025, subtitle, ha="center", va="center",
                fontsize=7.5, color=sub_col, weight="semibold")

    draw_response(0.062, 0.440, "Generic activator",
                  r"Lifts both · large $|\Delta_H|$", CRIMSON_700,
                  h_after=0.440, l_after=0.318, l_col=CRIMSON_500, show_gap_label=False)

    draw_response(0.548, 0.926, "Compensatory edit",
                  r"Repairs L · spares H ($U>0$)", EMER_700,
                  h_after=0.337, l_after=0.333, l_col=EMER_700, show_gap_label=True)

    ax.text(0.016, 0.33, "Activity", ha="center", va="center", rotation=90,
            fontsize=7.8, color=SLATE_500)

    # ----- (b) Three-Stage Empirical Arc -----
    ax2 = fig.add_subplot(gs[1])
    style_grid(ax2, axis="x")

    ax2.axvspan(0.0, 0.62, color=EMER_50, alpha=0.68, zorder=0)
    ax2.axvline(0.0, color=CRIMSON_700, ls="--", lw=0.95, zorder=2)

    y1 = 2.30
    draw_ci_bar(ax2, v1_act["locus_ci95"][0], v1_act["locus_ci95"][1], y1, SLATE_500, lw=1.5, cap=0.07)
    ax2.scatter([v1_act["mean"]], [y1], facecolor="white", edgecolor=SLATE_600,
                marker="o", s=32, linewidths=1.25, zorder=4)
    ax2.text(v1_act["mean"], y1 + 0.14, fmt_signed(v1_act["mean"], 2), ha="center", va="bottom",
             fontsize=7.8, color=SLATE_600, weight="semibold")

    s2_items = [
        (1.38, v2_lv["activity"], COBALT_400, COBALT_700, "o", "Activity"),
        (1.14, v2_lv["aware"], OCHRE_400, OCHRE_700, "s", "Aware"),
        (0.90, v2_lv["aware_resolved15"], EMER_400, EMER_700, "^", "Res15"),
    ]
    for y, st, fc, ec, mk, lab in s2_items:
        draw_ci_bar(ax2, st["locus_ci95"][0], st["locus_ci95"][1], y, ec, lw=1.4, cap=0.06)
        ax2.scatter([st["mean"]], [y], facecolor=fc, edgecolor=ec, marker=mk,
                    s=26, linewidths=0.9, zorder=4, label=lab)

    s3_items = [
        (0.24, ab_gl["activity"], COBALT_400, COBALT_700, "o"),
        (0.00, ab_gl["aware"], OCHRE_400, OCHRE_700, "s"),
        (-0.24, ab_gl["aware_resolved15"], EMER_400, EMER_700, "^"),
    ]
    for y, st, fc, ec, mk in s3_items:
        draw_ci_bar(ax2, st["utility_ci95"][0], st["utility_ci95"][1], y, ec, lw=1.6, cap=0.065)
        ax2.scatter([st["utility_mean"]], [y], facecolor=ec, edgecolor="white", marker=mk,
                    s=36, linewidths=0.65, zorder=4)

    ax2.axhline(1.84, color=SLATE_200, lw=0.60)
    ax2.axhline(0.56, color=SLATE_200, lw=0.60)

    ax2.annotate("", xy=(0.015, 1.64), xytext=(-0.415, 1.64),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.20",
                                 color=COBALT_700, lw=1.1))
    ax2.text(-0.21, 1.70, "+0.44 pretrain", ha="center", va="bottom",
             fontsize=7.6, color=COBALT_700, weight="semibold")

    ax2.text(0.03, 2.50, "No edit (0)", ha="left", va="bottom", fontsize=7.6,
             color=CRIMSON_700, weight="semibold")
    ax2.text(0.225, 1.14, "within\n±0.10", ha="left", va="center",
             fontsize=7.5, color=SLATE_600)
    ax2.text(0.300, 0.00, "+0.13 to +0.14\n(CIs > 0)", ha="left", va="center",
             fontsize=7.3, color=EMER_700, weight="semibold")

    ax2.set_yticks([y1, 1.14, 0.00])
    ax2.set_yticklabels(["1-cell v1\n(always)", "3-cell v2\n(always)", "v2 + gate\n(Û ≥ 0.15)"],
                        fontsize=8.0, color=SLATE_700)
    ax2.set_xlim(-0.58, 0.62)
    ax2.set_ylim(-0.52, 2.90)
    ax2.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax2.set_xlabel(r"K562 net utility ($\log_2$, 63 loci)", fontsize=8.5)
    ax2.set_title("(b) Three-stage empirical arc", loc="left", fontsize=9.3, pad=16)
    ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.04, 1.14),
               ncol=3, fontsize=7.6, handletextpad=0.20, columnspacing=0.65)

    fig.subplots_adjust(left=0.01, right=0.985, bottom=0.21, top=0.825)
    fig.savefig(OUT / "fig1_workflow.pdf")
    fig.savefig(OUT / "fig1_workflow.png", dpi=300)
    plt.close(fig)


def load_interaction_arrays() -> tuple[np.ndarray, np.ndarray]:
    splits = load_json("k562-splits.json")
    directions = splits["directions"]
    I_list, seI_list = [], []
    with gzip.open(CACHE / "dense-quartets.tsv.gz", "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        idx = {c: i for i, c in enumerate(header)}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            el = f[idx["element"]]
            if el not in directions or f[idx["cell_type"]] != "K562":
                continue
            high = directions[el]["high_allele"]
            pH, pL = ("ref", "alt") if high == "R" else ("alt", "ref")
            yH = float(f[idx[pH + "_log2FC"]])
            yL = float(f[idx[pL + "_log2FC"]])
            yHm = float(f[idx[pH + "_edit_log2FC"]])
            yLm = float(f[idx[pL + "_edit_log2FC"]])
            seH = float(f[idx[pH + "_log2FC_SE"]])
            seL = float(f[idx[pL + "_log2FC_SE"]])
            seHm = float(f[idx[pH + "_edit_log2FC_SE"]])
            seLm = float(f[idx[pL + "_edit_log2FC_SE"]])
            I_list.append((yLm - yL) - (yHm - yH))
            seI_list.append(np.sqrt(seHm**2 + seLm**2 + seH**2 + seL**2))
    return np.asarray(I_list), np.asarray(seI_list)


# =============================================================================
# FIGURE 2: Tail-Highlighted Noise, Dumbbell Pretraining Leap, Tabular Hierarchy
# =============================================================================
def make_fig2_data_and_encoder() -> None:
    I_arr, seI_arr = load_interaction_arrays()
    enc = load_json("results/clean-encoder-v2-2026-12-05/encoder-audit.json")
    ng = load_json("results/clean-encoder-v2-2026-12-05/nested-gamma/nested-gamma-utility-results.json")
    v1_e2 = load_json("results/e2-k562-ranking-2026-11-29/results.json")
    ra = load_json("results/reanalysis-2026-11-14-corrected/reanalysis.json")
    eda = load_json("report/figures/eda-stats.json")
    zi = load_json("results/mechanistic-and-extensions-2026-12-05/zero-interaction-ablation.json")["dense_63_loci"]
    t2 = load_json("results/mechanistic-and-extensions-2026-12-05/upstream-matched-baselines.json")["models"]

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.32),
                             gridspec_kw={"width_ratios": [0.95, 1.02, 1.66]})

    # ----- (a) Interaction vs. 4-state noise -----
    ax = axes[0]
    style_grid(ax, axis="y")
    bins = np.linspace(-2.1, 2.1, 49)
    counts, edges = np.histogram(I_arr, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bw = edges[1] - edges[0]
    thresh = 1.96 * eda["I_median_SE"]

    core_mask = np.abs(centers) <= thresh
    ax.bar(centers[core_mask], counts[core_mask], width=bw * 0.92,
           color=SLATE_200, edgecolor=SLATE_400, linewidth=0.40, zorder=2)
    ax.bar(centers[~core_mask], counts[~core_mask], width=bw * 0.92,
           color=EMER_400, edgecolor=EMER_700, linewidth=0.40, zorder=2, label="Resolved")

    grid = np.linspace(-2.1, 2.1, 260)
    null_dens = np.zeros_like(grid)
    inv_sqrt2pi = 1.0 / np.sqrt(2.0 * np.pi)
    for start in range(0, len(seI_arr), 10000):
        s = seI_arr[start:start + 10000, None]
        null_dens += np.sum(np.exp(-0.5 * (grid[None, :] / s) ** 2) * (inv_sqrt2pi / s), axis=0)
    null_dens /= len(seI_arr)
    ax.plot(grid, null_dens, color=CRIMSON_700, lw=1.6, label="4-state null", zorder=3)

    ax.axvline(-thresh, color=SLATE_400, ls=":", lw=0.75, zorder=1)
    ax.axvline(+thresh, color=SLATE_400, ls=":", lw=0.75, zorder=1)

    ax.text(-2.02, 1.54, "84.7%\nin noise", ha="left", va="top", fontsize=7.6,
            color=SLATE_600, weight="semibold")
    ax.text(2.02, 1.54, "15.3%\n>1.96 SE", ha="right", va="top", fontsize=7.6,
            color=EMER_700, weight="semibold")
    ax.text(0.0, 1.96, f"med SE = {eda['I_median_SE']:.2f}", ha="center", va="bottom",
            fontsize=7.5, color=CRIMSON_700,
            bbox=dict(facecolor=SLATE_50, edgecolor="none", pad=0.8), zorder=4)

    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(0, 2.48)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_xlabel(r"Interaction $I$ ($\log_2$)")
    ax.set_ylabel("Density")
    ax.set_title("(a) Interaction vs. noise", loc="left", pad=18)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.06, 1.13),
              ncol=2, fontsize=7.5, handlelength=0.95, handletextpad=0.25, columnspacing=0.60)

    # ----- (b) Paired Cleveland dumbbell pretraining leap (v1 -> v2) -----
    ax = axes[1]
    style_grid(ax, axis="x")
    labels = ["Val $R^2$", "Act $\\rho$", "$\\Delta_H$ $\\rho$", "$\\Delta_L$ $\\rho$",
              "Util $\\rho$", "Int $I$ $\\rho$"]
    v1_z = enc["old_v1_epoch08"]["zero_shot_k562_101_loci"]
    v2_z = enc["clean_v2"]["zero_shot_k562_101_loci"]
    v1_pre = load_json("results/clean-transfer-2026-11-08/pretraining/results.json")
    v1_ep = [h for h in v1_pre["history"] if h["epoch"] == v1_pre["selected_epoch"]][0]
    v1_vals = [v1_ep["validation"]["r2"], v1_z["activity"]["spearman"], v1_z["high_effect"]["spearman"],
               v1_z["low_effect"]["spearman"], v1_z["utility"]["spearman"], v1_z["interaction"]["spearman"]]
    v2_vals = [enc["v2_pretraining_validation"]["K562"]["r2"], v2_z["activity"]["spearman"],
               v2_z["high_effect"]["spearman"], v2_z["low_effect"]["spearman"],
               v2_z["utility"]["spearman"], v2_z["interaction"]["spearman"]]

    ys = np.arange(len(labels))[::-1]
    for y, v1, v2 in zip(ys, v1_vals, v2_vals):
        ax.plot([v1, v2], [y, y], color=COBALT_400, lw=2.3, solid_capstyle="round", zorder=2)
        ax.scatter([v1], [y], facecolor="white", edgecolor=SLATE_500, s=30, linewidths=1.2, zorder=3)
        ax.scatter([v2], [y], facecolor=COBALT_700, edgecolor=COBALT_700, s=34, linewidths=0.8, zorder=4)
        ax.text(v2 + 0.032, y, f"+{v2 - v1:.2f}", va="center", ha="left",
                fontsize=7.6, color=COBALT_700, weight="semibold")

    ax.scatter([], [], facecolor="white", edgecolor=SLATE_500, s=26, linewidths=1.2, label="1-cell v1")
    ax.scatter([], [], facecolor=COBALT_700, edgecolor=COBALT_700, s=28, label="3-cell v2")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlim(0.0, 0.99)
    ax.set_ylim(-0.6, 5.6)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75])
    ax.set_xlabel("Correlation or $R^2$")
    ax.set_title("(b) Pretraining leap", loc="left", pad=18)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.06, 1.13),
              ncol=2, fontsize=7.5, handletextpad=0.22, columnspacing=0.65)

    # ----- (c) 63-locus K562 hierarchy with aligned tabular readout -----
    ax = axes[2]
    style_grid(ax, axis="x")
    rand_u = ra["analysis_A_comparators_and_noise_references"]["policies"]["random_edit"]["utility"]
    rand_r = 100.0 * ra["analysis_A_comparators_and_noise_references"]["policies"]["random_edit"]["restoration"]["mean"]
    v1_act = v1_e2["arms"]["activity"]["policies"]["fixed"]["utility"]
    v1_act_r = 100.0 * v1_e2["arms"]["activity"]["policies"]["fixed"]["restoration"]["mean"]
    v1_aw = v1_e2["arms"]["aware"]["policies"]["fixed"]["utility"]
    v1_aw_r = 100.0 * v1_e2["arms"]["aware"]["policies"]["fixed"]["restoration"]["mean"]
    v2_zs = v2_z["top5_eligible"]["utility"]
    v2_zs_r = 100.0 * v2_z["top5_eligible"]["restoration"]["mean"]
    v2_lv = ng["fixed_gamma_1"]["utility"]["levels"]
    v2_rl = ng["fixed_gamma_1"]["restoration"]["levels"]

    entries = [
        (10.2, "Random edit", rand_u["mean"], rand_u["locus_ci95"], rand_r, SLATE_300, SLATE_600, "o", False),
        (9.2,  "v1 Act (1-cell)", v1_act["mean"], v1_act["locus_ci95"], v1_act_r, SLATE_300, SLATE_500, "o", False),
        (8.2,  "v1 Aw (1-cell)", v1_aw["mean"], v1_aw["locus_ci95"], v1_aw_r, SLATE_200, SLATE_500, "o", False),
        (6.8,  "Additive (Zero-I)", zi["activity"]["zeroI_utility"]["mean"],
         zi["activity"]["zeroI_utility"]["ci95"], 100.0 * zi["activity"]["zeroI_restoration"]["mean"], TEAL_100, TEAL_700, "s", False),
        (5.8,  "Global epistasis", t2["v2_global_epistasis_isotonic"]["utility"]["mean"],
         t2["v2_global_epistasis_isotonic"]["utility"]["ci95"],
         100.0 * t2["v2_global_epistasis_isotonic"]["restoration"]["mean"], TEAL_400, TEAL_700, "s", False),
        (4.4,  "v2 Zero-shot", v2_zs["mean"], v2_zs["locus_ci95"], v2_zs_r, PLUM_100, PLUM_700, "D", False),
        (3.4,  "v2 Frozen probe", t2["v2_frozen_ridge_probe"]["utility"]["mean"],
         t2["v2_frozen_ridge_probe"]["utility"]["ci95"],
         100.0 * t2["v2_frozen_ridge_probe"]["restoration"]["mean"], PLUM_400, PLUM_700, "D", False),
        (2.0,  "v2 Activity", v2_lv["activity"]["mean"], v2_lv["activity"]["locus_ci95"],
         100.0 * v2_rl["activity"]["mean"], COBALT_400, COBALT_700, "o", True),
        (1.0,  "v2 Aware", v2_lv["aware"]["mean"], v2_lv["aware"]["locus_ci95"],
         100.0 * v2_rl["aware"]["mean"], OCHRE_400, OCHRE_700, "s", True),
        (0.0,  "v2 Res15", v2_lv["aware_resolved15"]["mean"], v2_lv["aware_resolved15"]["locus_ci95"],
         100.0 * v2_rl["aware_resolved15"]["mean"], EMER_400, EMER_700, "^", True),
    ]

    ax.axhspan(-0.55, 2.55, color=COBALT_50, alpha=0.55, zorder=0)
    ax.plot([0.0, 0.0], [-0.55, 10.65], color=CRIMSON_700, ls="--", lw=1.0, zorder=2)

    for y, lab, mean, ci, rest_pct, fc, ec, mk, emph in entries:
        draw_ci_bar(ax, ci[0], ci[1], y, ec, lw=1.9 if emph else 1.35, cap=0.17)
        ax.scatter([mean], [y], facecolor=fc, edgecolor=ec, marker=mk,
                   s=30 if emph else 22, linewidths=0.9, zorder=4)
        ax.text(0.455, y, fmt_signed(mean, 2), va="center", ha="right",
                fontsize=7.5, color=INK if emph else SLATE_600,
                weight="semibold" if emph else "normal")
        rest_str = f"\u2212{abs(rest_pct):.1f}%" if rest_pct < 0 else f"{rest_pct:.1f}%"
        ax.text(0.735, y, rest_str,
                va="center", ha="right", fontsize=7.5, color=ec,
                weight="semibold" if emph else "normal")

    for sep_y in (7.5, 5.1, 2.7):
        ax.axhline(sep_y, color=SLATE_200, lw=0.60, zorder=1)
    ax.text(0.0, 10.85, "No edit", va="bottom", ha="center", fontsize=7.6, color=CRIMSON_700, weight="semibold")
    ax.text(0.455, 10.85, "U", va="bottom", ha="right", fontsize=7.7, color=SLATE_700, weight="semibold")
    ax.text(0.735, 10.85, "Rest.", va="bottom", ha="right", fontsize=7.7, color=SLATE_700, weight="semibold")

    ax.set_yticks([e[0] for e in entries])
    ax.set_yticklabels([e[1] for e in entries], fontsize=7.8)
    ax.set_xlim(-0.57, 0.76)
    ax.set_ylim(-0.65, 11.65)
    ax.set_xticks([-0.4, -0.2, 0.0, 0.2])
    ax.set_xlabel(r"Net utility ($\log_2$, $\gamma=1$)")
    ax.set_title("(c) 63-locus K562 hierarchy", loc="left", pad=18)

    fig.tight_layout(pad=0.32, w_pad=0.60)
    fig.savefig(OUT / "fig2_data_and_encoder.pdf")
    fig.savefig(OUT / "fig2_data_and_encoder.png", dpi=300)
    plt.close(fig)


# =============================================================================
# FIGURE 3: Cross-Cell Equivalence, Nested Gamma, Cross-Cell Selective Abstention
# =============================================================================
def make_fig3_equivalence_and_nested_gamma() -> None:
    ng = load_json("results/clean-encoder-v2-2026-12-05/nested-gamma/nested-gamma-utility-results.json")
    v1_u = load_json("results/corrected-comparison-2026-11-09/utility-report.json")["results"]["utility"]
    v1_e2 = load_json("results/e2-k562-ranking-2026-11-29/results.json")
    abst = load_json("results/abstention-and-hepg2-2026-12-06/abstention-policy-v2.json")
    hep = load_json("results/abstention-and-hepg2-2026-12-06/hepg2-v2-replication.json")

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.36), gridspec_kw={"width_ratios": [1.14, 0.96, 1.30]})

    # ----- (a) Cross-cell paired arm contrasts -----
    ax = axes[0]
    style_grid(ax, axis="x")
    ax.axvspan(-0.10, 0.10, color=EMER_50, alpha=0.95, zorder=0)
    ax.axvline(-0.10, color=EMER_600, ls=":", lw=0.9, zorder=1)
    ax.axvline(0.10, color=EMER_600, ls=":", lw=0.9, zorder=1)
    ax.axvline(0.0, color=SLATE_500, ls="--", lw=0.85, zorder=1)

    f_con = ng["fixed_gamma_1"]["utility"]["paired_arm_contrasts"]
    n_con = ng["nested_gamma"]["utility"]["paired_arm_contrasts"]
    hf_con = hep["selection_policies"]["utility"]["fixed_gamma_1"]["arm_contrasts"]
    hn_con = hep["selection_policies"]["utility"]["nested_gamma"]["arm_contrasts"]

    rows = [
        (9.3, "K562 v1: Aw−Act", v1_u["paired_difference"], v1_u["paired_locus_ci95"],
         v1_u["crossed_seed_locus_ci95"], SLATE_300, SLATE_600, "o"),
        (7.8, "K562 fix: Aw−Act", f_con["aware_minus_activity"]["mean"],
         f_con["aware_minus_activity"]["ci95"],
         f_con["aware_minus_activity"]["crossed_seed_locus_ci95"], OCHRE_400, OCHRE_700, "o"),
        (6.8, "K562 fix: R15−Act", f_con["aware_resolved15_minus_activity"]["mean"],
         f_con["aware_resolved15_minus_activity"]["ci95"],
         f_con["aware_resolved15_minus_activity"]["crossed_seed_locus_ci95"], EMER_400, EMER_700, "o"),
        (5.8, "K562 nest: Aw−Act", n_con["aware_minus_activity"]["mean"],
         n_con["aware_minus_activity"]["ci95"],
         n_con["aware_minus_activity"]["crossed_seed_locus_ci95"], OCHRE_400, OCHRE_700, "o"),
        (4.8, "K562 nest: R15−Act", n_con["aware_resolved15_minus_activity"]["mean"],
         n_con["aware_resolved15_minus_activity"]["ci95"],
         n_con["aware_resolved15_minus_activity"]["crossed_seed_locus_ci95"], EMER_400, EMER_700, "o"),
        (3.2, "HepG2 fix: Aw−Act", hf_con["aware_minus_activity"]["mean"],
         hf_con["aware_minus_activity"]["ci95"], None, OCHRE_400, OCHRE_700, "D"),
        (2.2, "HepG2 fix: R15−Act", hf_con["aware_resolved15_minus_activity"]["mean"],
         hf_con["aware_resolved15_minus_activity"]["ci95"], None, EMER_400, EMER_700, "D"),
        (1.2, "HepG2 nest: Aw−Act", hn_con["aware_minus_activity"]["mean"],
         hn_con["aware_minus_activity"]["ci95"], None, OCHRE_400, OCHRE_700, "D"),
        (0.2, "HepG2 nest: R15−Act", hn_con["aware_resolved15_minus_activity"]["mean"],
         hn_con["aware_resolved15_minus_activity"]["ci95"], None, EMER_400, EMER_700, "D"),
    ]
    for y, lab, mean, lci, cci, fc, ec, mk in rows:
        if cci is not None:
            draw_ci_bar(ax, cci[0], cci[1], y, ec, lw=0.95, cap=0.19, alpha=0.40, zorder=2)
        draw_ci_bar(ax, lci[0], lci[1], y, ec, lw=1.90, cap=0.13, zorder=3)
        ax.scatter([mean], [y], facecolor=fc, edgecolor=ec, marker=mk, s=26 if mk == "o" else 22,
                   linewidths=0.9, zorder=4)

    ax.axhline(8.55, color=SLATE_200, lw=0.60)
    ax.axhline(4.0, color=SLATE_200, lw=0.60)
    ax.set_yticks([r[0] for r in rows])
    ax.set_yticklabels([r[1] for r in rows], fontsize=7.6)
    ax.set_xlim(-0.13, 0.13)
    ax.set_ylim(-0.55, 10.15)
    ax.set_xticks([-0.10, 0.0, 0.10])
    ax.set_xlabel(r"Paired $\Delta$ utility ($\log_2$)")
    ax.set_title(r"(a) Equivalence ($\pm 0.10$)", loc="left", pad=18)
    ax.plot([], [], color=SLATE_700, lw=2.0, label="Locus")
    ax.plot([], [], color=SLATE_700, lw=1.0, alpha=0.45, label="Cross")
    ax.scatter([], [], facecolor="white", edgecolor=SLATE_700, marker="D", s=18, label="HepG2")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.08, 1.13),
              ncol=3, fontsize=7.4, columnspacing=0.60, handlelength=0.85, handletextpad=0.22)

    # ----- (b) Nested gamma calibration -----
    ax = axes[1]
    style_grid(ax, axis="x")
    ax.axvline(0.0, color=SLATE_600, ls="--", lw=0.9, zorder=1)
    nmf = ng["nested_minus_fixed_by_arm"]["utility"]
    hnmf = hep["selection_policies"]["utility"]["nested_gamma"]["nested_minus_fixed_by_arm"]
    v1_act_d = v1_e2["arms"]["activity"]["minus_fixed"]["validation_selected"]["utility"]
    v1_aw_d = v1_e2["arms"]["aware"]["minus_fixed"]["validation_selected"]["utility"]

    d_rows = [
        (8.6, "K562 v1 Act", v1_act_d["mean_difference"], v1_act_d["paired_locus_ci95"], SLATE_300, SLATE_600, "o"),
        (7.6, "K562 v1 Aw", v1_aw_d["mean_difference"], v1_aw_d["paired_locus_ci95"], SLATE_200, SLATE_500, "o"),
        (6.0, "K562 v2 Act", nmf["activity"]["mean"], nmf["activity"]["ci95"], COBALT_400, COBALT_700, "o"),
        (5.0, "K562 v2 Aw", nmf["aware"]["mean"], nmf["aware"]["ci95"], OCHRE_400, OCHRE_700, "o"),
        (4.0, "K562 v2 R15", nmf["aware_resolved15"]["mean"], nmf["aware_resolved15"]["ci95"], EMER_400, EMER_700, "o"),
        (2.4, "HepG2 v2 Act", hnmf["activity"]["mean"], hnmf["activity"]["ci95"], COBALT_400, COBALT_700, "D"),
        (1.4, "HepG2 v2 Aw", hnmf["aware"]["mean"], hnmf["aware"]["ci95"], OCHRE_400, OCHRE_700, "D"),
        (0.4, "HepG2 v2 R15", hnmf["aware_resolved15"]["mean"], hnmf["aware_resolved15"]["ci95"], EMER_400, EMER_700, "D"),
    ]
    ax.axhspan(-0.25, 3.05, color=PLUM_100, alpha=0.25, zorder=0)
    for y, lab, mean, ci, fc, ec, mk in d_rows:
        draw_ci_bar(ax, ci[0], ci[1], y, ec, lw=1.85, cap=0.15)
        ax.scatter([mean], [y], facecolor=fc, edgecolor=ec, marker=mk, s=26 if mk == "o" else 22,
                   linewidths=0.9, zorder=4)
        ax.text(ci[1] + 0.012, y, fmt_signed(mean, 3), va="center", ha="left",
                fontsize=7.5, color=ec, weight="semibold")

    ax.axhline(6.8, color=SLATE_200, lw=0.60)
    ax.axhline(3.2, color=SLATE_200, lw=0.60)
    ax.set_yticks([r[0] for r in d_rows])
    ax.set_yticklabels([r[1] for r in d_rows], fontsize=7.6)
    ax.set_xlim(-0.075, 0.365)
    ax.set_ylim(-0.35, 9.35)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax.set_xlabel(r"Nested $\gamma$ minus $\gamma=1$")
    ax.set_title(r"(b) Nested $\gamma$ lift", loc="left", pad=18)

    # ----- (c) Cross-cell selective abstention -----
    ax = axes[2]
    style_grid(ax, axis="y")
    ax.axhline(0.0, color=CRIMSON_700, ls="--", lw=1.0, zorder=2)
    rc = abst["dense_k562"]["slot"]["risk_coverage_curve"]
    gl = abst["dense_k562"]["slot"]["global_locked_outer_test"]["arms"]

    for arm, lab, fc, ec, ls in (
        ("activity", "K562 Act", COBALT_400, COBALT_700, "-"),
        ("aware", "K562 Aw", OCHRE_400, OCHRE_700, "--"),
        ("aware_resolved15", "K562 R15", EMER_400, EMER_700, ":"),
    ):
        pts = [r for r in rc[arm] if r["slot_coverage"] >= 0.03]
        cov = np.array([100.0 * r["slot_coverage"] for r in pts])
        u = np.array([r["utility_mean"] for r in pts])
        lo = np.array([r["utility_ci95"][0] for r in pts])
        hi = np.array([r["utility_ci95"][1] for r in pts])
        if arm == "activity":
            ax.fill_between(cov, lo, hi, color=COBALT_100, alpha=0.52, linewidth=0, zorder=1)
        ax.plot(cov, u, color=ec, lw=1.8 if arm == "activity" else 1.35, ls=ls, label=lab, zorder=3)
        ax.scatter([100.0 * gl[arm]["slot_coverage"]], [gl[arm]["utility_mean"]],
                   marker="*", s=74, facecolor=fc, edgecolor=INK, linewidths=0.55, zorder=5)

    hep_u = hep["selection_policies"]["utility"]
    h_alw = hep_u["fixed_gamma_1"]["arms"]["activity"]["utility"]
    h_gl = hep_u["selective_abstention_slot"]["global_locked_outer_test"]["arms"]["activity"]
    h_cov = 100.0 * h_gl["slot_coverage"]
    ax.annotate("", xy=(h_cov + 2.8, h_gl["utility_mean"] - 0.005),
                xytext=(97.0, h_alw["mean"] + 0.005),
                arrowprops=dict(arrowstyle="-|>,head_width=0.15,head_length=0.22",
                                color=PLUM_700, lw=1.25, ls="-", connectionstyle="arc3,rad=0.12"),
                zorder=4)
    ax.plot([100.0, 100.0], h_alw["ci95"], color=PLUM_700, lw=1.1, alpha=0.55, zorder=3)
    ax.plot([h_cov, h_cov], h_gl["utility_ci95"], color=PLUM_700, lw=1.25, alpha=0.75, zorder=3)
    ax.scatter([100.0], [h_alw["mean"]], marker="D", s=24, facecolor="white", edgecolor=PLUM_700, lw=1.1, zorder=5)
    ax.scatter([h_cov], [h_gl["utility_mean"]], marker="D", s=30, facecolor=PLUM_400, edgecolor=PLUM_700,
               lw=1.0, zorder=5, label="HepG2")

    ax.annotate(r"$\tau^*=0.15$:" "\n" r"$+0.13$ to $+0.14$",
                xy=(53.0, 0.148), xytext=(74.0, 0.245),
                fontsize=7.3, color=EMER_700, weight="semibold", ha="center", va="bottom", linespacing=1.10,
                arrowprops=dict(arrowstyle="-|>,head_width=0.13,head_length=0.19",
                                color=EMER_700, lw=0.9))
    ax.annotate("Top 6%:\n+1.39/slot",
                xy=(6.3, 0.098), xytext=(2.5, 0.365),
                fontsize=7.3, color=COBALT_700, weight="semibold", ha="left", va="top", linespacing=1.10,
                arrowprops=dict(arrowstyle="-|>,head_width=0.13,head_length=0.19",
                                color=COBALT_700, lw=0.9))
    ax.text(72.0, -0.170, "HepG2:\n" r"$-0.15 \to +0.01$", ha="center", va="top",
            fontsize=7.3, color=PLUM_700, weight="semibold", linespacing=1.10)
    ax.text(98.5, -0.016, "No edit", ha="right", va="top", fontsize=7.4, color=CRIMSON_700, weight="semibold")

    ax.set_xlim(0, 105)
    ax.set_ylim(-0.34, 0.39)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Edited slot coverage (%)")
    ax.set_ylabel(r"Net utility ($\log_2$, abstain $=0$)")
    ax.set_title("(c) Cross-cell abstention", loc="left", pad=18)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.00, -0.025),
              ncol=1, fontsize=7.1, handlelength=1.0, handletextpad=0.22, labelspacing=0.12)

    fig.tight_layout(pad=0.30, w_pad=0.55)
    fig.savefig(OUT / "fig3_equivalence_and_nested_gamma.pdf")
    fig.savefig(OUT / "fig3_equivalence_and_nested_gamma.png", dpi=300)
    plt.close(fig)


# =============================================================================
# FIGURE 4: Universal Local Motif Decay + Dual-Track Base-Resolution Saliency & TF Motifs
# =============================================================================
def make_fig4_mechanistic_saliency() -> None:
    dd = load_json("results/mechanistic-and-extensions-2026-12-05/mechanistic-distance-decay.json")
    sal = load_json("results/mechanistic-and-extensions-2026-12-05/saliency-ism-case-studies.json")
    hep = load_json("results/abstention-and-hepg2-2026-12-06/hepg2-v2-replication.json")

    fig = plt.figure(figsize=(FIG_W, 2.38))
    outer = fig.add_gridspec(1, 2, width_ratios=[0.98, 1.54], wspace=0.26)

    # ----- (a) Distance decay of interaction Spearman rho -----
    ax = fig.add_subplot(outer[0])
    style_grid(ax, axis="y")
    bins = ["1-5 bp", "6-10 bp", "11-20 bp", "21-50 bp", ">50 bp"]
    x = np.arange(len(bins))
    ax.axvspan(-0.35, 1.45, color=COBALT_50, alpha=0.95, zorder=0)
    ax.text(0.55, 0.74, r"Motif ($\leq 10$ bp)", ha="center", va="top",
            fontsize=7.6, color=COBALT_700, weight="semibold")

    series = [
        ("K562: Act", dd["dense_k562"]["fine_bins"], "activity", COBALT_400, COBALT_700, "o", "-", 0.0, True),
        ("K562: Aw", dd["dense_k562"]["fine_bins"], "aware", OCHRE_400, OCHRE_700, "s", "--", -0.06, False),
        ("K562: R15", dd["dense_k562"]["fine_bins"], "aware_resolved15", EMER_400, EMER_700, "^", ":", +0.06, False),
        ("Reserved: Act", dd["reserved_k562"]["fine_bins"], "activity", CRIMSON_400, CRIMSON_700, "D", "-", 0.0, True),
    ]
    for lab, bdict, arm, fc, ec, mk, ls, dx, primary in series:
        means = [bdict[b]["arms"][arm]["interaction_spearman"]["mean"] for b in bins]
        los = [bdict[b]["arms"][arm]["interaction_spearman"]["ci95"][0] for b in bins]
        his = [bdict[b]["arms"][arm]["interaction_spearman"]["ci95"][1] for b in bins]
        if primary:
            ax.fill_between(x, los, his, color=fc, alpha=0.14, linewidth=0, zorder=1)
        ax.plot(x + dx, means, color=ec, marker=mk, markerfacecolor=fc, markeredgecolor=ec,
                markeredgewidth=0.85, ms=4.8 if primary else 3.8,
                lw=1.75 if primary else 1.0, ls=ls, label=lab, zorder=3 if primary else 2)

    hdd = hep["selection_policies"]["utility"]["fixed_gamma_1"]["arms"]["activity"]["distance_decay_i_rho"]
    h_means = [hdd[b]["mean"] for b in bins]
    ax.fill_between(x, [hdd[b]["ci95"][0] for b in bins], [hdd[b]["ci95"][1] for b in bins],
                    color=PLUM_400, alpha=0.14, linewidth=0, zorder=1)
    ax.plot(x, h_means, color=PLUM_700, marker="v", markerfacecolor=PLUM_400, markeredgecolor=PLUM_700,
            markeredgewidth=0.85, ms=5.0, lw=1.75, ls="-.", label="HepG2: Act", zorder=4)

    ax.text(0.10, 0.595, "0.57", ha="left", va="bottom", fontsize=7.6, color=CRIMSON_700, weight="semibold")
    ax.annotate("0.47–0.48", xy=(0.0, 0.445), xytext=(-0.28, 0.23),
                ha="left", va="center", fontsize=7.5, color=COBALT_700, weight="semibold",
                arrowprops=dict(arrowstyle="-|>,head_width=0.12,head_length=0.18",
                                color=COBALT_700, lw=0.85))

    ax.set_xticks(x)
    ax.set_xticklabels(["1–5", "6–10", "11–20", "21–50", ">50"], fontsize=8.0)
    ax.set_xlabel("Distance from focal variant (bp)")
    ax.set_ylabel(r"Interaction Spearman $\rho$")
    ax.set_ylim(0.0, 0.77)
    ax.set_xlim(-0.35, 4.35)
    ax.set_title("(a) Local vs. distal epistasis", loc="left", pad=16)
    ax.legend(frameon=False, loc="upper right", fontsize=7.4, handlelength=1.25, labelspacing=0.18)

    # ----- (b) Dual-track: Single-base saliency + TF motifs + Measured utility strip -----
    right_gs = outer[1].subgridspec(2, 1, height_ratios=[4.2, 0.80], hspace=0.08)
    ax_sal = fig.add_subplot(right_gs[0])
    ax_u = fig.add_subplot(right_gs[1], sharex=ax_sal)

    c = sal["cases"]["motif_repair_proximal"]
    lo_bp, hi_bp = 89, 110
    pos = np.arange(lo_bp, hi_bp + 1)
    gH = np.array(c["grad_x_input_high"])[lo_bp - 1:hi_bp]
    gL = np.array(c["grad_x_input_low"])[lo_bp - 1:hi_bp]
    obs_u = np.array([np.nan if c["pos_obs_max_u"][p - 1] is None else c["pos_obs_max_u"][p - 1]
                      for p in pos], dtype=float)

    style_grid(ax_sal, axis="y")
    ax_sal.axvspan(88.5, 94.5, color=COBALT_50, alpha=0.82, zorder=0)
    ax_sal.axvspan(96.5, 104.5, color=CRIMSON_50, alpha=0.92, zorder=0)
    ax_sal.axhline(0.0, color=SLATE_400, lw=0.75, ls="--", zorder=1)
    ax_sal.axvline(100.0, color=CRIMSON_700, lw=0.95, ls=":", zorder=1)

    w = 0.38
    ax_sal.bar(pos - w / 2, gH, width=w, color=COBALT_400, edgecolor=COBALT_700,
               linewidth=0.55, label=r"High ($3.42$)", zorder=3)
    ax_sal.bar(pos + w / 2, gL, width=w, color=CRIMSON_400, edgecolor=CRIMSON_700,
               linewidth=0.55, label=r"Low ($0.42$, T$\!\to\!$C)", zorder=3)
    ax_sal.scatter([98, 99], [-1.20, -1.20], marker="*", s=86, facecolor=OCHRE_400,
                   edgecolor=OCHRE_700, linewidths=0.65, zorder=5, label="v2 picks (98–99)")

    ax_sal.text(91.5, 2.98, "ETS activator\n(CTTCCT)", ha="center", va="top",
                fontsize=7.5, color=COBALT_700, weight="semibold", linespacing=1.08)
    ax_sal.text(106.2, 2.82, "Top-5 picks\n$U=+2.15$\n(oracle $+2.50$)", ha="center", va="top",
                fontsize=7.6, color=EMER_700, weight="semibold", linespacing=1.12)
    ax_sal.annotate("GFI1/GFI1B repressor\n(AATCACAG)", xy=(99.6, -0.96), xytext=(101.8, -1.04),
                    fontsize=7.4, color=CRIMSON_700, weight="semibold", va="center", linespacing=1.08,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.20",
                                    color=CRIMSON_700, lw=0.9))

    ax_sal.set_xlim(lo_bp - 0.65, hi_bp + 0.65)
    ax_sal.set_ylim(-1.48, 3.12)
    ax_sal.set_ylabel(r"Saliency ($\nabla_x \hat{y} \cdot x$)", fontsize=8.4)
    ax_sal.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_sal.set_title("(b) Saliency & utility on chr7:139.88M (fold 1)",
                     loc="left", pad=16)
    ax_sal.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.03, 1.15),
                  ncol=3, fontsize=7.4, handlelength=0.90, handletextpad=0.25, columnspacing=0.55)

    # Bottom aligned heatmap strip: measured MPRA max net utility
    norm = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=2.7)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "utility_div", [CRIMSON_700, CRIMSON_100, "#FFFFFF", EMER_100, EMER_700]
    )
    for p, val in zip(pos, obs_u):
        if np.isnan(val):
            ax_u.add_patch(Rectangle((p - 0.48, 0.0), 0.96, 1.0, fc=SLATE_200, ec="white", lw=0.5))
            ax_u.text(p, 0.50, "·", ha="center", va="center", fontsize=9.0, color=CRIMSON_700, weight="bold")
        else:
            col = cmap(norm(np.clip(val, -2.0, 2.7)))
            ax_u.add_patch(Rectangle((p - 0.48, 0.0), 0.96, 1.0, fc=col, ec="white", lw=0.5))
    ax_u.set_facecolor("white")
    ax_u.set_ylim(0.0, 1.0)
    ax_u.set_yticks([0.5])
    ax_u.set_yticklabels(["Obs\nmax U"], fontsize=7.4, color=SLATE_700)
    ax_u.tick_params(axis="y", length=0)
    ax_u.spines["left"].set_visible(False)
    ax_u.spines["bottom"].set_visible(False)

    ax_u.text(hi_bp + 0.78, 0.80, "+2.7", ha="left", va="center", fontsize=7.3, color=EMER_700, weight="semibold")
    ax_u.text(hi_bp + 0.78, 0.20, "−1.8", ha="left", va="center", fontsize=7.3, color=CRIMSON_700, weight="semibold")

    seqH = c["high_seq"][lo_bp - 1:hi_bp]
    xlabels = [f"{b}\n{p}" if p in (90, 95, 105, 110) else ("T/C\n100" if p == 100 else b)
               for p, b in zip(pos, seqH)]
    ax_u.set_xticks(pos)
    ax_u.set_xticklabels(xlabels, fontsize=7.5, fontfamily=MONO, color=SLATE_700)
    for tick, p in zip(ax_u.get_xticklabels(), pos):
        if p == 100:
            tick.set_color(CRIMSON_700)
            tick.set_fontweight("bold")
            tick.set_fontsize(6.8)
        elif 97 <= p <= 99:
            tick.set_color(INK)
            tick.set_fontweight("bold")

    fig.subplots_adjust(left=0.082, right=0.950, bottom=0.195, top=0.835)
    fig.savefig(OUT / "fig4_mechanistic_saliency.pdf")
    fig.savefig(OUT / "fig4_mechanistic_saliency.png", dpi=300)
    plt.close(fig)


# =============================================================================
# FIGURE 5: Reserved Utility, Contrasts & Transport, Lollipop Interference Split
# =============================================================================
def make_fig5_reserved_confirmation() -> None:
    rv2 = load_json("results/clean-encoder-v2-2026-12-05/reserved-confirmation/reserved-results.json")
    rv1 = load_json("results/k562-replicate-and-transfer-2026-11-29/reserved-results.json")
    rp = load_json("results/mechanistic-and-extensions-2026-12-05/reserved-paradox.json")
    abst = load_json("results/abstention-and-hepg2-2026-12-06/abstention-policy-v2.json")

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.36), gridspec_kw={"width_ratios": [1.26, 1.02, 1.28]})

    # ----- (a) Reserved utility with right-aligned exact U values -----
    ax = axes[0]
    style_grid(ax, axis="x")
    f1 = rv2["rules"]["fixed_gamma_1"]["all_eligible"]["levels"]
    lg = rv2["rules"]["locked_global_gamma"]["all_eligible"]["levels"]
    v1a = rv1["all_eligible"]
    rab = abst["reserved_posthoc_dev_locked_check"]["slot"]["activity"]
    rab_stat = {"mean": rab["utility_mean"], "lo": rab["utility_ci95"][0], "hi": rab["utility_ci95"][1]}

    entries = [
        (10.6, "Random", f1["random"]["utility"], SLATE_300, SLATE_600, "o"),
        (9.6,  "v1 Activity", v1a["activity_fixed"]["utility"], SLATE_300, SLATE_500, "o"),
        (8.6,  "v1 Aware", v1a["aware_fixed"]["utility"], SLATE_200, SLATE_500, "o"),
        (7.2,  "v2 Zero-shot", f1["zero_shot_same"]["utility"], PLUM_400, PLUM_700, "D"),
        (6.2,  "v2 Activity", f1["activity_same"]["utility"], COBALT_400, COBALT_700, "o"),
        (5.2,  "v2 Aware", f1["aware_same"]["utility"], OCHRE_400, OCHRE_700, "s"),
        (4.2,  "v2 Res15", f1["aware_resolved15_same"]["utility"], EMER_400, EMER_700, "^"),
        (2.8,  r"v2 Act ($\gamma^*=.5$)", lg["activity_same"]["utility"], COBALT_100, COBALT_700, "s"),
        (1.8,  r"v2 R15 ($\gamma^*=.5$)", lg["aware_resolved15_same"]["utility"], EMER_100, EMER_700, "s"),
        (0.25, r"v2 Act ($\tau^*=.15$)", rab_stat, TEAL_400, TEAL_700, "*"),
    ]
    ax.axhspan(-0.35, 0.90, color=TEAL_100, alpha=0.45, zorder=0)
    ax.plot([0.0, 0.0], [-0.55, 11.05], color=CRIMSON_700, ls="--", lw=1.0, zorder=2)
    ax.axvline(f1["random"]["utility"]["mean"], color=SLATE_400, ls=":", lw=0.8, zorder=1)
    for y, lab, st, fc, ec, mk in entries:
        draw_ci_bar(ax, st["lo"], st["hi"], y, ec, lw=1.75, cap=0.17)
        ax.scatter([st["mean"]], [y], facecolor=fc, edgecolor=ec, marker=mk,
                   s=66 if mk == "*" else 25, linewidths=0.85, zorder=4)
        ax.text(0.28, y, fmt_signed(st["mean"], 2), va="center", ha="right",
                fontsize=7.5, color=ec, weight="semibold" if mk == "*" else "normal")
    for sep_y in (7.9, 3.5, 1.0):
        ax.axhline(sep_y, color=SLATE_200, lw=0.60)
    ax.text(-0.02, 11.20, "No edit", va="bottom", ha="right", fontsize=7.5, color=CRIMSON_700, weight="semibold")
    ax.text(0.28, 11.20, "U", va="bottom", ha="right", fontsize=7.6, color=SLATE_700, weight="semibold")
    ax.set_yticks([e[0] for e in entries])
    ax.set_yticklabels([e[1] for e in entries], fontsize=7.6)
    ax.set_xlim(-0.76, 0.31)
    ax.set_ylim(-0.55, 11.95)
    ax.set_xticks([-0.6, -0.4, -0.2, 0.0])
    ax.set_xlabel(r"Net utility ($\log_2$, $n=10$)")
    ax.set_title("(a) Reserved utility", loc="left", pad=10)

    # ----- (b) Paired contrasts & cross-background transport -----
    ax = axes[1]
    style_grid(ax, axis="x")
    ax.axvspan(-0.10, 0.10, color=EMER_50, alpha=0.95, zorder=0)
    ax.axvline(-0.10, color=EMER_600, ls=":", lw=0.85, zorder=1)
    ax.axvline(0.10, color=EMER_600, ls=":", lw=0.85, zorder=1)
    ax.axvline(0.0, color=SLATE_600, ls="--", lw=0.9, zorder=1)

    p10 = rv2["rules"]["fixed_gamma_1"]["all_eligible"]["paired"]
    p8 = rv2["rules"]["fixed_gamma_1"]["both_eligible"]["paired"]
    c_rows = [
        (9.6, "Act−Rand", p10["activity_same_minus_random"]["utility"], COBALT_400, COBALT_700, "o"),
        (8.6, "Aw−Rand", p10["aware_same_minus_random"]["utility"], OCHRE_400, OCHRE_700, "s"),
        (7.6, "R15−Rand", p10["aware_resolved15_same_minus_random"]["utility"], EMER_400, EMER_700, "^"),
        (6.1, "Aw−Act", p10["aware_same_minus_activity_same"]["utility"], OCHRE_400, OCHRE_700, "s"),
        (5.1, "R15−Act", p10["aware_resolved15_same_minus_activity_same"]["utility"], EMER_400, EMER_700, "^"),
        (3.5, "Tr: Act", p8["activity_transport_minus_activity_same"]["utility"], COBALT_400, COBALT_700, "o"),
        (2.5, "Tr: Aw", p8["aware_transport_minus_aware_same"]["utility"], OCHRE_400, OCHRE_700, "s"),
        (1.5, "Tr: R15", p8["aware_resolved15_transport_minus_aware_resolved15_same"]["utility"], EMER_400, EMER_700, "^"),
        (0.5, "Tr: ZS", p8["zero_shot_transport_minus_zero_shot_same"]["utility"], PLUM_400, PLUM_700, "D"),
    ]
    for y, lab, st, fc, ec, mk in c_rows:
        draw_ci_bar(ax, st["lo"], st["hi"], y, ec, lw=1.75, cap=0.16)
        ax.scatter([st["mean"]], [y], facecolor=fc, edgecolor=ec, marker=mk, s=26, linewidths=0.9, zorder=4)
    ax.axhline(6.85, color=SLATE_200, lw=0.60)
    ax.axhline(4.30, color=SLATE_200, lw=0.60)
    ax.text(0.37, 6.25, "arm\ndiff.", ha="right", va="top", fontsize=7.3, color=SLATE_500)
    ax.text(0.37, 3.65, "transp.\n(n=8)", ha="right", va="top", fontsize=7.3, color=SLATE_500)

    ax.set_yticks([r[0] for r in c_rows])
    ax.set_yticklabels([r[1] for r in c_rows], fontsize=7.6)
    ax.set_xlim(-0.20, 0.39)
    ax.set_ylim(-0.3, 10.35)
    ax.set_xlabel(r"Paired $\Delta$ utility ($\gamma=1$)")
    ax.set_title("(b) Contrasts & transport", loc="left", pad=10)

    # ----- (c) 10-locus interference lollipop stem plot -----
    ax = axes[2]
    style_grid(ax, axis="y")
    ax.axvspan(3.5, 13.5, color=CRIMSON_50, alpha=0.85, zorder=0)
    ax.axvspan(13.5, 195, color=EMER_50, alpha=0.75, zorder=0)
    ax.axhline(0.0, color=SLATE_700, ls="-", lw=0.9, zorder=2)
    ax.axvline(13.5, color=SLATE_400, ls=":", lw=1.0, zorder=1)

    rows_rp = sorted(rp["reserved_per_locus"], key=lambda r: r["variant_sep_bp"])
    seps = np.array([r["variant_sep_bp"] for r in rows_rp], dtype=float)
    gains = np.array([r["arms"]["activity"]["u"] - r["arms"]["activity"]["zeroI_u"] for r in rows_rp], dtype=float)

    neg_mean = float(np.mean(gains[seps <= 13]))
    pos_mean = float(np.mean(gains[seps >= 14]))
    ax.plot([4.0, 13.0], [neg_mean, neg_mean], color=CRIMSON_700, ls="--", lw=1.0, alpha=0.65, zorder=2)
    ax.plot([14.2, 145.0], [pos_mean, pos_mean], color=EMER_700, ls="--", lw=1.0, alpha=0.65, zorder=2)

    for s_bp, g_val in zip(seps, gains):
        fc, ec, mk = (CRIMSON_400, CRIMSON_700, "o") if s_bp <= 13 else (EMER_400, EMER_700, "o")
        ax.plot([s_bp, s_bp], [0.0, g_val], color=ec, lw=1.6, alpha=0.80, zorder=3)
        ax.scatter([s_bp], [g_val], facecolor=fc, edgecolor=ec, marker=mk, s=44, linewidths=1.05, zorder=4)

    ax.text(7.2, 0.30, "4/4 neg.\n($\\leq 13$ bp)\n−0.23", ha="center", va="top",
            fontsize=7.4, color=CRIMSON_700, weight="semibold", linespacing=1.10)
    ax.text(56.0, -0.14, "6/6 pos. ($\\geq 14$ bp)\nmean +0.10\n$p=0.0048$", ha="center", va="top",
            fontsize=7.4, color=EMER_700, weight="semibold", linespacing=1.12)
    ax.annotate("chr22 (5 bp)", xy=(5.3, -0.405), xytext=(15.5, -0.415),
                fontsize=7.3, fontfamily=MONO, color=SLATE_700, va="center",
                arrowprops=dict(arrowstyle="-", color=SLATE_400, lw=0.75))
    ax.annotate("chr1 (26 bp)", xy=(27.8, 0.262), xytext=(35.0, 0.275),
                fontsize=7.1, fontfamily=MONO, color=SLATE_700, va="center",
                arrowprops=dict(arrowstyle="-", color=SLATE_400, lw=0.75))

    ax.set_xscale("log")
    ax.set_xlim(3.8, 195)
    ax.set_ylim(-0.48, 0.35)
    ax.set_xticks([5, 10, 20, 50, 100])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("Variant separation (bp, log)")
    ax.set_ylabel(r"Epistasis gain (Full $-$ Zero-$I$)")
    ax.set_title("(c) Interference (n=10)", loc="left", pad=10)

    fig.tight_layout(pad=0.30, w_pad=0.55)
    fig.savefig(OUT / "fig5_reserved_confirmation.pdf")
    fig.savefig(OUT / "fig5_reserved_confirmation.png", dpi=300)
    plt.close(fig)


def main() -> None:
    make_fig1_workflow()
    make_fig2_data_and_encoder()
    make_fig3_equivalence_and_nested_gamma()
    make_fig4_mechanistic_saliency()
    make_fig5_reserved_confirmation()
    print("Generated all 5 print-legible 1:1 (7.26 in) vector PDF + 300-DPI PNG figures in", OUT)


if __name__ == "__main__":
    main()
