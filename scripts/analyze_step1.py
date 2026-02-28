#!/usr/bin/env python3
"""
Post-processing analysis for Step 1 (pileup rejection).

Usage:
    python3 scripts/analyze_step1.py --energy 7p7

Generates in output/<energy>/step1/plots/:
  1. pileup_2d_<vzbin>.png  — 2D RefMult vs TOFMatch per Vz bin with cut lines
  2. pileup_2d_all.png      — all Vz bins in one figure
  3. refmult_1d.png         — 1D RefMult before/after cut (log scale)

Prints to stdout:
  - Per-Vz-bin summary table (n_in, n_pass, frac_cut, TOFMatch range)
  - Overall event yield summary
"""

import argparse
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.physics.fit_functions import eval_poly4


# ── helpers ───────────────────────────────────────────────────────────────────

def load_data(base: Path):
    s0 = np.load(base / "step1" / "step1_presel.npz")
    s1 = np.load(base / "step1" / "step1.npz")
    with open(base / "step1" / "step1_cut_params.yaml") as f:
        cut_params = yaml.safe_load(f)
    with open(base / "step1" / "step1_meta.yaml") as f:
        results = yaml.safe_load(f)
    return s0, s1, cut_params, results


# ── plot 1: 2D per-Vz-bin ─────────────────────────────────────────────────────

def plot_2d_all_vzbins(s0, cut_params, out_path: Path):
    vz_labels = list(cut_params.keys())
    n_bins    = len(vz_labels)
    ncols     = 3
    nrows     = (n_bins + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(6 * ncols, 5 * nrows),
                             squeeze=False)
    fig.suptitle("TOFMatch–RefMult pileup rejection", fontsize=14)

    vz_all  = s0["vz"]
    rm_all  = s0["refmult"]
    tof_all = s0["tof_match"]

    for idx, label in enumerate(vz_labels):
        ax  = axes[idx // ncols][idx % ncols]
        cp  = cut_params[label]
        vlo = cp["vz_lo"]
        vhi = cp["vz_hi"]

        mask = (vz_all >= vlo) & (vz_all < vhi)
        rm   = rm_all[mask]
        tof  = tof_all[mask]

        # 2D histogram (log color)
        tof_max = min(int(tof.max()) + 1, 400) if len(tof) else 400
        h2, xedge, yedge = np.histogram2d(
            tof, rm,
            bins=[np.arange(0, tof_max + 5, 5),
                  np.arange(0, int(rm.max()) + 5, 5)]
        )
        h2 = np.ma.masked_where(h2 == 0, h2)
        ax.pcolormesh(xedge, yedge, h2.T,
                      norm=mcolors.LogNorm(vmin=1),
                      cmap="jet", rasterized=True)

        # Cut lines
        t_plot = np.linspace(0, tof_max, 300)
        high   = eval_poly4(t_plot, np.array(cp["high_coeffs"]))
        low    = eval_poly4(t_plot, np.array(cp["low_coeffs"]))
        mode   = eval_poly4(t_plot, np.array(cp["mode_coeffs"]))
        ax.plot(t_plot, high, "r-",  lw=1.5, label="upper cut")
        ax.plot(t_plot, low,  "r--", lw=1.2, label="lower cut")
        ax.plot(t_plot, mode, "w-",  lw=0.8, alpha=0.6, label="mode")

        ax.set_xlim(0, tof_max)
        ax.set_ylim(0, min(int(rm.max()) + 10, 500))
        ax.set_title(f"Vz [{vlo}, {vhi}] cm", fontsize=10)
        ax.set_xlabel("nBTOFMatch")
        ax.set_ylabel("RefMult")
        if idx == 0:
            ax.legend(fontsize=8, loc="upper left")

    # Hide unused axes
    for idx in range(n_bins, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path.name}")


# ── plot 2: 1D RefMult before/after ──────────────────────────────────────────

def plot_refmult_1d(s0, s1, out_path: Path):
    rm_before = s0["refmult"]
    rm_after  = s1["refmult"]

    bins = np.arange(0, max(rm_before.max(), rm_after.max()) + 2)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10, 7),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True
    )

    h_before, _ = np.histogram(rm_before, bins=bins)
    h_after,  _ = np.histogram(rm_after,  bins=bins)
    centers = 0.5 * (bins[:-1] + bins[1:])

    ax_top.step(centers, h_before, where="mid", color="black", lw=1.5,
                label=f"Before ({len(rm_before):,} events)")
    ax_top.step(centers, h_after,  where="mid", color="red",   lw=1.5,
                label=f"After  ({len(rm_after):,} events)")
    ax_top.set_yscale("log")
    ax_top.set_ylabel("Counts", fontsize=12)
    ax_top.legend(fontsize=10)
    ax_top.grid(True, alpha=0.25)
    ax_top.set_title("RefMult distribution before/after pileup cut", fontsize=13)

    # Ratio: after/before
    mask = h_before > 0
    ratio = np.where(mask, h_after / h_before, np.nan)
    ax_bot.step(centers, ratio, where="mid", color="steelblue", lw=1.2)
    ax_bot.axhline(1.0, color="black", lw=1.0, ls="--")
    ax_bot.set_ylim(0, 1.1)
    ax_bot.set_ylabel("After / Before", fontsize=11)
    ax_bot.set_xlabel("RefMult", fontsize=12)
    ax_bot.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path.name}")


# ── summary table ─────────────────────────────────────────────────────────────

def print_summary(results, cut_params):
    print(f"\n{'='*70}")
    print(f"  Step 1 pileup rejection summary")
    print(f"{'='*70}")

    metrics = results.get("metrics", results)
    n_in  = metrics.get("n_in",  "?")
    n_out = metrics.get("n_out", "?")
    frac  = metrics.get("frac_pileup_cut", 0)
    print(f"  Total:  {n_in:>12,}  →  {n_out:>12,}  ({100*frac:.2f}% cut)")
    print()

    per_bin = metrics.get("per_vz_bin", [])
    if per_bin:
        print(f"  {'Vz bin':>20}  {'n_in':>10}  {'n_pass':>10}  {'%cut':>7}  "
              f"{'slices_fit':>10}  {'slices_fail':>11}")
        print("  " + "-" * 68)
        for b in per_bin:
            print(f"  {b['vz_label']:>20}  {b['n_in']:>10,}  {b['n_pass']:>10,}  "
                  f"{100*b['frac_cut']:>6.2f}%  {b['n_slices_fit']:>10}  "
                  f"{b['n_slices_failed']:>11}")
    print(f"{'='*70}\n")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Step 1 pileup post-processing")
    parser.add_argument("--energy", default="7p7")
    args = parser.parse_args()

    base     = Path("output") / args.energy
    plot_dir = base / "step1" / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Step 1 analysis — energy: {args.energy}")
    print(f"{'='*60}")

    s0, s1, cut_params, results = load_data(base)

    print("\n[1] 2D pileup scatter plot (all Vz bins) ...")
    plot_2d_all_vzbins(s0, cut_params, plot_dir / "pileup_2d_all.png")

    print("\n[2] 1D RefMult before/after ...")
    plot_refmult_1d(s0, s1, plot_dir / "refmult_1d.png")

    print("\n[3] Summary table ...")
    print_summary(results, cut_params)

    print(f"  Done. Plots in: {plot_dir}\n")


if __name__ == "__main__":
    main()
