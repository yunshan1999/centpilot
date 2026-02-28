#!/usr/bin/env python3
"""
Post-processing analysis for Step 2 (BBC/ZDC luminosity correction).

Usage:
    python3 scripts/analyze_step2.py --energy 7p7

Reads:
  output/<energy>/step2/step2_meta.yaml   — correction decisions + fit results
  output/<energy>/step2/step2_fit_params.yaml
  output/<energy>/step2/step2.npz         — weight_bbc, weight_zdc arrays

Generates in output/<energy>/step2/plots/ (if not already made by pipeline):
  bbc_nocut.png, bbc_cut.png  — <RefMult> vs BBC rate profiles
  zdc_nocut.png, zdc_cut.png  — <RefMult> vs ZDC rate profiles

Prints to stdout:
  - Summary of BBC/ZDC fit results and applied corrections
  - Weight distribution summary (min/max/mean)
"""

import argparse
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load_meta(step2dir: Path) -> dict:
    meta_path = step2dir / "step2_meta.yaml"
    if not meta_path.exists():
        print(f"  step2_meta.yaml not found at {meta_path}")
        return {}
    with open(meta_path) as f:
        return yaml.safe_load(f)


def load_fit_params(step2dir: Path) -> dict:
    fp_path = step2dir / "step2_fit_params.yaml"
    if not fp_path.exists():
        return {}
    with open(fp_path) as f:
        return yaml.safe_load(f)


def print_correction_summary(meta: dict, fit_params: dict) -> None:
    print(f"\n{'='*65}")
    print(f"  Step 2 Luminosity Correction Summary")
    print(f"{'='*65}")
    print(f"  Total events: {meta.get('n_events', '?'):,}")

    for var in ("bbc", "zdc"):
        r = meta.get(var, {})
        fp = fit_params.get(var, {})
        print(f"\n  {var.upper()} rate:")
        print(f"    Slope a        = {r.get('a', float('nan')):.5g}"
              f" ± {r.get('a_err', float('nan')):.2g}")
        print(f"    Intercept b    = {r.get('b', float('nan')):.3f}")
        print(f"    chi2/ndf       = {r.get('chi2_ndf', float('nan')):.2f}")
        print(f"    Variation      = {r.get('variation', float('nan')):.2f} counts")
        print(f"    Bins used      = {r.get('n_bins_used', '?')}")
        print(f"    Correction     = {'APPLIED' if r.get('correction_applied') else 'NOT APPLIED'}")

    print(f"{'='*65}\n")


def print_weight_summary(step2_npz: Path) -> None:
    if not step2_npz.exists():
        print(f"  step2.npz not found at {step2_npz}")
        return

    data = np.load(step2_npz)
    print(f"\n  Weight arrays in step2.npz:")
    for key in ("weight_bbc", "weight_zdc"):
        if key in data:
            w = data[key]
            print(f"    {key}: min={w.min():.5f}, max={w.max():.5f}, "
                  f"mean={w.mean():.5f}, std={w.std():.5f}")
            n_nontrivial = np.sum(np.abs(w - 1.0) > 1e-4)
            print(f"             non-trivial (|w-1|>1e-4): {n_nontrivial:,} events "
                  f"({100*n_nontrivial/len(w):.2f}%)")
        else:
            print(f"    {key}: not found")


def plot_weight_distributions(step2_npz: Path, plot_dir: Path) -> None:
    """Plot histograms of weight_bbc and weight_zdc distributions."""
    if not step2_npz.exists():
        return

    data = np.load(step2_npz)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, label in zip(axes,
                               ("weight_bbc", "weight_zdc"),
                               ("BBC weight", "ZDC weight")):
        if key not in data:
            ax.text(0.5, 0.5, f"{key} not available",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title(label)
            continue
        w = data[key]
        ax.hist(w, bins=100, color="steelblue", alpha=0.7, edgecolor="none")
        ax.axvline(1.0, color="red", lw=1.5, ls="--", label="w=1 (no correction)")
        ax.set_xlabel(label, fontsize=12)
        ax.set_ylabel("Events", fontsize=12)
        ax.set_title(f"{label} distribution", fontsize=13)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out_path = plot_dir / "weight_distributions.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Step 2 luminosity correction analysis")
    parser.add_argument("--energy", default="7p7")
    args = parser.parse_args()

    base     = Path("output") / args.energy
    step2dir = base / "step2"
    plot_dir = step2dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Step 2 analysis — energy: {args.energy}")
    print(f"{'='*60}")

    if not step2dir.exists():
        print(f"  Step 2 output directory not found: {step2dir}")
        print(f"  Run the pipeline first: python run_pipeline.py --energy {args.energy}")
        return

    meta       = load_meta(step2dir)
    fit_params = load_fit_params(step2dir)

    if not meta:
        print("  No metadata found — has step 2 been run?")
        return

    # Print summary
    print_correction_summary(meta, fit_params)

    # Weight summary
    print("\n[Weight distributions]")
    print_weight_summary(step2dir / "step2.npz")

    # Plot weight histograms
    print("\n[Plotting weight distributions]")
    plot_weight_distributions(step2dir / "step2.npz", plot_dir)

    # List existing QA plots from pipeline
    existing_plots = list(plot_dir.glob("*.png"))
    if existing_plots:
        print(f"\n  Existing plots in {plot_dir}:")
        for p in sorted(existing_plots):
            print(f"    {p.name}")

    print(f"\n  Done. Plots in: {plot_dir}\n")


if __name__ == "__main__":
    main()
