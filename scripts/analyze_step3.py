#!/usr/bin/env python3
"""
Post-processing analysis for Step 3 (Vz correction).

Step 3 always applies both sub-steps:
  Sub-step 1: fit h(Vz) with raw per-bin h-ratio → scale RefMult → weight_vz1
  Sub-step 2: bin-by-bin ratio reweighting → weight_vz2 (pure event weight)

Usage:
    python3 scripts/analyze_step3.py --energy 7p7

Generates in output/<energy>/step3/plots/:
  1. hvz_substeps.png          — h(Vz) for s1 and s2 on same axes
  2. hvz_ratio_substeps.png    — h(Vz)/h(Vz=0) ratio for s1 and s2
  3. refmult_overlay_final.png — corrected RefMult, all Vz bins overlaid (log)
  4. scale_factors.png         — scale factor h0/h(Vz) per substep
  5. weight_vz2_map.png        — mean weight_vz2 per Vz bin

Prints to stdout:
  - Scale factor and weight summary per sub-step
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


# ── helpers ───────────────────────────────────────────────────────────────────

def load_substep(path: Path):
    """Load h_fits yaml for one substep. Returns dict or None."""
    if not path.exists():
        return None
    with open(path) as f:
        return yaml.safe_load(f)


def extract_hvz(h_fits: dict):
    """Return (vz_centers, h_vals, h_errs, h0) arrays from h_fits dict."""
    fits = h_fits["fits"]
    good = [b for b in fits if b["success"] and not np.isnan(b["h"])]
    vz   = np.array([b["vz_center"] for b in good])
    h    = np.array([b["h"]         for b in good])
    herr = np.array([b["h_err"]     for b in good])
    h0   = h_fits["h0"]
    return vz, h, herr, h0


# ── plot 1: h(Vz) both substeps ───────────────────────────────────────────────

def plot_hvz_substeps(s1, s2, out_path: Path):
    fig, ax = plt.subplots(figsize=(11, 5))

    vz1, h1, e1, h0_1 = extract_hvz(s1)
    ax.errorbar(vz1, h1, yerr=e1, fmt="o-", ms=4, lw=1.4,
                color="steelblue", label=f"Sub-step 1  (h₀={h0_1:.3f})")
    ax.axhline(h0_1, color="steelblue", lw=0.8, ls="--", alpha=0.5)

    if s2 is not None:
        vz2, h2, e2, h0_2 = extract_hvz(s2)
        ax.errorbar(vz2, h2, yerr=e2, fmt="s-", ms=4, lw=1.4,
                    color="tomato", label=f"Sub-step 2  (h₀={h0_2:.3f})")
        ax.axhline(h0_2, color="tomato", lw=0.8, ls="--", alpha=0.5)

    ax.set_xlabel("Vz (cm)", fontsize=12)
    ax.set_ylabel("h — shoulder position", fontsize=12)
    ax.set_title("h(Vz) — sub-steps 1 and 2", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path.name}")


# ── plot 2: h(Vz)/h(Vz=0) ratio ──────────────────────────────────────────────

def plot_hvz_ratio_substeps(s1, s2, out_path: Path):
    fig, ax = plt.subplots(figsize=(11, 5))

    vz1, h1, e1, h0_1 = extract_hvz(s1)
    ratio1 = h1 / h0_1
    rerr1  = e1 / h0_1
    ax.errorbar(vz1, ratio1, yerr=rerr1, fmt="o-", ms=4, lw=1.4,
                color="steelblue", label="Sub-step 1 (original refmult)")

    if s2 is not None:
        vz2, h2, e2, h0_2 = extract_hvz(s2)
        ratio2 = h2 / h0_2
        rerr2  = e2 / h0_2
        ax.errorbar(vz2, ratio2, yerr=rerr2, fmt="s-", ms=4, lw=1.4,
                    color="tomato", label="Sub-step 2 (after h-scaling)")

    ax.axhline(1.0,   color="black", lw=1.0, ls="--")
    ax.axhline(1.005, color="gray",  lw=0.7, ls=":", alpha=0.7)
    ax.axhline(0.995, color="gray",  lw=0.7, ls=":", alpha=0.7)
    ax.set_ylim(0.98, 1.02)
    ax.set_xlabel("Vz (cm)", fontsize=12)
    ax.set_ylabel("h(Vz) / h(Vz=0)", fontsize=12)
    ax.set_title("Vz correction convergence — h(Vz)/h(Vz=0)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path.name}")


# ── plot 3: corrected RefMult overlay ────────────────────────────────────────

def plot_refmult_overlay(base: Path, out_path: Path, bin_width: float = 10.0):
    s3   = np.load(base / "step3" / "step3.npz")
    vz   = s3["vz"]
    rm   = s3["refmult_corr"].astype(float)

    # Optional weights: weight_bbc × weight_zdc × weight_vz2 (not vz1 — baked in)
    w = np.ones(len(rm), dtype=float)
    for key in ("weight_bbc", "weight_zdc", "weight_vz2"):
        if key in s3:
            w = w * s3[key].astype(float)

    vz_max  = abs(vz).max()
    vz_bins = np.arange(-vz_max, vz_max, bin_width)
    rm_max  = int(rm.max()) + 1
    bins_rm = np.arange(0, rm_max + 1)
    centers = 0.5 * (bins_rm[:-1] + bins_rm[1:])

    # Reference: bin containing Vz=0
    ref_lo, ref_hi = -bin_width / 2, bin_width / 2
    ref_mask = (vz >= ref_lo) & (vz < ref_hi)
    w_ref    = w[ref_mask]
    h_ref, _ = np.histogram(rm[ref_mask], bins=bins_rm, weights=w_ref)
    norm_ref  = h_ref.sum()

    cmap   = plt.cm.coolwarm
    colors = [cmap(i / max(len(vz_bins) - 1, 1)) for i in range(len(vz_bins))]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(12, 8),
        gridspec_kw={"height_ratios": [3, 1.5]},
        sharex=True
    )

    for i, vlo in enumerate(vz_bins):
        vhi  = vlo + bin_width
        mask = (vz >= vlo) & (vz < vhi)
        if mask.sum() < 100:
            continue
        w_b  = w[mask]
        h, _ = np.histogram(rm[mask], bins=bins_rm, weights=w_b)
        norm  = h.sum()
        h_n   = h / norm if norm > 0 else h
        ref_n = h_ref / norm_ref if norm_ref > 0 else h_ref

        ax_top.step(centers, h_n, where="mid", color=colors[i], lw=0.7, alpha=0.5)

        ratio = np.where(ref_n > 0, h_n / ref_n, np.nan)
        ax_bot.step(centers, ratio, where="mid", color=colors[i], lw=0.6, alpha=0.4)

    ax_top.set_yscale("log")
    ax_top.set_ylabel("Normalized counts", fontsize=12)
    ax_top.set_title("Corrected RefMult — all Vz bins overlaid", fontsize=13)
    ax_top.grid(True, alpha=0.2)

    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=plt.Normalize(vmin=vz_bins[0], vmax=vz_bins[-1]))
    sm.set_array([])
    plt.colorbar(sm, ax=ax_top, label="Vz bin lo edge (cm)", pad=0.01)

    ax_bot.axhline(1.0,  color="black", lw=1.0, ls="--")
    ax_bot.axhline(1.05, color="gray",  lw=0.7, ls=":", alpha=0.7)
    ax_bot.axhline(0.95, color="gray",  lw=0.7, ls=":", alpha=0.7)
    ax_bot.set_ylim(0.7, 1.3)
    ax_bot.set_ylabel("Ratio to Vz≈0 bin", fontsize=11)
    ax_bot.set_xlabel("RefMult (corrected)", fontsize=12)
    ax_bot.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path.name}")


# ── plot 4: scale factors ─────────────────────────────────────────────────────

def plot_scale_factors(s1, s2, out_path: Path):
    fig, ax = plt.subplots(figsize=(11, 4))

    vz1, h1, e1, h0_1 = extract_hvz(s1)
    sf1    = h0_1 / h1
    sferr1 = (e1 / h1) * sf1
    ax.errorbar(vz1, sf1, yerr=sferr1, fmt="o-", ms=4, lw=1.4,
                color="steelblue", label="Sub-step 1 (h-ratio SF → weight_vz1)")

    if s2 is not None:
        vz2, h2, e2, h0_2 = extract_hvz(s2)
        sf2    = h0_2 / h2
        sferr2 = (e2 / h2) * sf2
        ax.errorbar(vz2, sf2, yerr=sferr2, fmt="s-", ms=4, lw=1.4,
                    color="tomato", label="Sub-step 2 (after h-scaling)")

    ax.axhline(1.0, color="black", lw=1.0, ls="--")
    ax.set_xlabel("Vz (cm)", fontsize=12)
    ax.set_ylabel("Scale factor  h₀ / h(Vz)", fontsize=12)
    ax.set_title("Vz correction scale factors (= weight_vz1)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path.name}")


# ── plot 5: weight_vz2 per Vz bin ─────────────────────────────────────────────

def plot_weight_vz2_map(base: Path, out_path: Path, bin_width: float = 10.0):
    s3      = np.load(base / "step3" / "step3.npz")
    vz      = s3["vz"]
    vz2     = s3.get("weight_vz2")
    if vz2 is None:
        print("  weight_vz2 not found in step3.npz — skipping plot")
        return

    vz_max  = abs(vz).max()
    vz_bins = np.arange(-vz_max, vz_max + bin_width, bin_width)

    means, stds, centers = [], [], []
    for vlo in vz_bins[:-1]:
        vhi  = vlo + bin_width
        mask = (vz >= vlo) & (vz < vhi)
        if mask.sum() < 10:
            continue
        w = vz2[mask]
        means.append(float(w.mean()))
        stds.append(float(w.std()))
        centers.append(0.5 * (vlo + vhi))

    centers = np.array(centers)
    means   = np.array(means)
    stds    = np.array(stds)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.errorbar(centers, means, yerr=stds, fmt="o-", ms=4, lw=1.4, color="steelblue")
    ax.axhline(1.0, color="black", lw=1.0, ls="--")
    ax.set_xlabel("Vz bin center (cm)", fontsize=12)
    ax.set_ylabel("mean(weight_vz2)", fontsize=12)
    ax.set_title("weight_vz2 per Vz bin (pure event weight — does not change RefMult)",
                 fontsize=12)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path.name}")


# ── summary table ─────────────────────────────────────────────────────────────

def print_summary(s1, s2, meta):
    print(f"\n{'='*65}")
    print(f"  Step 3 Vz correction summary")
    print(f"{'='*65}")

    print(f"  Sub-step 1 (h-ratio scaling → weight_vz1):")
    print(f"    h(Vz=0) = {meta['h_at_zero_s1']:.3f}")
    print(f"    Bins fitted: {meta['n_bins_fitted_s1']} / {meta['n_bins_total']}")

    print(f"\n  Sub-step 2 (re-fit on corrected refmult):")
    print(f"    h(Vz=0) = {meta['h_at_zero_s2']:.3f}")
    print(f"    Bins fitted: {meta['n_bins_fitted_s2']} / {meta['n_bins_total']}")

    print(f"\n  weight_vz1 (RefMult-scaling, baked into refmult_corr):")
    print(f"    min={meta.get('weight_vz1_min', '?'):.4f}, "
          f"max={meta.get('weight_vz1_max', '?'):.4f}, "
          f"mean={meta.get('weight_vz1_mean', '?'):.4f}")

    print(f"\n  weight_vz2 (pure event weight):")
    print(f"    min={meta.get('weight_vz2_min', '?'):.4f}, "
          f"max={meta.get('weight_vz2_max', '?'):.4f}, "
          f"mean={meta.get('weight_vz2_mean', '?'):.4f}")

    # Final scale factor table from sub-step 1 h-fits
    vz, h, herr, h0 = extract_hvz(s1)
    print(f"\n  Per-bin scale factors (weight_vz1, sub-step 1):")
    print(f"  {'Vz (cm)':>10}  {'h':>9}  {'h0/h':>8}  {'±err':>8}")
    print("  " + "-" * 42)
    for i in range(len(vz)):
        sf    = h0 / h[i]
        sferr = (herr[i] / h[i]) * sf
        print(f"  {vz[i]:>10.0f}  {h[i]:>9.3f}  {sf:>8.5f}  {sferr:>8.5f}")
    print(f"{'='*65}\n")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Step 3 Vz correction post-processing")
    parser.add_argument("--energy", default="7p7")
    args = parser.parse_args()

    base     = Path("output") / args.energy
    step3dir = base / "step3"
    plot_dir = step3dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Step 3 analysis — energy: {args.energy}")
    print(f"{'='*60}")

    s1 = load_substep(step3dir / "step3_h_fits_s1.yaml")
    s2 = load_substep(step3dir / "step3_h_fits_s2.yaml")

    with open(step3dir / "step3_meta.yaml") as f:
        meta = yaml.safe_load(f)

    if s1 is None:
        print("  step3_h_fits_s1.yaml not found — has step 3 been run?")
        return

    print(f"  Sub-step 1 loaded.  Sub-step 2: {'loaded' if s2 else 'not available'}")

    print("\n[1] h(Vz) both substeps ...")
    plot_hvz_substeps(s1, s2, plot_dir / "hvz_substeps.png")

    print("\n[2] h(Vz)/h(Vz=0) ratio ...")
    plot_hvz_ratio_substeps(s1, s2, plot_dir / "hvz_ratio_substeps.png")

    print("\n[3] Corrected RefMult overlay (all Vz bins) ...")
    plot_refmult_overlay(base, plot_dir / "refmult_overlay_final.png")

    print("\n[4] Scale factors (weight_vz1) ...")
    plot_scale_factors(s1, s2, plot_dir / "scale_factors.png")

    print("\n[5] weight_vz2 per Vz bin ...")
    plot_weight_vz2_map(base, plot_dir / "weight_vz2_map.png")

    print("\n[6] Summary table ...")
    print_summary(s1, s2, meta)

    print(f"  Done. Plots in: {plot_dir}\n")


if __name__ == "__main__":
    main()
