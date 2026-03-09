"""
Step 3: Vz-dependent RefMult correction.

Two sub-steps, ALWAYS applied sequentially:

  Sub-step 1 — h-ratio scaling (modifies RefMult):
    - Fit h(Vz) via erf_edge in each 10-cm Vz bin
    - Compute per-bin scale factor SF(Vz) = h(Vz=0) / h(Vz)
    - Apply with stochastic rounding: refmult_s1 = round(refmult × SF)
    - Store SF as per-event weight_vz1 (constant within each Vz bin)
    - weight_vz1 is a RefMult-scaling weight (already baked into refmult_corr)

  Sub-step 2 — bin-by-bin ratio reweighting (pure event weight):
    - Build RefMult histogram for Vz=0 bin (using refmult_s1)
    - For each other Vz bin: compute H(Vz=0, r) / H(Vz_bin, r) per event
    - Store as weight_vz2 (pure event weight, does NOT modify refmult)
    - weight_vz2 corrects residual shape differences not captured by h-ratio scaling

Input RefMult:
  Uses events["refmult_lumi"] if present (output of step 2 stochastic rounding),
  falling back to events["refmult"].  No prior pure event weights to apply here —
  bbc/zdc corrections are already baked into refmult_lumi.

QA plots generated internally:
  - step3_refmult_vzbins_before.png   (per-Vz-bin RefMult overlay, before)
  - step3_refmult_vzbins_after_s1.png (per-Vz-bin RefMult overlay, after s1)
  - step3_h_vz.png                    (h(Vz) and h(Vz)/h(0) before & after)
"""

import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..physics.fit_functions import fit_erf_edge
from ..io.result_writer import save_step_result, save_yaml, ensure_dir


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _stochastic_round(x: np.ndarray) -> np.ndarray:
    """Round floats to int stochastically: round up with probability = fractional part."""
    floors = np.floor(x).astype(np.int32)
    frac   = x - floors
    up     = np.random.random(len(x)) < frac
    return floors + up.astype(np.int32)


def make_vz_bins(vz_max: float, bin_width: float = 10.0) -> List[Tuple[float, float]]:
    """Return list of (lo, hi) pairs for symmetric Vz bins of given width."""
    edges = np.arange(-vz_max, vz_max + bin_width, bin_width)
    return [(float(edges[i]), float(edges[i + 1])) for i in range(len(edges) - 1)]


# ---------------------------------------------------------------------------
# h(Vz) fitting
# ---------------------------------------------------------------------------

def fit_shoulder_all_bins(
    refmult: np.ndarray,
    vz: np.ndarray,
    vz_bins: List[Tuple[float, float]],
    fit_range: Tuple[float, float],
    weights: Optional[np.ndarray] = None,
) -> List[dict]:
    """
    Fit erf_edge shoulder in each Vz bin (optionally weighted).

    Returns list of dicts: vz_center, vz_lo, vz_hi, h, h_err, success, n_events, message.
    """
    rm_bins    = np.arange(0, fit_range[1] + 2, 1)
    rm_centers = 0.5 * (rm_bins[:-1] + rm_bins[1:])
    results    = []

    for (lo, hi) in vz_bins:
        mask = (vz >= lo) & (vz < hi)
        n_ev = int(mask.sum())
        vz_c = 0.5 * (lo + hi)

        if n_ev < 100:
            results.append({"vz_center": vz_c, "vz_lo": lo, "vz_hi": hi,
                             "h": np.nan, "h_err": np.nan, "success": False,
                             "n_events": n_ev, "message": "too few events"})
            continue

        w_bin  = weights[mask] if weights is not None else None
        counts, _ = np.histogram(refmult[mask], bins=rm_bins, weights=w_bin)
        r = fit_erf_edge(counts, rm_centers, fit_range)
        results.append({"vz_center": vz_c, "vz_lo": lo, "vz_hi": hi,
                         "h": r["h"], "h_err": r["h_err"],
                         "success": r["success"], "n_events": n_ev,
                         "message": r["message"]})
    return results


def get_h_at_zero(fit_results: List[dict]) -> float:
    """Return h of the Vz bin whose center is closest to Vz=0."""
    good = [(r["vz_center"], r["h"]) for r in fit_results
            if r["success"] and not np.isnan(r["h"])]
    if not good:
        raise ValueError("No successful h fits found")
    vz_c, h_vals = zip(*good)
    idx = int(np.argmin(np.abs(np.array(vz_c))))
    return float(h_vals[idx])


# ---------------------------------------------------------------------------
# Sub-step 1: h-ratio scaling (modifies RefMult)
# ---------------------------------------------------------------------------

def apply_scale_substep1(
    refmult: np.ndarray,
    vz: np.ndarray,
    fit_results: List[dict],
    h0: float,
    vz_bins: List[Tuple[float, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply per-bin h-ratio scale factor to RefMult (stochastic rounding).

    Returns (refmult_s1, weight_vz1):
      - refmult_s1: stochastically rounded scaled RefMult (int32)
      - weight_vz1: SF(Vz) = h0/h per event — same constant within each Vz bin.
                   This is a RefMult-scaling weight; it is already baked into
                   refmult_s1 via stochastic rounding.
    """
    weight_vz1 = np.ones(len(refmult), dtype=np.float32)

    for r, (lo, hi) in zip(fit_results, vz_bins):
        mask = (vz >= lo) & (vz < hi)
        if r["success"] and not np.isnan(r["h"]) and r["h"] > 0:
            sf = float(h0 / r["h"])
        else:
            sf = 1.0  # failed fit: no correction
        weight_vz1[mask] = sf

    refmult_s1 = np.maximum(
        _stochastic_round(refmult.astype(float) * weight_vz1.astype(float)), 0
    )
    return refmult_s1, weight_vz1


# ---------------------------------------------------------------------------
# Sub-step 2: bin-by-bin ratio reweighting (pure event weight)
# ---------------------------------------------------------------------------

def apply_reweight_substep2(
    refmult_s1: np.ndarray,
    vz: np.ndarray,
    vz_bins: List[Tuple[float, float]],
    rm_max: int = 600,
) -> np.ndarray:
    """
    Compute per-event bin-by-bin ratio weight.

    weight_vz2[event] = H(Vz=0, refmult_s1[event]) / H(Vz_bin, refmult_s1[event])

    This is a PURE EVENT WEIGHT — does not modify RefMult.
    Events in the Vz=0 bin get weight_vz2 = 1.0.
    Events at RefMult bins where H(Vz_bin, r) == 0 get weight_vz2 = 1.0.
    """
    vz_centers = np.array([0.5 * (lo + hi) for lo, hi in vz_bins])
    iz0        = int(np.argmin(np.abs(vz_centers)))
    lo0, hi0   = vz_bins[iz0]

    rm_bins = np.arange(0, rm_max + 2)  # length rm_max + 1
    mask0   = (vz >= lo0) & (vz < hi0)
    H0, _   = np.histogram(refmult_s1[mask0], bins=rm_bins)

    weight_vz2 = np.ones(len(refmult_s1), dtype=np.float32)

    for i, (lo, hi) in enumerate(vz_bins):
        if i == iz0:
            continue  # reference bin stays weight = 1.0

        mask = (vz >= lo) & (vz < hi)
        if mask.sum() == 0:
            continue

        H_bin, _ = np.histogram(refmult_s1[mask], bins=rm_bins)

        # Index into histogram: clip to valid range
        rm_idx  = np.clip(refmult_s1[mask], 0, rm_max)
        h_bin_v = H_bin[rm_idx].astype(float)
        h0_v    = H0[rm_idx].astype(float)

        w = np.where(h_bin_v > 0, h0_v / h_bin_v, 1.0).astype(np.float32)
        weight_vz2[mask] = w

    return weight_vz2


# ---------------------------------------------------------------------------
# QA plots (generated inside run_step3)
# ---------------------------------------------------------------------------

def _plot_refmult_vzbins(
    refmult: np.ndarray,
    vz: np.ndarray,
    vz_bins: List[Tuple[float, float]],
    title_suffix: str,
    out_path: Path,
    weights: Optional[np.ndarray] = None,
    xlim: Optional[list] = None,
    ylim: Optional[list] = None,
) -> None:
    """Plot RefMult distributions per Vz bin overlaid, with ratio panel.

    Uses the 'turbo' colormap (perceptually uniform, clearly not red-blue)
    and annotates each curve with its Vz bin center value as a text label.
    """
    vz_centers = np.array([0.5 * (lo + hi) for lo, hi in vz_bins])
    iz0        = int(np.argmin(np.abs(vz_centers)))
    lo0, hi0   = vz_bins[iz0]

    rm_max  = min(int(refmult.max()) + 1, 600)
    rm_bins = np.arange(0, rm_max + 1)
    centers = 0.5 * (rm_bins[:-1] + rm_bins[1:])

    mask0 = (vz >= lo0) & (vz < hi0)
    w0    = weights[mask0] if weights is not None else None
    H0, _ = np.histogram(refmult[mask0], bins=rm_bins, weights=w0)
    norm0 = H0.sum()

    # turbo: perceptually uniform gradient, clearly distinguishable across ~30 bins
    cmap   = plt.cm.turbo
    n_bins = len(vz_bins)
    colors = [cmap(i / max(n_bins - 1, 1)) for i in range(n_bins)]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(14, 9),
        gridspec_kw={"height_ratios": [3, 1.5]},
        sharex=True
    )

    # RefMult position where text labels will be placed (shoulder region)
    label_rm  = 280
    label_idx = min(np.searchsorted(centers, label_rm), len(centers) - 1)
    label_points: List[Tuple[float, object, str]] = []  # (y, color, text)

    for i, (lo, hi) in enumerate(vz_bins):
        mask = (vz >= lo) & (vz < hi)
        if mask.sum() < 100:
            continue
        w_b = weights[mask] if weights is not None else None
        H, _ = np.histogram(refmult[mask], bins=rm_bins, weights=w_b)
        norm  = H.sum()

        h_n   = H / norm  if norm  > 0 else H.astype(float)
        ref_n = H0 / norm0 if norm0 > 0 else H0.astype(float)

        ax_top.step(centers, h_n, where="mid", color=colors[i], lw=0.9, alpha=0.75)

        ratio = np.where(ref_n > 0, h_n / ref_n, np.nan)
        ax_bot.step(centers, ratio, where="mid", color=colors[i], lw=0.7, alpha=0.6)

        y_at_label = h_n[label_idx] if h_n[label_idx] > 0 else np.nan
        label_points.append((y_at_label, colors[i], f"{0.5*(lo+hi):.0f}"))

    # Place text labels sorted by y-value; enforce minimum log-space gap to reduce overlap
    finite_pts = [(y, c, t) for y, c, t in label_points if np.isfinite(y) and y > 0]
    finite_pts.sort(key=lambda pt: pt[0])
    placed_log: List[float] = []
    min_gap = 0.10   # minimum gap in log10 units between adjacent labels
    for y_raw, col, txt in finite_pts:
        y_log = np.log10(y_raw)
        for prev in placed_log:
            if abs(y_log - prev) < min_gap:
                y_log = prev + min_gap
        placed_log.append(y_log)
        ax_top.text(label_rm + 6, 10 ** y_log, txt,
                    color=col, fontsize=5.5, va="center", ha="left",
                    fontweight="bold")

    ax_top.set_yscale("log")
    ax_top.set_ylabel("Normalized counts", fontsize=12)
    ax_top.set_title(f"RefMult per Vz bin — {title_suffix}\n"
                     f"(text labels = Vz bin center [cm])", fontsize=13)
    ax_top.grid(True, alpha=0.2)
    if xlim:
        ax_top.set_xlim(xlim)
    else:
        ax_top.set_xlim(0, min(500, rm_max))
    if ylim:
        ax_top.set_ylim(ylim)

    sm = plt.cm.ScalarMappable(
        cmap=cmap,
        norm=plt.Normalize(vmin=vz_bins[0][0], vmax=vz_bins[-1][1])
    )
    sm.set_array([])
    plt.colorbar(sm, ax=ax_top, label="Vz bin center (cm)", pad=0.01)

    ax_bot.axhline(1.0,  color="black", lw=1.0, ls="--")
    ax_bot.axhline(1.05, color="gray",  lw=0.7, ls=":", alpha=0.7)
    ax_bot.axhline(0.95, color="gray",  lw=0.7, ls=":", alpha=0.7)
    ax_bot.set_ylim(0.7, 1.3)
    ax_bot.set_ylabel("Ratio to Vz≈0", fontsize=11)
    ax_bot.set_xlabel("RefMult", fontsize=12)
    ax_bot.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_h_vz(
    fits_before: List[dict],
    fits_after_s1: List[dict],
    fits_after_s2: List[dict],
    h0_before: float,
    h0_after_s1: float,
    h0_after_s2: float,
    out_path: Path,
    xlim: Optional[list] = None,
    ylim: Optional[list] = None,
) -> None:
    """Left: h(Vz) before / after s1 / after s2.  Right: h(Vz)/h(0) ratio."""

    def _extract(fits):
        good = [(r["vz_center"], r["h"], r["h_err"]) for r in fits
                if r["success"] and not np.isnan(r["h"])]
        if not good:
            return np.array([]), np.array([]), np.array([])
        vz, h, herr = zip(*good)
        return np.array(vz), np.array(h), np.array(herr)

    series = [
        (_extract(fits_before),    h0_before,    "steelblue", "o-", "Before"),
        (_extract(fits_after_s1),  h0_after_s1,  "tomato",    "s-", "After s1 (h-ratio)"),
        (_extract(fits_after_s2),  h0_after_s2,  "seagreen",  "^-", "After s2 (reweight)"),
    ]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14, 5), sharex=True)

    for (vz_arr, h_arr, e_arr), h0, color, fmt, label in series:
        if len(vz_arr) == 0:
            continue
        ax_l.errorbar(vz_arr, h_arr, yerr=e_arr, fmt=fmt, ms=4, lw=1.4,
                      color=color, label=f"{label}  (h₀={h0:.3f})")
        ax_l.axhline(h0, color=color, lw=0.8, ls="--", alpha=0.4)
        if h0 > 0:
            ax_r.errorbar(vz_arr, h_arr / h0, yerr=e_arr / h0, fmt=fmt,
                          ms=4, lw=1.4, color=color, label=label)

    ax_l.set_xlabel("Vz (cm)", fontsize=12)
    ax_l.set_ylabel("h — shoulder position", fontsize=12)
    ax_l.set_title("h(Vz) — before, after s1, after s2", fontsize=13)
    ax_l.legend(fontsize=10)
    ax_l.grid(True, alpha=0.25)
    if xlim:
        ax_l.set_xlim(xlim)
    if ylim:
        ax_l.set_ylim(ylim)

    ax_r.axhline(1.0,   color="black", lw=1.0, ls="--")
    ax_r.axhline(1.005, color="gray",  lw=0.7, ls=":", alpha=0.7)
    ax_r.axhline(0.995, color="gray",  lw=0.7, ls=":", alpha=0.7)
    if not ylim:
        ax_r.set_ylim(0.97, 1.03)
    if xlim:
        ax_r.set_xlim(xlim)
    ax_r.set_xlabel("Vz (cm)", fontsize=12)
    ax_r.set_ylabel("h(Vz) / h(Vz=0)", fontsize=12)
    ax_r.set_title("h(Vz)/h(0) — after should be flat at 1", fontsize=13)
    ax_r.legend(fontsize=10)
    ax_r.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Main step
# ---------------------------------------------------------------------------

def run_step3_vz_correction(events: dict, config: dict, output_dir: Path) -> dict:
    """
    Main entry point for Step 3 (Vz correction).

    Parameters
    ----------
    events     : event dict from Step 2 (uses 'refmult_lumi' if present, else 'refmult')
    config     : full merged config dict
    output_dir : path to output/energy/step3/

    Returns
    -------
    dict with keys:
        events   : event dict with refmult_corr, weight_vz1, weight_vz2 added
        fits_s1  : per-bin erf_edge fits on original refmult
        fits_s2  : per-bin erf_edge fits on refmult_s1 (for QA)
        h0_s1    : h(Vz=0) from original refmult
        h0_s2    : h(Vz=0) from refmult_s1
        metrics  : summary for LLM checkpoint
    """
    ensure_dir(output_dir)
    plot_dir = output_dir / "plots"
    ensure_dir(plot_dir)

    vz_cfg  = config["vz_correction"]
    vz_max  = config["cuts"]["vz_max_cm"]
    bin_w   = vz_cfg["vz_bin_width_cm"]
    fit_rng = tuple(vz_cfg["erf_fit_range"])
    plot_xlim = vz_cfg.get("plot_xlim", None)
    plot_ylim = vz_cfg.get("plot_ylim", None)

    vz      = events["vz"]
    # Use refmult_lumi if available (bbc/zdc correction baked in via stochastic rounding)
    refmult = events.get("refmult_lumi", events["refmult"])
    vz_bins = make_vz_bins(vz_max, bin_w)
    n_bins  = len(vz_bins)

    # No prior pure event weights at this step — bbc/zdc are already in refmult_lumi.

    print(f"Step 3: {n_bins} Vz bins of {bin_w} cm  "
          f"({len(refmult):,} events)")

    # -- QA Plot 1: before sub-step 1 --
    try:
        _plot_refmult_vzbins(
            refmult, vz, vz_bins, "before Vz correction",
            plot_dir / "step3_refmult_vzbins_before.png",
            xlim=plot_xlim, ylim=plot_ylim,
        )
        print("  Plot: step3_refmult_vzbins_before.png")
    except Exception as e:
        print(f"  Warning: plot 1 failed: {e}")

    # -- Sub-step 1: fit h(Vz) on refmult_lumi (or refmult) --
    print("  Sub-step 1: fitting h(Vz) and applying per-bin scale factors...")
    fits_s1 = fit_shoulder_all_bins(refmult, vz, vz_bins, fit_rng)
    n_ok    = sum(1 for r in fits_s1 if r["success"])
    print(f"    {n_ok}/{n_bins} bins fitted")

    h0_s1 = get_h_at_zero(fits_s1)
    print(f"    h(Vz=0) = {h0_s1:.3f}")

    refmult_s1, weight_vz1 = apply_scale_substep1(
        refmult, vz, fits_s1, h0_s1, vz_bins
    )
    print(f"    weight_vz1: min={weight_vz1.min():.4f}, max={weight_vz1.max():.4f}")

    # -- QA Plot 2: after sub-step 1 --
    try:
        _plot_refmult_vzbins(
            refmult_s1, vz, vz_bins, "after sub-step 1 (h-ratio scaling)",
            plot_dir / "step3_refmult_vzbins_after_s1.png",
            xlim=plot_xlim, ylim=plot_ylim,
        )
        print("  Plot: step3_refmult_vzbins_after_s1.png")
    except Exception as e:
        print(f"  Warning: plot 2 failed: {e}")

    # Re-fit h on corrected distributions for QA Plot 3
    fits_s2 = fit_shoulder_all_bins(refmult_s1, vz, vz_bins, fit_rng)
    n_ok2   = sum(1 for r in fits_s2 if r["success"])
    h0_s2   = get_h_at_zero(fits_s2)
    print(f"    After s1: {n_ok2}/{n_bins} bins fitted, h(Vz=0) = {h0_s2:.3f}")

    # -- Sub-step 2: bin-by-bin ratio reweighting (pure event weight) --
    print("  Sub-step 2: bin-by-bin ratio reweighting...")
    rm_max     = int(refmult_s1.max()) + 10
    weight_vz2 = apply_reweight_substep2(refmult_s1, vz, vz_bins, rm_max=rm_max)
    print(f"    weight_vz2: min={weight_vz2.min():.4f}, max={weight_vz2.max():.4f}, "
          f"mean={weight_vz2.mean():.4f}")

    # -- QA Plot 4: after sub-step 2 (refmult_s1 weighted by weight_vz2) --
    try:
        _plot_refmult_vzbins(
            refmult_s1, vz, vz_bins, "after sub-step 2 (weight_vz2 applied)",
            plot_dir / "step3_refmult_vzbins_after_s2.png",
            weights=weight_vz2,
            xlim=plot_xlim, ylim=plot_ylim,
        )
        print("  Plot: step3_refmult_vzbins_after_s2.png")
    except Exception as e:
        print(f"  Warning: plot 4 failed: {e}")

    # Re-fit h on s2-reweighted distributions for QA Plot 5
    fits_s2w = fit_shoulder_all_bins(refmult_s1, vz, vz_bins, fit_rng,
                                     weights=weight_vz2)
    n_ok2w   = sum(1 for r in fits_s2w if r["success"])
    h0_s2w   = get_h_at_zero(fits_s2w)
    print(f"    After s2: {n_ok2w}/{n_bins} bins fitted, h(Vz=0) = {h0_s2w:.3f}")

    # -- QA Plot 5: h vs Vz (all three stages) --
    try:
        _plot_h_vz(fits_s1, fits_s2, fits_s2w, h0_s1, h0_s2, h0_s2w,
                   plot_dir / "step3_h_vz.png",
                   xlim=plot_xlim, ylim=plot_ylim)
        print("  Plot: step3_h_vz.png")
    except Exception as e:
        print(f"  Warning: plot 5 failed: {e}")

    # -- Save --
    events_out = dict(events)
    events_out["refmult_corr"] = refmult_s1   # stochastically rounded (int32)
    events_out["weight_vz1"]   = weight_vz1   # RefMult-scaling weight (already in refmult_corr)
    events_out["weight_vz2"]   = weight_vz2   # pure event weight

    metrics = {
        "h_at_zero_s1":      float(h0_s1),
        "h_at_zero_s2":      float(h0_s2),
        "h_at_zero_s2w":     float(h0_s2w),
        "n_bins_fitted_s1":  n_ok,
        "n_bins_fitted_s2":  n_ok2,
        "n_bins_fitted_s2w": n_ok2w,
        "n_bins_total":      n_bins,
        "weight_vz1_min":    float(weight_vz1.min()),
        "weight_vz1_max":    float(weight_vz1.max()),
        "weight_vz1_mean":   float(weight_vz1.mean()),
        "weight_vz2_min":    float(weight_vz2.min()),
        "weight_vz2_max":    float(weight_vz2.max()),
        "weight_vz2_mean":   float(weight_vz2.mean()),
        "refmult_corr_mean": float(refmult_s1.mean()),
        "refmult_corr_max":  int(refmult_s1.max()),
        "n_events":          int(len(refmult_s1)),
    }

    save_step_result(events_out, metrics, output_dir, "step3")

    def _yaml_safe(results):
        return [{k: (float(v) if isinstance(v, (float, np.floating)) else
                     int(v)   if isinstance(v, (int,   np.integer))  else v)
                 for k, v in r.items()} for r in results]

    save_yaml({"h0": float(h0_s1), "fits": _yaml_safe(fits_s1)},
              output_dir, "step3_h_fits_s1")
    save_yaml({"h0": float(h0_s2), "fits": _yaml_safe(fits_s2)},
              output_dir, "step3_h_fits_s2")
    save_yaml({"h0": float(h0_s2w), "fits": _yaml_safe(fits_s2w)},
              output_dir, "step3_h_fits_s2w")

    return {
        "events":  events_out,
        "fits_s1": fits_s1,
        "fits_s2": fits_s2,
        "fits_s2w": fits_s2w,
        "h0_s1":   h0_s1,
        "h0_s2":   h0_s2,
        "h0_s2w":  h0_s2w,
        "metrics": metrics,
    }
