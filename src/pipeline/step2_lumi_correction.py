"""
Step 2: BBC/ZDC luminosity correction.

Detects and optionally corrects luminosity-dependent <RefMult> variations
using the BBC coincidence rate (BBCco) and ZDC coincidence rate (ZDCcoin).

Procedure (per rate variable: bbc, zdc):
  1. Bin events by rate value into N bins
  2. Compute <RefMult> per bin — without RefMult cut (QA plot A)
  3. Compute <RefMult> per bin — with RefMult > refmult_cut (QA plot B)
  4. Fit y = a*rate + b (linear) to the "with cut" profile
  5. Compute variation: delta = |a| * (rate_max - rate_min)
  6. Prompt user: apply correction? (default N)
  7. If yes: compute per-event weights clipped to [0.5, 2.0]

No events are filtered — event count is unchanged.
If a rate branch is absent or all-zero, correction is skipped silently.

Weight classification:
  weight_bbc, weight_zdc are RefMult-scaling weights — they are applied via
  stochastic rounding to produce refmult_lumi (carries the luminosity correction).
  Step 3 (Vz correction) uses refmult_lumi as its input RefMult.

Output arrays added to events dict:
  weight_bbc   (float32, all-ones if correction not applied)
  weight_zdc   (float32, all-ones if correction not applied)
  refmult_lumi (int32, stochastically rounded from refmult × weight_bbc × weight_zdc)
"""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


# ---------------------------------------------------------------------------
# Profile helpers
# ---------------------------------------------------------------------------

def _rate_profile(
    rate: np.ndarray,
    refmult: np.ndarray,
    n_bins: int,
    refmult_cut: Optional[float] = None,
    weights: Optional[np.ndarray] = None,
    pct_lo: float = 1.0,
    pct_hi: float = 99.0,
    abs_range: Optional[list] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute <RefMult> vs rate in n_bins equal-width rate bins.
    If refmult_cut is given, only include events with RefMult > refmult_cut.
    abs_range overrides pct_lo/pct_hi with explicit [lo, hi] values.

    Returns (rate_centers, mean_rm, stderr_rm, n_events_per_bin).
    """
    mask = refmult > refmult_cut if refmult_cut is not None else np.ones(len(refmult), bool)
    r    = rate[mask]
    rm   = refmult[mask].astype(float)
    w    = weights[mask].astype(float) if weights is not None else None

    if abs_range:
        lo, hi = float(abs_range[0]), float(abs_range[1])
    else:
        lo, hi = np.percentile(r, [pct_lo, pct_hi])
    if lo >= hi:
        empty = np.zeros(n_bins)
        return empty, empty, empty, empty.astype(int)

    edges   = np.linspace(lo, hi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    mean_rm = np.full(n_bins, np.nan)
    stderr  = np.full(n_bins, np.nan)
    n_ev    = np.zeros(n_bins, dtype=int)

    bin_idx = np.searchsorted(edges[1:-1], r)  # bin index for each event (0..n_bins-1)

    for i in range(n_bins):
        sel = bin_idx == i
        if sel.sum() < 5:
            continue
        n_ev[i] = sel.sum()
        if w is not None:
            ws = w[sel]
            rmsel = rm[sel]
            wsum  = ws.sum()
            if wsum <= 0:
                continue
            mean_rm[i] = (ws * rmsel).sum() / wsum
            # Weighted stderr estimate
            stderr[i] = np.sqrt((ws * (rmsel - mean_rm[i])**2).sum() / wsum) / np.sqrt(n_ev[i])
        else:
            mean_rm[i] = rm[sel].mean()
            stderr[i]  = rm[sel].std() / np.sqrt(n_ev[i])

    return centers, mean_rm, stderr, n_ev


def _fit_linear(
    x: np.ndarray,
    y: np.ndarray,
    yerr: np.ndarray,
) -> dict:
    """
    Fit y = a*x + b (linear) using weighted least squares.
    Returns dict: a, b, a_err, b_err, chi2_ndf, success.
    """
    mask = np.isfinite(y) & np.isfinite(yerr) & (yerr > 0)
    if mask.sum() < 3:
        return {"success": False, "a": 0.0, "b": 0.0,
                "a_err": np.nan, "b_err": np.nan, "chi2_ndf": np.nan}

    xm, ym, wm = x[mask], y[mask], 1.0 / yerr[mask]**2

    S   = wm.sum()
    Sx  = (wm * xm).sum()
    Sy  = (wm * ym).sum()
    Sxx = (wm * xm**2).sum()
    Sxy = (wm * xm * ym).sum()
    D   = S * Sxx - Sx**2

    if D <= 0:
        return {"success": False, "a": 0.0, "b": 0.0,
                "a_err": np.nan, "b_err": np.nan, "chi2_ndf": np.nan}

    a = (S * Sxy - Sx * Sy) / D
    b = (Sxx * Sy - Sx * Sxy) / D
    a_err = float(np.sqrt(S / D))
    b_err = float(np.sqrt(Sxx / D))

    residuals = ym - (a * xm + b)
    chi2      = float((wm * residuals**2).sum())
    ndf       = int(mask.sum()) - 2
    chi2_ndf  = chi2 / ndf if ndf > 0 else np.nan

    return {"success": True, "a": float(a), "b": float(b),
            "a_err": a_err, "b_err": b_err, "chi2_ndf": chi2_ndf}


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _plot_profile(
    centers: np.ndarray,
    mean_nocut: np.ndarray,
    stderr_nocut: np.ndarray,
    mean_cut: np.ndarray,
    stderr_cut: np.ndarray,
    fit: dict,
    rate_label: str,
    refmult_cut: float,
    out_dir: Path,
    prefix: str,
    xlim: Optional[list] = None,
    ylim: Optional[list] = None,
) -> None:
    """Generate two QA plots: nocut and cut profiles."""
    # --- Plot A: no RefMult cut ---
    fig, ax = plt.subplots(figsize=(9, 5))
    valid = np.isfinite(mean_nocut)
    ax.errorbar(centers[valid], mean_nocut[valid], yerr=stderr_nocut[valid],
                fmt="o", ms=4, color="steelblue", label="<RefMult> (no cut)")
    ax.set_xlabel(f"{rate_label} rate", fontsize=12)
    ax.set_ylabel("<RefMult>", fontsize=12)
    ax.set_title(f"<RefMult> vs {rate_label} rate (no cut)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    plt.tight_layout()
    out_nocut = out_dir / f"{prefix}_nocut.png"
    plt.savefig(out_nocut, dpi=150)
    plt.close()

    # --- Plot B: with RefMult cut + fit ---
    fig, ax = plt.subplots(figsize=(9, 5))
    valid_c = np.isfinite(mean_cut)
    ax.errorbar(centers[valid_c], mean_cut[valid_c], yerr=stderr_cut[valid_c],
                fmt="o", ms=4, color="tomato",
                label=f"<RefMult> (RefMult > {refmult_cut:.0f})")

    if fit["success"]:
        x_line = np.linspace(centers[valid_c].min(), centers[valid_c].max(), 200)
        y_line = fit["a"] * x_line + fit["b"]
        ax.plot(x_line, y_line, "--", lw=1.5, color="black",
                label=f"fit: a={fit['a']:.5g}, b={fit['b']:.3f}")

    ax.set_xlabel(f"{rate_label} rate", fontsize=12)
    ax.set_ylabel("<RefMult>", fontsize=12)
    ax.set_title(f"<RefMult> vs {rate_label} rate (RefMult > {refmult_cut:.0f})", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    plt.tight_layout()
    out_cut = out_dir / f"{prefix}_cut.png"
    plt.savefig(out_cut, dpi=150)
    plt.close()

    print(f"  Plots: {out_nocut.name}, {out_cut.name}")


# ---------------------------------------------------------------------------
# Per-rate correction
# ---------------------------------------------------------------------------

def _process_one_rate(
    rate: np.ndarray,
    refmult: np.ndarray,
    rate_label: str,
    n_bins: int,
    refmult_cut: float,
    variation_threshold: float,
    weight_clip: Tuple[float, float],
    rate_reference: str,
    out_dir: Path,
    plot_prefix: str,
    non_interactive: bool,
    prior_weights: Optional[np.ndarray] = None,
) -> dict:
    """
    Full processing for one rate variable (BBC or ZDC).

    Returns dict with keys:
        a, b, a_err, b_err, chi2_ndf, variation,
        n_bins_used, correction_applied, weights
    """
    # --- Filter out zero/NaN rates ---
    valid_rate = np.isfinite(rate) & (rate > 0)
    if valid_rate.sum() < 100:
        print(f"  {rate_label}: too few events with valid rate ({valid_rate.sum()}) "
              "— skipping correction")
        return {
            "a": 0.0, "b": float(refmult.mean()),
            "a_err": np.nan, "b_err": np.nan,
            "chi2_ndf": np.nan, "variation": 0.0,
            "n_bins_used": 0, "correction_applied": False,
            "weights": np.ones(len(refmult), dtype=np.float32),
        }

    rate_vals = rate[valid_rate]
    rate_min  = float(np.percentile(rate_vals, 1))
    rate_max  = float(np.percentile(rate_vals, 99))

    # --- Build profiles ---
    w_prior = prior_weights if prior_weights is not None else None

    centers, mean_nc, se_nc, _ = _rate_profile(
        rate, refmult, n_bins, refmult_cut=None, weights=w_prior)
    centers_c, mean_c, se_c, n_ev_c = _rate_profile(
        rate, refmult, n_bins, refmult_cut=refmult_cut, weights=w_prior)

    # Use the "with cut" profile for fitting (more sensitive to lumi effects)
    fit = _fit_linear(centers_c, mean_c, se_c)

    # --- Compute variation ---
    if fit["success"]:
        variation = abs(fit["a"]) * (rate_max - rate_min)
    else:
        variation = 0.0

    n_bins_used = int(np.isfinite(mean_c).sum())

    # --- QA plots ---
    try:
        _plot_profile(
            centers, mean_nc, se_nc, mean_c, se_c,
            fit, rate_label, refmult_cut, out_dir, plot_prefix,
        )
    except Exception as e:
        print(f"  Warning: {rate_label} plot failed: {e}")

    # --- Print summary ---
    print(f"\n{rate_label} rate correction:")
    if fit["success"]:
        print(f"  slope    = {fit['a']:+.5g} ± {fit['a_err']:.2g}")
        print(f"  chi2/ndf = {fit['chi2_ndf']:.2f}")
        print(f"  variation = {variation:.2f} counts  "
              f"(threshold = {variation_threshold:.1f})")
    else:
        print(f"  Linear fit failed — no correction possible")
    print(f"  Plots: {out_dir}/{plot_prefix}_nocut.png, {plot_prefix}_cut.png")

    # --- Decision ---
    should_correct = (fit["success"]
                      and variation > variation_threshold)

    if should_correct:
        prompt_default = "y"
        print(f"  [SUGGESTED: apply correction — variation {variation:.2f} > {variation_threshold}]")
    else:
        prompt_default = "N"
        print(f"  [SUGGESTED: skip — variation {variation:.2f} ≤ {variation_threshold}]")

    if non_interactive:
        apply = should_correct
        print(f"  Non-interactive: {'applying' if apply else 'skipping'} correction")
    else:
        answer = input(f"  Apply {rate_label} weight? [y/N]: ").strip().lower()
        apply  = (answer == "y")

    correction_applied = apply

    # --- Compute weights ---
    if correction_applied and fit["success"]:
        rate_ref = (float(np.mean(rate_vals)) if rate_reference == "mean"
                    else float(np.median(rate_vals)))
        f_ref  = fit["a"] * rate_ref + fit["b"]

        f_rate = fit["a"] * rate.astype(float) + fit["b"]
        # Guard against near-zero denominator
        f_rate = np.where(np.abs(f_rate) > 1e-6, f_rate, f_ref)

        raw_w  = f_ref / f_rate
        weights = np.clip(raw_w, weight_clip[0], weight_clip[1]).astype(np.float32)
        # Events with invalid rate get weight = 1.0
        weights[~valid_rate] = 1.0
        print(f"  Weights: min={weights.min():.4f}, max={weights.max():.4f}, "
              f"mean={weights.mean():.4f}")
    else:
        weights = np.ones(len(refmult), dtype=np.float32)

    return {
        "a":         fit["a"] if fit["success"] else 0.0,
        "b":         fit["b"] if fit["success"] else float(refmult.mean()),
        "a_err":     fit.get("a_err", np.nan),
        "b_err":     fit.get("b_err", np.nan),
        "chi2_ndf":  fit.get("chi2_ndf", np.nan),
        "variation": variation,
        "n_bins_used": n_bins_used,
        "correction_applied": bool(correction_applied),
        "weights":   weights,
    }


# ---------------------------------------------------------------------------
# Main step
# ---------------------------------------------------------------------------

def run_step2(events: dict, config: dict, output_dir: Path) -> dict:
    """
    Main entry point for Step 2: BBC/ZDC luminosity correction.

    Parameters
    ----------
    events     : event dict from Step 1 (must contain 'refmult')
    config     : full merged config dict
    output_dir : path to output/energy/step2/

    Returns
    -------
    dict with keys:
        events  : event dict with 'weight_bbc', 'weight_zdc', 'refmult_lumi' added
        metrics : summary dict
    """
    ensure_dir(output_dir)
    plot_dir = output_dir / "plots"
    ensure_dir(plot_dir)

    lumi_cfg     = config.get("lumi_correction", {})
    bbc_n_bins   = lumi_cfg.get("bbc_n_bins", 100)
    zdc_n_bins   = lumi_cfg.get("zdc_n_bins", 50)
    refmult_cut  = lumi_cfg.get("refmult_cut", 20)
    var_thresh   = lumi_cfg.get("variation_threshold", 5.0)
    weight_clip  = tuple(lumi_cfg.get("weight_clip", [0.5, 2.0]))
    rate_ref     = lumi_cfg.get("rate_reference", "mean")
    non_interac  = config.get("agent", {}).get("non_interactive", False)

    refmult = events["refmult"]
    n_events = len(refmult)

    # Default weights: all ones
    weight_bbc = np.ones(n_events, dtype=np.float32)
    weight_zdc = np.ones(n_events, dtype=np.float32)

    bbc_result = {
        "a": 0.0, "b": float(refmult.mean()), "a_err": np.nan, "b_err": np.nan,
        "chi2_ndf": np.nan, "variation": 0.0, "n_bins_used": 0,
        "correction_applied": False,
    }
    zdc_result = dict(bbc_result)

    print(f"Step 2: Luminosity correction  ({n_events:,} events)")

    # --- BBC ---
    bbc_rate = events.get("bbc_rate")
    if bbc_rate is not None and np.any(bbc_rate > 0):
        print(f"\n  BBC rate: {np.count_nonzero(bbc_rate):,} non-zero events, "
              f"range [{bbc_rate.min():.1f}, {bbc_rate.max():.1f}]")
        res_bbc = _process_one_rate(
            bbc_rate, refmult, "BBC", bbc_n_bins, refmult_cut,
            var_thresh, weight_clip, rate_ref,
            plot_dir, "bbc", non_interac,
        )
        weight_bbc  = res_bbc["weights"]
        bbc_result  = {k: v for k, v in res_bbc.items() if k != "weights"}
    else:
        print("  BBC rate: not available or all-zero — skipping")

    # --- ZDC ---
    zdc_rate = events.get("zdc_rate")
    if zdc_rate is not None and np.any(zdc_rate > 0):
        # Apply BBC weights as prior for ZDC profile
        prior_w = weight_bbc if bbc_result["correction_applied"] else None
        print(f"\n  ZDC rate: {np.count_nonzero(zdc_rate):,} non-zero events, "
              f"range [{zdc_rate.min():.1f}, {zdc_rate.max():.1f}]")
        res_zdc = _process_one_rate(
            zdc_rate, refmult, "ZDC", zdc_n_bins, refmult_cut,
            var_thresh, weight_clip, rate_ref,
            plot_dir, "zdc", non_interac,
            prior_weights=prior_w,
        )
        weight_zdc = res_zdc["weights"]
        zdc_result = {k: v for k, v in res_zdc.items() if k != "weights"}
    else:
        print("  ZDC rate: not available or all-zero — skipping")

    # --- Apply stochastic rounding to produce refmult_lumi ---
    # weight_bbc and weight_zdc are RefMult-scaling weights.
    # Their combined effect is baked into refmult_lumi via stochastic rounding.
    w_lumi       = weight_bbc.astype(np.float64) * weight_zdc.astype(np.float64)
    refmult_lumi = np.maximum(_stochastic_round(refmult.astype(np.float64) * w_lumi), 0)
    print(f"\n  refmult_lumi: min={refmult_lumi.min()}, max={refmult_lumi.max()}, "
          f"mean={refmult_lumi.mean():.2f}")

    # --- Assemble output ---
    events_out = dict(events)
    events_out["weight_bbc"]    = weight_bbc
    events_out["weight_zdc"]    = weight_zdc
    events_out["refmult_lumi"]  = refmult_lumi

    def _clean(d):
        return {k: (float(v) if isinstance(v, (float, np.floating)) else
                    int(v)   if isinstance(v, (int,   np.integer))  else
                    bool(v)  if isinstance(v, (bool,  np.bool_))    else v)
                for k, v in d.items()}

    meta = {
        "n_events": n_events,
        "bbc": _clean(bbc_result),
        "zdc": _clean(zdc_result),
    }

    fit_params = {
        "bbc": {"a": bbc_result["a"], "b": bbc_result["b"]},
        "zdc": {"a": zdc_result["a"], "b": zdc_result["b"]},
    }

    save_step_result(events_out, meta, output_dir, "step2")
    save_yaml(meta,       output_dir, "step2_meta")
    save_yaml(fit_params, output_dir, "step2_fit_params")

    print(f"\n  BBC correction applied: {bbc_result['correction_applied']}")
    print(f"  ZDC correction applied: {zdc_result['correction_applied']}")

    metrics = {
        "n_events": n_events,
        "bbc_correction_applied": bbc_result["correction_applied"],
        "bbc_variation": bbc_result["variation"],
        "bbc_slope": bbc_result["a"],
        "bbc_chi2_ndf": bbc_result["chi2_ndf"],
        "zdc_correction_applied": zdc_result["correction_applied"],
        "zdc_variation": zdc_result["variation"],
        "zdc_slope": zdc_result["a"],
        "zdc_chi2_ndf": zdc_result["chi2_ndf"],
    }

    return {
        "events":  events_out,
        "metrics": metrics,
    }
