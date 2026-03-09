"""
Step 5: Centrality bin definition and physics observables.

- 0-20%: integrate experimental data directly
- 20-80%: integrate Glauber MC distribution
- Compute Npart/Ncoll per centrality bin
- Fit trigger efficiency correction (MC/data ratio)
- Output event_weight_table.npz combining all weights

Cumulative weights applied when histogramming (trigger efficiency fit):
  w_cumul = weight_vz2 only
  (weight_bbc, weight_zdc, weight_vz1 NOT included — already baked into refmult_corr)
"""

import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple

from ..physics.nbd_utils import sample_nbd_refmult
from ..physics.fit_functions import fit_trigger_eff, eval_trigger_eff
from ..io.result_writer import save_step_result, save_yaml, ensure_dir
from ..pipeline.step4_glauber_fit import (
    precompute_unique_pairs, analytical_model_histogram,
)


# ---------------------------------------------------------------------------
# RefMult distribution integration
# ---------------------------------------------------------------------------

def find_refmult_at_percentile(
    refmult: np.ndarray,
    percentile: float,
) -> int:
    """
    Find the RefMult cut such that `percentile`% of events have RefMult >= cut.
    (Most central = highest RefMult → integrate from the top.)

    percentile: fraction in [0, 1] from the top.
    """
    if len(refmult) == 0:
        return 0
    sorted_rm = np.sort(refmult)[::-1]  # descending
    idx = int(np.floor(percentile * len(sorted_rm)))
    idx = min(idx, len(sorted_rm) - 1)
    return int(sorted_rm[idx])


def generate_mc_refmult(
    glauber_table: dict,
    best_params: dict,
    n_trials: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate MC RefMult distribution using best-fit Glauber parameters.

    Returns (refmult_mc, npart_mc, ncoll_mc) — parallel arrays.
    Each Glauber event appears n_trials times for statistics; the
    returned arrays repeat npart/ncoll to match.
    """
    rng = np.random.default_rng(seed)
    npart = glauber_table["Npart"].astype(float)
    ncoll = glauber_table["Ncoll"].astype(float)

    rm_list, np_list, nc_list = [], [], []
    for _ in range(n_trials):
        rm = sample_nbd_refmult(npart, ncoll,
                                best_params["npp"], best_params["k"],
                                best_params["x"],   best_params["eff"],
                                rng)
        rm_list.append(rm)
        np_list.append(npart)
        nc_list.append(ncoll)

    return (np.concatenate(rm_list),
            np.concatenate(np_list),
            np.concatenate(nc_list))


# ---------------------------------------------------------------------------
# Analytical MC histogram helpers
# ---------------------------------------------------------------------------

def build_analytical_mc_histogram(
    glauber_table: dict,
    best_params: dict,
    rm_max: int = 500,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build smooth MC RefMult histogram using analytical NBD PMF.

    Returns (mc_counts, bin_centers) where mc_counts[i] = expected count
    at RefMult = bin_centers[i].  Histogram has unit-width bins [0, rm_max+1).
    mc_counts is unnormalized (proportional to number of Glauber events).
    """
    npart_u, ncoll_u, counts_u = precompute_unique_pairs(glauber_table)
    bin_edges = np.arange(0, rm_max + 2, dtype=np.float64)
    mc_counts = analytical_model_histogram(
        npart_u, ncoll_u, counts_u,
        best_params["npp"], best_params["k"],
        best_params["x"],   best_params["eff"],
        bin_edges,
    )
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return mc_counts, bin_centers


# ---------------------------------------------------------------------------
# Centrality table
# ---------------------------------------------------------------------------

def build_centrality_table(
    refmult_data: np.ndarray,
    mc_counts: np.ndarray,
    refmult_mc: np.ndarray,
    npart_mc: np.ndarray,
    ncoll_mc: np.ndarray,
    bin_edges_pct: List[float],
    data_fraction_pct: float,
) -> List[dict]:
    """
    Build centrality bin table.

    All percentiles use total data count as denominator.
    Integration starts from the highest RefMult bin (most central) downward.

    - 0 to data_fraction_pct: RefMult cuts from data integration.
    - Beyond data_fraction_pct: MC shape determines how to subdivide.
      MC is scaled so its cumulative count matches data at the crossover
      RefMult.  Each 5% bin target = 0.05 * n_data events.

    Npart/Ncoll always from stochastic MC events in the RefMult range.
    """
    table = []
    n_data = len(refmult_data)

    # --- Build data histogram (full range, unit-width bins) ---
    rm_max = max(int(refmult_data.max()), len(mc_counts) - 1)
    data_bins = np.arange(0, rm_max + 2)
    h_data, _ = np.histogram(refmult_data, bins=data_bins)
    # Cumulative from top: cum_data[i] = number of data events with RefMult >= i
    cum_data = np.cumsum(h_data[::-1])[::-1]

    # --- Scale MC to match data at the crossover point ---
    # Find crossover RefMult from data (top data_fraction_pct%)
    crossover_count = data_fraction_pct / 100.0 * n_data
    # Smallest RefMult where cum_data >= crossover_count
    # cum_data is decreasing; search from the right
    rm_crossover = 0
    for rm in range(len(cum_data) - 1, -1, -1):
        if cum_data[rm] >= crossover_count:
            rm_crossover = rm
            break

    # MC cumulative (pad/trim to same length as data)
    n_bins = len(h_data)
    if len(mc_counts) >= n_bins:
        mc_hist = mc_counts[:n_bins].copy()
    else:
        mc_hist = np.zeros(n_bins, dtype=np.float64)
        mc_hist[:len(mc_counts)] = mc_counts
    cum_mc = np.cumsum(mc_hist[::-1])[::-1]

    # Scale: MC above crossover should equal data above crossover
    mc_above = cum_mc[rm_crossover] if rm_crossover < len(cum_mc) else 0
    data_above = cum_data[rm_crossover] if rm_crossover < len(cum_data) else 0
    mc_scale = data_above / max(mc_above, 1e-9)
    cum_mc_scaled = cum_mc * mc_scale

    print(f"  Crossover: RefMult={rm_crossover}, data_above={data_above:.0f}, "
          f"mc_scale={mc_scale:.4f}")

    # --- Build table by integrating from top ---
    for i in range(len(bin_edges_pct) - 1):
        pct_lo = bin_edges_pct[i]
        pct_hi = bin_edges_pct[i + 1]
        label  = f"{pct_lo:.0f}-{pct_hi:.0f}%"

        # Target counts from total data (each 5% = 0.05 * n_data)
        count_lo = pct_lo / 100.0 * n_data  # events above rm_high
        count_hi = pct_hi / 100.0 * n_data  # events above rm_low

        use_data = pct_hi <= data_fraction_pct

        if use_data:
            # From data cumulative: find RefMult where cum_data crosses target
            rm_high = _find_rm_at_cumcount(cum_data, count_lo)
            rm_low  = _find_rm_at_cumcount(cum_data, count_hi, undershoot=True)
        else:
            # From scaled MC cumulative
            rm_high = _find_rm_at_cumcount(cum_mc_scaled, count_lo)
            rm_low  = _find_rm_at_cumcount(cum_mc_scaled, count_hi, undershoot=True)

        # Npart/Ncoll from stochastic MC events in this RefMult range
        mask_mc = (refmult_mc >= rm_low) & (refmult_mc <= rm_high)
        if mask_mc.sum() > 0:
            np_mean = float(npart_mc[mask_mc].mean())
            np_std  = float(npart_mc[mask_mc].std())
            nc_mean = float(ncoll_mc[mask_mc].mean())
            nc_std  = float(ncoll_mc[mask_mc].std())
        else:
            np_mean = np_std = nc_mean = nc_std = np.nan

        # Actual data fraction in this bin
        data_in_bin = int(np.sum((refmult_data >= rm_low) & (refmult_data <= rm_high)))
        data_frac = data_in_bin / n_data * 100 if n_data > 0 else 0.0

        table.append({
            "centrality": label,
            "pct_lo": pct_lo,
            "pct_hi": pct_hi,
            "refmult_high": rm_high,
            "refmult_low":  rm_low,
            "data_fraction_pct": round(data_frac, 2),
            "source": "data" if use_data else "mc",
            "npart_mean": np_mean,
            "npart_err":  np_std,
            "ncoll_mean": nc_mean,
            "ncoll_err":  nc_std,
            "n_mc_events": int(mask_mc.sum()),
        })

    return table


def _find_rm_at_cumcount(cum: np.ndarray, target: float,
                         undershoot: bool = False) -> int:
    """
    Find RefMult where cumulative count from the top crosses *target*.
    cum[i] = number of events with RefMult >= i (decreasing array).

    undershoot=False (default): smallest rm where cum[rm] >= target.
    undershoot=True:  largest rm where cum[rm] < target  (i.e. rm+1),
        so the bin does NOT include more events than the target.
    """
    if target <= 0:
        return len(cum) - 1
    # Search from right (high RefMult) to left (low RefMult)
    for rm in range(len(cum) - 1, -1, -1):
        if cum[rm] >= target:
            if undershoot:
                return min(rm + 1, len(cum) - 1)
            return rm
    return 0


# ---------------------------------------------------------------------------
# Trigger efficiency correction
# ---------------------------------------------------------------------------

def compute_trigger_efficiency(
    refmult_data: np.ndarray,
    mc_counts: np.ndarray,
    fit_range: Tuple[float, float],
    rm_max: int = 500,
    weights: Optional[np.ndarray] = None,
    norm_range: Optional[Tuple[float, float]] = None,
) -> dict:
    """
    Compute MC/data ratio as function of RefMult and fit with rational function.

    Parameters
    ----------
    refmult_data : data RefMult array
    mc_counts    : analytical MC histogram (smooth, from build_analytical_mc_histogram).
                   Must cover bins [0, rm_max+1) with unit width.
    fit_range    : RefMult range for the rational-function fit
    rm_max       : upper limit for histogram
    weights      : per-event weights for data (cumulative weight_vz2)
    norm_range   : RefMult range for MC-to-data normalization (default: Glauber
                   fit range). Should be where MC matches data well.

    Returns dict with params, rm_grid, ratio_data, ratio_fit, success.
    """
    bins = np.arange(0, rm_max + 2)
    centers = 0.5 * (bins[:-1] + bins[1:])

    h_data, _ = np.histogram(refmult_data, bins=bins, weights=weights)

    # mc_counts may cover a different range; truncate/pad to match
    n_bins = len(centers)
    if len(mc_counts) >= n_bins:
        h_mc = mc_counts[:n_bins].copy()
    else:
        h_mc = np.zeros(n_bins, dtype=np.float64)
        h_mc[:len(mc_counts)] = mc_counts

    # Normalize MC to data within norm_range (Glauber fit range)
    nr = norm_range if norm_range is not None else fit_range
    nr_lo, nr_hi = int(nr[0]), int(nr[1])
    nr_mask = (centers >= nr_lo) & (centers <= nr_hi)
    d_fit = h_data[nr_mask].sum()
    m_fit = h_mc[nr_mask].sum()
    if m_fit == 0 or d_fit == 0:
        return {"success": False, "params": None}

    h_mc_norm = h_mc * (d_fit / m_fit)

    # Ratio MC/data (avoid division by zero)
    mask_nonzero = h_data > 0
    ratio = np.where(mask_nonzero,
                     h_mc_norm / np.maximum(h_data, 1),
                     np.nan)
    ratio_err = np.where(mask_nonzero,
                         ratio / np.sqrt(np.maximum(h_data, 1)),
                         np.nan)

    # Fit
    mask_fit = mask_nonzero & np.isfinite(ratio)
    fit_result = fit_trigger_eff(
        centers[mask_fit], ratio[mask_fit],
        fit_range=fit_range,
        yerr=ratio_err[mask_fit],
    )

    rm_grid = centers[mask_fit]
    ratio_fit = (eval_trigger_eff(rm_grid, fit_result["params"])
                 if fit_result["success"] else np.full_like(rm_grid, np.nan))

    return {
        "success": fit_result["success"],
        "params": fit_result["params"].tolist() if fit_result["success"] else None,
        "chi2_ndf": fit_result["chi2_ndf"],
        "rm_grid": rm_grid,
        "ratio_data": ratio[mask_fit],
        "ratio_fit": ratio_fit,
    }


def compute_event_weights(
    refmult: np.ndarray,
    eff_params: np.ndarray,
    data_fraction_pct: float,
    centrality_table: List[dict],
) -> np.ndarray:
    """
    Per-event trigger efficiency weight.
    Weight = 1 for 0 to data_fraction_pct% centrality (0-20%).
    Weight = MC/data ratio for 20-80%.

    Returns weights array (same length as refmult).
    """
    # Find RefMult threshold between data and MC regimes
    threshold_bin = [b for b in centrality_table
                     if b["pct_hi"] == data_fraction_pct]
    if threshold_bin:
        rm_threshold = threshold_bin[0]["refmult_low"]
    else:
        rm_threshold = 0

    weights = np.ones(len(refmult), dtype=np.float32)
    mask_peripheral = refmult < rm_threshold
    if eff_params is not None and mask_peripheral.any():
        weights[mask_peripheral] = eval_trigger_eff(
            refmult[mask_peripheral].astype(float),
            eff_params
        ).astype(np.float32)

    return weights


# ---------------------------------------------------------------------------
# Main step
# ---------------------------------------------------------------------------

def run_step5(
    events: dict,
    glauber_table: dict,
    best_params: dict,
    config: dict,
    output_dir: Path,
) -> dict:
    """
    Main entry point for Step 5.

    Parameters
    ----------
    events        : event dict with 'refmult_corr' and prior weight arrays
    glauber_table : {'b', 'Npart', 'Ncoll'} from Step 4
    best_params   : {'npp', 'k', 'x', 'eff'} from Step 4 MCMC
    config        : full merged config dict
    output_dir    : path to output/energy/step5/

    Returns
    -------
    dict with keys:
        centrality_table : list of per-bin dicts
        trigger_weights  : per-event trigger efficiency weight array
        trigger_eff      : trigger efficiency fit result
        metrics          : summary for LLM checkpoint
    """
    ensure_dir(output_dir)

    cent_cfg = config["centrality"]
    bin_edges_pct  = cent_cfg["bin_edges_pct"]
    data_frac_pct  = cent_cfg["data_fraction_pct"]
    eff_fit_range  = tuple(cent_cfg["trigger_eff"]["fit_range"])
    eff_enabled    = cent_cfg["trigger_eff"]["enabled"]

    refmult_data = events.get("refmult_corr", events["refmult"])

    # Cumulative weight: weight_vz2 only.
    # weight_bbc, weight_zdc, weight_vz1 are already baked into refmult_corr.
    w_cumul = events.get("weight_vz2", np.ones(len(refmult_data), dtype=np.float32))

    # Analytical MC histogram (smooth, for percentile cuts + trigger eff)
    print("Step 5: building analytical MC RefMult histogram...")
    mc_counts, mc_centers = build_analytical_mc_histogram(
        glauber_table, best_params, rm_max=500
    )
    print(f"  Analytical MC: {mc_counts.sum():.0f} weighted events, "
          f"{len(mc_counts)} bins")

    # Stochastic MC (for Npart/Ncoll averages per centrality bin)
    print("  Generating stochastic MC for Npart/Ncoll lookup...")
    refmult_mc, npart_mc, ncoll_mc = generate_mc_refmult(
        glauber_table, best_params, n_trials=5, seed=42
    )
    print(f"  Data: {len(refmult_data):,} events   "
          f"Stochastic MC: {len(refmult_mc):,} events")

    # Build centrality table (analytical MC for cuts, stochastic for Npart/Ncoll)
    print("  Building centrality table...")
    cent_table = build_centrality_table(
        refmult_data, mc_counts, refmult_mc, npart_mc, ncoll_mc,
        bin_edges_pct, data_frac_pct
    )

    # Trigger efficiency correction (analytical MC vs data)
    trigger_eff = {"success": False, "params": None}
    if eff_enabled:
        glauber_fit_range = tuple(config.get("glauber", {}).get("fit_range", [30, 500]))
        print(f"  Fitting trigger efficiency (RefMult {eff_fit_range}), "
              f"norm range {glauber_fit_range}...")
        trigger_eff = compute_trigger_efficiency(
            refmult_data, mc_counts, eff_fit_range, weights=w_cumul,
            norm_range=glauber_fit_range
        )
        if trigger_eff["success"]:
            print(f"  Trigger eff fit: chi2/ndf={trigger_eff['chi2_ndf']:.2f}")
        else:
            print("  Warning: trigger efficiency fit failed")

    # Per-event trigger weights
    eff_params = (np.array(trigger_eff["params"])
                  if trigger_eff["success"] else None)
    trigger_weights = compute_event_weights(
        refmult_data, eff_params, data_frac_pct, cent_table
    )

    # Print centrality table
    print(f"\n{'Centrality':>12} {'RefMult':>12} {'Data%':>7} {'Src':>4} {'Npart':>10} {'Ncoll':>10}")
    print("-" * 62)
    for row in cent_table:
        print(f"  {row['centrality']:>10}  "
              f"{row['refmult_low']:>4}-{row['refmult_high']:<4}  "
              f"{row['data_fraction_pct']:>5.1f}%  "
              f"{row['source']:>4}  "
              f"{row['npart_mean']:>8.1f}  {row['ncoll_mean']:>8.1f}")

    # Sanity check: Npart in 0-5% should be ~336 for Au+Au 7.7 GeV
    npart_0_5 = next((r["npart_mean"] for r in cent_table
                      if r["centrality"] == "0-5%"), np.nan)
    ncoll_0_5 = next((r["ncoll_mean"] for r in cent_table
                      if r["centrality"] == "0-5%"), np.nan)

    metrics = {
        "n_centrality_bins": len(cent_table),
        "data_fraction_pct": data_frac_pct,
        "npart_0_5pct": float(npart_0_5),
        "ncoll_0_5pct": float(ncoll_0_5),
        "trigger_eff_fit_success": trigger_eff["success"],
        "trigger_eff_chi2_ndf": trigger_eff.get("chi2_ndf", np.nan),
        "centrality_table": cent_table,
        "refmult_0_5pct_low": next((r["refmult_low"] for r in cent_table
                                    if r["centrality"] == "0-5%"), None),
    }

    # Collect all individual weight arrays for the final event weight table
    weight_bbc = events.get("weight_bbc", np.ones(len(refmult_data), dtype=np.float32))
    weight_zdc = events.get("weight_zdc", np.ones(len(refmult_data), dtype=np.float32))
    weight_vz1 = events.get("weight_vz1", np.ones(len(refmult_data), dtype=np.float32))
    weight_vz2 = events.get("weight_vz2", np.ones(len(refmult_data), dtype=np.float32))

    # Total weight: only pure event weights (not baked into refmult_corr).
    # weight_bbc, weight_zdc, weight_vz1 are already baked into refmult_corr
    # via stochastic rounding — including them here would double-count.
    weight_total = weight_vz2 * trigger_weights

    # Save outputs
    save_yaml(cent_table, output_dir, "centrality_table")
    save_yaml(metrics,    output_dir, "step5_metrics")

    # Per-event weight table (for downstream physics analysis)
    np.savez_compressed(
        output_dir / "event_weight_table.npz",
        run_id         = events["run_id"],
        refmult_corr   = refmult_data,
        weight_bbc     = weight_bbc,
        weight_zdc     = weight_zdc,
        weight_vz1     = weight_vz1,
        weight_vz2     = weight_vz2,
        weight_trigger = trigger_weights,
        weight_total   = weight_total,
    )
    print(f"  Saved event_weight_table.npz ({len(refmult_data):,} events)")

    # Legacy event_weights.npz (trigger weight only) for backwards compat
    np.savez_compressed(output_dir / "event_weights.npz",
                        weights=trigger_weights,
                        refmult=refmult_data)

    # Save trigger eff arrays for plotting
    if trigger_eff["success"]:
        np.savez_compressed(
            output_dir / "trigger_eff.npz",
            rm_grid=trigger_eff["rm_grid"],
            ratio_data=trigger_eff["ratio_data"],
            ratio_fit=trigger_eff["ratio_fit"],
        )

    return {
        "centrality_table": cent_table,
        "trigger_weights":  trigger_weights,
        "trigger_eff":      trigger_eff,
        "mc_counts":        mc_counts,
        "mc_centers":       mc_centers,
        "metrics":          metrics,
    }
