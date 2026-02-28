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
# Centrality table
# ---------------------------------------------------------------------------

def build_centrality_table(
    refmult_data: np.ndarray,
    refmult_mc: np.ndarray,
    npart_mc: np.ndarray,
    ncoll_mc: np.ndarray,
    bin_edges_pct: List[float],
    data_fraction_pct: float,
) -> List[dict]:
    """
    Build centrality bin table.

    For bins within [0, data_fraction_pct]%: use experimental data.
    For bins beyond data_fraction_pct: use MC.

    Returns list of dicts, one per centrality bin.
    """
    table = []
    n_data = len(refmult_data)
    n_mc   = len(refmult_mc)

    # Sort descending (most central = highest RefMult)
    data_sorted = np.sort(refmult_data)[::-1]
    mc_order    = np.argsort(refmult_mc)[::-1]
    mc_sorted   = refmult_mc[mc_order]
    np_sorted   = npart_mc[mc_order]
    nc_sorted   = ncoll_mc[mc_order]

    for i in range(len(bin_edges_pct) - 1):
        pct_lo = bin_edges_pct[i]
        pct_hi = bin_edges_pct[i + 1]
        label  = f"{pct_lo:.0f}-{pct_hi:.0f}%"

        # Decide source: data or MC
        use_data = pct_hi <= data_fraction_pct

        if use_data:
            # RefMult cuts from experimental data
            idx_lo = int(np.floor(pct_lo / 100 * n_data))
            idx_hi = int(np.floor(pct_hi / 100 * n_data))
            idx_lo = min(idx_lo, n_data - 1)
            idx_hi = min(idx_hi, n_data - 1)
            rm_high = int(data_sorted[idx_lo])
            rm_low  = int(data_sorted[idx_hi])
            # Npart/Ncoll from MC in same refmult range
            mask_mc = (refmult_mc >= rm_low) & (refmult_mc <= rm_high)
        else:
            # RefMult cuts from MC
            idx_lo = int(np.floor(pct_lo / 100 * n_mc))
            idx_hi = int(np.floor(pct_hi / 100 * n_mc))
            idx_lo = min(idx_lo, n_mc - 1)
            idx_hi = min(idx_hi, n_mc - 1)
            rm_high = int(mc_sorted[idx_lo])
            rm_low  = int(mc_sorted[idx_hi])
            mask_mc = (refmult_mc >= rm_low) & (refmult_mc <= rm_high)

        # Npart / Ncoll for events in this bin
        if mask_mc.sum() > 0:
            np_mean = float(npart_mc[mask_mc].mean())
            np_std  = float(npart_mc[mask_mc].std())
            nc_mean = float(ncoll_mc[mask_mc].mean())
            nc_std  = float(ncoll_mc[mask_mc].std())
        else:
            np_mean = np_std = nc_mean = nc_std = np.nan

        table.append({
            "centrality": label,
            "pct_lo": pct_lo,
            "pct_hi": pct_hi,
            "refmult_high": rm_high,
            "refmult_low":  rm_low,
            "source": "data" if use_data else "mc",
            "npart_mean": np_mean,
            "npart_err":  np_std,
            "ncoll_mean": nc_mean,
            "ncoll_err":  nc_std,
            "n_mc_events": int(mask_mc.sum()),
        })

    return table


# ---------------------------------------------------------------------------
# Trigger efficiency correction
# ---------------------------------------------------------------------------

def compute_trigger_efficiency(
    refmult_data: np.ndarray,
    refmult_mc: np.ndarray,
    fit_range: Tuple[float, float],
    rm_max: int = 500,
    weights: Optional[np.ndarray] = None,
) -> dict:
    """
    Compute MC/data ratio as function of RefMult and fit with rational function.
    Optionally weighted (cumulative weight = weight_vz2 only).

    Returns dict with:
        params         : fit parameters
        rm_grid        : RefMult values for plotting
        ratio_data     : raw MC/data ratio per bin
        ratio_fit      : fitted curve
        success        : bool
    """
    bins = np.arange(0, rm_max + 2)
    centers = 0.5 * (bins[:-1] + bins[1:])

    h_data, _ = np.histogram(refmult_data, bins=bins, weights=weights)
    h_mc,   _ = np.histogram(refmult_mc,   bins=bins)

    # Normalize MC to data
    d_total = h_data.sum()
    m_total = h_mc.sum()
    if m_total == 0 or d_total == 0:
        return {"success": False, "params": None}

    h_mc_norm = h_mc * (d_total / m_total)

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

    print("Step 5: generating MC RefMult distribution...")
    refmult_mc, npart_mc, ncoll_mc = generate_mc_refmult(
        glauber_table, best_params, n_trials=5, seed=42
    )

    print(f"  Data: {len(refmult_data):,} events   "
          f"MC: {len(refmult_mc):,} events")

    # Build centrality table
    print("  Building centrality table...")
    cent_table = build_centrality_table(
        refmult_data, refmult_mc, npart_mc, ncoll_mc,
        bin_edges_pct, data_frac_pct
    )

    # Trigger efficiency correction (uses cumulative weights when histogramming)
    trigger_eff = {"success": False, "params": None}
    if eff_enabled:
        print(f"  Fitting trigger efficiency (RefMult {eff_fit_range})...")
        trigger_eff = compute_trigger_efficiency(
            refmult_data, refmult_mc, eff_fit_range, weights=w_cumul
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
    print(f"\n{'Centrality':>12} {'RefMult':>12} {'Npart':>10} {'Ncoll':>10}")
    print("-" * 50)
    for row in cent_table:
        print(f"  {row['centrality']:>10}  "
              f"{row['refmult_low']:>4}-{row['refmult_high']:<4}  "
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

    # Total weight: all corrections combined
    # weight_vz1 is included even though it is already baked into refmult_corr,
    # so that users computing per-event quantities can reconstruct the full correction chain.
    weight_total = (weight_bbc * weight_zdc * weight_vz1 * weight_vz2 * trigger_weights)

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
        "metrics":          metrics,
    }
