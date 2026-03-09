"""
Step 1: Data loading, preselection, and pileup rejection.

Sub-steps (all in one):
  1. Load raw event data from ROOT/text file
  2. Bad run rejection (run_id in bad run list)
  3. Basic vertex cuts (|Vr| < vr_max, |Vz| < vz_max)
  4. Pileup rejection via 2D RefMult vs nBTOFMatch correlation:
     - Slice nBTOFMatch into narrow windows per broad Vz bin
     - For each slice: iterative sigma-clipping on the RefMult distribution
     - Fit (tof_center, mu, sigma) as 4th-degree polynomials
     - Apply upper/lower cuts: mu ± n_sigma * sigma
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from ..physics.fit_functions import fit_poly, eval_poly
from ..io.data_loader import load_event_data
from ..io.result_writer import save_step_result, ensure_dir


# ---------------------------------------------------------------------------
# Helpers: bad run rejection + vertex cuts (previously in step0)
# ---------------------------------------------------------------------------

def _load_bad_runs(bad_run_file: str) -> Set[int]:
    """Load bad run numbers from text file (one per line, # = comment)."""
    if not bad_run_file:
        return set()
    path = Path(bad_run_file)
    if not path.exists():
        print(f"Warning: bad run file not found: {path}. No runs will be rejected.")
        return set()
    bad = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for token in line.split():
                try:
                    bad.add(int(token))
                except ValueError:
                    pass
    print(f"  Loaded {len(bad)} bad runs from {path}")
    return bad


def _mask_bad_runs(run_id: np.ndarray, bad_runs: Set[int]) -> np.ndarray:
    """Boolean mask: True = keep (run NOT in bad run list)."""
    if not bad_runs:
        return np.ones(len(run_id), dtype=bool)
    return ~np.isin(run_id, list(bad_runs))


def _mask_vertex(vr: np.ndarray, vz: np.ndarray,
                 vr_max: float, vz_max: float) -> np.ndarray:
    """Boolean mask: True = keep (|Vr| < vr_max AND |Vz| < vz_max)."""
    return (np.abs(vr) < vr_max) & (np.abs(vz) < vz_max)


def get_vz_bin_mask(vz: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (vz >= lo) & (vz < hi)


def get_tof_slices(tof_min: int, tof_max: int, width: int) -> List[Tuple[int, int]]:
    """Return list of (lo, hi) TOFMatch slice edges."""
    edges = np.arange(tof_min, tof_max + width, width)
    return [(int(edges[i]), int(edges[i+1])) for i in range(len(edges)-1)]


def sigma_clip_slice(
    rm_slice: np.ndarray,
    sigma_clip: float = 3.0,
    max_iter: int = 10,
    tol: float = 0.001,
    min_events: int = 100,
) -> Optional[Tuple[float, float, int]]:
    """
    Iterative sigma-clipping on a 1D RefMult distribution within one TOFMatch slice.

    Seeds from median/MAD (robust against large pileup fractions), then
    iterates mean/std clipping until convergence.

    Returns
    -------
    (mu, sigma, n_survived)  or  None if slice has too few events or diverges.
    """
    if len(rm_slice) < min_events:
        return None

    x = rm_slice.astype(float)

    # Robust seed
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    sigma = 1.4826 * mad   # MAD → Gaussian-equivalent sigma
    mu = med

    if sigma == 0:
        return None

    for _ in range(max_iter):
        mask = (x >= mu - sigma_clip * sigma) & (x <= mu + sigma_clip * sigma)
        n_pass = int(mask.sum())
        if n_pass < min_events:
            return None

        new_mu = x[mask].mean()
        new_sigma = x[mask].std()

        if new_sigma == 0:
            return None

        converged = abs(new_mu - mu) / max(abs(mu), 1e-6) < tol
        mu, sigma = new_mu, new_sigma
        if converged:
            break

    return mu, sigma, n_pass


def fit_pileup_polynomials(
    refmult: np.ndarray,
    tof_match: np.ndarray,
    tof_range: Tuple[int, int],
    slice_width: int,
    nsigma_upper: float = 3.5,
    nsigma_lower: float = 3.0,
    sigma_clip: float = 3.0,
    max_iter: int = 10,
    tol: float = 0.001,
    min_events_slice: int = 100,
    poly_degree: int = 4,
) -> dict:
    """
    For one Vz bin:
      1. Slice TOFMatch into windows of width slice_width
      2. In each slice: sigma-clip the RefMult distribution → mu, sigma
      3. Collect (tof_center, mu, sigma) across slices
      4. Fit degree-poly_degree polynomials to:
           mode(tof)  = mu
           high(tof)  = mu + nsigma_upper * sigma
           low(tof)   = mu - nsigma_lower * sigma

    Returns
    -------
    dict with:
        mode_coeffs, high_coeffs, low_coeffs  : polynomial coefficients
        tof_centers, mus, sigmas               : per-slice results
        n_slices_fit, n_slices_failed          : QA counters
        success                                : bool
    """
    tof_min, tof_max = tof_range
    slices = get_tof_slices(tof_min, tof_max, slice_width)

    tof_centers, mus, sigmas = [], [], []
    n_failed = 0

    for (t_lo, t_hi) in slices:
        mask_slice = (tof_match >= t_lo) & (tof_match < t_hi)
        rm_slice = refmult[mask_slice]

        result = sigma_clip_slice(
            rm_slice,
            sigma_clip=sigma_clip,
            max_iter=max_iter,
            tol=tol,
            min_events=min_events_slice,
        )
        if result is None:
            n_failed += 1
            continue

        mu, sigma, _ = result
        tof_centers.append(0.5 * (t_lo + t_hi))
        mus.append(mu)
        sigmas.append(sigma)

    dummy = np.zeros(poly_degree + 1)
    if len(tof_centers) < poly_degree + 2:
        return {
            "success": False,
            "mode_coeffs": dummy, "high_coeffs": dummy, "low_coeffs": dummy,
            "tof_centers": np.array(tof_centers),
            "mus": np.array(mus), "sigmas": np.array(sigmas),
            "n_slices_fit": len(tof_centers), "n_slices_failed": n_failed,
        }

    tof_centers = np.array(tof_centers)
    mus    = np.array(mus)
    sigmas = np.array(sigmas)

    r_mode = fit_poly(tof_centers, mus,                        degree=poly_degree)
    r_high = fit_poly(tof_centers, mus + nsigma_upper * sigmas, degree=poly_degree)
    r_low  = fit_poly(tof_centers, mus - nsigma_lower * sigmas, degree=poly_degree)

    return {
        "success": r_mode["success"],
        "mode_coeffs": r_mode["coeffs"],
        "high_coeffs": r_high["coeffs"],
        "low_coeffs":  r_low["coeffs"],
        "tof_centers": tof_centers,
        "mus": mus, "sigmas": sigmas,
        "n_slices_fit": len(tof_centers), "n_slices_failed": n_failed,
    }


def apply_pileup_cut(
    refmult: np.ndarray,
    tof_match: np.ndarray,
    high_coeffs: np.ndarray,
    low_coeffs: np.ndarray,
) -> np.ndarray:
    """
    Apply polynomial cut boundaries to events.
    high_coeffs / low_coeffs already encode mu ± n_sigma * sigma.

    Returns boolean mask: True = keep.
    """
    x = tof_match.astype(float)
    upper = eval_poly(x, high_coeffs)
    lower = eval_poly(x, low_coeffs)
    return (refmult >= lower) & (refmult <= upper)


def run_step1(config: dict, output_dir: Path) -> dict:
    """
    Main entry point for Step 1: loads data, applies preselection, runs pileup rejection.

    Parameters
    ----------
    config     : full merged config dict
    output_dir : path to output/energy/step1/

    Returns
    -------
    dict with keys:
        events        : pileup-rejected event dict
        events_input  : events after preselection, before pileup cut (for QA plots)
        cut_params    : per-Vz-bin polynomial coefficients
        metrics       : summary for LLM checkpoint
        keep_mask     : boolean mask over events_input
    """
    ensure_dir(output_dir)

    # --- Load raw data ---
    events_raw = load_event_data(
        filepath=config["input_file"],
        fmt=config["input_format"],
        columns=config["columns"],
        tree_name=config.get("input_tree_name", "tree"),
    )
    n_raw = len(events_raw["run_id"])
    print(f"  Loaded {n_raw:,} raw events")

    # --- Bad run rejection ---
    bad_runs = _load_bad_runs(config.get("bad_run_file", "") or "")
    m_run = _mask_bad_runs(events_raw["run_id"], bad_runs)
    n_after_run = int(m_run.sum())

    # --- Vertex cuts ---
    vr = events_raw.get("vr", np.zeros(n_raw, dtype=np.float32))
    m_vertex = _mask_vertex(
        vr, events_raw["vz"],
        vr_max=config["cuts"]["vr_max_cm"],
        vz_max=config["cuts"]["vz_max_cm"],
    )
    m_presel = m_run & m_vertex
    n_presel = int(m_presel.sum())
    print(f"  After bad run + vertex cuts: {n_presel:,} ({100*n_presel/max(n_raw,1):.1f}% kept)")

    # events_input = pre-pileup events for QA plots
    events_input = {k: v[m_presel] for k, v in events_raw.items()
                    if isinstance(v, np.ndarray)}

    # --- Pileup rejection ---
    vz        = events_input["vz"]
    refmult   = events_input["refmult"]
    tof_match = events_input["tof_match"]
    n_in = len(vz)

    pileup_cfg = config["pileup"]
    vz_edges   = pileup_cfg["vz_bin_edges"]
    tof_ranges = pileup_cfg["tof_fit_ranges"]
    slice_w    = pileup_cfg["tof_slice_width"]
    nsig_up    = pileup_cfg["nsigma_upper"]
    nsig_lo    = pileup_cfg["nsigma_lower"]
    sc_thresh  = pileup_cfg.get("sigma_clip_threshold", 3.0)
    sc_iters   = pileup_cfg.get("sigma_clip_max_iter", 10)
    sc_tol     = pileup_cfg.get("sigma_clip_tol", 0.001)
    min_ev     = pileup_cfg.get("min_events_slice", 100)
    poly_deg   = pileup_cfg.get("poly_degree", 4)

    n_vz_bins = len(vz_edges) - 1
    keep_mask = np.zeros(n_in, dtype=bool)

    cut_params = {}
    per_bin_metrics = []

    for i in range(n_vz_bins):
        vz_lo, vz_hi = vz_edges[i], vz_edges[i + 1]
        tof_range = tuple(tof_ranges[i])
        vz_label = f"Vz[{vz_lo},{vz_hi}]"

        bin_mask = get_vz_bin_mask(vz, vz_lo, vz_hi)
        idx = np.where(bin_mask)[0]
        n_bin = len(idx)

        if n_bin == 0:
            print(f"  {vz_label}: no events, skipping")
            keep_mask[bin_mask] = True
            continue

        print(f"  {vz_label}: {n_bin:,} events, TOFMatch {tof_range}...")

        poly_result = fit_pileup_polynomials(
            refmult[bin_mask], tof_match[bin_mask],
            tof_range=tof_range,
            slice_width=slice_w,
            nsigma_upper=nsig_up,
            nsigma_lower=nsig_lo,
            sigma_clip=sc_thresh,
            max_iter=sc_iters,
            tol=sc_tol,
            min_events_slice=min_ev,
            poly_degree=poly_deg,
        )

        if not poly_result["success"]:
            print(f"  Warning: polynomial fit failed for {vz_label}, "
                  "passing all events in this bin.")
            keep_mask[bin_mask] = True
        else:
            bin_keep = apply_pileup_cut(
                refmult[bin_mask], tof_match[bin_mask],
                poly_result["high_coeffs"],
                poly_result["low_coeffs"],
            )
            keep_mask[idx[bin_keep]] = True

        n_pass = int(keep_mask[bin_mask].sum())
        frac_cut = 1.0 - n_pass / max(n_bin, 1)
        print(f"    → {n_pass:,} pass ({100*frac_cut:.1f}% cut)")

        cut_params[vz_label] = {
            "vz_lo": vz_lo, "vz_hi": vz_hi,
            "mode_coeffs": poly_result["mode_coeffs"].tolist(),
            "high_coeffs": poly_result["high_coeffs"].tolist(),
            "low_coeffs":  poly_result["low_coeffs"].tolist(),
            "n_slices_fit":    poly_result["n_slices_fit"],
            "n_slices_failed": poly_result["n_slices_failed"],
        }
        per_bin_metrics.append({
            "vz_label":        vz_label,
            "n_in":            n_bin,
            "n_pass":          n_pass,
            "frac_cut":        float(frac_cut),
            "n_slices_fit":    poly_result["n_slices_fit"],
            "n_slices_failed": poly_result["n_slices_failed"],
            "fit_success":     poly_result["success"],
        })

    # Filter events (arrays only — skip any scalar metadata keys)
    events_out = {k: v[keep_mask] for k, v in events_input.items() if isinstance(v, np.ndarray)}
    n_out = int(keep_mask.sum())

    print(f"Step 1: {n_in:,} → {n_out:,} events "
          f"({100*(1-n_out/max(n_in,1)):.1f}% pileup cut)")

    anomalous = [b["vz_label"] for b in per_bin_metrics if b["frac_cut"] > 0.3]

    metrics = {
        "n_raw":               n_raw,
        "n_bad_runs_in_list":  len(bad_runs),
        "n_after_bad_run_cut": n_after_run,
        "n_after_vertex_cut":  n_presel,
        "frac_presel_kept":    float(n_presel / max(n_raw, 1)),
        "n_in":                n_in,
        "n_out":               n_out,
        "frac_pileup_cut":     float(1 - n_out / max(n_in, 1)),
        "per_vz_bin":          per_bin_metrics,
        "anomalous_vz_bins":   anomalous,
    }

    save_step_result(events_out, metrics, output_dir, "step1_sigma_clip")

    # Save pre-pileup events for auxiliary scripts (replaces step0 output)
    np.savez_compressed(
        output_dir / "step1_presel.npz",
        **{k: v for k, v in events_input.items() if isinstance(v, np.ndarray)},
    )

    from ..io.result_writer import save_yaml
    save_yaml(cut_params, output_dir, "step1_cut_params")

    return {
        "events":       events_out,
        "events_input": events_input,
        "cut_params":   cut_params,
        "metrics":      metrics,
        "keep_mask":    keep_mask,
    }
