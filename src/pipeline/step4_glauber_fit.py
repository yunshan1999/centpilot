"""
Step 4: MCMC Glauber fit to corrected RefMult distribution.

Uses emcee EnsembleSampler with a Poisson log-likelihood comparing
data RefMult histogram to Glauber MC + NBD model prediction.

4 free parameters: npp, k, x, eff

Cumulative weights applied when histogramming:
  w_cumul = weight_vz2 only
  (weight_bbc, weight_zdc, weight_vz1 are NOT included here — they are all
   already baked into refmult_corr via stochastic rounding in Steps 2–3)
"""

import numpy as np
import emcee
from pathlib import Path
from typing import Optional, Tuple
from multiprocessing import Pool


class CancelledError(Exception):
    """Raised when user cancels via the web UI."""
    pass


def _check_cancel(config: dict):
    """Raise CancelledError if the user has requested cancellation."""
    flag = config.get("agent", {}).get("cancel_flag")
    if flag is not None and flag.is_set():
        raise CancelledError("Cancelled by user")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..physics.glauber_mc import GlauberConfig, load_or_generate, glauber_summary
from ..io.result_writer import save_step_result, save_yaml, ensure_dir


# ---------------------------------------------------------------------------
# Histogram helpers
# ---------------------------------------------------------------------------

def build_data_histogram(
    refmult: np.ndarray,
    fit_range: Tuple[int, int],
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Histogram corrected RefMult in unit-width bins within fit_range.
    Optionally weighted (for cumulative luminosity/Vz corrections).

    Returns (counts, bin_centers, bin_edges)
    """
    lo, hi = int(fit_range[0]), int(fit_range[1])
    bin_edges = np.arange(lo, hi + 2)
    counts, _ = np.histogram(refmult, bins=bin_edges, weights=weights)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return counts.astype(np.float64), bin_centers, bin_edges


# ---------------------------------------------------------------------------
# MCMC likelihood
# ---------------------------------------------------------------------------

def log_prior(params: np.ndarray, prior_ranges: dict) -> float:
    """Uniform prior within configured bounds. Returns 0 or -inf."""
    npp, k, x, eff = params
    bounds = [
        prior_ranges["prior_npp"],
        prior_ranges["prior_k"],
        prior_ranges["prior_x"],
        prior_ranges["prior_eff"],
    ]
    for val, (lo, hi) in zip(params, bounds):
        if not (lo <= val <= hi):
            return -np.inf
    return 0.0




# ---------------------------------------------------------------------------
# Analytical PMF likelihood (deterministic CPU path)
# ---------------------------------------------------------------------------

def precompute_unique_pairs(
    glauber_table: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract unique (Npart, Ncoll) pairs and their event counts.
    Returns (npart_u, ncoll_u, counts_u) each of shape (n_unique,).
    """
    npart = glauber_table["Npart"].astype(np.int32)
    ncoll = glauber_table["Ncoll"].astype(np.int32)
    pairs = np.stack([npart, ncoll], axis=1)
    unique_pairs, counts = np.unique(pairs, axis=0, return_counts=True)
    return (
        unique_pairs[:, 0].astype(np.float64),
        unique_pairs[:, 1].astype(np.float64),
        counts.astype(np.float64),
    )


def analytical_model_histogram(
    npart_u: np.ndarray,
    ncoll_u: np.ndarray,
    counts_u: np.ndarray,
    npp: float,
    k: float,
    x: float,
    eff: float,
    bin_edges: np.ndarray,
    N_resolution: float = 0.1,
) -> np.ndarray:
    """
    Compute expected RefMult histogram analytically via NBD PMF.
    No stochastic sampling — fully deterministic.

    For each unique (Npart, Ncoll) pair:
      N_i    = 0.5*(1-x)*Npart_i + x*Ncoll_i   (number of NN sources)
      mu_i   = npp * N_i                         (total mean)
      p_det  = 0.98*(1 - mu_i*eff/540)           (trigger efficiency)
      mu_d_i = mu_i * p_det                      (detected mean)
      k_eff  = k * N_i                           (NBD dispersion)

    Events are first binned by their N value (resolution N_resolution) to
    collapse ~47k unique pairs into ~1k unique N bins, reducing the PMF
    matrix from 47k x n_bins to ~1k x n_bins for fast evaluation.

    model[r] = sum_i  counts_i * NBD_PMF(r; mu_d_i, k_eff_i)

    Returns unnormalized histogram (n_bins,).
    """
    from scipy.special import gammaln as _gammaln

    lo, hi = int(bin_edges[0]), int(bin_edges[-1])
    r_vals = np.arange(lo, hi, dtype=np.float64)   # (n_bins,)

    # --- Bin events by N value to reduce unique rows ---
    N_raw = 0.5 * (1.0 - x) * npart_u + x * ncoll_u
    N_raw = np.maximum(N_raw, 1e-6)
    N_idx = np.round(N_raw / N_resolution).astype(np.int64)
    N_idx_min = int(N_idx.min())
    span = int(N_idx.max()) - N_idx_min + 1
    N_agg = np.bincount(N_idx - N_idx_min, weights=counts_u, minlength=span)
    N_vals = (np.arange(span, dtype=np.float64) + N_idx_min) * N_resolution
    nz = N_agg > 0
    N_vals = N_vals[nz]
    N_agg  = N_agg[nz]   # (n_N,)

    # --- Per-N quantities ---
    N     = np.maximum(N_vals, 1e-6)
    mu    = npp * N
    p_det = np.clip(0.98 * (1.0 - mu * eff / 540.0), 0.0, 1.0)
    mu_d  = np.maximum(mu * p_det, 1e-9)
    keff  = np.maximum(k * N, 1e-9)

    # --- NBD PMF matrix: (n_N, n_bins) ---
    mu_2d   = mu_d[:, None]           # (n_N, 1)
    keff_2d = keff[:, None]           # (n_N, 1)
    r_2d    = r_vals[None, :]         # (1,  n_bins)
    log_p   = np.log(mu_2d   / (mu_2d + keff_2d))
    log_q   = np.log(keff_2d / (mu_2d + keff_2d))
    log_pmf = (
        _gammaln(r_2d + keff_2d)
        - _gammaln(keff_2d)
        - _gammaln(r_2d + 1.0)
        + r_2d * log_p
        + keff_2d * log_q
    )   # (n_N, n_bins)
    pmf = np.exp(log_pmf)

    # Weighted sum: (n_N,) @ (n_N, n_bins) → (n_bins,)
    return N_agg @ pmf


def log_likelihood_pmf(
    params: np.ndarray,
    data_counts: np.ndarray,
    bin_edges: np.ndarray,
    npart_u: np.ndarray,
    ncoll_u: np.ndarray,
    counts_u: np.ndarray,
) -> float:
    """Poisson log-likelihood using analytical NBD PMF (no sampling)."""
    npp, k, x, eff = params
    model_raw = analytical_model_histogram(
        npart_u, ncoll_u, counts_u, npp, k, x, eff, bin_edges
    )
    data_total  = data_counts.sum()
    model_total = model_raw.sum()
    if model_total <= 0:
        return -np.inf
    model = model_raw * (data_total / model_total)
    mask  = model > 0
    if np.any((data_counts > 0) & ~mask):
        return -np.inf
    return float(np.sum(data_counts[mask] * np.log(model[mask]) - model[mask]))


class _LogPosteriorPMF:
    """
    Deterministic log posterior using analytical NBD PMF.
    No RNG — identical parameters always return identical log-posterior.
    Picklable for multiprocessing.Pool.
    """
    def __init__(self, data_counts, bin_edges, npart_u, ncoll_u, counts_u,
                 prior_ranges):
        self.data_counts  = data_counts
        self.bin_edges    = bin_edges
        self.npart_u      = npart_u
        self.ncoll_u      = ncoll_u
        self.counts_u     = counts_u
        self.prior_ranges = prior_ranges

    def __call__(self, params):
        lp = log_prior(params, self.prior_ranges)
        if not np.isfinite(lp):
            return -np.inf
        return log_likelihood_pmf(
            params, self.data_counts, self.bin_edges,
            self.npart_u, self.ncoll_u, self.counts_u,
        )


# ---------------------------------------------------------------------------
# Walker initialization
# ---------------------------------------------------------------------------

def initialize_walkers(
    n_walkers: int,
    init_point: np.ndarray,
    prior_ranges: dict,
    scatter: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Initialize walkers in a tight Gaussian ball around init_point.
    Resample any walkers outside prior bounds.
    """
    bounds = [
        prior_ranges["prior_npp"],
        prior_ranges["prior_k"],
        prior_ranges["prior_x"],
        prior_ranges["prior_eff"],
    ]
    n_params = len(init_point)
    p0 = np.empty((n_walkers, n_params))

    for i in range(n_walkers):
        for attempt in range(1000):
            proposal = init_point * (1 + scatter * rng.standard_normal(n_params))
            ok = all(lo <= v <= hi for v, (lo, hi) in zip(proposal, bounds))
            if ok:
                p0[i] = proposal
                break
        else:
            p0[i] = init_point  # fallback: use center

    return p0


# ---------------------------------------------------------------------------
# Chi2 / NDF for reporting
# ---------------------------------------------------------------------------

def compute_chi2_ndf(
    data_counts: np.ndarray,
    model_counts: np.ndarray,
    n_params: int = 4,
) -> dict:
    """Chi-square/ndf using bins where model > 0."""
    mask = model_counts > 0
    chi2 = float(np.sum((data_counts[mask] - model_counts[mask])**2
                        / model_counts[mask]))
    ndf = int(mask.sum()) - n_params
    return {"chi2": chi2, "ndf": ndf,
            "chi2_ndf": chi2 / ndf if ndf > 0 else np.nan}


# ---------------------------------------------------------------------------
# SOP: prior range confirmation and nominal parameter comparison
# ---------------------------------------------------------------------------

def _confirm_prior_ranges(mcmc_cfg: dict, config: dict = None) -> dict:
    """
    Display current prior ranges and optionally let the user modify them.

    In interactive mode (stdin is a tty) the user can type new bounds as
    'npp_lo npp_hi  k_lo k_hi  x_lo x_hi  eff_lo eff_hi' (8 values),
    or press Enter to keep defaults.

    Returns a dict with keys prior_npp, prior_k, prior_x, prior_eff,
    each a [lo, hi] list.
    """
    import sys as _sys
    ranges = {
        "prior_npp": list(mcmc_cfg["prior_npp"]),
        "prior_k":   list(mcmc_cfg["prior_k"]),
        "prior_x":   list(mcmc_cfg["prior_x"]),
        "prior_eff": list(mcmc_cfg["prior_eff"]),
    }
    print(f"\n  [MCMC] Prior ranges:")
    print(f"         npp: {ranges['prior_npp']}")
    print(f"         k:   {ranges['prior_k']}")
    print(f"         x:   {ranges['prior_x']}")
    print(f"         eff: {ranges['prior_eff']}")

    non_interactive = (config or {}).get("agent", {}).get("non_interactive", False)
    if not non_interactive and _sys.stdin.isatty():
        try:
            answer = input(
                "  Press Enter to use these, or type 8 values "
                "'npp_lo npp_hi k_lo k_hi x_lo x_hi eff_lo eff_hi': "
            ).strip()
        except (EOFError, OSError):
            answer = ""
        if answer:
            vals = answer.split()
            if len(vals) == 8:
                try:
                    ranges["prior_npp"] = [float(vals[0]), float(vals[1])]
                    ranges["prior_k"]   = [float(vals[2]), float(vals[3])]
                    ranges["prior_x"]   = [float(vals[4]), float(vals[5])]
                    ranges["prior_eff"] = [float(vals[6]), float(vals[7])]
                    print(f"  Updated priors: {ranges}")
                except ValueError:
                    print("  Could not parse input — keeping defaults.")
            else:
                print(f"  Expected 8 values, got {len(vals)} — keeping defaults.")
    return ranges

def _get_nominal_params(config: dict) -> dict:
    """
    Resolve nominal parameters for the pre-MCMC comparison.

    Priority (highest to lowest):
      1. config[glauber][nominal_params]   — set per energy in energy_*.yaml
      2. config[bes1_reference]            — BES-I reference values
      3. config[glauber][mcmc] init_*      — MCMC starting point
    In interactive mode, print the resolved values and prompt the user to
    confirm or enter new values (format: 'npp k x eff').
    """
    glauber_cfg = config.get("glauber", {})
    nom         = glauber_cfg.get("nominal_params") or {}
    bes1        = config.get("bes1_reference") or {}
    mcmc        = glauber_cfg.get("mcmc", {})

    def _pick(key, mcmc_key):
        v = nom.get(key)
        if v is not None:
            return float(v)
        v = bes1.get(key)
        if v is not None:
            return float(v)
        return float(mcmc.get(mcmc_key, 1.0))

    params = {
        "npp": _pick("npp", "init_npp"),
        "k":   _pick("k",   "init_k"),
        "x":   _pick("x",   "init_x"),
        "eff": _pick("eff", "init_eff"),
    }

    import sys as _sys
    non_interactive = config.get("agent", {}).get("non_interactive", False)
    print(f"\n  [SOP] Nominal parameters for pre-MCMC check:")
    print(f"        npp={params['npp']}, k={params['k']}, "
          f"x={params['x']}, eff={params['eff']}")
    if not non_interactive and _sys.stdin.isatty():
        try:
            answer = input(
                "  Press Enter to use these, or type new values as 'npp k x eff': "
            ).strip()
        except (EOFError, OSError):
            answer = ""
            print("  (non-interactive: using defaults)")
        if answer:
            parts = answer.split()
            if len(parts) == 4:
                params = {
                    "npp": float(parts[0]),
                    "k":   float(parts[1]),
                    "x":   float(parts[2]),
                    "eff": float(parts[3]),
                }
                print(f"  Updated nominal params: {params}")

    return params


def run_nominal_comparison(
    data_counts: np.ndarray,
    bin_centers: np.ndarray,
    bin_edges: np.ndarray,
    nominal_params: dict,
    output_dir: Path,
    npart_u: np.ndarray,
    ncoll_u: np.ndarray,
    counts_u: np.ndarray,
    xlim=None,
    ylim=None,
) -> dict:
    """
    SOP pre-MCMC sanity check: generate MC histogram with nominal parameters
    and overlay on data.  Saves step4_nominal_comparison.png and returns
    chi2/ndf for the nominal point.
    """
    npp = nominal_params["npp"]
    k   = nominal_params["k"]
    x   = nominal_params["x"]
    eff = nominal_params["eff"]

    model_raw = analytical_model_histogram(
        npart_u, ncoll_u, counts_u, npp, k, x, eff, bin_edges
    )
    data_total  = data_counts.sum()
    model_total = model_raw.sum()
    if model_total <= 0:
        print("  [SOP] Warning: nominal MC produced empty histogram — skipping.")
        return {"chi2_ndf": np.nan}

    model_scaled = model_raw * (data_total / model_total)
    chi2_result  = compute_chi2_ndf(data_counts, model_scaled, n_params=0)  # 0 free params

    print(f"  [SOP] Nominal chi2/ndf = {chi2_result['chi2_ndf']:.2f}  "
          f"(chi2={chi2_result['chi2']:.0f}, ndf={chi2_result['ndf']})")
    if chi2_result["chi2_ndf"] < 5:
        print("  [SOP] chi2/ndf < 5 — nominal parameters look reasonable, proceed.")
    elif chi2_result["chi2_ndf"] < 20:
        print("  [SOP] chi2/ndf in 5-20 — nominal parameters are approximate; "
              "MCMC will refine.")
    else:
        print("  [SOP] WARNING: chi2/ndf > 20 — nominal parameters are poor. "
              "Check Vz correction and nominal values before MCMC.")

    # --- Plot ---
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )

    ax1.semilogy(bin_centers, data_counts,  "k-",  lw=1.2, label="Data (Vz corr)")
    ax1.semilogy(bin_centers, model_scaled, "r--", lw=1.2,
                 label=f"Glauber MC nominal\n"
                       f"npp={npp}, k={k}, x={x}, eff={eff}")
    ax1.set_ylabel("Counts", fontsize=12)
    ax1.set_title(
        f"Pre-MCMC nominal parameter check\n"
        f"χ²/ndf = {chi2_result['chi2_ndf']:.2f}  "
        f"(fit range RefMult {int(bin_edges[0])}–{int(bin_edges[-1])})",
        fontsize=12,
    )
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.2)
    if xlim:
        ax1.set_xlim(xlim)
    if ylim:
        ax1.set_ylim(ylim)

    safe_data = np.where(data_counts > 0, data_counts, np.nan)
    ratio = model_scaled / safe_data
    ax2.plot(bin_centers, ratio, "r-", lw=1)
    ax2.axhline(1.0, color="black", ls="--", lw=0.9)
    ax2.axhline(1.2, color="gray",  ls=":",  lw=0.6)
    ax2.axhline(0.8, color="gray",  ls=":",  lw=0.6)
    ax2.set_ylim(0.0, 2.5)
    if xlim:
        ax2.set_xlim(xlim)
    ax2.set_xlabel("RefMult", fontsize=12)
    ax2.set_ylabel("MC / data", fontsize=11)
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    out_path = plot_dir / "step4_nominal_comparison.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  [SOP] Plot saved: plots/{out_path.name}")

    return {
        "nominal_params": nominal_params,
        "chi2_ndf":  chi2_result["chi2_ndf"],
        "chi2":      chi2_result["chi2"],
        "ndf":       chi2_result["ndf"],
    }


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------

def run_grid_search(
    data_counts: np.ndarray,
    bin_centers: np.ndarray,
    bin_edges: np.ndarray,
    npart_u: np.ndarray,
    ncoll_u: np.ndarray,
    counts_u: np.ndarray,
    gs_cfg: dict,
    output_dir: Path,
    xlim=None,
    ylim=None,
    display_counts: np.ndarray = None,
    display_centers: np.ndarray = None,
    display_edges: np.ndarray = None,
    fit_range: tuple = None,
    config: dict = None,
) -> list:
    """
    Brute-force grid search over (npp, k, x, eff).

    Evaluates the analytical PMF model at every point of a uniform n_grid^4
    grid within the configured ranges, computes chi2/ndf for each, and saves
    n_report figures for the parameter sets with the lowest chi2/ndf.

    gs_cfg keys: npp, k, x, eff ([min, max]), n_grid, n_report.

    Returns
    -------
    List of n_report dicts sorted by chi2/ndf (ascending), each with:
        npp, k, x, eff, chi2, ndf, chi2_ndf
    """
    import itertools

    n_grid   = int(gs_cfg.get("n_grid",   10))
    n_report = int(gs_cfg.get("n_report", 5))

    npp_vals = np.linspace(*gs_cfg["npp"], n_grid)
    k_vals   = np.linspace(*gs_cfg["k"],   n_grid)
    x_vals   = np.linspace(*gs_cfg["x"],   n_grid)
    eff_vals = np.linspace(*gs_cfg["eff"],  n_grid)

    n_total    = n_grid ** 4
    data_total = float(data_counts.sum())
    print(f"  Grid search: {n_grid}^4 = {n_total:,} combinations, "
          f"reporting top {n_report}...")

    results = []
    for i, (npp, k, x, eff) in enumerate(
            itertools.product(npp_vals, k_vals, x_vals, eff_vals)):
        model_raw = analytical_model_histogram(
            npart_u, ncoll_u, counts_u, npp, k, x, eff, bin_edges
        )
        model_total = model_raw.sum()
        if model_total <= 0:
            continue
        model = model_raw * (data_total / model_total)
        r = compute_chi2_ndf(data_counts, model, n_params=4)
        results.append({
            "npp": float(npp), "k": float(k), "x": float(x), "eff": float(eff),
            "chi2": r["chi2"], "ndf": r["ndf"], "chi2_ndf": r["chi2_ndf"],
            "_model": model,
        })
        if (i + 1) % 2000 == 0:
            if config:
                _check_cancel(config)
            print(f"    {i+1:,}/{n_total:,} done...")

    results.sort(key=lambda r: r["chi2_ndf"])

    # --- Refined grid search (round 2) ---
    n_refine = int(gs_cfg.get("n_refine", 1))
    for refine_i in range(n_refine):
        best = results[0]
        param_info = [
            ("npp", npp_vals, gs_cfg["npp"]),
            ("k",   k_vals,   gs_cfg["k"]),
            ("x",   x_vals,   gs_cfg["x"]),
            ("eff", eff_vals,  gs_cfg["eff"]),
        ]
        refined_ranges = {}
        for pname, vals, orig_bounds in param_info:
            step = vals[1] - vals[0] if len(vals) > 1 else 0
            lo = max(best[pname] - step, orig_bounds[0])
            hi = min(best[pname] + step, orig_bounds[1])
            refined_ranges[pname] = (lo, hi)

        r_npp = np.linspace(*refined_ranges["npp"], n_grid)
        r_k   = np.linspace(*refined_ranges["k"],   n_grid)
        r_x   = np.linspace(*refined_ranges["x"],   n_grid)
        r_eff = np.linspace(*refined_ranges["eff"],  n_grid)

        n_refine_total = n_grid ** 4
        print(f"\n  Refined grid {refine_i+1}: ±1 step around best, "
              f"{n_grid}^4 = {n_refine_total:,} points")
        for pname in ("npp", "k", "x", "eff"):
            lo, hi = refined_ranges[pname]
            print(f"    {pname}: [{lo:.4f}, {hi:.4f}]")

        for i, (npp, k, x, eff) in enumerate(
                itertools.product(r_npp, r_k, r_x, r_eff)):
            model_raw = analytical_model_histogram(
                npart_u, ncoll_u, counts_u, npp, k, x, eff, bin_edges
            )
            model_total = model_raw.sum()
            if model_total <= 0:
                continue
            model = model_raw * (data_total / model_total)
            r = compute_chi2_ndf(data_counts, model, n_params=4)
            results.append({
                "npp": float(npp), "k": float(k), "x": float(x), "eff": float(eff),
                "chi2": r["chi2"], "ndf": r["ndf"], "chi2_ndf": r["chi2_ndf"],
                "_model": model,
            })
            if (i + 1) % 2000 == 0:
                if config:
                    _check_cancel(config)
                print(f"    {i+1:,}/{n_refine_total:,} done...")

        results.sort(key=lambda r: r["chi2_ndf"])
        # Update vals arrays for next refinement round
        npp_vals, k_vals, x_vals, eff_vals = r_npp, r_k, r_x, r_eff

    top = results[:n_report]

    # Print summary table
    label = "coarse" if n_refine == 0 else f"after {n_refine} refinement(s)"
    print(f"\n  Top {n_report} results ({label}, lowest χ²/ndf):")
    print(f"  {'Rank':>4}  {'npp':>6}  {'k':>6}  {'x':>6}  {'eff':>7}  "
          f"{'chi2/ndf':>10}  {'chi2':>10}  {'ndf':>5}")
    for rank, r in enumerate(top, 1):
        print(f"  {rank:>4}  {r['npp']:>6.3f}  {r['k']:>6.3f}  "
              f"{r['x']:>6.3f}  {r['eff']:>7.4f}  "
              f"{r['chi2_ndf']:>10.2f}  {r['chi2']:>10.0f}  {r['ndf']:>5}")

    # Save figures
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Use display-range arrays for plots if provided, else fall back to fit-range
    plot_data    = display_counts  if display_counts  is not None else data_counts
    plot_centers = display_centers if display_centers is not None else bin_centers
    plot_edges   = display_edges   if display_edges   is not None else bin_edges

    for rank, r in enumerate(top, 1):
        # Build model over the display range, normalized with fit-range scale
        fit_model_raw = analytical_model_histogram(
            npart_u, ncoll_u, counts_u,
            r["npp"], r["k"], r["x"], r["eff"],
            bin_edges,
        )
        rank_fit_scale = data_total / max(fit_model_raw.sum(), 1)
        plot_model_raw = analytical_model_histogram(
            npart_u, ncoll_u, counts_u,
            r["npp"], r["k"], r["x"], r["eff"],
            plot_edges,
        )
        plot_model = plot_model_raw * rank_fit_scale

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(9, 8), sharex=True,
            gridspec_kw={"height_ratios": [3, 1]},
        )
        ax1.semilogy(plot_centers, plot_data,  "k-",  lw=1.2, label="Data (Vz corr)")
        ax1.semilogy(plot_centers, plot_model, "r--", lw=1.2,
                     label=f"Glauber MC\n"
                           f"npp={r['npp']:.3f}  k={r['k']:.3f}  "
                           f"x={r['x']:.3f}  eff={r['eff']:.4f}")
        fit_str = f"  fit range: [{fit_range[0]}, {fit_range[1]}]" if fit_range else ""
        ax1.set_ylabel("Counts", fontsize=12)
        ax1.set_title(
            f"Grid search rank {rank}  —  "
            f"χ²/ndf = {r['chi2_ndf']:.2f}  "
            f"(χ²={r['chi2']:.0f}, ndf={r['ndf']}){fit_str}",
            fontsize=12,
        )
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.2)
        if fit_range:
            for ax in (ax1, ax2):
                ax.axvline(fit_range[0], color="blue", ls="--", lw=0.8, alpha=0.6)
                ax.axvline(fit_range[1], color="blue", ls="--", lw=0.8, alpha=0.6)
        if xlim:
            ax1.set_xlim(xlim)
        if ylim:
            ax1.set_ylim(ylim)

        safe_data = np.where(plot_data > 0, plot_data, np.nan)
        ratio = plot_model / safe_data
        ax2.plot(plot_centers, ratio, "r-", lw=1)
        ax2.axhline(1.0, color="black", ls="--", lw=0.9)
        ax2.axhline(1.2, color="gray",  ls=":",  lw=0.6)
        ax2.axhline(0.8, color="gray",  ls=":",  lw=0.6)
        ax2.set_ylim(0.0, 2.5)
        if xlim:
            ax2.set_xlim(xlim)
        ax2.set_xlabel("RefMult", fontsize=12)
        ax2.set_ylabel("MC / data", fontsize=11)
        ax2.grid(True, alpha=0.2)

        plt.tight_layout()
        plt.savefig(plot_dir / f"step4_grid_rank{rank:02d}.png", dpi=150)
        plt.close()

    print(f"  Saved {len(top)} figures to {plot_dir}")
    return [{k: v for k, v in r.items() if k != "_model"} for r in top]


# ---------------------------------------------------------------------------
# Main step — shared setup + method dispatch
# ---------------------------------------------------------------------------

def run_step4(events: dict, config: dict, output_dir: Path) -> dict:
    """
    Main entry point for Step 4.

    Selects the fitting method via config["glauber"]["method"]:
      "mcmc"        — MCMC with emcee (default)
      "grid_search" — brute-force chi2 grid scan

    Both paths return a compatible dict with at minimum:
        best_params   : dict {npp, k, x, eff}
        glauber_table : {b, Npart, Ncoll} arrays
        data_counts, model_counts, bin_centers, bin_edges
        metrics       : summary for LLM checkpoint
    MCMC additionally returns: chain, flat_chain, posterior
    """
    ensure_dir(output_dir)

    glauber_cfg = config["glauber"]
    mcmc_cfg    = glauber_cfg["mcmc"]
    fit_range   = tuple(glauber_cfg["nbd_fit_range"])
    method      = glauber_cfg.get("method", "mcmc")
    plot_xlim   = glauber_cfg.get("plot_xlim", None)
    plot_ylim   = glauber_cfg.get("plot_ylim", None)

    # ---- Shared setup --------------------------------------------------------

    refmult = events.get("refmult_corr", events["refmult"])
    w_cumul = events.get("weight_vz2",
                         np.ones(len(refmult), dtype=np.float64)).astype(np.float64)

    data_counts, bin_centers, bin_edges = build_data_histogram(
        refmult, fit_range, weights=w_cumul
    )
    print(f"Step 4 [{method}]: {len(data_counts)} bins, "
          f"{data_counts.sum():.0f} weighted events in fit range")

    # Full-range histogram for display (0 to fit_range upper bound)
    plot_range = tuple(glauber_cfg.get("plot_range", [0, fit_range[1]]))
    display_counts, display_centers, display_edges = build_data_histogram(
        refmult, plot_range, weights=w_cumul
    )

    glauber_config = GlauberConfig(
        A=glauber_cfg["A"], Z=glauber_cfg["Z"],
        R_fm=glauber_cfg["R_fm"], a_fm=glauber_cfg["a_fm"],
        sigma_nn_mb=glauber_cfg["sigma_nn_mb"],
        n_events=glauber_cfg["n_events"], b_max_fm=glauber_cfg["b_max_fm"],
        hard_core_fm=glauber_cfg["hard_core_fm"], seed=glauber_cfg["seed"],
    )
    cache_path   = output_dir / "glauber_table.npz"
    glauber_table = load_or_generate(glauber_config, cache_path)
    print(f"Glauber summary: {glauber_summary(glauber_table)}")

    npart_u, ncoll_u, counts_u = precompute_unique_pairs(glauber_table)
    print(f"  {len(npart_u):,} unique (Npart,Ncoll) pairs")

    nominal_params = _get_nominal_params(config)
    run_nominal_comparison(data_counts, bin_centers, bin_edges,
                           nominal_params, output_dir,
                           npart_u, ncoll_u, counts_u,
                           xlim=plot_xlim, ylim=plot_ylim)

    prior_ranges = _confirm_prior_ranges(mcmc_cfg, config)

    # ---- Method dispatch ------------------------------------------------------

    if method == "grid_search":
        gs_cfg = glauber_cfg.get("grid_search", {})

        top = run_grid_search(
            data_counts, bin_centers, bin_edges,
            npart_u, ncoll_u, counts_u,
            gs_cfg, output_dir,
            xlim=plot_xlim, ylim=plot_ylim,
            display_counts=display_counts,
            display_centers=display_centers,
            display_edges=display_edges,
            fit_range=fit_range,
            config=config,
        )

        best = top[0]
        best_params = {k: best[k] for k in ("npp", "k", "x", "eff")}

        model_raw = analytical_model_histogram(
            npart_u, ncoll_u, counts_u,
            best_params["npp"], best_params["k"],
            best_params["x"],   best_params["eff"],
            bin_edges,
        )
        data_total   = float(data_counts.sum())
        fit_scale    = data_total / max(model_raw.sum(), 1)
        model_scaled = model_raw * fit_scale

        bes1 = config.get("bes1_reference", {}) or {}
        metrics = {
            "method":      "grid_search",
            "best_params": best_params,
            "chi2_ndf":    best["chi2_ndf"],
            "chi2":        best["chi2"],
            "ndf":         best["ndf"],
            "n_grid":      gs_cfg.get("n_grid", 10),
            "top_results": top,
            "bes1_reference": bes1,
        }
        np.savez_compressed(output_dir / "model_histogram.npz",
                            data_counts=data_counts,
                            model_counts=model_scaled,
                            bin_centers=bin_centers,
                            bin_edges=bin_edges)
        save_yaml(metrics,      output_dir, "step4_results")
        save_yaml(best_params,  output_dir, "best_fit_params")

        # Build display-range model histogram
        display_model_raw = analytical_model_histogram(
            npart_u, ncoll_u, counts_u,
            best_params["npp"], best_params["k"],
            best_params["x"],   best_params["eff"],
            display_edges,
        )
        display_model = display_model_raw * fit_scale

        return {
            "best_params":      best_params,
            "glauber_table":    glauber_table,
            "data_counts":      data_counts,
            "model_counts":     model_scaled,
            "bin_centers":      bin_centers,
            "bin_edges":        bin_edges,
            "display_counts":   display_counts,
            "display_model":    display_model,
            "display_centers":  display_centers,
            "display_edges":    display_edges,
            "fit_range":        fit_range,
            "metrics":          metrics,
        }

    elif method == "mcmc":
        rng = np.random.default_rng(42)

        init_point = np.array([
            nominal_params["npp"], nominal_params["k"],
            nominal_params["x"],   nominal_params["eff"],
        ])
        p0 = initialize_walkers(
            n_walkers=mcmc_cfg["n_walkers"],
            init_point=init_point,
            prior_ranges=prior_ranges,
            scatter=mcmc_cfg["init_scatter"],
            rng=rng,
        )

        n_walkers           = mcmc_cfg["n_walkers"]
        n_steps             = mcmc_cfg["n_steps"]
        n_burnin            = mcmc_cfg["n_burnin"]
        n_procs             = mcmc_cfg["n_processes"]
        check_every         = mcmc_cfg.get("check_every", 100)
        convergence_ratio   = mcmc_cfg.get("convergence_ratio", 50)
        stability_threshold = mcmc_cfg.get("stability_threshold", 0.01)

        backend_path = str(output_dir / "mcmc_chain_pmf.h5")
        backend      = emcee.backends.HDFBackend(backend_path)

        chain_complete = False
        try:
            existing_steps = backend.iteration
            if existing_steps >= n_steps:
                print(f"Found completed PMF chain ({existing_steps} steps) — skipping MCMC.")
                chain_complete = True
            elif existing_steps > 0:
                print(f"Resuming PMF chain ({existing_steps} steps already done).")
            else:
                backend.reset(n_walkers, 4)
        except Exception:
            backend.reset(n_walkers, 4)

        converged_at = None
        old_tau      = np.full(4, np.inf)
        cancel_flag  = config.get("agent", {}).get("cancel_flag")

        def _run_sampler(sampler):
            nonlocal converged_at, old_tau
            for _ in sampler.sample(p0, iterations=n_steps, progress=True, store=True):
                step = sampler.iteration
                if cancel_flag is not None and cancel_flag.is_set():
                    print(f"\n  [MCMC] Cancelled by user at step {step}.")
                    raise CancelledError("Cancelled by user")
                if step % check_every != 0:
                    continue
                try:
                    tau = sampler.get_autocorr_time(tol=0)
                except Exception:
                    continue
                converged = np.all(tau * convergence_ratio < step)
                stable    = np.all(np.abs(old_tau - tau) / tau < stability_threshold)
                print(f"\n  [step {step}] tau={np.round(tau,1)}  "
                      f"{'CONVERGED' if converged and stable else ''}")
                if converged and stable:
                    converged_at = step
                    break
                old_tau = tau

        log_post_pmf = _LogPosteriorPMF(
            data_counts, bin_edges, npart_u, ncoll_u, counts_u, prior_ranges
        )
        print("Using analytical PMF likelihood (CPU, deterministic)")

        if chain_complete:
            sampler = emcee.EnsembleSampler(n_walkers, 4, log_post_pmf, backend=backend)
        else:
            print(f"Running MCMC: {n_walkers} walkers × up to {n_steps} steps "
                  f"(checking convergence every {check_every} steps)...")
            if n_procs > 1:
                with Pool(processes=n_procs) as pool:
                    sampler = emcee.EnsembleSampler(
                        n_walkers, 4, log_post_pmf, backend=backend, pool=pool
                    )
                    _run_sampler(sampler)
            else:
                sampler = emcee.EnsembleSampler(
                    n_walkers, 4, log_post_pmf, backend=backend
                )
                _run_sampler(sampler)

            if converged_at is not None:
                print(f"Early stop at step {converged_at} (of {n_steps} max)")
            else:
                print(f"Reached max steps ({n_steps}) without convergence")

        chain      = sampler.get_chain()
        flat_chain = sampler.get_chain(discard=n_burnin, thin=1, flat=True)
        log_probs  = sampler.get_log_prob(discard=n_burnin, flat=True)
        accept_frac = float(np.mean(sampler.acceptance_fraction))

        best_idx = int(np.argmax(log_probs))
        best_arr = flat_chain[best_idx]
        best_params = {
            "npp": float(best_arr[0]), "k": float(best_arr[1]),
            "x":   float(best_arr[2]), "eff": float(best_arr[3]),
        }

        q = np.percentile(flat_chain, [16, 50, 84], axis=0)
        param_names = ["npp", "k", "x", "eff"]
        posterior = {}
        for i, name in enumerate(param_names):
            posterior[name] = {
                "median": float(q[1, i]),
                "lo":     float(q[1, i] - q[0, i]),
                "hi":     float(q[2, i] - q[1, i]),
            }

        try:
            tau      = sampler.get_autocorr_time(quiet=True)
            mean_tau = np.mean(tau)
            n_eff    = int((n_steps - n_burnin) * n_walkers / mean_tau) \
                       if np.isfinite(mean_tau) else -1
        except emcee.autocorr.AutocorrError:
            tau   = np.full(4, np.nan)
            n_eff = -1

        model_at_map = analytical_model_histogram(
            npart_u, ncoll_u, counts_u,
            best_params["npp"], best_params["k"],
            best_params["x"],   best_params["eff"],
            bin_edges,
        )
        data_total   = float(data_counts.sum())
        fit_scale    = data_total / max(model_at_map.sum(), 1)
        model_scaled = model_at_map * fit_scale
        chi2_result  = compute_chi2_ndf(data_counts, model_scaled, n_params=4)

        print(f"  MAP: npp={best_params['npp']:.3f}, k={best_params['k']:.3f}, "
              f"x={best_params['x']:.3f}, eff={best_params['eff']:.4f}")
        print(f"  chi2/ndf = {chi2_result['chi2_ndf']:.3f}  "
              f"accept={accept_frac:.2f}  n_eff~{n_eff}")

        bes1 = config.get("bes1_reference", {}) or {}
        deviations = {}
        for name in param_names:
            if bes1.get(name) is not None:
                ref = bes1[name]
                err = posterior[name]["lo"]
                deviations[name] = float((best_params[name] - ref) / max(err, 1e-6))

        metrics = {
            "method":              "mcmc",
            "best_params":         best_params,
            "posterior":           posterior,
            "chi2_ndf":            chi2_result["chi2_ndf"],
            "chi2":                chi2_result["chi2"],
            "ndf":                 chi2_result["ndf"],
            "acceptance_fraction": accept_frac,
            "n_effective_samples": n_eff,
            "autocorr_time":       tau.tolist() if not np.any(np.isnan(tau)) else None,
            "converged_at_step":   converged_at,
            "n_steps_max":         n_steps,
            "likelihood":          "analytical_pmf",
            "bes1_reference":      bes1,
            "deviations_from_bes1": deviations,
        }

        np.savez_compressed(output_dir / "flat_chain.npz",
                            chain=flat_chain, log_probs=log_probs)
        np.savez_compressed(output_dir / "model_histogram.npz",
                            data_counts=data_counts, model_counts=model_scaled,
                            bin_centers=bin_centers, bin_edges=bin_edges)
        save_yaml(metrics,     output_dir, "step4_results")
        save_yaml(best_params, output_dir, "best_fit_params")

        # Build display-range model histogram
        display_model_raw = analytical_model_histogram(
            npart_u, ncoll_u, counts_u,
            best_params["npp"], best_params["k"],
            best_params["x"],   best_params["eff"],
            display_edges,
        )
        display_model = display_model_raw * fit_scale

        return {
            "best_params":      best_params,
            "posterior":        posterior,
            "chain":            chain,
            "flat_chain":       flat_chain,
            "glauber_table":    glauber_table,
            "data_counts":      data_counts,
            "model_counts":     model_scaled,
            "bin_centers":      bin_centers,
            "bin_edges":        bin_edges,
            "display_counts":   display_counts,
            "display_model":    display_model,
            "display_centers":  display_centers,
            "display_edges":    display_edges,
            "fit_range":        fit_range,
            "metrics":          metrics,
        }

    else:
        raise ValueError(f"Unknown glauber.method: '{method}'. "
                         f"Choose 'mcmc' or 'grid_search'.")
