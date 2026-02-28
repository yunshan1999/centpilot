#!/usr/bin/env python3
"""
Post-processing analysis for Step 4 MCMC Glauber fit.

Usage:
    python3 scripts/analyze_step4.py --energy 7p7

Generates in output/<energy>/step4/plots/:
  1. acceptance_vs_step.png  — rolling acceptance rate vs iteration
  2. walker_traces.png       — all walkers' values vs step (4 panels)
  3. corner_postburnin.png   — corner plot after estimated burn-in
  4. bestfit_vs_data.png     — Glauber MC at MAP vs data (log scale + ratio)

Prints to stdout:
  - Estimated burn-in
  - Parameter summary table (mean, median, std, skewness, kurtosis, Gaussianity)
"""

import argparse
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

# ── allow running from repo root ──────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import emcee
import corner

from src.pipeline.step4_glauber_fit import compute_model_histogram
from src.physics.nbd_utils import sample_nbd_refmult


PARAM_NAMES  = ["npp", "k", "x", "eff"]
PARAM_LABELS = [r"$n_{pp}$", r"$k$", r"$x$", r"$\varepsilon$"]
BES1_REF     = {"npp": 0.89, "k": 2.0, "x": 0.12, "eff": 0.039}


# ── helpers ───────────────────────────────────────────────────────────────────

def load_chain(chain_path: Path):
    backend  = emcee.backends.HDFBackend(str(chain_path), read_only=True)
    chain    = backend.get_chain()       # (n_steps, n_walkers, n_params)
    log_prob = backend.get_log_prob()    # (n_steps, n_walkers)
    return chain, log_prob, backend


def estimate_burnin(chain: np.ndarray, backend) -> int:
    n_steps = chain.shape[0]
    try:
        tau    = backend.get_autocorr_time(tol=0)
        burnin = int(2 * np.max(tau))
        burnin = min(burnin, n_steps // 2)
        print(f"  Autocorr time (per param): {np.round(tau, 1)}")
        print(f"  Estimated burn-in: {burnin} steps (= 2 × max τ)")
    except Exception as e:
        burnin = n_steps // 2
        print(f"  Autocorr time unavailable ({e})")
        print(f"  Falling back to burn-in = {burnin} steps (n_steps / 2)")
    return burnin


# ── plot 1: acceptance rate vs step ──────────────────────────────────────────

def plot_acceptance_vs_step(chain: np.ndarray, out_path: Path, window: int = 100):
    """
    Detect accepted moves as steps where ANY parameter changed.
    Plot rolling acceptance rate over a sliding window.
    """
    # moved[i, w] = True if walker w moved at step i→i+1
    moved = np.any(np.diff(chain, axis=0) != 0, axis=2)   # (n_steps-1, n_walkers)
    n = moved.shape[0]

    steps           = np.arange(window, n + 1)
    rolling_accept  = np.array([moved[i - window : i].mean() for i in range(window, n + 1)])
    overall_accept  = moved.mean()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(steps, rolling_accept, lw=1.5, color="steelblue",
            label=f"Rolling {window}-step acceptance")
    ax.axhline(overall_accept, ls="-",  color="steelblue", lw=0.8, alpha=0.5,
               label=f"Overall mean = {overall_accept:.3f}")
    ax.axhline(0.234, ls="--", color="orange", lw=1.2, label="Optimal ~23%")
    ax.axhline(0.10,  ls=":",  color="red",    lw=1.0, label="Low threshold 10%")
    ax.set_xlabel("Iteration step")
    ax.set_ylabel(f"Acceptance rate (window={window})")
    ax.set_title("MCMC Acceptance Rate vs Step")
    ax.set_ylim(0, min(1.0, rolling_accept.max() * 1.4 + 0.05))
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path.name}")


# ── plot 2: walker traces ─────────────────────────────────────────────────────

def plot_walker_traces(chain: np.ndarray, burnin: int, out_path: Path):
    n_steps, n_walkers, n_params = chain.shape
    fig, axes = plt.subplots(n_params, 1, figsize=(13, 10), sharex=True)

    for i, (ax, name, label) in enumerate(zip(axes, PARAM_NAMES, PARAM_LABELS)):
        # all walkers as thin semi-transparent lines
        ax.plot(chain[:, :, i], alpha=0.15, lw=0.6, color="steelblue")
        # median across walkers per step
        ax.plot(np.median(chain[:, :, i], axis=1),
                color="black", lw=1.2, label="Median")
        ax.axvline(burnin, color="red", ls="--", lw=1.4,
                   label=f"Burn-in ({burnin})")
        # BES-I reference
        ax.axhline(BES1_REF[name], color="green", ls="-.", lw=1.0,
                   label=f"BES-I ref ({BES1_REF[name]})")
        ax.set_ylabel(label, fontsize=12)
        ax.grid(True, alpha=0.2)
        if i == 0:
            ax.legend(fontsize=8, loc="upper right", ncol=3)

    axes[-1].set_xlabel("Iteration step", fontsize=12)
    fig.suptitle(
        f"Walker Traces — {n_walkers} walkers × {n_steps} steps",
        fontsize=13
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path.name}")


# ── summary table ─────────────────────────────────────────────────────────────

def print_summary_table(flat_chain: np.ndarray, burnin: int):
    print(f"\n{'='*78}")
    print(f"  Parameter summary  (post burn-in: {len(flat_chain):,} samples)")
    print(f"{'='*78}")
    hdr = f"{'Param':>6}  {'Mean':>8}  {'Median':>8}  {'Std':>8}  "
    hdr += f"{'Skew':>7}  {'Kurt':>7}  {'16%':>8}  {'84%':>8}  {'Gaussian?':>10}"
    print(hdr)
    print("-" * 78)

    for i, name in enumerate(PARAM_NAMES):
        s      = flat_chain[:, i]
        mean   = np.mean(s)
        median = np.median(s)
        std    = np.std(s)
        skew   = stats.skew(s)
        kurt   = stats.kurtosis(s)          # excess kurtosis (0 for Gaussian)
        p16, p84 = np.percentile(s, [16, 84])
        is_gauss = abs(skew) < 0.5 and abs(kurt) < 1.0
        ref    = BES1_REF[name]

        print(
            f"{name:>6}  {mean:>8.4f}  {median:>8.4f}  {std:>8.4f}  "
            f"{skew:>7.3f}  {kurt:>7.3f}  {p16:>8.4f}  {p84:>8.4f}  "
            f"{'YES' if is_gauss else 'NO':>10}   BES-I: {ref}"
        )
    print("=" * 78)


# ── plot 3: corner plot ───────────────────────────────────────────────────────

def plot_corner(flat_chain: np.ndarray, log_prob_flat: np.ndarray,
                burnin: int, out_path: Path):
    map_idx    = np.argmax(log_prob_flat)
    map_params = flat_chain[map_idx]

    fig = corner.corner(
        flat_chain,
        labels=PARAM_LABELS,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_fmt=".3f",
        smooth=1.0,
        truths=map_params,
        truth_color="red",
    )
    fig.suptitle(
        f"Posterior corner plot (burn-in={burnin} discarded)\n"
        f"Red lines = MAP estimate",
        fontsize=12, y=1.01
    )
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path.name}")


# ── plot 4: best-fit vs data ──────────────────────────────────────────────────

def plot_bestfit_vs_data(
    flat_chain: np.ndarray,
    log_prob_flat: np.ndarray,
    glauber_path: Path,
    step3_path: Path,
    fit_range: tuple,
    out_path: Path,
    n_trials: int = 30,
):
    # Load data (step3 = Vz correction output; refmult_corr is the corrected RefMult)
    step3 = np.load(step3_path)
    refmult_data = step3.get("refmult_corr", step3.get("refmult")).astype(np.int32)

    lo, hi = fit_range
    bin_edges   = np.arange(lo, hi + 2, dtype=float)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    data_counts, _ = np.histogram(refmult_data, bins=bin_edges)
    data_counts     = data_counts.astype(float)

    # Load Glauber table
    glauber = np.load(glauber_path)
    npart   = glauber["Npart"].astype(float)
    ncoll   = glauber["Ncoll"].astype(float)

    # MAP parameters
    map_idx = np.argmax(log_prob_flat)
    map_p   = flat_chain[map_idx]
    npp, k, x, eff = map_p

    # Median parameters
    median_p = np.median(flat_chain, axis=0)

    rng = np.random.default_rng(42)

    def make_mc_hist(params):
        npp_, k_, x_, eff_ = params
        mc = compute_model_histogram(npart, ncoll, npp_, k_, x_, eff_,
                                     bin_edges, n_trials, rng)
        # Scale to same integral as data
        scale = data_counts.sum() / max(mc.sum(), 1)
        return mc * scale

    mc_map    = make_mc_hist(map_p)
    mc_median = make_mc_hist(median_p)

    # ── figure ──────────────────────────────────────────────────────────────
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11, 8),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True
    )

    ax_top.step(bin_centers, data_counts, where="mid",
                color="black", lw=1.5, label="Data")
    ax_top.step(bin_centers, mc_map,      where="mid",
                color="red",   lw=1.5, alpha=0.85,
                label=f"MAP: npp={npp:.3f}, k={k:.3f}, x={x:.3f}, eff={eff:.4f}")
    ax_top.step(bin_centers, mc_median,   where="mid",
                color="blue",  lw=1.2, alpha=0.7, ls="--",
                label=(f"Median: npp={median_p[0]:.3f}, k={median_p[1]:.3f}, "
                       f"x={median_p[2]:.3f}, eff={median_p[3]:.4f}"))

    ax_top.set_yscale("log")
    ax_top.set_ylabel("Counts", fontsize=12)
    ax_top.legend(fontsize=9)
    ax_top.grid(True, alpha=0.25)
    ax_top.set_title("Glauber MC vs Data — RefMult distribution", fontsize=13)

    # Ratio panel
    mask = data_counts > 0
    ratio_map    = np.where(mask, mc_map    / data_counts, np.nan)
    ratio_median = np.where(mask, mc_median / data_counts, np.nan)

    ax_bot.step(bin_centers, ratio_map,    where="mid", color="red",  lw=1.5)
    ax_bot.step(bin_centers, ratio_median, where="mid", color="blue", lw=1.2, ls="--")
    ax_bot.axhline(1.0, color="black", lw=1.0, ls="--")
    ax_bot.axhline(1.1, color="gray",  lw=0.8, ls=":", alpha=0.7)
    ax_bot.axhline(0.9, color="gray",  lw=0.8, ls=":", alpha=0.7)
    ax_bot.set_ylim(0.5, 2.0)
    ax_bot.set_ylabel("MC / Data", fontsize=12)
    ax_bot.set_xlabel("RefMult", fontsize=12)
    ax_bot.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path.name}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Step 4 MCMC post-processing analysis")
    parser.add_argument("--energy", default="7p7", help="Energy tag (e.g. 7p7)")
    parser.add_argument("--window", type=int, default=100,
                        help="Rolling window size for acceptance plot")
    parser.add_argument("--n-trials", type=int, default=30,
                        help="MC trials for best-fit histogram")
    parser.add_argument("--fit-range", type=int, nargs=2, default=[30, 350],
                        metavar=("LO", "HI"))
    args = parser.parse_args()

    base    = Path("output") / args.energy / "step4"
    plot_dir = base / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    chain_path   = base / "mcmc_chain.h5"
    glauber_path = base / "glauber_table.npz"
    step3_path   = Path("output") / args.energy / "step3" / "step3.npz"

    print(f"\n{'='*60}")
    print(f"  Step 4 post-processing — energy: {args.energy}")
    print(f"{'='*60}")

    # Load chain
    print("\n[1] Loading chain ...")
    chain, log_prob, backend = load_chain(chain_path)
    n_steps, n_walkers, n_params = chain.shape
    print(f"  Chain shape: {n_steps} steps × {n_walkers} walkers × {n_params} params")

    # Burn-in
    print("\n[2] Estimating burn-in ...")
    burnin = estimate_burnin(chain, backend)

    # Flat chain post burn-in
    flat_chain    = chain[burnin:].reshape(-1, n_params)
    flat_log_prob = log_prob[burnin:].reshape(-1)
    print(f"  Post burn-in samples: {len(flat_chain):,}")

    # Plot 1: acceptance vs step
    print("\n[3] Acceptance rate vs step ...")
    plot_acceptance_vs_step(chain, plot_dir / "acceptance_vs_step.png", args.window)

    # Plot 2: walker traces
    print("\n[4] Walker traces ...")
    plot_walker_traces(chain, burnin, plot_dir / "walker_traces.png")

    # Summary table
    print("\n[5] Parameter summary table ...")
    print_summary_table(flat_chain, burnin)

    # Plot 3: corner plot
    print("\n[6] Corner plot ...")
    plot_corner(flat_chain, flat_log_prob, burnin, plot_dir / "corner_postburnin.png")

    # Plot 4: best-fit vs data
    print("\n[7] Best-fit vs data ...")
    plot_bestfit_vs_data(
        flat_chain, flat_log_prob,
        glauber_path, step3_path,
        tuple(args.fit_range),
        plot_dir / "bestfit_vs_data.png",
        n_trials=args.n_trials,
    )

    print(f"\n{'='*60}")
    print(f"  Done. Plots in: {plot_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
