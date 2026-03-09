"""
QA plot functions for all pipeline steps.
Matches the visual style of the reference slides.
All functions save to disk and return the figure path.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Optional


# ---------------------------------------------------------------------------
# Style defaults
# ---------------------------------------------------------------------------

STYLE = {
    "figure.dpi": 150,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
}
plt.rcParams.update(STYLE)


def _save(fig, path: Path, tight: bool = True) -> Path:
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Step 0: Event cuts QA
# ---------------------------------------------------------------------------

def plot_step0(
    events_raw: dict,
    events_filtered: dict,
    masks: dict,
    output_dir: Path,
    xlim: Optional[list] = None,
    ylim: Optional[list] = None,
) -> List[Path]:
    """
    Plots:
      1. Vz distribution before/after cuts
      2. RefMult distribution before/after cuts
      3. Vy vs Vx scatter (if Vr available)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    # --- Vz distribution ---
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(events_raw["vz"], bins=100, histtype="step",
            color="black", label="before cuts", density=True)
    ax.hist(events_filtered["vz"], bins=100, histtype="step",
            color="red", label="after cuts", density=True)
    ax.set_xlabel("Vz (cm)")
    ax.set_ylabel("Normalized counts")
    ax.set_title("Vz distribution")
    ax.legend()
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    p = _save(fig, output_dir / "step0_vz.png")
    paths.append(p)

    # --- RefMult distribution ---
    rm_max = int(events_raw["refmult"].max()) + 1
    bins = np.arange(0, rm_max + 2)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(events_raw["refmult"], bins=bins, histtype="step",
            color="black", label="before cuts", log=True)
    ax.hist(events_filtered["refmult"], bins=bins, histtype="step",
            color="red", label="after cuts", log=True)
    ax.set_xlabel("RefMult")
    ax.set_ylabel("Counts")
    ax.set_title("RefMult distribution")
    ax.legend()
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    p = _save(fig, output_dir / "step0_refmult.png")
    paths.append(p)

    return paths


# ---------------------------------------------------------------------------
# Step 1: Pileup rejection QA
# ---------------------------------------------------------------------------

def plot_step1_2d(
    events: dict,
    keep_mask: np.ndarray,
    vz_bin_edges: list,
    cut_params: dict,
    output_dir: Path,
    xlim: Optional[list] = None,
    ylim: Optional[list] = None,
) -> List[Path]:
    """
    2D RefMult vs TOFMatch plots per Vz bin with cut lines overlaid.
    Plus 1D RefMult before/after.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    from ..physics.fit_functions import eval_poly4

    vz    = events["vz"]
    rm    = events["refmult"]
    tof   = events["tof_match"]
    n_vz_bins = len(vz_bin_edges) - 1

    # One 2D plot per Vz bin
    ncols = min(3, n_vz_bins)
    nrows = (n_vz_bins + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    axes = np.array(axes).flatten()

    for i in range(n_vz_bins):
        vz_lo, vz_hi = vz_bin_edges[i], vz_bin_edges[i + 1]
        mask = (vz >= vz_lo) & (vz < vz_hi)
        label = f"Vz[{vz_lo},{vz_hi}]"

        ax = axes[i]
        h = ax.hist2d(tof[mask], rm[mask], bins=[100, 100],
                      range=[[0, 350], [0, 450]],
                      cmap="jet", norm=matplotlib.colors.LogNorm())
        plt.colorbar(h[3], ax=ax)
        ax.set_xlabel("nBTOFMatch")
        ax.set_ylabel("RefMult")
        ax.set_title(f"{label}")

        # Overlay cut lines if available
        if label in cut_params:
            cp = cut_params[label]
            tof_x = np.linspace(0, 350, 500)
            high_c = np.array(cp["high_coeffs"])
            low_c  = np.array(cp["low_coeffs"])
            ax.plot(tof_x, eval_poly4(tof_x, high_c), "r-", lw=1.5,
                    label="upper cut")
            ax.plot(tof_x, eval_poly4(tof_x, low_c),  "r-", lw=1.5,
                    label="lower cut")

    # Hide unused panels
    for j in range(n_vz_bins, len(axes)):
        axes[j].set_visible(False)

    if xlim or ylim:
        for ax_i in axes[:n_vz_bins]:
            if xlim:
                ax_i.set_xlim(xlim)
            if ylim:
                ax_i.set_ylim(ylim)
    fig.suptitle("TOFMatch-RefMult pileup rejection", fontsize=12)
    p = _save(fig, output_dir / "step1_2d_pileup.png")
    paths.append(p)

    # 1D RefMult before/after
    rm_max = int(rm.max()) + 1
    bins = np.arange(0, rm_max + 2)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(rm, bins=bins, histtype="step", color="black",
            label="before pileup cut", log=True)
    ax.hist(rm[keep_mask], bins=bins, histtype="step", color="red",
            label="after pileup cut", log=True)
    ax.set_xlabel("RefMult")
    ax.set_ylabel("Counts")
    ax.set_title(f"RefMult before/after pileup cut")
    ax.legend()
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    p = _save(fig, output_dir / "step1_refmult_1d.png")
    paths.append(p)

    return paths


def plot_step1_image_seg(
    events: dict,
    keep_mask: np.ndarray,
    vz_bin_edges: list,
    sam2_masks: dict,
    cut_params: dict,
    output_dir: Path,
    contour_color: str = "red",
    xlim: Optional[list] = None,
    ylim: Optional[list] = None,
) -> List[Path]:
    """
    Summary plots for SAM2 image-seg pileup rejection.
    Panel 1: multi-panel 2D RefMult vs TOFMatch with SAM2 contours per Vz bin.
    Panel 2: 1D RefMult before/after pileup cut.
    """
    import matplotlib.colors as mcolors

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    vz  = events["vz"]
    rm  = events["refmult"]
    tof = events["tof_match"]
    n_vz_bins = len(vz_bin_edges) - 1

    # ── Multi-panel 2D with SAM2 contours ─────────────────────────────────
    ncols = min(3, n_vz_bins)
    nrows = (n_vz_bins + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    axes = np.array(axes).flatten()

    for i in range(n_vz_bins):
        vz_lo, vz_hi = vz_bin_edges[i], vz_bin_edges[i + 1]
        label = f"Vz[{vz_lo},{vz_hi}]"
        mask_vz = (vz >= vz_lo) & (vz < vz_hi)

        ax = axes[i]
        h = ax.hist2d(tof[mask_vz], rm[mask_vz], bins=[100, 100],
                      range=[[0, 350], [0, 450]],
                      cmap="jet", norm=matplotlib.colors.LogNorm())
        plt.colorbar(h[3], ax=ax)
        ax.set_xlabel("nBTOFMatch")
        ax.set_ylabel("RefMult")
        ax.set_title(f"{label}")

        # Overlay SAM2 contour
        if label in sam2_masks and label in cut_params:
            seg_mask = sam2_masks[label]
            cp = cut_params[label]
            H, W = seg_mask.shape
            tof_lo_h = cp.get("tof_range", [0, W])[0]
            rm_lo_h = cp.get("rm_range", [0, H])[0]
            # 1-unit bins starting at range origin
            tof_edges = np.arange(tof_lo_h, tof_lo_h + W + 1, 1)
            rm_edges = np.arange(rm_lo_h, rm_lo_h + H + 1, 1)
            t_centres = 0.5 * (tof_edges[:-1] + tof_edges[1:])
            r_centres = 0.5 * (rm_edges[:-1] + rm_edges[1:])
            # mask row 0 = rm_edges[-1]; flip so row 0 = low RefMult
            mask_plot = seg_mask[::-1]
            ax.contour(t_centres, r_centres, mask_plot.astype(float),
                       levels=[0.5], colors=[contour_color], linewidths=[1.5])

        if xlim:
            ax.set_xlim(xlim)
        if ylim:
            ax.set_ylim(ylim)

    for j in range(n_vz_bins, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("SAM2 image-seg pileup rejection", fontsize=12)
    p = _save(fig, output_dir / "sam2_2d_pileup.png")
    paths.append(p)

    # ── 1D RefMult before/after ───────────────────────────────────────────
    rm_max = int(rm.max()) + 1
    bins = np.arange(0, rm_max + 2)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(rm, bins=bins, histtype="step", color="black",
            label="before pileup cut", log=True)
    ax.hist(rm[keep_mask], bins=bins, histtype="step", color="red",
            label="after pileup cut", log=True)
    ax.set_xlabel("RefMult")
    ax.set_ylabel("Counts")
    ax.set_title("RefMult before/after SAM2 pileup cut")
    ax.legend()
    if xlim:
        ax.set_xlim(xlim)
    p = _save(fig, output_dir / "sam2_refmult_1d.png")
    paths.append(p)

    return paths


# ---------------------------------------------------------------------------
# Step 2: Vz correction QA
# ---------------------------------------------------------------------------

def plot_step2_hvz(
    fit_results: list,
    h0: float,
    poly_result: Optional[dict],
    label: str,
    output_dir: Path,
    xlim: Optional[list] = None,
    ylim: Optional[list] = None,
) -> List[Path]:
    """
    Plot h vs Vz with optional symmetric poly4 fit overlaid,
    and h(Vz)/h(0) ratio panel.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    good = [r for r in fit_results if r["success"] and not np.isnan(r["h"])]
    if not good:
        return paths

    vz_c   = np.array([r["vz_center"] for r in good])
    h_vals = np.array([r["h"]         for r in good])
    h_errs = np.array([r["h_err"]     for r in good])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    ax1.errorbar(vz_c, h_vals, yerr=h_errs, fmt="o", color="steelblue",
                 markersize=4, capsize=3, label="raw h per bin")
    ax1.axhline(h0, color="red", ls="--", label=f"h(Vz=0) = {h0:.2f}")

    # Overlay polynomial fit if provided
    if poly_result is not None and poly_result.get("success") and poly_result.get("coeffs"):
        from ..pipeline.step2_vz_correction import eval_h_poly4
        vz_fine = np.linspace(vz_c.min(), vz_c.max(), 300)
        h_fit   = eval_h_poly4(vz_fine, poly_result["coeffs"])
        ax1.plot(vz_fine, h_fit, "r-", lw=1.5, label="poly4 fit")

    ax1.set_ylabel("h [shoulder position]")
    ax1.set_title(f"h(Vz) — {label}")
    ax1.legend()
    if xlim:
        ax1.set_xlim(xlim)
    if ylim:
        ax1.set_ylim(ylim)

    ratio     = h_vals / h0
    ratio_err = h_errs / h0
    ax2.errorbar(vz_c, ratio, yerr=ratio_err, fmt="o", color="steelblue",
                 markersize=4, capsize=3)
    ax2.axhline(1.0,   color="red",  ls="--")
    ax2.axhline(1.005, color="gray", ls=":", lw=0.8)
    ax2.axhline(0.995, color="gray", ls=":", lw=0.8)
    ax2.set_xlabel("Vz (cm)")
    ax2.set_ylabel("h(Vz) / h(Vz=0)")
    if not ylim:
        ax2.set_ylim(0.98, 1.02)
    if xlim:
        ax2.set_xlim(xlim)

    p = _save(fig, output_dir / f"step2_hvz_{label}.png")
    paths.append(p)
    return paths


def plot_step2_ratio_slopes(
    flatness: dict,
    label: str,
    output_dir: Path,
    xlim: Optional[list] = None,
    ylim: Optional[list] = None,
) -> List[Path]:
    """
    Plot the slope of the ratio curve (b) vs Vz center for each bin,
    with ±1-sigma error bars. Bins failing the |b|/sigma_b > 1 test are
    highlighted in red.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    bin_results = flatness.get("bin_results", [])
    non_ref = [b for b in bin_results if not b.get("is_ref_bin", False)
               and not np.isnan(b.get("slope", np.nan))]
    if not non_ref:
        return paths

    vz_c    = np.array([b["vz_center"] for b in non_ref])
    slopes  = np.array([b["slope"]     for b in non_ref])
    s_errs  = np.array([b["slope_err"] for b in non_ref])
    passing = np.array([b["is_flat"]   for b in non_ref])

    fig, ax = plt.subplots(figsize=(9, 4))
    colors = np.where(passing, "steelblue", "red")
    for i in range(len(vz_c)):
        ax.errorbar(vz_c[i], slopes[i], yerr=s_errs[i], fmt="o",
                    color=colors[i], markersize=4, capsize=3)
    ax.axhline(0.0, color="black", lw=1, ls="--")
    ax.axhline(0.0, color="gray",  lw=0)   # dummy for legend spacing
    ax.set_xlabel("Vz (cm)")
    ax.set_ylabel("Slope b [per RefMult unit]")
    ax.set_title(f"Ratio curve slope vs Vz — {label}  "
                 f"({flatness['n_failing']} failing bins in red)")
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)

    p = _save(fig, output_dir / f"step2_ratio_slopes_{label}.png")
    paths.append(p)
    return paths


def plot_step2_refmult_overlay(
    refmult: np.ndarray,
    vz: np.ndarray,
    vz_max: float,
    bin_width: float,
    label: str,
    output_dir: Path,
    xlim: Optional[list] = None,
    ylim: Optional[list] = None,
) -> List[Path]:
    """
    Overlay RefMult distributions for all Vz bins (normalized),
    plus ratio to Vz=0 bin.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    edges = np.arange(-vz_max, vz_max + bin_width, bin_width)
    bins_rm = np.arange(0, 360, 1)
    rm_centers = 0.5 * (bins_rm[:-1] + bins_rm[1:])

    # Reference: Vz=0 bin
    m0 = (vz >= -bin_width/2) & (vz < bin_width/2)
    h0, _ = np.histogram(refmult[m0], bins=bins_rm)
    h0_norm = h0 / max(h0.sum(), 1)

    import matplotlib.cm as mcm
    import matplotlib.colors as mcolors

    n_bins = len(edges) - 1
    vz_centers_plot = 0.5 * (edges[:-1] + edges[1:])
    norm = mcolors.Normalize(vmin=-vz_max, vmax=vz_max)
    cmap = mcm.get_cmap("coolwarm")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (vz >= lo) & (vz < hi)
        if mask.sum() < 10:
            continue
        h, _ = np.histogram(refmult[mask], bins=bins_rm)
        h_norm = h / max(h.sum(), 1)
        col = cmap(norm(vz_centers_plot[i]))
        ax1.plot(rm_centers, h_norm, lw=0.7, color=col)
        ax2.plot(rm_centers, np.where(h0_norm > 1e-8,
                                      h_norm / h0_norm, np.nan),
                 lw=0.7, color=col)

    ax1.set_yscale("log")
    ax1.set_ylabel("Normalized counts")
    ax1.set_title(f"Scaled RefMult — {label}")
    ax2.axhline(1.0, color="black", lw=1)
    if not ylim:
        ax2.set_ylim(0.5, 1.5)
    ax2.set_xlabel("RefMult")
    ax2.set_ylabel("Ratio to Vz=0 bin")
    if xlim:
        ax1.set_xlim(xlim)
        ax2.set_xlim(xlim)
    if ylim:
        ax1.set_ylim(ylim)

    # Colorbar showing Vz bin center
    sm = mcm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=[ax1, ax2], pad=0.02, fraction=0.03)
    cbar.set_label("Vz bin center (cm)")

    p = _save(fig, output_dir / f"step2_refmult_overlay_{label}.png")
    paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# Step 3: Glauber fit QA
# ---------------------------------------------------------------------------

def plot_step4_fit(
    data_counts: np.ndarray,
    model_counts: np.ndarray,
    bin_centers: np.ndarray,
    best_params: dict,
    chi2_ndf: float,
    output_dir: Path,
    xlim: Optional[list] = None,
    ylim: Optional[list] = None,
    fit_range: Optional[tuple] = None,
) -> List[Path]:
    """Overlay data and MC Glauber fit, plus MC/data ratio.

    If fit_range is given, vertical dashed lines mark the fit boundaries.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})

    ax1.semilogy(bin_centers, data_counts, "k-", lw=1, label="data")
    ax1.semilogy(bin_centers, model_counts, "r-", lw=1, label="Glauber fit")
    ax1.set_ylabel("Counts")
    fit_range_str = f"  fit range: [{fit_range[0]}, {fit_range[1]}]" if fit_range else ""
    ax1.set_title(
        f"Glauber fit: npp={best_params['npp']:.3f}, "
        f"k={best_params['k']:.3f}, "
        f"x={best_params['x']:.3f}, "
        f"eff={best_params['eff']:.4f}\n"
        f"χ²/ndf = {chi2_ndf:.3f}{fit_range_str}"
    )
    ax1.legend()
    if fit_range:
        for ax in (ax1, ax2):
            ax.axvline(fit_range[0], color="blue", ls="--", lw=0.8, alpha=0.6)
            ax.axvline(fit_range[1], color="blue", ls="--", lw=0.8, alpha=0.6)
    if xlim:
        ax1.set_xlim(xlim)
    if ylim:
        ax1.set_ylim(ylim)

    safe_data = np.where(data_counts > 0, data_counts, np.nan)
    ratio = model_counts / safe_data
    ax2.plot(bin_centers, ratio, "r-", lw=1)
    ax2.axhline(1.0, color="black", ls="--", lw=0.8)
    ax2.axhline(1.2, color="gray",  ls=":", lw=0.5)
    ax2.axhline(0.8, color="gray",  ls=":", lw=0.5)
    ax2.set_ylim(0.0, 2.5)
    if xlim:
        ax2.set_xlim(xlim)
    ax2.set_xlabel("RefMult")
    ax2.set_ylabel("MC / data")

    p = _save(fig, output_dir / "step4_glauber_fit.png")
    paths.append(p)
    return paths


def plot_step4_corner(
    flat_chain: np.ndarray,
    output_dir: Path,
) -> List[Path]:
    """Corner plot of MCMC posterior."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    try:
        import corner
        labels = ["npp", "k", "x", "eff"]
        fig = corner.corner(flat_chain, labels=labels,
                            quantiles=[0.16, 0.5, 0.84],
                            show_titles=True, title_kwargs={"fontsize": 10})
        p = _save(fig, output_dir / "step4_mcmc_corner.png", tight=False)
        paths.append(p)
    except ImportError:
        print("Warning: 'corner' package not available; skipping corner plot")
    return paths


def plot_step4_walker_traces(
    chain: np.ndarray,
    output_dir: Path,
    n_burnin: int = 0,
) -> List[Path]:
    """
    Walker trace plot: parameter value vs step for all walkers.

    Parameters
    ----------
    chain    : (n_steps, n_walkers, n_params) array from sampler.get_chain()
    n_burnin : burn-in steps to mark with a vertical line
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    param_names = ["npp", "k", "x", "eff"]
    n_steps, n_walkers, n_params = chain.shape
    steps = np.arange(n_steps)

    fig, axes = plt.subplots(n_params, 1, figsize=(10, 8), sharex=True)
    for i, (ax, name) in enumerate(zip(axes, param_names)):
        ax.plot(steps, chain[:, :, i], color="steelblue", alpha=0.15, lw=0.5)
        ax.plot(steps, chain[:, :, i].mean(axis=1), color="black", lw=1.2,
                label="mean")
        if n_burnin > 0:
            ax.axvline(n_burnin, color="red", ls="--", lw=0.9, label="burn-in")
        ax.set_ylabel(name, fontsize=11)
        ax.yaxis.set_label_position("right")
        if i == 0:
            ax.legend(fontsize=8, loc="upper right")

    axes[-1].set_xlabel("Step", fontsize=11)
    fig.suptitle(f"Walker traces  ({n_walkers} walkers, {n_steps} steps)",
                 fontsize=12)
    plt.tight_layout()

    p = _save(fig, output_dir / "step4_walker_traces.png")
    return [p]


# ---------------------------------------------------------------------------
# Step 5: Centrality QA
# ---------------------------------------------------------------------------

def plot_step5_centrality(
    refmult_data: np.ndarray,
    mc_counts: np.ndarray,
    mc_centers: np.ndarray,
    centrality_table: list,
    output_dir: Path,
    xlim: Optional[list] = None,
    ylim: Optional[list] = None,
    fit_range: Optional[list] = None,
) -> List[Path]:
    """
    1D RefMult with centrality bin boundaries marked.
    Uses analytical MC histogram (smooth curve) instead of stochastic MC.
    fit_range: [lo, hi] from step4 Glauber fit — used for MC normalization
               to stay consistent with step4's MC/data scaling.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    # Data histogram with same binning as analytical MC
    bins = np.arange(1, int(mc_centers[-1]) + 2)
    centers = 0.5 * (bins[:-1] + bins[1:])
    h_data, _ = np.histogram(refmult_data, bins=bins)

    # Analytical MC — trim to same range (skip bin 0)
    # mc_centers starts at 0.5 (bin 0), we want from bin 1
    mc_start = 1  # skip RefMult=0
    mc_end = min(len(mc_counts), len(centers) + mc_start)
    h_mc = mc_counts[mc_start:mc_end]
    # Pad if needed
    if len(h_mc) < len(centers):
        h_mc = np.concatenate([h_mc, np.zeros(len(centers) - len(h_mc))])
    else:
        h_mc = h_mc[:len(centers)]

    # Normalize MC to data using fit range (same as step4)
    if fit_range is not None:
        norm_mask = (centers >= fit_range[0]) & (centers <= fit_range[1])
    else:
        norm_mask = centers > 50
    d_norm = h_data[norm_mask].sum()
    m_norm = h_mc[norm_mask].sum()
    scale = d_norm / max(m_norm, 1)
    h_mc_scaled = h_mc * scale

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogy(centers, h_data, "k-", lw=1, label="data (Vz corr)")
    ax.semilogy(centers, h_mc_scaled, "r-", lw=1, alpha=0.7, label="Glauber MC (analytical)")

    # Centrality bin boundaries
    for row in centrality_table:
        ax.axvline(row["refmult_low"], color="blue", lw=0.5, alpha=0.5)
        mid = 0.5 * (row["refmult_low"] + row["refmult_high"])
        ymax = ax.get_ylim()[1] if ax.get_ylim()[1] > 1 else 1e6
        ax.text(mid, ymax * 0.3, row["centrality"],
                ha="center", va="top", fontsize=6, rotation=90, color="blue")

    ax.set_xlabel("RefMult")
    ax.set_ylabel("Counts")
    ax.set_title("Centrality definition")
    ax.legend()
    ax.set_xlim(xlim if xlim else [0, int(centers[-1]) + 10])
    ax.set_ylim(ylim if ylim else [1e-1, None])

    p = _save(fig, output_dir / "step5_centrality.png")
    paths.append(p)

    return paths


def plot_step5_trigger_eff(
    trigger_eff: dict,
    output_dir: Path,
    xlim: Optional[list] = None,
    ylim: Optional[list] = None,
) -> List[Path]:
    """Trigger efficiency MC/data ratio and fit."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    if not trigger_eff.get("success"):
        return paths

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(trigger_eff["rm_grid"], trigger_eff["ratio_data"],
            "o", ms=3, color="black", label="MC/data")
    ax.plot(trigger_eff["rm_grid"], trigger_eff["ratio_fit"],
            "r-", lw=1.5, label="fit")
    ax.axhline(1.0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("RefMult")
    ax.set_ylabel("MC / data")
    ax.set_title(f"Trigger efficiency correction  "
                 f"χ²/ndf = {trigger_eff.get('chi2_ndf', np.nan):.2f}")
    ax.legend()
    ax.set_xlim(xlim if xlim else [0, max(trigger_eff["rm_grid"]) + 10])
    ax.set_ylim(ylim if ylim else [0, 2.5])

    p = _save(fig, output_dir / "step5_trigger_eff.png")
    paths.append(p)
    return paths
