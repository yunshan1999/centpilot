"""
Tool schemas (Gemini FunctionDeclaration format) and dispatch for the orchestrator.

Design principle: every tool exposes one decision-point, not a full step.
The agent guides the user through analysis choices; it never auto-executes a pipeline.
"""

import base64
import gc
import json
import traceback
from pathlib import Path

import numpy as np
import yaml

from .session import Session, STEP_ORDER, STEP_DESCRIPTIONS


def _find_sam2_checkpoint() -> str | None:
    """Auto-detect SAM2 checkpoint in project checkpoints/ directory."""
    ckpt_dir = Path(__file__).resolve().parent.parent.parent / "checkpoints"
    if ckpt_dir.is_dir():
        for p in sorted(ckpt_dir.glob("sam2*.pt")):
            return str(p)
    return None


def _collect_plot_images(
    plot_dir: Path,
    output_dir: Path,
    only: list[str] | None = None,
    prefix: str | None = None,
    exclude_prefix: str | None = None,
) -> list[dict]:
    """Read PNGs from plot_dir and return as base64 image dicts.

    Parameters
    ----------
    only           : whitelist of relative paths (to output_dir); only these are returned.
    prefix         : if set (and *only* is None), only files whose name starts with this.
    exclude_prefix : if set, exclude files whose name starts with this.
    """
    result = []
    if not plot_dir.exists():
        return result
    only_set = set(only) if only else None
    for p in sorted(plot_dir.glob("*.png")):
        try:
            rel = str(p.relative_to(output_dir))
        except ValueError:
            rel = str(p)
        if only_set is not None and rel not in only_set:
            continue
        if only_set is None and prefix and not p.name.startswith(prefix):
            continue
        if exclude_prefix and p.name.startswith(exclude_prefix):
            continue
        data = base64.b64encode(p.read_bytes()).decode()
        result.append({"mime_type": "image/png", "data": data, "path": rel})
    return result


# ---------------------------------------------------------------------------
# Method registry — single source of truth for what's available
# ---------------------------------------------------------------------------

METHOD_REGISTRY = {
    "pileup": [
        {
            "name": "sigma_clip",
            "status": "available",
            "description": (
                "Iterative sigma clipping per TOFMatch slice + polynomial "
                "fit for mode/width curves. Fully automated. Default method. "
                "Configurable: nsigma_upper (default 3.5), nsigma_lower (3.0), "
                "tof_fit_ranges, vz_bin_edges, poly_degree (default 4, range 2–6)."
            ),
        },
        {
            "name": "image_seg",
            "status": "available",
            "description": (
                "Image segmentation of the 2D RefMult vs TOFMatch histogram "
                "using SAM2 (Meta SAM2 model; requires sam2 checkpoint). "
                "More flexible for unusual/non-Gaussian pileup distributions. "
                "Output saved to step1/image/."
            ),
        },
    ],
    "lumi_correction": [
        {
            "name": "check",
            "status": "available",
            "description": (
                "Profile <RefMult> vs BBC/ZDC rate, fit linear slope. "
                "Call this FIRST. Does not modify any data or save arrays. "
                "Use the slope and variation to decide if correction is needed."
            ),
        },
        {
            "name": "apply",
            "status": "available",
            "description": (
                "Apply luminosity correction using computed weights. "
                "Call only after check + user decision. "
                "User specifies which rates to correct (apply_bbc, apply_zdc)."
            ),
        },
    ],
    "vz_correction": [
        {
            "name": "standard",
            "status": "available",
            "description": (
                "Erf-edge fitting per 10-cm Vz bin to extract shoulder position h(Vz), "
                "then h-ratio scaling + bin-by-bin reweighting. "
                "Configurable: fit_range (default [200,300]), vz_bin_width (default 10 cm)."
            ),
        },
    ],
    "glauber_fit": [
        {
            "name": "grid_search",
            "status": "available",
            "description": (
                "Brute-force chi2 grid scan over 4 parameters (npp, k, x, eff). "
                "Fast. No uncertainty quantification. "
                "Good for initial exploration of parameter space. "
                "Configurable: fit_range, npp/k/x/eff ranges, n_grid."
            ),
        },
        {
            "name": "mcmc",
            "status": "available",
            "description": (
                "MCMC sampling with emcee (ensemble sampler). "
                "Gives full posterior distributions and proper uncertainties. "
                "Recommended after grid_search narrows the parameter space. "
                "Configurable: fit_range, prior bounds per parameter, "
                "n_walkers (default 64), n_steps (default 4000)."
            ),
        },
    ],
    "centrality": [
        {
            "name": "hybrid_data_mc",
            "status": "available",
            "description": (
                "Hybrid definition: 0–data_fraction% from experimental data "
                "(trigger ~100% efficient there), data_fraction–80% from Glauber MC "
                "(corrects for trigger inefficiency). Configurable: "
                "data_fraction_pct (default 20), bin_edges_pct."
            ),
        },
    ],
}


# ---------------------------------------------------------------------------
# Step1 loader — resolves active method's npz file
# ---------------------------------------------------------------------------

def _load_step1_events(session: Session) -> dict:
    """Load step1 event arrays from the active method's npz file."""
    from src.io.result_writer import load_step_arrays
    step1_dir = session.output_dir / "step1"
    npz_stem = session.step1_npz_name().replace(".npz", "")
    try:
        return load_step_arrays(step1_dir, npz_stem)
    except FileNotFoundError:
        # Legacy fallback: try plain step1.npz
        return load_step_arrays(step1_dir, "step1")


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def tool_list_available_methods(args: dict, session: Session) -> str:
    step = args.get("step")
    registry = {step: METHOD_REGISTRY[step]} if step and step in METHOD_REGISTRY \
               else METHOD_REGISTRY
    lines = []
    for analysis, methods in registry.items():
        lines.append(f"\n## {analysis}")
        for m in methods:
            lines.append(f"  [{m['status']:9s}] {m['name']}")
            lines.append(f"             {m['description']}")
    return "\n".join(lines)


def tool_get_pipeline_status(args: dict, session: Session) -> str:
    session.refresh_completed_steps()
    completed = session.completed_steps
    next_step = session.next_step
    lines = [f"Energy: {session.energy_gev} GeV (label: {session.energy})"]
    lines.append(f"Output: {session.output_dir}")
    lines.append("")
    for step in STEP_ORDER:
        status = "DONE" if step in completed else "pending"
        desc = STEP_DESCRIPTIONS.get(step, "")
        lines.append(f"  [{status:7s}] {step}: {desc}")
    lines.append("")
    lines.append(f"Next step: {next_step or 'all complete'}")
    return "\n".join(lines)


def tool_run_pileup(args: dict, session: Session) -> str:
    method = args.get("method", "sigma_clip")
    config = session.config
    output_dir = session.output_dir

    # Apply any per-call overrides to pileup config (shallow copy — no mutation)
    override_keys = ("poly_degree", "nsigma_upper", "nsigma_lower",
                     "tof_fit_ranges", "vz_bin_edges")
    if any(args.get(k) is not None for k in override_keys):
        config = {**config, "pileup": dict(config.get("pileup", {}))}
        if args.get("poly_degree") is not None:
            config["pileup"]["poly_degree"] = int(args["poly_degree"])
        if args.get("nsigma_upper") is not None:
            config["pileup"]["nsigma_upper"] = float(args["nsigma_upper"])
        if args.get("nsigma_lower") is not None:
            config["pileup"]["nsigma_lower"] = float(args["nsigma_lower"])
        if args.get("vz_bin_edges") is not None:
            config["pileup"]["vz_bin_edges"] = list(args["vz_bin_edges"])
        if args.get("tof_fit_ranges") is not None:
            raw = args["tof_fit_ranges"]
            vz_edges = config["pileup"]["vz_bin_edges"]
            n_bins = len(vz_edges) - 1
            # Normalize to [[lo,hi], ...] — handle all input shapes:
            #   [lo, hi]                        → broadcast to all bins
            #   [[lo1,hi1],[lo2,hi2],...]       → already correct
            #   [lo1,hi1,lo2,hi2,...]           → re-pair from flat list
            if raw and not isinstance(raw[0], (list, tuple)):
                if len(raw) == 2:
                    raw = [list(raw)] * n_bins
                elif len(raw) == 2 * n_bins:
                    raw = [raw[j:j+2] for j in range(0, len(raw), 2)]
                else:
                    raw = [list(raw)] * n_bins  # best-effort broadcast
            config["pileup"]["tof_fit_ranges"] = [list(r) for r in raw]

    plot_dir = output_dir / "step1" / "plots"
    plot_warnings = []
    new_plots = []

    try:
        if method == "sigma_clip":
            from src.pipeline.step1_pileup_rejection import run_step1

            # Clear old plots so stale files from prior runs don't linger
            if plot_dir.exists():
                import shutil
                shutil.rmtree(plot_dir)
            plot_dir.mkdir(parents=True, exist_ok=True)

            result = run_step1(config, output_dir / "step1")

            try:
                from src.qa.plots import plot_step1_2d
                generated = plot_step1_2d(
                    result["events_input"], result["keep_mask"],
                    config["pileup"]["vz_bin_edges"],
                    result["cut_params"],
                    plot_dir,
                )
                new_plots = [str(p.relative_to(output_dir)) for p in (generated or [])]
            except Exception as pe:
                plot_warnings.append(f"Plot generation warning: {pe}")

            del result
            gc.collect()

        elif method == "image_seg":
            backend = args.get("backend", "sam2")
            from src.io.data_loader import load_event_data
            from src.pipeline.step1_pileup_rejection import _load_bad_runs, _mask_bad_runs, _mask_vertex
            from src.pipeline.step1_pileup_image import run_step1_image
            import numpy as np

            data_path = Path(config["input_file"])
            events_raw = load_event_data(
                data_path,
                config["input_format"],
                config["columns"],
                config.get("input_tree_name", "tr"),
            )
            bad_runs = _load_bad_runs(config.get("bad_run_file"))
            mask = _mask_bad_runs(events_raw["run_id"], bad_runs)
            cuts = config.get("cuts", {})
            vr = events_raw.get("vr", np.zeros(len(events_raw["vz"]), dtype=np.float32))
            mask &= _mask_vertex(vr, events_raw["vz"],
                                 cuts.get("vr_max_cm", 2.0),
                                 cuts.get("vz_max_cm", 145.0))
            events_pre = {k: v[mask] for k, v in events_raw.items()}
            del events_raw; gc.collect()

            sam2_color = args.get("sam2_contour_color", "red")
            sam2_thresh = args.get("sam2_mask_threshold", 0.0)
            sam2_ckpt = (args.get("sam2_checkpoint")
                         or config.get("pileup", {}).get("sam2_checkpoint")
                         or _find_sam2_checkpoint())
            if backend == "sam2" and not sam2_ckpt:
                del events_pre; gc.collect()
                return (
                    "SAM2 checkpoint not configured. "
                    "Download a checkpoint first, e.g.:\n"
                    "  wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt\n"
                    "Then pass it directly: run_pileup(method='image_seg', backend='sam2', "
                    "sam2_checkpoint='/absolute/path/to/sam2.1_hiera_tiny.pt')\n"
                    "Or set it once in the config: update_config('pileup.sam2_checkpoint', '/absolute/path/...')"
                )
            result = run_step1_image(events_pre, config,
                                     output_dir / "step1",
                                     backend=backend,
                                     sam2_checkpoint=sam2_ckpt,
                                     sam2_contour_color=sam2_color,
                                     sam2_mask_threshold=sam2_thresh,
                                     render_dir=plot_dir)

            # Generate summary plots (multi-panel 2D + 1D before/after)
            try:
                from src.qa.plots import plot_step1_image_seg
                vz_edges = config.get("pileup", {}).get(
                    "vz_bin_edges", [-145, -87, -29, 29, 87, 145])
                generated = plot_step1_image_seg(
                    events_pre, result["keep_mask"], vz_edges,
                    result["sam2_masks"], result["cut_params"],
                    plot_dir, contour_color=sam2_color,
                )
                new_plots = [str(p.relative_to(output_dir)) for p in (generated or [])]
            except Exception as pe:
                plot_warnings.append(f"Summary plot generation warning: {pe}")

            del events_pre, result
            gc.collect()

        else:
            return f"Unknown pileup method '{method}'. Available: sigma_clip, image_seg"

        session.active_methods["step1"] = method
        session.refresh_completed_steps()
        metrics = session.get_step_metrics("step1")
        lines = [f"Pileup rejection ({method}) complete.", _format_metrics(metrics)]
        if plot_warnings:
            lines.extend(plot_warnings)

        # Add plot descriptions so agent knows what each plot shows
        lines.append("\nGenerated plots:")
        if method == "sigma_clip":
            lines.append(
                "- step1_2d_pileup.png: 2D RefMult vs TOFMatch per Vz bin with "
                "polynomial cut boundaries (red lines). Method: sigma_clip."
            )
            lines.append(
                "- step1_refmult_1d.png: 1D RefMult before (black) and after "
                "(red) pileup cut. Method: sigma_clip."
            )
        elif method == "image_seg":
            lines.append(
                "- sam2_2d_pileup.png: multi-panel 2D RefMult vs TOFMatch "
                "with SAM2 contour per Vz bin. Method: image_seg."
            )
            lines.append(
                "- sam2_refmult_1d.png: 1D RefMult before (black) and after "
                "(red) pileup cut. Method: image_seg."
            )
            lines.append(
                "(sam2_overlay_Vz*.png and sam2_input_Vz*.png per-bin images "
                "saved for debugging but not shown.)"
            )

        text = "\n".join(lines)

        # Return only the summary plots that were just generated
        plot_images = _collect_plot_images(plot_dir, output_dir,
                                          only=new_plots if new_plots else None)
        if plot_images:
            return {"text": text, "images": plot_images}
        return text

    except Exception as e:
        return f"Error running pileup ({method}): {e}\n{traceback.format_exc()}"


def tool_check_lumi_dependence(args: dict, session: Session) -> str:
    """Profile <RefMult> vs BBC/ZDC rate without applying any correction."""
    from src.io.result_writer import load_step_arrays, ensure_dir
    from src.pipeline.step2_lumi_correction import (
        _rate_profile, _fit_linear, _plot_profile
    )

    if "step1" not in session.completed_steps:
        return "Error: step1 (pileup rejection) must be complete first."

    try:
        events = _load_step1_events(session)
        refmult = events["refmult"]
        cfg = session.config.get("lumi_correction", {})
        refmult_cut = cfg.get("refmult_cut", 20)
        min_rate = cfg.get("min_rate", 0)
        pct_range = cfg.get("rate_percentile_range", [1, 99])
        pct_lo, pct_hi = float(pct_range[0]), float(pct_range[1])
        plot_xlim = cfg.get("plot_xlim", None)
        plot_ylim = cfg.get("plot_ylim", None)
        plot_dir = session.output_dir / "step2" / "plots"
        ensure_dir(plot_dir)

        lines = [f"<RefMult> vs rate profiles ({len(refmult):,} events)\n"]
        if min_rate > 0:
            lines.append(f"(filtering out events with rate <= {min_rate})\n")

        for rate_key, label, n_bins, prefix in [
            ("bbc_rate", "BBC", cfg.get("bbc_n_bins", 100), "bbc"),
            ("zdc_rate", "ZDC", cfg.get("zdc_n_bins", 50), "zdc"),
        ]:
            rate = events.get(rate_key)
            if rate is None or not np.any(rate > 0):
                lines.append(f"{label}: not available in data (branch absent or all-zero)")
                continue

            # Per-rate xlim/ylim override, falling back to shared plot_xlim/plot_ylim
            rate_xlim = cfg.get(f"{prefix}_plot_xlim", plot_xlim)
            rate_ylim = cfg.get(f"{prefix}_plot_ylim", plot_ylim)

            # Filter out events with rate <= min_rate (e.g. ZDC rate == 0)
            if min_rate > 0:
                rate_mask = rate > min_rate
                rate_f = rate[rate_mask]
                refmult_f = refmult[rate_mask]
                lines.append(f"{label}: {rate_mask.sum():,}/{len(rate):,} events with rate > {min_rate}")
            else:
                rate_f = rate
                refmult_f = refmult

            # When explicit xlim is set, use it as the data binning range
            # so data fills the visible plot area
            data_range = rate_xlim if rate_xlim else None

            # Profile without RefMult cut
            centers, mean_nc, stderr_nc, _ = _rate_profile(
                rate_f, refmult_f, n_bins, pct_lo=pct_lo, pct_hi=pct_hi,
                abs_range=data_range)
            # Profile with RefMult cut
            centers, mean_c, stderr_c, _ = _rate_profile(
                rate_f, refmult_f, n_bins, refmult_cut=refmult_cut,
                pct_lo=pct_lo, pct_hi=pct_hi, abs_range=data_range,
            )
            fit = _fit_linear(centers, mean_c, stderr_c)
            variation = abs(fit["a"]) * (
                np.nanmax(centers) - np.nanmin(centers)
            ) if fit["success"] else 0.0

            _plot_profile(centers, mean_nc, stderr_nc, mean_c, stderr_c,
                          fit, label, refmult_cut, plot_dir, prefix,
                          xlim=rate_xlim, ylim=rate_ylim)

            sig = abs(fit["a"]) / fit["a_err"] if fit.get("a_err", 0) > 0 else 0
            verdict = ("SIGNIFICANT — correction likely needed"
                       if variation > cfg.get("variation_threshold", 5.0)
                       else "small — correction probably not needed")
            lines.append(
                f"{label}:\n"
                f"  slope    = {fit['a']:.5g} ± {fit['a_err']:.2g}  ({sig:.1f}σ)\n"
                f"  variation = {variation:.2f} counts  [{verdict}]\n"
                f"  chi2/ndf  = {fit['chi2_ndf']:.2f}"
            )

        del events
        gc.collect()

        lines.append(
            "\nDecision: based on the above, tell me whether to apply "
            "BBC correction, ZDC correction, both, or neither."
        )
        text = "\n".join(lines)

        plot_images = _collect_plot_images(plot_dir, session.output_dir)
        if plot_images:
            return {"text": text, "images": plot_images}
        return text

    except Exception as e:
        return f"Error checking lumi dependence: {e}\n{traceback.format_exc()}"


def tool_apply_lumi_correction(args: dict, session: Session) -> str:
    apply_bbc = args.get("apply_bbc", True)
    apply_zdc = args.get("apply_zdc", False)

    if "step1" not in session.completed_steps:
        return "Error: step1 must be complete first."

    try:
        from src.io.result_writer import load_step_arrays
        from src.pipeline.step2_lumi_correction import run_step2

        events = _load_step1_events(session)

        # If user says don't apply a rate, hide it from events
        if not apply_bbc:
            events.pop("bbc_rate", None)
        if not apply_zdc:
            events.pop("zdc_rate", None)

        # Force non-interactive and always-apply (user already decided)
        config = {**session.config}
        lumi_cfg = dict(config.get("lumi_correction", {}))
        lumi_cfg["variation_threshold"] = 0.0  # always apply if rate present
        config["lumi_correction"] = lumi_cfg
        config.setdefault("agent", {})["non_interactive"] = True
        config["agent"]["cancel_flag"] = session.cancel_flag

        result = run_step2(events, config, session.output_dir / "step2")
        del events, result
        gc.collect()
        session.refresh_completed_steps()
        metrics = session.get_step_metrics("step2")
        applied = []
        if apply_bbc: applied.append("BBC")
        if apply_zdc: applied.append("ZDC")
        label = ", ".join(applied) if applied else "none (pass-through)"
        return f"Lumi correction applied ({label}).\n{_format_metrics(metrics)}"

    except Exception as e:
        return f"Error applying lumi correction: {e}\n{traceback.format_exc()}"


def tool_run_vz_correction(args: dict, session: Session) -> str:
    if "step2" not in session.completed_steps:
        return "Error: step2 (lumi correction) must be complete first."

    # Allow overriding key Vz correction parameters
    fit_range = args.get("fit_range")
    vz_bin_width = args.get("vz_bin_width")

    config = session.config
    if fit_range or vz_bin_width:
        config = {**config}
        config["vz_correction"] = dict(config.get("vz_correction", {}))
        if fit_range:
            config["vz_correction"]["erf_fit_range"] = fit_range
        if vz_bin_width:
            config["vz_correction"]["vz_bin_width_cm"] = vz_bin_width

    try:
        from src.io.result_writer import load_step_arrays
        from src.pipeline.step3_vz_correction import run_step3_vz_correction

        events = load_step_arrays(session.output_dir / "step2", "step2")
        result = run_step3_vz_correction(events, config, session.output_dir / "step3")
        del events, result
        gc.collect()
        session.refresh_completed_steps()
        metrics = session.get_step_metrics("step3")
        text = f"Vz correction complete.\n{_format_metrics(metrics)}"

        plot_dir = session.output_dir / "step3" / "plots"
        plot_images = _collect_plot_images(plot_dir, session.output_dir)
        if plot_images:
            return {"text": text, "images": plot_images}
        return text

    except Exception as e:
        return f"Error in Vz correction: {e}\n{traceback.format_exc()}"


def tool_run_glauber_fit(args: dict, session: Session) -> str:
    if "step3" not in session.completed_steps:
        return "Error: step3 (Vz correction) must be complete first."

    method = args.get("method", "grid_search")
    fit_range = args.get("fit_range")
    plot_range = args.get("plot_range")

    # Build config with overrides
    config = {**session.config}
    config["glauber"] = dict(config["glauber"])
    config["glauber"]["method"] = method
    config.setdefault("agent", {})["non_interactive"] = True
    config["agent"]["cancel_flag"] = session.cancel_flag
    if fit_range:
        config["glauber"]["nbd_fit_range"] = fit_range
    if plot_range:
        config["glauber"]["plot_range"] = plot_range

    # Method-specific overrides
    if method == "grid_search":
        gs = dict(config["glauber"].get("grid_search", {}))
        for k in ["npp", "k", "x", "eff"]:
            key = f"{k}_range"
            if args.get(key):
                gs[k] = args[key]
        if args.get("n_grid"):
            gs["n_grid"] = args["n_grid"]
        if args.get("n_refine") is not None:
            gs["n_refine"] = args["n_refine"]
        config["glauber"]["grid_search"] = gs

    elif method == "mcmc":
        mcmc = dict(config["glauber"].get("mcmc", {}))
        for k in ["npp", "k", "x", "eff"]:
            prior_key = f"prior_{k}"
            if args.get(prior_key):
                mcmc[prior_key] = args[prior_key]
        if args.get("n_walkers"):
            mcmc["n_walkers"] = args["n_walkers"]
        if args.get("n_steps"):
            mcmc["n_steps"] = args["n_steps"]
        config["glauber"]["mcmc"] = mcmc

    try:
        from src.io.result_writer import load_step_arrays
        from src.pipeline.step4_glauber_fit import run_step4

        events = load_step_arrays(session.output_dir / "step3", "step3")
        result = run_step4(events, config, session.output_dir / "step4")

        # QA plots
        plot_dir4 = session.output_dir / "step4" / "plots"
        new_plots4 = []
        plot_warn4 = []
        try:
            from src.qa.plots import (plot_step4_fit, plot_step4_corner,
                                      plot_step4_walker_traces)
            p = plot_step4_fit(
                result.get("display_counts", result["data_counts"]),
                result.get("display_model", result["model_counts"]),
                result.get("display_centers", result["bin_centers"]),
                result["best_params"],
                result["metrics"]["chi2_ndf"],
                plot_dir4,
                fit_range=result.get("fit_range"),
            )
            if p:
                new_plots4 += [str(x.relative_to(session.output_dir)) for x in (p if isinstance(p, list) else [p])]
            if "flat_chain" in result:
                p = plot_step4_corner(result["flat_chain"], plot_dir4)
                if p:
                    new_plots4 += [str(x.relative_to(session.output_dir)) for x in (p if isinstance(p, list) else [p])]
            if "chain" in result:
                n_burnin = config["glauber"]["mcmc"].get("n_burnin", 0)
                p = plot_step4_walker_traces(result["chain"], plot_dir4, n_burnin=n_burnin)
                if p:
                    new_plots4 += [str(x.relative_to(session.output_dir)) for x in (p if isinstance(p, list) else [p])]
        except Exception as pe:
            plot_warn4.append(f"Plot generation warning: {pe}")

        del events, result
        gc.collect()
        session.refresh_completed_steps()
        metrics = session.get_step_metrics("step4")
        lines = [f"Glauber fit ({method}) complete.", _format_metrics(metrics)]
        lines.extend(plot_warn4)
        if new_plots4:
            lines.append(f"\nGenerated plots: {', '.join(Path(p).name for p in new_plots4)}")
        text = "\n".join(lines)

        plot_images = _collect_plot_images(plot_dir4, session.output_dir,
                                           only=new_plots4 if new_plots4 else None)
        if plot_images:
            return {"text": text, "images": plot_images}
        return text

    except Exception as e:
        if "Cancelled by user" in str(e):
            return "Glauber fit cancelled by user."
        return f"Error in Glauber fit: {e}\n{traceback.format_exc()}"


def tool_run_centrality(args: dict, session: Session) -> str:
    if "step4" not in session.completed_steps:
        return "Error: step4 (Glauber fit) must be complete first."

    config = session.config
    if args.get("data_fraction_pct") or args.get("bin_edges_pct"):
        config = {**config}
        config["centrality"] = dict(config.get("centrality", {}))
        if args.get("data_fraction_pct"):
            config["centrality"]["data_fraction_pct"] = args["data_fraction_pct"]
        if args.get("bin_edges_pct"):
            config["centrality"]["bin_edges_pct"] = args["bin_edges_pct"]

    try:
        from src.io.result_writer import load_step_arrays, load_yaml
        from src.pipeline.step5_centrality import run_step5

        events = load_step_arrays(session.output_dir / "step3", "step3")
        glauber_table = dict(np.load(session.output_dir / "step4" / "glauber_table.npz"))
        best_params = load_yaml(session.output_dir / "step4", "best_fit_params")
        result = run_step5(events, glauber_table, best_params, config,
                           session.output_dir / "step5")

        new_plots5 = []
        plot_warn5 = []
        try:
            from src.qa.plots import plot_step5_centrality, plot_step5_trigger_eff
            rm_data = events.get("refmult_corr", events["refmult"])
            plot_dir5 = session.output_dir / "step5" / "plots"
            shared_xlim = [0, int(np.max(rm_data)) + 10]
            glauber_fit_range = config.get("glauber", {}).get("fit_range", [30, 500])
            p = plot_step5_centrality(
                rm_data, result["mc_counts"], result["mc_centers"],
                result["centrality_table"], plot_dir5, xlim=shared_xlim,
                fit_range=glauber_fit_range
            )
            if p:
                new_plots5 += [str(x.relative_to(session.output_dir)) for x in (p if isinstance(p, list) else [p])]
            p = plot_step5_trigger_eff(result["trigger_eff"], plot_dir5, xlim=shared_xlim)
            if p:
                new_plots5 += [str(x.relative_to(session.output_dir)) for x in (p if isinstance(p, list) else [p])]
        except Exception as pe:
            plot_warn5.append(f"Plot generation warning: {pe}")

        cent_table = result["centrality_table"]

        del events, glauber_table, best_params, result
        gc.collect()
        session.refresh_completed_steps()
        metrics = session.get_step_metrics("step5")
        lines = ["Centrality definition complete.\n"]
        # Formatted table
        lines.append(f"{'Cent':>8}  {'RefMult':>10}  {'Data%':>6}  {'Cum%':>6}  {'Src':>4}  {'Npart':>8}  {'Ncoll':>8}")
        lines.append("-" * 65)
        cum_pct = 0.0
        for r in cent_table:
            cum_pct += r["data_fraction_pct"]
            lines.append(
                f"{r['centrality']:>8}  "
                f"{r['refmult_low']:>3}-{r['refmult_high']:<4}   "
                f"{r['data_fraction_pct']:>5.1f}  "
                f"{cum_pct:>5.1f}%  "
                f"{r['source']:>4}  "
                f"{r['npart_mean']:>7.1f}  "
                f"{r['ncoll_mean']:>7.1f}"
            )
        lines.append("")
        # Key metrics
        lines.append(f"Npart(0-5%) = {metrics.get('npart_0_5pct', 'N/A')}")
        lines.append(f"Ncoll(0-5%) = {metrics.get('ncoll_0_5pct', 'N/A')}")
        lines.append(f"Trigger eff fit: {'OK' if metrics.get('trigger_eff_fit_success') else 'FAILED'}")
        if metrics.get('trigger_eff_chi2_ndf'):
            lines.append(f"Trigger eff chi2/ndf = {metrics['trigger_eff_chi2_ndf']:.2f}")
        lines.extend(plot_warn5)
        if new_plots5:
            lines.append(f"\nGenerated plots: {', '.join(Path(p).name for p in new_plots5)}")
        text = "\n".join(lines)

        plot_images = _collect_plot_images(plot_dir5, session.output_dir,
                                           only=new_plots5 if new_plots5 else None)
        if plot_images:
            return {"text": text, "images": plot_images}
        return text

    except Exception as e:
        return f"Error in centrality definition: {e}\n{traceback.format_exc()}"


def tool_get_step_metrics(args: dict, session: Session) -> str:
    step = args["step"]
    if step not in STEP_ORDER:
        return f"Error: unknown step '{step}'."
    metrics = session.get_step_metrics(step)
    if not metrics:
        return f"No metrics found for {step}. Step may not be complete."
    return _format_metrics(metrics)


def tool_list_plots(args: dict, session: Session) -> str:
    step = args.get("step")
    if step:
        plot_dir = session.output_dir / step / "plots"
    else:
        plot_dir = session.output_dir
    if not plot_dir.exists():
        return f"No plots directory found at {plot_dir}"
    pngs = sorted(plot_dir.rglob("*.png"))
    if not pngs:
        return "No PNG plots found."
    lines = [f"Plots in {plot_dir}:"]
    for p in pngs:
        try:
            rel = p.relative_to(session.output_dir)
        except ValueError:
            rel = p
        lines.append(f"  {rel}")
    return "\n".join(lines)


def tool_view_plot(args: dict, session: Session) -> dict:
    path_str = args["path"]
    path = Path(path_str)
    if not path.is_absolute():
        path = session.output_dir / path
    if not path.exists():
        return {"error": f"Plot not found: {path}"}
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode()
    return {"mime_type": "image/png", "data": b64, "path": str(path)}


def tool_get_config(args: dict, session: Session) -> str:
    section = args.get("section")
    if section:
        parts = section.split(".")
        obj = session.config
        for p in parts:
            if isinstance(obj, dict) and p in obj:
                obj = obj[p]
            else:
                return f"Config section '{section}' not found."
        return yaml.dump(obj, default_flow_style=False)
    return yaml.dump(session.config, default_flow_style=False)


def tool_update_config(args: dict, session: Session) -> str:
    key = args["key"]
    value = args["value"]
    try:
        value = json.loads(value) if isinstance(value, str) else value
    except (json.JSONDecodeError, TypeError):
        pass
    parts = key.split(".")
    obj = session.config
    for p in parts[:-1]:
        if isinstance(obj, dict) and p in obj:
            obj = obj[p]
        else:
            return f"Config key '{key}' not found."
    old_val = obj.get(parts[-1], "<not set>")
    obj[parts[-1]] = value
    return f"Updated config: {key} = {value} (was: {old_val}). In-memory only."


def tool_read_centrality_table(args: dict, session: Session) -> str:
    # Check both step4 and step5 locations
    for step_dir in ["step5", "step4"]:
        path = session.output_dir / step_dir / "centrality_table.yaml"
        if path.exists():
            with open(path) as f:
                table = yaml.safe_load(f)
            break
    else:
        return "Centrality table not found. Run centrality step first."
    if not table:
        return "Centrality table is empty."
    lines = [f"{'Centrality':>10}  {'RefMult':>12}  {'Npart':>10}  {'Ncoll':>10}"]
    lines.append("-" * 50)
    for row in table:
        lines.append(
            f"{row['centrality']:>10}  "
            f"{row['refmult_low']:>4}-{row['refmult_high']:<5}  "
            f"{row['npart_mean']:>6.1f}+/-{row['npart_err']:<4.1f}  "
            f"{row['ncoll_mean']:>6.1f}+/-{row['ncoll_err']:<4.1f}"
        )
    return "\n".join(lines)


def tool_compare_with_reference(args: dict, session: Session) -> str:
    for step_dir in ["step4", "step3"]:
        params_path = session.output_dir / step_dir / "best_fit_params.yaml"
        if params_path.exists():
            with open(params_path) as f:
                best = yaml.safe_load(f)
            break
    else:
        return "No best-fit parameters found. Run Glauber fit first."
    bes1 = session.config.get("bes1_reference", {})
    if not any(v is not None for v in bes1.values()):
        return "No BES-I reference values configured for this energy."
    lines = [f"Comparison: current fit vs BES-I @ {session.energy_gev} GeV",
             f"{'Param':>6}  {'Current':>10}  {'BES-I':>10}  {'Delta':>10}"]
    lines.append("-" * 45)
    for k in ["npp", "k", "x", "eff"]:
        cur = best.get(k)
        ref = bes1.get(k)
        if cur is not None and ref is not None:
            lines.append(f"{k:>6}  {cur:>10.4f}  {ref:>10.4f}  {cur-ref:>+10.4f}")
        elif cur is not None:
            lines.append(f"{k:>6}  {cur:>10.4f}  {'N/A':>10}")
    return "\n".join(lines)


def tool_list_data_files(args: dict, session: Session) -> str:
    """Search data/ and configured input paths for available data files."""
    import os
    project_root = Path(__file__).parent.parent.parent  # agent/
    search_dirs = []

    # Always include the canonical data/ folder
    data_dir = project_root / "data"
    if data_dir.exists():
        search_dirs.append(data_dir)

    # Also include the directory of the configured input_file (if set)
    input_file = session.config.get("input_file")
    if input_file:
        p = Path(input_file)
        if not p.is_absolute():
            p = project_root / p
        if p.parent.exists() and p.parent not in search_dirs:
            search_dirs.append(p.parent)

    # Optional: user-specified additional path
    extra = args.get("path")
    if extra:
        ep = Path(extra)
        if not ep.is_absolute():
            ep = project_root / ep
        if ep.exists():
            search_dirs.append(ep)

    extensions = {".root", ".txt", ".csv", ".npz", ".h5", ".hdf5"}
    found = []
    for d in search_dirs:
        for entry in sorted(d.rglob("*")):
            if entry.is_file() and entry.suffix.lower() in extensions:
                size = entry.stat().st_size
                mtime = entry.stat().st_mtime
                import datetime
                ts = datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
                # Human-readable size
                if size >= 1_073_741_824:
                    sz = f"{size/1_073_741_824:.1f} GB"
                elif size >= 1_048_576:
                    sz = f"{size/1_048_576:.1f} MB"
                elif size >= 1024:
                    sz = f"{size/1024:.1f} KB"
                else:
                    sz = f"{size} B"
                try:
                    rel = entry.relative_to(project_root)
                except ValueError:
                    rel = entry
                found.append((str(rel), sz, ts))

    if not found:
        dirs_str = ", ".join(str(d) for d in search_dirs)
        return (
            f"No data files found in: {dirs_str}\n"
            f"Supported extensions: {', '.join(sorted(extensions))}\n"
            f"Place input files in data/ or set input_file in config."
        )

    lines = [f"Data files found ({len(found)} total):"]
    lines.append(f"{'File':<55}  {'Size':>8}  {'Modified'}")
    lines.append("-" * 80)
    for rel, sz, ts in found:
        lines.append(f"{str(rel):<55}  {sz:>8}  {ts}")

    # Flag the configured input_file
    if input_file:
        lines.append(f"\nConfigured input_file: {input_file}")
        exists = (project_root / input_file).exists() if not Path(input_file).is_absolute() \
                 else Path(input_file).exists()
        lines.append("  Status: " + ("FOUND" if exists else "NOT FOUND — update config.input_file"))

    return "\n".join(lines)


def tool_update_notes(args: dict, session: Session) -> str:
    content = args.get("content", "").strip()
    if not content:
        return "Error: content is empty."
    session.save_notes(content)
    return f"Notes saved to {session.notes_path} ({len(content)} chars)."


def tool_query_knowledge_base(args: dict, session: Session):
    """Search the KB for prior analysis slides and user notes."""
    try:
        from kb.query import query_kb, format_results_for_display
    except ImportError:
        return "KB not available (kb package not installed or not embedded yet)."

    query = args.get("query", "")
    if not query:
        return "Error: query is required."

    energy = args.get("energy") or session.energy
    include_general = args.get("include_general", False)
    include_other_energies = args.get("include_other_energies", False)

    results = query_kb(
        query, energy=energy,
        include_general=include_general,
        include_other_energies=include_other_energies,
        top_k=2,
    )

    # If no results with energy filter, auto-retry with broader scope
    if not results and not include_other_energies:
        results = query_kb(
            query, energy=energy,
            include_general=True,
            include_other_energies=True,
            top_k=2,
        )

    # If still no results, try without distance threshold and flag as weak matches
    weak_match = False
    if not results:
        results = query_kb(
            query, energy=None,
            include_general=True,
            include_other_energies=True,
            top_k=2,
            max_distance=None,
        )
        weak_match = bool(results)

    if not results:
        return {"text": "No relevant results found in KB.", "kb_references": []}

    formatted = format_results_for_display(results)

    # Build text summary for the agent
    if weak_match:
        lines = [f"No strong matches. Found {len(formatted)} weak matches (showing anyway):"]
    else:
        lines = [f"Found {len(formatted)} KB results (slide images are auto-displayed in the user's chat):"]
    for i, r in enumerate(formatted):
        lines.append(f"\n[{i + 1}] {r['source_label']} (score={r['score']:.3f})")
        lines.append(r["text_preview"])
    lines.append("\nNote: Slide images are automatically shown to the user as collapsible reference cards. "
                 "Do NOT use view_plot for KB images. "
                 "To show a specific page inline, use view_kb_image(path='kb/images/{stem}_p{N}.png'). "
                 "To browse ALL pages of a document, use list_kb_pages(pdf_stem='...').")

    return {
        "text": "\n".join(lines),
        "kb_references": formatted,
    }


def tool_view_kb_image(args: dict, session: Session):
    """View a KB slide image inline (same format as view_plot)."""
    image_path = args.get("path", "")
    if not image_path:
        return "Error: path is required."

    p = Path(image_path)
    if not p.exists():
        # Try under kb/images/
        p = Path("kb/images") / Path(image_path).name
    if not p.exists():
        return f"Error: KB image not found: {image_path}"

    import base64
    data = base64.b64encode(p.read_bytes()).decode()
    return {"data": data, "mime_type": "image/png", "path": str(p)}


def tool_list_kb_pages(args: dict, session: Session) -> str:
    """List all pages of a KB document, with extracted text snippets."""
    pdf_stem = args.get("pdf_stem", "")
    if not pdf_stem:
        return "Error: pdf_stem is required."

    # Try to find the extracted JSON
    extracted_path = Path("kb/extracted") / f"{pdf_stem}.json"
    if not extracted_path.exists():
        # Try fuzzy match
        candidates = list(Path("kb/extracted").glob(f"*{pdf_stem}*"))
        if candidates:
            extracted_path = candidates[0]
            pdf_stem = extracted_path.stem
        else:
            return f"Error: no extracted data for '{pdf_stem}'. Use query_knowledge_base to find PDFs first."

    with open(extracted_path) as f:
        chunks = json.load(f)

    page_chunks = [c for c in chunks if c.get("granularity") == "page"]
    doc_chunk = next((c for c in chunks if c.get("granularity") == "document"), None)

    lines = [f"Document: {page_chunks[0]['pdf'] if page_chunks else pdf_stem}",
             f"Total pages: {len(page_chunks)}",
             ""]

    if doc_chunk:
        lines.append(f"Summary: {doc_chunk['text'][:200]}...")
        lines.append("")

    lines.append("Pages:")
    for c in page_chunks:
        snippet = c["text"][:80].replace("\n", " ") if c.get("text") else "(no text)"
        step_tag = f" [{c['step']}]" if c.get("step") else ""
        lines.append(f"  p{c['page']}{step_tag}: {snippet}...")
        lines.append(f"    image: kb/images/{pdf_stem}_p{c['page']}.png")

    lines.append(f"\nTo view any page: use view_kb_image with path 'kb/images/{pdf_stem}_p{{N}}.png'")
    return "\n".join(lines)


def tool_save_to_knowledge_base(args: dict, session: Session) -> str:
    """Save a user note to the KB."""
    try:
        from kb.embed import add_user_chunk
    except ImportError:
        return "KB not available (kb package not installed or not embedded yet)."

    text = args.get("text", "").strip()
    if not text:
        return "Error: text is required."

    tags = args.get("tags", [])
    if isinstance(tags, str):
        tags = [tags]

    try:
        chunk_id = add_user_chunk(
            text, tags=tags, energy=session.energy,
        )
        return f"Saved to KB as {chunk_id}."
    except Exception as e:
        return f"Error saving to KB: {e}"


def tool_request_code_change(args: dict, session: Session) -> str:
    from .coder_pipeline import run_coder_pipeline
    description = args["description"]
    context_files = args.get("context_files", [])
    if isinstance(context_files, str):
        context_files = [context_files]
    try:
        result = run_coder_pipeline(
            description=description,
            context_files=context_files,
            session=session,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return f"Coder pipeline error: {e}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_metrics(metrics: dict) -> str:
    if not metrics:
        return "(no metrics)"
    lines = []
    for k, v in metrics.items():
        if isinstance(v, list) and len(v) > 5:
            lines.append(f"  {k}: [{len(v)} items]")
        elif isinstance(v, dict):
            lines.append(f"  {k}:")
            for k2, v2 in v.items():
                lines.append(f"    {k2}: {v2}")
        else:
            lines.append(f"  {k}: {v}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Gemini tool declarations
# ---------------------------------------------------------------------------

TOOL_DECLARATIONS = [
    {
        "name": "list_available_methods",
        "description": (
            "List all analysis methods available for each step. "
            "Call this when the user asks what options exist, or to orient yourself "
            "on what tools are available before recommending an approach."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "step": {
                    "type": "string",
                    "description": "Filter to one analysis step (optional). "
                                   "E.g. 'pileup', 'lumi_correction', 'glauber_fit'.",
                },
            },
        },
    },
    {
        "name": "get_pipeline_status",
        "description": "Get current analysis status: which steps are complete, which are pending.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "run_pileup",
        "description": (
            "Run pileup rejection (step 1) with a chosen method. "
            "HARD CUT: rejected events are removed from arrays entirely (not recoverable). "
            "Steps 2–5 all operate on the surviving events only. "
            "All pileup parameters are passed directly here — do NOT use update_config for pileup. "
            "Available methods: 'sigma_clip' (default) or 'image_seg'. "
            "For image_seg, uses SAM2 backend (requires sam2 checkpoint). "
            "BEFORE running either method: show the user the current Vz bin edges "
            "(default [-145,-87,-29,29,87,145]) and ask if they want to change them. "
            "Both methods use the same vz_bin_edges parameter. "
            "For sigma_clip only: nsigma_upper, nsigma_lower, poly_degree, tof_fit_ranges. "
            "For image_seg only: sam2_contour_color, sam2_checkpoint, sam2_mask_threshold "
            "(default 0.0; lower = looser boundary keeping more events, higher = tighter). "
            "IMPORTANT for sigma_clip tof_fit_ranges: pass a flat [min,max] pair to apply "
            "the same range to all Vz bins (broadcast automatically). "
            "Example: tof_fit_ranges=[0,300] → applied to all Vz bins. "
            "Plot axis ranges: set pileup.plot_xlim and pileup.plot_ylim via update_config."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "method": {
                    "type": "string",
                    "description": "Pileup method: 'sigma_clip' or 'image_seg'.",
                    "enum": ["sigma_clip", "image_seg"],
                },
                "backend": {
                    "type": "string",
                    "description": "For image_seg only: 'sam2' (default).",
                    "enum": ["sam2"],
                },
                "sam2_checkpoint": {
                    "type": "string",
                    "description": (
                        "For image_seg + sam2 backend only: absolute path to the SAM2 "
                        "model checkpoint file. Default: checkpoints/sam2_hiera_tiny.pt "
                        "in the project root. Falls back to pileup.sam2_checkpoint in config. "
                        "If not set anywhere, the tool will return an error with instructions. "
                        "Do NOT ask the user for this path — just call the tool and let it "
                        "use the default or report the error."
                    ),
                },
                "sam2_contour_color": {
                    "type": "string",
                    "description": (
                        "For image_seg + sam2 backend only: color of the contour line "
                        "drawn on the QA overlay plot. Any matplotlib color name or hex "
                        "code (e.g. 'red', 'cyan', 'lime', '#FF4500'). Default: 'red'."
                    ),
                },
                "tof_fit_ranges": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": (
                        "[sigma_clip only] TOFMatch fitting range(s). Pass a flat [min, max] pair to use "
                        "the same range for ALL Vz bins (e.g. [0, 300]). "
                        "The tool automatically broadcasts it to each Vz bin. "
                        "Default from config: [[10,260],[10,300],[10,300],[10,300],[10,260]]."
                    ),
                },
                "vz_bin_edges": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": (
                        "Vz bin boundaries in cm. N+1 values for N bins. "
                        "Used by both sigma_clip and image_seg. "
                        "Default: [-145,-87,-29,29,87,145] (5 bins). "
                        "Example: [-145,-86,-26,26,86,145]."
                    ),
                },
                "nsigma_upper": {
                    "type": "number",
                    "description": "[sigma_clip only] Upper cut: mu + nsigma_upper * sigma (default 3.5).",
                },
                "nsigma_lower": {
                    "type": "number",
                    "description": "[sigma_clip only] Lower cut: mu - nsigma_lower * sigma (default 3.0).",
                },
                "poly_degree": {
                    "type": "integer",
                    "description": (
                        "[sigma_clip only] Degree of polynomial for mode/upper/lower bound fitting "
                        "(default 4). Typical range 2–6."
                    ),
                },
                "sam2_mask_threshold": {
                    "type": "number",
                    "description": (
                        "[image_seg only] SAM2 mask binarization threshold (default 0.0). "
                        "Lower values (e.g. -1.0) make the mask larger (looser boundary, keeps more events). "
                        "Higher values (e.g. 1.0) make the mask smaller (tighter boundary, cuts more events). "
                        "Start at 0.0; adjust if the contour is too tight or too loose on the overlay plot."
                    ),
                },
            },
            "required": ["method"],
        },
    },
    {
        "name": "check_lumi_dependence",
        "description": (
            "Profile <RefMult> vs BBC/ZDC rate and fit linear slope. "
            "Reads from the active step1 output (step1_sigma_clip.npz or "
            "step1_image_seg.npz, whichever was run most recently). "
            "Does NOT apply any correction or modify data. "
            "Call this BEFORE deciding whether lumi correction is needed. "
            "Returns slope, variation, and significance for each rate. "
            "Already applies RefMult > refmult_cut filter (default 20). "
            "Configurable options (all via update_config, NO code change needed): "
            "lumi_correction.refmult_cut (default 20), "
            "lumi_correction.min_rate (default 0, set to 1 to exclude rate=0 events), "
            "lumi_correction.rate_percentile_range (default [1,99], controls data binning range "
            "by percentile — use [0.01,99.99] for wider range or [0,100] for full range), "
            "lumi_correction.plot_xlim / plot_ylim (shared default for both BBC and ZDC), "
            "lumi_correction.bbc_plot_xlim (e.g. [0,12000], BBC-specific x-axis range), "
            "lumi_correction.bbc_plot_ylim (e.g. [0,100], BBC-specific y-axis range), "
            "lumi_correction.zdc_plot_xlim (e.g. [0,400], ZDC-specific x-axis range), "
            "lumi_correction.zdc_plot_ylim (e.g. [0,100], ZDC-specific y-axis range). "
            "Per-rate keys override shared plot_xlim/plot_ylim. "
            "These keys may not appear in get_config until set — use update_config to create them."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "apply_lumi_correction",
        "description": (
            "Apply luminosity correction. Reads from the active step1 output "
            "(step1_sigma_clip.npz or step1_image_seg.npz). Saves to step2/step2.npz. "
            "Call only after check_lumi_dependence and user decision. Specify which rates to correct. "
            "Produces weight_bbc and weight_zdc (RefMult-scaling weights). "
            "These are baked into refmult_lumi via stochastic rounding: "
            "refmult_lumi = round(refmult × weight_bbc × weight_zdc). "
            "The weights are NOT carried forward as event weights — their effect "
            "is already inside refmult_lumi (and later refmult_corr)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "apply_bbc": {
                    "type": "boolean",
                    "description": "Apply BBC rate correction.",
                },
                "apply_zdc": {
                    "type": "boolean",
                    "description": "Apply ZDC rate correction.",
                },
            },
            "required": ["apply_bbc", "apply_zdc"],
        },
    },
    {
        "name": "run_vz_correction",
        "description": (
            "Run Vz correction (erf-edge fitting + h-ratio scaling + bin-by-bin reweighting). "
            "Optionally override fit_range and vz_bin_width. "
            "Produces two weights: "
            "(1) weight_vz1 = h(Vz=0)/h(Vz_bin), a RefMult-scaling weight baked into "
            "refmult_corr via stochastic rounding (NOT carried as event weight). "
            "(2) weight_vz2 = H0(r)/H_bin(r), a pure event weight that corrects "
            "residual shape differences. weight_vz2 is the ONLY prior weight used "
            "in step 4 (Glauber fit) and step 5 (centrality). "
            "Plot axis ranges: set vz_correction.plot_xlim and vz_correction.plot_ylim via update_config."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "fit_range": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "RefMult range for erf-edge fit, e.g. [200, 300].",
                },
                "vz_bin_width": {
                    "type": "number",
                    "description": "Vz bin width in cm (default 10).",
                },
            },
        },
    },
    {
        "name": "run_glauber_fit",
        "description": (
            "Fit RefMult distribution with Glauber MC model. "
            "Method: 'grid_search' (fast, no uncertainties) or 'mcmc' (posteriors). "
            "Always specify fit_range based on the RefMult distribution shape. "
            "For grid_search: specify npp_range, k_range, x_range, eff_range as [min, max]. "
            "For mcmc: specify prior_npp, prior_k, prior_x, prior_eff as [min, max]. "
            "Plot axis ranges: set glauber.plot_xlim and glauber.plot_ylim via update_config. "
            "Model: N_i=(1-x)*Npart/2+x*Ncoll, n~NBD(npp*N, k*N), "
            "p_det=0.98*(1-n*eff/540), RefMult~Binom(n,p_det). "
            "MC is normalized to data within fit_range for comparison plots. "
            "Data histogram uses refmult_corr (has weight_bbc, weight_zdc, weight_vz1 "
            "baked in) with weight_vz2 as histogram weights. No new weights produced."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "method": {
                    "type": "string",
                    "description": "Fitting method: 'grid_search' or 'mcmc'.",
                    "enum": ["grid_search", "mcmc"],
                },
                "fit_range": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "RefMult range for chi2 fitting, e.g. [50, 350].",
                },
                "plot_range": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "RefMult range for display plots, e.g. [0, 350]. Defaults to [0, fit_range upper]. Shows full data with fit range marked by vertical lines.",
                },
                "npp_range": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Range for npp [min, max]. Mean multiplicity per participant pair; controls overall RefMult scale. Typical: 0.8-2.0.",
                },
                "k_range": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Range for k [min, max]. NBD dispersion per NN collision; controls distribution width. Smaller k = wider tail. Typical: 1-5.",
                },
                "x_range": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Range for x [min, max]. Hard/soft mixing: x=0 pure Npart/2, x=1 pure Ncoll. Typical: 0.1-0.2.",
                },
                "eff_range": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Range for eff [min, max]. Multiplicity-dependent efficiency SLOPE (NOT trigger eff). p_det=0.98*(1-n*eff/540). eff=0 means flat 98% detection. Typical: 0.02-0.05.",
                },
                "n_grid": {
                    "type": "integer",
                    "description": "Grid steps per parameter (grid_search only).",
                },
                "n_refine": {
                    "type": "integer",
                    "description": "Number of refinement rounds after coarse grid (default 1). Each round zooms ±1 coarse step around the best point.",
                },
                "n_walkers": {
                    "type": "integer",
                    "description": "Number of MCMC walkers (mcmc only, default 64).",
                },
                "n_steps": {
                    "type": "integer",
                    "description": "Number of MCMC steps (mcmc only, default 4000).",
                },
            },
            "required": ["method"],
        },
    },
    {
        "name": "run_centrality",
        "description": (
            "Define centrality bins using hybrid data+MC method. "
            "Requires completed Glauber fit. "
            "data_fraction_pct controls the boundary between data-driven (central) "
            "and MC-driven (peripheral) region. "
            "Produces weight_trigger: MC/data ratio fitted with rational function, "
            "applied as per-event weight for peripheral events (RefMult below the "
            "data_fraction_pct crossover). Central events get weight=1. "
            "Final weight_total = weight_vz2 × weight_trigger (only pure event "
            "weights; weight_bbc/zdc/vz1 are already in refmult_corr)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "data_fraction_pct": {
                    "type": "number",
                    "description": "Percentile boundary: 0–X% from data, X–80% from MC. Default 20.",
                },
                "bin_edges_pct": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Centrality bin edges in %, e.g. [0,5,10,...,80].",
                },
            },
        },
    },
    {
        "name": "get_step_metrics",
        "description": "Read cached metrics/metadata for a completed step from disk.",
        "parameters": {
            "type": "object",
            "properties": {
                "step": {
                    "type": "string",
                    "enum": ["step1", "step2", "step3", "step4", "step5"],
                },
            },
            "required": ["step"],
        },
    },
    {
        "name": "list_plots",
        "description": "List available QA plot PNG files for a given step.",
        "parameters": {
            "type": "object",
            "properties": {
                "step": {
                    "type": "string",
                    "description": "Step name (e.g. 'step1', 'step2', 'step4').",
                },
            },
        },
    },
    {
        "name": "view_plot",
        "description": "View a QA plot image inline. Path relative to output directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to PNG file (relative to output dir or absolute).",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "get_config",
        "description": "Read pipeline configuration. Use dot notation for sections, e.g. 'glauber.mcmc'. "
            "NOTE: not all supported keys are shown — some (like plot_xlim, plot_ylim) only appear after being set via update_config. "
            "Check tool descriptions for the full list of configurable options per step.",
        "parameters": {
            "type": "object",
            "properties": {
                "section": {"type": "string", "description": "Config section (optional)."},
            },
        },
    },
    {
        "name": "update_config",
        "description": "Update a config value in memory (not saved to disk). Dot notation for keys.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Config key in dot notation."},
                "value": {"description": "New value. Pass strings, numbers, booleans, or arrays directly."},
            },
            "required": ["key", "value"],
        },
    },
    {
        "name": "read_centrality_table",
        "description": "Load and display the centrality bin table (RefMult cuts, Npart, Ncoll).",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "compare_with_reference",
        "description": "Compare current Glauber fit parameters with BES-I reference values.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "list_data_files",
        "description": (
            "Search for available input data files in the data/ directory and configured input paths. "
            "Call this to discover what ROOT or text files are available before starting analysis. "
            "Shows file path, size, and modification time. "
            "Also reports whether the configured input_file exists."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Optional additional directory path to search (relative to project root or absolute).",
                },
            },
        },
    },
    {
        "name": "update_notes",
        "description": (
            "Write persistent notes to disk. Injected into system prompt each session. "
            "Overwrite the full content each time — include all prior notes plus additions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Full notes in markdown bullet form."},
            },
            "required": ["content"],
        },
    },
    {
        "name": "query_knowledge_base",
        "description": (
            "Search the knowledge base of prior centrality analysis slides and notes. "
            "Returns relevant excerpts from PDF slides (with page images) and user-saved notes. "
            "Use this to find precedent, reference values, or methods from prior analyses. "
            "Results are scoped to the current energy by default. "
            "Slide images are AUTO-DISPLAYED to the user as collapsible reference cards — "
            "do NOT call view_plot to show them. Use view_kb_image to show a slide inline."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query (e.g. 'pileup rejection method for 7.7 GeV').",
                },
                "energy": {
                    "type": "string",
                    "description": "Energy label to filter by (default: current session energy).",
                },
                "include_general": {
                    "type": "boolean",
                    "description": "Include general-study PDFs with no energy tag (default false).",
                },
                "include_other_energies": {
                    "type": "boolean",
                    "description": "Include results from other energies (default false).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "view_kb_image",
        "description": (
            "Display a KB slide image inline in the chat. Use this when the user "
            "asks to see a specific slide from the knowledge base. "
            "Path pattern: 'kb/images/{pdf_stem}_p{page_number}.png'. "
            "Example: 'kb/images/ZuowenLiu_Centrality_7p7GeV_20230718_p6.png'. "
            "To show multiple pages, call this tool multiple times with different page numbers."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to KB slide image: kb/images/{pdf_stem}_p{N}.png",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "list_kb_pages",
        "description": (
            "List all pages of a KB document with text snippets and image paths. "
            "Use this to browse a full PDF document from the knowledge base — "
            "shows every page with a text preview and the image path for view_kb_image. "
            "Use after query_knowledge_base finds a relevant PDF, to see all its pages."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pdf_stem": {
                    "type": "string",
                    "description": (
                        "PDF filename without extension (e.g. 'HoSanKo_Isobar_RefMult3_Centrality'). "
                        "Supports partial match."
                    ),
                },
            },
            "required": ["pdf_stem"],
        },
    },
    {
        "name": "save_to_knowledge_base",
        "description": (
            "Save a finding or note to the knowledge base for future retrieval. "
            "Use this to record important results, decisions, or observations "
            "that should be searchable in future sessions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text content to save.",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional tags for categorization (e.g. ['pileup', 'decision']).",
                },
            },
            "required": ["text"],
        },
    },
    {
        "name": "request_code_change",
        "description": (
            "Request a code change via the 4-stage coder pipeline "
            "(Planner -> Coder -> Reviewer -> Tester). "
            "Use this to add new analysis methods, new tools, or modify existing ones. "
            "Changes are auto-applied if all gates pass."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "description": {"type": "string", "description": "Description of the change needed."},
                "context_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "File paths to provide as context.",
                },
            },
            "required": ["description"],
        },
    },
]


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

_TOOL_MAP = {
    "list_available_methods": tool_list_available_methods,
    "list_data_files": tool_list_data_files,
    "get_pipeline_status": tool_get_pipeline_status,
    "run_pileup": tool_run_pileup,
    "check_lumi_dependence": tool_check_lumi_dependence,
    "apply_lumi_correction": tool_apply_lumi_correction,
    "run_vz_correction": tool_run_vz_correction,
    "run_glauber_fit": tool_run_glauber_fit,
    "run_centrality": tool_run_centrality,
    "get_step_metrics": tool_get_step_metrics,
    "list_plots": tool_list_plots,
    "view_plot": tool_view_plot,
    "get_config": tool_get_config,
    "update_config": tool_update_config,
    "read_centrality_table": tool_read_centrality_table,
    "compare_with_reference": tool_compare_with_reference,
    "update_notes": tool_update_notes,
    "query_knowledge_base": tool_query_knowledge_base,
    "view_kb_image": tool_view_kb_image,
    "list_kb_pages": tool_list_kb_pages,
    "save_to_knowledge_base": tool_save_to_knowledge_base,
    "request_code_change": tool_request_code_change,
}




def dispatch_tool(name: str, args: dict, session: Session):
    fn = _TOOL_MAP.get(name)
    if fn is None:
        return f"Error: unknown tool '{name}'."
    return fn(args, session)
