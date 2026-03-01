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
                "Image segmentation of the 2D RefMult vs TOFMatch histogram. "
                "Two backends: 'claude' (Claude vision model identifies the pileup band) "
                "or 'sam2' (Meta SAM2 model; requires sam2 checkpoint). "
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
            # Broadcast: if user passes a single [lo, hi] pair, expand to one per Vz bin
            vz_edges = config["pileup"]["vz_bin_edges"]
            n_bins = len(vz_edges) - 1
            if raw and not isinstance(raw[0], (list, tuple)):
                # flat [lo, hi] → [[lo, hi], [lo, hi], ...]
                raw = [list(raw)] * n_bins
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
            backend = args.get("backend", "claude")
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

            sam2_color = args.get("sam2_contour_color", "lime")
            sam2_ckpt = (args.get("sam2_checkpoint")
                         or config.get("pileup", {}).get("sam2_checkpoint"))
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
                                     output_dir / "step1" / "image",
                                     backend=backend,
                                     sam2_checkpoint=sam2_ckpt,
                                     sam2_contour_color=sam2_color)
            del events_pre, result
            gc.collect()

        else:
            return f"Unknown pileup method '{method}'. Available: sigma_clip, image_seg"

        session.refresh_completed_steps()
        metrics = session.get_step_metrics("step1")
        lines = [f"Pileup rejection ({method}) complete.", _format_metrics(metrics)]
        if new_plots:
            lines.append("\nNew QA plots (use view_plot to inspect):")
            for p in new_plots:
                lines.append(f"  {p}")
        if plot_warnings:
            lines.extend(plot_warnings)
        return "\n".join(lines)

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
        events = load_step_arrays(session.output_dir / "step1", "step1")
        refmult = events["refmult"]
        cfg = session.config.get("lumi_correction", {})
        refmult_cut = cfg.get("refmult_cut", 20)
        plot_dir = session.output_dir / "lumi_check" / "plots"
        ensure_dir(plot_dir)

        lines = [f"<RefMult> vs rate profiles ({len(refmult):,} events)\n"]

        for rate_key, label, n_bins, prefix in [
            ("bbc_rate", "BBC", cfg.get("bbc_n_bins", 100), "bbc"),
            ("zdc_rate", "ZDC", cfg.get("zdc_n_bins", 50), "zdc"),
        ]:
            rate = events.get(rate_key)
            if rate is None or not np.any(rate > 0):
                lines.append(f"{label}: not available in data (branch absent or all-zero)")
                continue

            # Profile without cut
            centers, mean_nc, stderr_nc, _ = _rate_profile(rate, refmult, n_bins)
            # Profile with RefMult cut
            centers, mean_c, stderr_c, _ = _rate_profile(
                rate, refmult, n_bins, refmult_cut=refmult_cut
            )
            fit = _fit_linear(centers, mean_c, stderr_c)
            variation = abs(fit["a"]) * (
                np.nanmax(centers) - np.nanmin(centers)
            ) if fit["success"] else 0.0

            _plot_profile(centers, mean_nc, stderr_nc, mean_c, stderr_c,
                          fit, label, refmult_cut, plot_dir, prefix)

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

        plots = sorted(plot_dir.rglob("*.png"))
        if plots:
            lines.append("\nPlots saved (use list_plots or view_plot to inspect):")
            for p in plots:
                lines.append(f"  lumi_check/plots/{p.name}")

        lines.append(
            "\nDecision: based on the above, tell me whether to apply "
            "BBC correction, ZDC correction, both, or neither."
        )
        return "\n".join(lines)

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

        events = load_step_arrays(session.output_dir / "step1", "step1")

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
        return f"Vz correction complete.\n{_format_metrics(metrics)}"

    except Exception as e:
        return f"Error in Vz correction: {e}\n{traceback.format_exc()}"


def tool_run_glauber_fit(args: dict, session: Session) -> str:
    if "step3" not in session.completed_steps:
        return "Error: step3 (Vz correction) must be complete first."

    method = args.get("method", "grid_search")
    fit_range = args.get("fit_range")

    # Build config with overrides
    config = {**session.config}
    config["glauber"] = dict(config["glauber"])
    config["glauber"]["method"] = method
    if fit_range:
        config["glauber"]["nbd_fit_range"] = fit_range

    # Method-specific overrides
    if method == "grid_search":
        gs = dict(config["glauber"].get("grid_search", {}))
        for k in ["npp", "k", "x", "eff"]:
            key = f"{k}_range"
            if args.get(key):
                gs[k] = args[key]
        if args.get("n_grid"):
            gs["n_grid"] = args["n_grid"]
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
                result["data_counts"], result["model_counts"],
                result["bin_centers"], result["best_params"],
                result["metrics"]["chi2_ndf"],
                plot_dir4,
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
        if new_plots4:
            lines.append("\nNew QA plots (use view_plot to inspect):")
            for p in new_plots4:
                lines.append(f"  {p}")
        lines.extend(plot_warn4)
        return "\n".join(lines)

    except Exception as e:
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
            from src.pipeline.step5_centrality import generate_mc_refmult
            from src.qa.plots import plot_step5_centrality, plot_step5_trigger_eff
            rm_mc, _, _ = generate_mc_refmult(glauber_table, best_params)
            rm_data = events.get("refmult_corr", events["refmult"])
            plot_dir5 = session.output_dir / "step5" / "plots"
            p = plot_step5_centrality(rm_data, rm_mc, result["centrality_table"], plot_dir5)
            if p:
                new_plots5 += [str(x.relative_to(session.output_dir)) for x in (p if isinstance(p, list) else [p])]
            p = plot_step5_trigger_eff(result["trigger_eff"], plot_dir5)
            if p:
                new_plots5 += [str(x.relative_to(session.output_dir)) for x in (p if isinstance(p, list) else [p])]
        except Exception as pe:
            plot_warn5.append(f"Plot generation warning: {pe}")

        del events, glauber_table, best_params, result
        gc.collect()
        session.refresh_completed_steps()
        metrics = session.get_step_metrics("step5")
        lines = [f"Centrality definition complete.", _format_metrics(metrics)]
        if new_plots5:
            lines.append("\nNew QA plots (use view_plot to inspect):")
            for p in new_plots5:
                lines.append(f"  {p}")
        lines.extend(plot_warn5)
        return "\n".join(lines)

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
    # Also check lumi_check directory
    if step == "lumi_check":
        plot_dir = session.output_dir / "lumi_check" / "plots"
    elif step:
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


def tool_request_code_change(args: dict, session: Session) -> str:
    from .programmer import Programmer
    description = args["description"]
    context_files = args.get("context_files", [])
    if isinstance(context_files, str):
        context_files = [context_files]
    programmer = Programmer()
    try:
        result = programmer.propose_change(description, context_files)
        return json.dumps(result, indent=2)
    except Exception as e:
        return f"Programmer agent error: {e}"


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
            "All pileup parameters are passed directly here — do NOT use update_config for pileup. "
            "Available methods: 'sigma_clip' (default) or 'image_seg'. "
            "For image_seg, specify backend='claude' or backend='sam2'. "
            "For image_seg, the only relevant parameters are 'backend' and 'sam2_contour_color' — "
            "do NOT pass sigma_clip parameters (nsigma_upper, nsigma_lower, poly_degree, "
            "tof_fit_ranges, vz_bin_edges) when using image_seg; they are ignored. "
            "IMPORTANT for sigma_clip tof_fit_ranges: pass a flat [min,max] pair to apply "
            "the same range to all Vz bins (broadcast automatically). "
            "Example: tof_fit_ranges=[0,300] → applied to all Vz bins."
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
                    "description": "For image_seg only: 'claude' or 'sam2'.",
                    "enum": ["claude", "sam2"],
                },
                "sam2_checkpoint": {
                    "type": "string",
                    "description": (
                        "For image_seg + sam2 backend only: absolute path to the SAM2 "
                        "model checkpoint file (e.g. '/path/to/sam2_hiera_t.pt'). "
                        "Falls back to pileup.sam2_checkpoint in config if not provided."
                    ),
                },
                "sam2_contour_color": {
                    "type": "string",
                    "description": (
                        "For image_seg + sam2 backend only: color of the contour line "
                        "drawn on the QA overlay plot. Any matplotlib color name or hex "
                        "code (e.g. 'lime', 'red', 'cyan', '#FF4500'). Default: 'lime'."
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
                        "[sigma_clip only] Vz bin boundaries in cm. N+1 values for N bins. "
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
            },
            "required": ["method"],
        },
    },
    {
        "name": "check_lumi_dependence",
        "description": (
            "Profile <RefMult> vs BBC/ZDC rate and fit linear slope. "
            "Does NOT apply any correction or modify data. "
            "Call this BEFORE deciding whether lumi correction is needed. "
            "Returns slope, variation, and significance for each rate."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "apply_lumi_correction",
        "description": (
            "Apply luminosity correction. Call only after check_lumi_dependence "
            "and user decision. Specify which rates to correct."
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
            "Optionally override fit_range and vz_bin_width."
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
            "For mcmc: specify prior_npp, prior_k, prior_x, prior_eff as [min, max]."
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
                    "description": "RefMult range for fitting, e.g. [50, 350].",
                },
                "npp_range": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Search/prior range for npp [min, max].",
                },
                "k_range": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Search/prior range for k [min, max].",
                },
                "x_range": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Search/prior range for x [min, max].",
                },
                "eff_range": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Search/prior range for eff [min, max].",
                },
                "n_grid": {
                    "type": "integer",
                    "description": "Grid steps per parameter (grid_search only).",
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
            "and MC-driven (peripheral) region."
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
        "description": "List available QA plot PNG files. Pass 'lumi_check' for lumi check plots.",
        "parameters": {
            "type": "object",
            "properties": {
                "step": {
                    "type": "string",
                    "description": "Step or directory name (e.g. 'step1', 'step4', 'lumi_check').",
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
        "description": "Read pipeline configuration. Use dot notation for sections, e.g. 'glauber.mcmc'.",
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
                "value": {"type": "string", "description": "New value (JSON-encoded for lists/dicts)."},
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
        "name": "request_code_change",
        "description": (
            "Request a code change via the programmer agent (Claude Sonnet). "
            "Use this to add new analysis methods, new tools, or modify existing ones."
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
    "request_code_change": tool_request_code_change,
}


def dispatch_tool(name: str, args: dict, session: Session):
    fn = _TOOL_MAP.get(name)
    if fn is None:
        return f"Error: unknown tool '{name}'."
    return fn(args, session)
