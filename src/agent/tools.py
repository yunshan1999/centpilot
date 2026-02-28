"""
Tool schemas (Gemini FunctionDeclaration format) and dispatch for the orchestrator.

Each tool is a pure function: (args, session) -> result_str.
No event arrays stay in memory after tool execution.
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
# Tool implementations
# ---------------------------------------------------------------------------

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


def tool_run_pipeline_step(args: dict, session: Session) -> str:
    step = args["step"]
    force = args.get("force_rerun", False)

    if step not in STEP_ORDER:
        return f"Error: unknown step '{step}'. Valid: {STEP_ORDER}"

    # Check prerequisite
    idx = STEP_ORDER.index(step)
    if idx > 0:
        prereq = STEP_ORDER[idx - 1]
        session.refresh_completed_steps()
        if prereq not in session.completed_steps:
            return (f"Error: prerequisite {prereq} not complete. "
                    f"Run {prereq} first.")

    if step in session.completed_steps and not force:
        return (f"{step} already complete. Use force_rerun=true to re-run. "
                f"Use get_step_metrics to view cached results.")

    config = session.config
    output_dir = session.output_dir

    try:
        if step == "step1":
            return _run_step1(config, output_dir, session)
        elif step == "step2":
            return _run_step2(config, output_dir, session)
        elif step == "step3":
            return _run_step3(config, output_dir, session)
        elif step == "step4":
            return _run_step4(config, output_dir, session)
        elif step == "step5":
            return _run_step5(config, output_dir, session)
    except Exception as e:
        return f"Error running {step}: {e}\n{traceback.format_exc()}"


def _run_step1(config, output_dir, session):
    from src.pipeline.step1_pileup_rejection import run_step1
    result = run_step1(config, output_dir / "step1")
    # Try QA plots
    try:
        from src.qa.plots import plot_step1_2d
        plot_step1_2d(
            result["events_input"], result["keep_mask"],
            config["pileup"]["vz_bin_edges"],
            result["cut_params"],
            output_dir / "step1" / "plots",
        )
    except Exception as e:
        pass  # plots are best-effort
    # Release large arrays
    del result
    gc.collect()
    session.refresh_completed_steps()
    metrics = session.get_step_metrics("step1")
    return f"Step 1 complete.\n{_format_metrics(metrics)}"


def _run_step2(config, output_dir, session):
    from src.io.result_writer import load_step_arrays
    from src.pipeline.step2_lumi_correction import run_step2
    events = load_step_arrays(output_dir / "step1", "step1")
    result = run_step2(events, config, output_dir / "step2")
    del events, result
    gc.collect()
    session.refresh_completed_steps()
    metrics = session.get_step_metrics("step2")
    return f"Step 2 complete.\n{_format_metrics(metrics)}"


def _run_step3(config, output_dir, session):
    from src.io.result_writer import load_step_arrays
    from src.pipeline.step3_vz_correction import run_step3_vz_correction
    events = load_step_arrays(output_dir / "step2", "step2")
    result = run_step3_vz_correction(events, config, output_dir / "step3")
    del events, result
    gc.collect()
    session.refresh_completed_steps()
    metrics = session.get_step_metrics("step3")
    return f"Step 3 complete.\n{_format_metrics(metrics)}"


def _run_step4(config, output_dir, session):
    from src.io.result_writer import load_step_arrays
    from src.pipeline.step4_glauber_fit import run_step4
    events = load_step_arrays(output_dir / "step3", "step3")
    result = run_step4(events, config, output_dir / "step4")
    # QA plots
    try:
        from src.qa.plots import (plot_step4_fit, plot_step4_corner,
                                  plot_step4_walker_traces)
        plot_step4_fit(
            result["data_counts"], result["model_counts"],
            result["bin_centers"], result["best_params"],
            result["metrics"]["chi2_ndf"],
            output_dir / "step4" / "plots",
        )
        if "flat_chain" in result:
            plot_step4_corner(result["flat_chain"],
                              output_dir / "step4" / "plots")
        if "chain" in result:
            plot_step4_walker_traces(
                result["chain"], output_dir / "step4" / "plots",
                n_burnin=config["glauber"]["mcmc"].get("n_burnin", 0),
            )
    except Exception:
        pass
    del events, result
    gc.collect()
    session.refresh_completed_steps()
    metrics = session.get_step_metrics("step4")
    return f"Step 4 complete.\n{_format_metrics(metrics)}"


def _run_step5(config, output_dir, session):
    from src.io.result_writer import load_step_arrays, load_yaml
    from src.pipeline.step5_centrality import run_step5
    events = load_step_arrays(output_dir / "step3", "step3")
    glauber_table = dict(np.load(output_dir / "step4" / "glauber_table.npz"))
    best_params = load_yaml(output_dir / "step4", "best_fit_params")
    result = run_step5(events, glauber_table, best_params, config,
                       output_dir / "step5")
    # QA plots
    try:
        from src.pipeline.step5_centrality import generate_mc_refmult
        from src.qa.plots import plot_step5_centrality, plot_step5_trigger_eff
        rm_mc, _, _ = generate_mc_refmult(glauber_table, best_params)
        rm_data = events.get("refmult_corr", events["refmult"])
        plot_step5_centrality(rm_data, rm_mc, result["centrality_table"],
                              output_dir / "step5" / "plots")
        plot_step5_trigger_eff(result["trigger_eff"],
                               output_dir / "step5" / "plots")
    except Exception:
        pass
    del events, glauber_table, best_params, result
    gc.collect()
    session.refresh_completed_steps()
    metrics = session.get_step_metrics("step5")
    return f"Step 5 complete.\n{_format_metrics(metrics)}"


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
        rel = p.relative_to(session.output_dir)
        lines.append(f"  {rel}")
    return "\n".join(lines)


def tool_view_plot(args: dict, session: Session) -> dict:
    """Returns plot as base64 inline image data for Gemini."""
    path_str = args["path"]
    # Resolve relative to output_dir
    path = Path(path_str)
    if not path.is_absolute():
        path = session.output_dir / path
    if not path.exists():
        return {"error": f"Plot not found: {path}"}
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode()
    return {
        "mime_type": "image/png",
        "data": b64,
        "path": str(path),
    }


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
    # Parse value from string if needed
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
    path = session.output_dir / "step5" / "centrality_table.yaml"
    if not path.exists():
        return "Centrality table not found. Run step5 first."
    with open(path) as f:
        table = yaml.safe_load(f)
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
    # Load best-fit params
    params_path = session.output_dir / "step4" / "best_fit_params.yaml"
    if not params_path.exists():
        return "No best-fit parameters found. Run step4 first."
    with open(params_path) as f:
        best = yaml.safe_load(f)

    bes1 = session.config.get("bes1_reference", {})
    if not any(v is not None for v in bes1.values()):
        return "No BES-I reference values configured for this energy."

    lines = [f"Comparison: current fit vs BES-I reference @ {session.energy_gev} GeV",
             f"{'Param':>6}  {'Current':>10}  {'BES-I':>10}  {'Delta':>10}"]
    lines.append("-" * 45)
    for k in ["npp", "k", "x", "eff"]:
        cur = best.get(k)
        ref = bes1.get(k)
        if cur is not None and ref is not None:
            delta = cur - ref
            lines.append(f"{k:>6}  {cur:>10.4f}  {ref:>10.4f}  {delta:>+10.4f}")
        elif cur is not None:
            lines.append(f"{k:>6}  {cur:>10.4f}  {'N/A':>10}")
    return "\n".join(lines)


def tool_update_notes(args: dict, session: Session) -> str:
    """Write persistent notes to disk (overwrites prior content)."""
    content = args.get("content", "").strip()
    if not content:
        return "Error: content is empty."
    session.save_notes(content)
    return f"Notes saved to {session.notes_path} ({len(content)} chars)."


def tool_request_code_change(args: dict, session: Session) -> str:
    """Delegate to the programmer agent. Returns proposed changes."""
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
    """Format a metrics dict as readable text."""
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
        "name": "get_pipeline_status",
        "description": "Get current pipeline status: completed steps, next step, energy.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "run_pipeline_step",
        "description": (
            "Run a pipeline step. Loads prerequisite data from disk, executes "
            "the step, saves results, and releases memory. Returns metrics summary."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "step": {
                    "type": "string",
                    "description": "Step to run: step1, step2, step3, step4, or step5.",
                    "enum": ["step1", "step2", "step3", "step4", "step5"],
                },
                "force_rerun": {
                    "type": "boolean",
                    "description": "If true, re-run even if already complete.",
                },
            },
            "required": ["step"],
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
                    "description": "Step name: step1..step5.",
                    "enum": ["step1", "step2", "step3", "step4", "step5"],
                },
            },
            "required": ["step"],
        },
    },
    {
        "name": "list_plots",
        "description": "List available QA plot PNG files for a step.",
        "parameters": {
            "type": "object",
            "properties": {
                "step": {
                    "type": "string",
                    "description": "Step name (optional, lists all if omitted).",
                },
            },
        },
    },
    {
        "name": "view_plot",
        "description": (
            "View a QA plot image. Returns the image inline. "
            "Path is relative to the output directory."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the PNG file (relative to output dir or absolute).",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "get_config",
        "description": (
            "Read pipeline configuration. Optionally specify a section "
            "with dot notation (e.g. 'glauber.mcmc')."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "section": {
                    "type": "string",
                    "description": "Config section in dot notation (optional).",
                },
            },
        },
    },
    {
        "name": "update_config",
        "description": (
            "Update a config value in memory (not saved to disk). "
            "Use dot notation for nested keys (e.g. 'glauber.grid_search.npp')."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "description": "Config key in dot notation.",
                },
                "value": {
                    "type": "string",
                    "description": "New value (JSON-encoded for complex types).",
                },
            },
            "required": ["key", "value"],
        },
    },
    {
        "name": "read_centrality_table",
        "description": "Load and display the centrality bin table from step5.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "compare_with_reference",
        "description": (
            "Compare current Glauber fit parameters with BES-I reference values."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "update_notes",
        "description": (
            "Write persistent notes to disk. These notes are injected into "
            "the system prompt at the start of every session, giving you memory "
            "across server restarts. Overwrite the full notes each time — include "
            "all prior notes plus new additions. Use bullet points."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "Full notes content in markdown bullet form.",
                },
            },
            "required": ["content"],
        },
    },
    {
        "name": "request_code_change",
        "description": (
            "Request a code change via the programmer agent (Claude Sonnet). "
            "Describe what you want changed. The programmer will propose "
            "modifications for user approval."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "Description of the code change needed.",
                },
                "context_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of file paths to provide as context.",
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
    "update_notes": tool_update_notes,
    "get_pipeline_status": tool_get_pipeline_status,
    "run_pipeline_step": tool_run_pipeline_step,
    "get_step_metrics": tool_get_step_metrics,
    "list_plots": tool_list_plots,
    "view_plot": tool_view_plot,
    "get_config": tool_get_config,
    "update_config": tool_update_config,
    "read_centrality_table": tool_read_centrality_table,
    "compare_with_reference": tool_compare_with_reference,
    "request_code_change": tool_request_code_change,
}


def dispatch_tool(name: str, args: dict, session: Session):
    """Call a tool by name. Returns result (str or dict)."""
    fn = _TOOL_MAP.get(name)
    if fn is None:
        return f"Error: unknown tool '{name}'."
    return fn(args, session)
