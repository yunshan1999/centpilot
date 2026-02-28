"""
Step 0: Bad run rejection and basic event quality cuts.

Cuts applied (in order):
  1. Bad run list rejection
  2. |Vr| < vr_max
  3. |Vz| < vz_max
"""

import numpy as np
from pathlib import Path
from typing import Dict, Set

from ..io.data_loader import load_event_data
from ..io.result_writer import save_step_result, ensure_dir


def load_bad_runs(bad_run_file: str) -> Set[int]:
    """
    Load bad run numbers from text file (one per line, # = comment).
    Returns a Python set for O(1) lookup.
    """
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
    print(f"Loaded {len(bad)} bad runs from {path}")
    return bad


def mask_bad_runs(run_id: np.ndarray, bad_runs: Set[int]) -> np.ndarray:
    """Boolean mask: True = keep (run NOT in bad run list)."""
    if not bad_runs:
        return np.ones(len(run_id), dtype=bool)
    return ~np.isin(run_id, list(bad_runs))


def mask_vertex(
    vr: np.ndarray,
    vz: np.ndarray,
    vr_max: float,
    vz_max: float,
) -> np.ndarray:
    """Boolean mask: True = keep (|Vr| < vr_max AND |Vz| < vz_max)."""
    return (np.abs(vr) < vr_max) & (np.abs(vz) < vz_max)


def run_step0(config: dict, output_dir: Path) -> dict:
    """
    Main entry point for Step 0.

    Parameters
    ----------
    config     : full merged config dict
    output_dir : path to output/energy/step0/

    Returns
    -------
    dict with keys:
        events     : filtered event dict (arrays)
        metrics    : summary statistics for LLM checkpoint
        masks      : individual cut masks for QA plots
        events_raw : unfiltered events (for QA plots)
    """
    ensure_dir(output_dir)

    # --- Load data ---
    events = load_event_data(
        filepath=config["input_file"],
        fmt=config["input_format"],
        columns=config["columns"],
        tree_name=config.get("input_tree_name", "tree"),
    )
    n_raw = len(events["run_id"])

    # --- Apply cuts ---
    bad_runs = load_bad_runs(config.get("bad_run_file", ""))
    m_run = mask_bad_runs(events["run_id"], bad_runs)

    vr = events.get("vr", np.zeros(n_raw, dtype=np.float32))
    m_vertex = mask_vertex(
        vr, events["vz"],
        vr_max=config["cuts"]["vr_max_cm"],
        vz_max=config["cuts"]["vz_max_cm"],
    )

    m_all = m_run & m_vertex

    # --- Filter events ---
    events_filtered = {k: v[m_all] for k, v in events.items()}
    n_after = int(m_all.sum())

    n_after_run    = int(m_run.sum())
    n_after_vertex = n_after

    print(f"Step 0: {n_raw:,} → {n_after:,} events "
          f"({100*n_after/max(n_raw,1):.1f}% kept)")

    metrics = {
        "n_raw": n_raw,
        "n_bad_runs_in_list": len(bad_runs),
        "n_after_bad_run_cut": n_after_run,
        "n_after_vertex_cut": n_after_vertex,
        "frac_cut_bad_run": float(1 - n_after_run / max(n_raw, 1)),
        "frac_cut_vertex": float(1 - n_after_vertex / max(n_after_run, 1)),
        "frac_total_kept": float(n_after / max(n_raw, 1)),
        "vz_mean": float(np.mean(events_filtered["vz"])),
        "vz_std":  float(np.std(events_filtered["vz"])),
        "refmult_mean": float(np.mean(events_filtered["refmult"])),
        "refmult_std":  float(np.std(events_filtered["refmult"])),
        "refmult_max":  int(np.max(events_filtered["refmult"])),
    }

    save_step_result({k: v for k, v in events_filtered.items()},
                     metrics, output_dir, "step0")

    return {
        "events": events_filtered,
        "metrics": metrics,
        "masks": {"run": m_run, "vertex": m_vertex},
        "events_raw": events,
    }
