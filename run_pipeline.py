"""
Main pipeline orchestrator.

Usage:
  python run_pipeline.py --energy 7p7
  python run_pipeline.py --energy 7p7 --no-agent
  python run_pipeline.py --energy 7p7 --resume-from step2
  python run_pipeline.py --energy 7p7 --non-interactive   # auto-approve

Steps are numbered 1-5. Use --resume-from stepN to skip steps before N.

Step map:
  Step 1: Data loading + bad run + vertex cuts + pileup rejection
  Step 2: BBC/ZDC luminosity correction
  Step 3: Vz correction
  Step 4: Glauber MCMC fitting
  Step 5: Centrality definition
"""

import argparse
import sys
from pathlib import Path

import yaml


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base; override wins on conflicts."""
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_config(energy: str) -> dict:
    """Load base config and deep-merge with energy-specific overrides."""
    base_path   = Path("configs/base_config.yaml")
    energy_path = Path(f"configs/energy_{energy}.yaml")

    if not base_path.exists():
        sys.exit(f"Error: base config not found: {base_path}")

    with open(base_path) as f:
        config = yaml.safe_load(f)

    if energy_path.exists():
        with open(energy_path) as f:
            override = yaml.safe_load(f) or {}
        config = _deep_merge(config, override)
    else:
        print(f"Warning: no energy-specific config at {energy_path}, "
              "using base defaults only.")

    return config


# ---------------------------------------------------------------------------
# Step resume helpers
# ---------------------------------------------------------------------------

STEP_ORDER = ["step1", "step2", "step3", "step4", "step5"]


def should_run(step: str, resume_from: str) -> bool:
    if resume_from is None:
        return True
    return STEP_ORDER.index(step) >= STEP_ORDER.index(resume_from)


def load_cached(step: str, output_dir: Path) -> dict:
    """Load previously computed step result from disk (arrays only)."""
    from src.io.result_writer import load_step_arrays
    # step1 uses method-named files; try new names first, then legacy
    if step == "step1":
        for stem in ("step1_sigma_clip", "step1_image_seg", "step1"):
            result = load_step_arrays(output_dir / step, stem)
            if result:
                break
    else:
        result = load_step_arrays(output_dir / step, step)
    if not result:
        sys.exit(f"Error: cannot resume from {step} — no cached result at "
                 f"{output_dir / step}. Run from an earlier step.")
    print(f"Loaded cached {step} result from {output_dir / step}")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Centrality determination pipeline for Au+Au collisions"
    )
    parser.add_argument("--energy", required=True,
                        help="Energy label, e.g. 7p7, 11p5, 200")
    parser.add_argument("--no-agent", action="store_true",
                        help="Disable LLM checkpoints (pipeline only)")
    parser.add_argument("--resume-from", default=None,
                        choices=STEP_ORDER,
                        help="Skip steps before this one (use cached results)")
    parser.add_argument("--non-interactive", action="store_true",
                        help="Auto-approve checkpoints (for batch jobs)")
    args = parser.parse_args()

    # --- Config ---
    config = load_config(args.energy)
    energy_gev = config.get("energy_gev", args.energy)

    if args.no_agent:
        config["agent"]["enabled"] = False
    if args.non_interactive:
        config["agent"]["non_interactive"] = True

    output_dir = Path(config["output_dir"]) / args.energy
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Agent setup (stub — real QA is done via web UI agent) ---
    from enum import Enum

    class Decision(str, Enum):
        APPROVE = "approve"
        REJECT = "reject"

    class _StubCheckpoint:
        def run(self, step_name, metrics):
            print(f"[Checkpoint {step_name}] Auto-approved (no agent configured)")
            return Decision.APPROVE

    checkpoint = _StubCheckpoint()

    # =========================================================================
    # STEP 1: Data loading + bad run + vertex cuts + pileup rejection
    # =========================================================================
    if should_run("step1", args.resume_from):
        print("\n" + "=" * 60)
        print("STEP 1: Data loading + preselection + pileup rejection")
        print("=" * 60)

        from src.pipeline.step1_pileup_rejection import run_step1
        result1 = run_step1(config, output_dir / "step1")

        decision = checkpoint.run("step1", result1["metrics"])
        if decision == Decision.REJECT:
            print("Pipeline halted at Step 1.")
            return

        # QA plots
        try:
            from src.qa.plots import plot_step1_2d
            plot_step1_2d(
                result1["events_input"], result1["keep_mask"],
                config["pileup"]["vz_bin_edges"],
                result1["cut_params"],
                output_dir / "step1" / "plots",
            )
        except Exception as e:
            print(f"Warning: Step 1 plots failed: {e}")

    else:
        cached = load_cached("step1", output_dir)
        result1 = {"events": cached}

    events = result1["events"]

    # =========================================================================
    # STEP 2: BBC/ZDC luminosity correction  [NEW]
    # =========================================================================
    if should_run("step2", args.resume_from):
        print("\n" + "=" * 60)
        print("STEP 2: Luminosity correction (BBC/ZDC)")
        print("=" * 60)

        from src.pipeline.step2_lumi_correction import run_step2
        result2 = run_step2(events, config, output_dir / "step2")

        decision = checkpoint.run("step2", result2["metrics"])
        if decision == Decision.REJECT:
            print("Pipeline halted at Step 2.")
            return

    else:
        from src.io.result_writer import load_step_arrays
        cached = load_step_arrays(output_dir / "step2", "step2")
        if not cached:
            sys.exit("Error: no Step 2 cached result found.")
        result2 = {"events": cached}
        print(f"Loaded cached step2 result from {output_dir / 'step2'}")

    events = result2["events"]

    # =========================================================================
    # STEP 3: Vz correction
    # =========================================================================
    if should_run("step3", args.resume_from):
        print("\n" + "=" * 60)
        print("STEP 3: Vz correction")
        print("=" * 60)

        from src.pipeline.step3_vz_correction import run_step3_vz_correction

        result3 = run_step3_vz_correction(events, config, output_dir / "step3")

        decision = checkpoint.run("step3", result3["metrics"])
        if decision == Decision.REJECT:
            print("Pipeline halted at Step 3.")
            return

    else:
        from src.io.result_writer import load_step_arrays
        cached = load_step_arrays(output_dir / "step3", "step3")
        if not cached:
            sys.exit("Error: no Step 3 cached result found.")
        result3 = {"events": cached}
        print(f"Loaded cached step3 result from {output_dir / 'step3'}")

    events = result3["events"]

    # =========================================================================
    # STEP 4: Glauber MCMC fitting
    # =========================================================================
    if should_run("step4", args.resume_from):
        print("\n" + "=" * 60)
        print("STEP 4: Glauber MCMC fitting")
        print("=" * 60)

        from src.pipeline.step4_glauber_fit import run_step4
        result4 = run_step4(events, config, output_dir / "step4")

        decision = checkpoint.run("step4", result4["metrics"])
        if decision == Decision.REJECT:
            print("Pipeline halted at Step 4.")
            return

        # QA plots
        try:
            from src.qa.plots import plot_step4_fit, plot_step4_corner, plot_step4_walker_traces
            plot_step4_fit(
                result4["data_counts"], result4["model_counts"],
                result4["bin_centers"], result4["best_params"],
                result4["metrics"]["chi2_ndf"],
                output_dir / "step4" / "plots",
            )
            if "flat_chain" in result4:
                plot_step4_corner(result4["flat_chain"],
                                  output_dir / "step4" / "plots")
            if "chain" in result4:
                plot_step4_walker_traces(
                    result4["chain"],
                    output_dir / "step4" / "plots",
                    n_burnin=config["glauber"]["mcmc"].get("n_burnin", 0),
                )
        except Exception as e:
            print(f"Warning: Step 4 plots failed: {e}")

    else:
        from src.io.result_writer import load_step_result, load_yaml
        import numpy as np
        result4 = {
            "best_params": load_yaml(output_dir / "step4", "best_fit_params"),
            "glauber_table": dict(np.load(output_dir / "step4" / "glauber_table.npz")),
        }
        print("Loaded Step 4 results from cache.")

    # =========================================================================
    # STEP 5: Centrality definition
    # =========================================================================
    if should_run("step5", args.resume_from):
        print("\n" + "=" * 60)
        print("STEP 5: Centrality definition")
        print("=" * 60)

        from src.pipeline.step5_centrality import run_step5
        result5 = run_step5(
            events,
            result4["glauber_table"],
            result4["best_params"],
            config,
            output_dir / "step5",
        )

        decision = checkpoint.run("step5", result5["metrics"])

        # QA plots
        try:
            import numpy as np
            from src.pipeline.step5_centrality import generate_mc_refmult
            from src.qa.plots import plot_step5_centrality, plot_step5_trigger_eff
            rm_mc, _, _ = generate_mc_refmult(result4["glauber_table"],
                                              result4["best_params"])
            rm_data = events.get("refmult_corr", events["refmult"])
            plot_step5_centrality(rm_data, rm_mc, result5["centrality_table"],
                                  output_dir / "step5" / "plots")
            plot_step5_trigger_eff(result5["trigger_eff"],
                                   output_dir / "step5" / "plots")
        except Exception as e:
            print(f"Warning: Step 5 plots failed: {e}")

    # =========================================================================
    # Done
    # =========================================================================
    print("\n" + "=" * 60)
    print(f"Pipeline complete. Results in: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
