#!/usr/bin/env python3
"""
Step 1 pileup rejection via image segmentation (parallel alternative to sigma-clipping).

Renders the 2D (nBTOFMatch, RefMult) scatter for each Vz bin, then uses a
vision model to identify the main correlation band and produce polynomial
cut boundaries — in the same format as the standard step1_cut_params.yaml.

Outputs go to output/<energy>/step1_image/ — the original step1/ directory
is never touched.

Usage
-----
  # Claude vision (default — requires ANTHROPIC_API_KEY)
  python3 scripts/step1_image_segment.py --energy 7p7

  # SAM2 (after installation + checkpoint download)
  python3 scripts/step1_image_segment.py --energy 7p7 --backend sam2 \\
      --sam2-checkpoint checkpoints/sam2_hiera_tiny.pt

SAM2 installation
-----------------
  pip install git+https://github.com/facebookresearch/sam2.git
  mkdir -p checkpoints
  wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt
"""

import argparse
import sys
import numpy as np
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline.step1_pileup_image import run_step1_image
from src.io.result_writer import load_arrays


def load_config(energy: str) -> dict:
    """Merge base_config.yaml with energy-specific overrides."""
    base_path   = Path("configs") / "base_config.yaml"
    energy_path = Path("configs") / f"energy_{energy}.yaml"

    with open(base_path) as f:
        config = yaml.safe_load(f)

    if energy_path.exists():
        with open(energy_path) as f:
            overrides = yaml.safe_load(f) or {}
        # Shallow-merge top-level keys (energy YAML only overrides what it sets)
        config.update(overrides)

    return config


def main():
    parser = argparse.ArgumentParser(
        description="Step 1 pileup rejection via image segmentation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--energy", default="7p7",
                        help="Energy tag matching configs/energy_<tag>.yaml (default: 7p7)")
    parser.add_argument("--backend", default="claude", choices=["claude", "sam2"],
                        help="Vision backend: 'claude' (default) or 'sam2'")
    parser.add_argument("--sam2-checkpoint", default=None, metavar="PATH",
                        help="Path to SAM2 .pt checkpoint file (sam2 backend only)")
    parser.add_argument("--sam2-cfg", default="sam2_hiera_t",
                        help="SAM2 model config name (default: sam2_hiera_t for tiny)")
    parser.add_argument("--sam2-threshold", type=float, default=0.0,
                        help="SAM2 mask logit threshold (default: 0.0). "
                             "Lower values expand the mask boundary (e.g. -2.0). "
                             "sam2 backend only.")
    parser.add_argument("--claude-model", default="claude-sonnet-4-6",
                        help="Claude model ID for vision backend")
    args = parser.parse_args()

    base       = Path("output") / args.energy
    step1_dir  = base / "step1"
    output_dir = step1_dir / "image"      # data: step1/image/step1_image.npz, *.yaml
    render_dir = step1_dir / "plots"      # figures alongside other step1 plots

    print(f"\n{'='*60}")
    print(f"  Step 1 image segmentation — energy: {args.energy}")
    print(f"  Backend: {args.backend}")
    print(f"{'='*60}")

    # Load pre-pileup events (saved by step1 as step1_presel.npz)
    step1_dir = base / "step1"
    presel_path = step1_dir / "step1_presel.npz"
    if not presel_path.exists():
        print(f"ERROR: pre-pileup events not found at {presel_path}")
        print("  Run the pipeline through step1 first.")
        sys.exit(1)

    print(f"\nLoading pre-pileup events from {presel_path} ...")
    events = dict(np.load(presel_path))
    print(f"  Events: {len(events['vz']):,}")

    # Load config
    print("Loading config ...")
    config = load_config(args.energy)

    # Run
    result = run_step1_image(
        events=events,
        config=config,
        output_dir=output_dir,
        render_dir=render_dir,
        backend=args.backend,
        sam2_checkpoint=args.sam2_checkpoint,
        sam2_cfg=args.sam2_cfg,
        sam2_mask_threshold=args.sam2_threshold,
        claude_model=args.claude_model,
    )

    m = result["metrics"]
    print(f"\n{'='*60}")
    print(f"  Events in : {m['n_in']:>12,}")
    print(f"  Events out: {m['n_out']:>12,}  ({100*m['frac_pileup_cut']:.2f}% cut)")
    print(f"  Data      : {output_dir}")
    print(f"  Figures   : {render_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
