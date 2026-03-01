"""
Step 1 pileup rejection via image segmentation.

Alternative to step1_pileup_rejection.py (sigma-clipping + poly4 approach).
Runs in parallel — outputs go to a separate directory and never overwrite
the sigma-clipping results.

Supported backends
------------------
  'claude'  — Claude vision API  (ANTHROPIC_API_KEY must be set)
  'sam2'    — Meta SAM2 segmentation
              Install:  pip install git+https://github.com/facebookresearch/sam2.git
              Checkpoint: wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt

Design
------
Claude backend
  histogram → matplotlib PNG (with axes/labels) → Claude API → poly4 coefficients
  → eval_poly4 for event selection

SAM2 backend
  histogram → log1p uint8 RGB (no matplotlib, no PNG) → SAM2 → 2D bool mask
  → direct bin-index lookup for event selection (works for any mask shape:
    stripe, closed contour, etc.)

The SAM2 image uses log1p scaling so that boundary regions with counts like
9.6 and 9.9 get distinct uint8 values, preserving sensitivity at the
band edge.  The image is passed to SAM2 as a numpy array — no PNG
encoding/decoding, no colormap distortion.
"""

import base64
import io
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from typing import Dict, Optional, Tuple

from ..physics.fit_functions import fit_poly4, eval_poly4
from ..io.result_writer import save_step_result, save_yaml, ensure_dir


# ── Claude image rendering ────────────────────────────────────────────────────

def render_scatter_image(
    tof: np.ndarray,
    refmult: np.ndarray,
    vz_lo: float,
    vz_hi: float,
    tof_range: Tuple[int, int] = (0, 350),
    rm_range: Tuple[int, int] = (0, 500),
    dpi: int = 100,
    figsize: Tuple[float, float] = (10, 8),
) -> bytes:
    """
    Render 2D (TOFMatch, RefMult) log-scale histogram as PNG bytes.
    Used by the Claude backend — includes labeled axes so the model can read
    the coordinate system.
    """
    tof_lo, tof_hi = tof_range
    rm_lo,  rm_hi  = rm_range

    tof_edges = np.arange(tof_lo, tof_hi + 5, 5)
    rm_edges  = np.arange(rm_lo,  rm_hi  + 5, 5)

    h2d, _, _ = np.histogram2d(tof, refmult, bins=[tof_edges, rm_edges])
    h2d_masked = np.ma.masked_where(h2d == 0, h2d)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.pcolormesh(tof_edges, rm_edges, h2d_masked.T,
                  norm=mcolors.LogNorm(vmin=1), cmap="jet", rasterized=True)
    ax.set_xlim(tof_lo, tof_hi)
    ax.set_ylim(rm_lo,  rm_hi)
    ax.set_xlabel("nBTOFMatch", fontsize=12)
    ax.set_ylabel("RefMult",    fontsize=12)
    ax.set_title(f"TOFMatch vs RefMult — Vz [{vz_lo}, {vz_hi}] cm", fontsize=13)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ── SAM2 image builder ────────────────────────────────────────────────────────

def build_sam2_image(
    h2d: np.ndarray,
    tof_edges: np.ndarray,
    rm_edges: np.ndarray,
) -> np.ndarray:
    """
    Convert a 2D histogram to a uint8 RGB image for SAM2.

    No matplotlib rendering.  Bin counts are mapped to pixel values via
    log1p scaling: pixel = round( log(1+count) / log(1+max_count) * 255 ).

    This keeps the full relative ordering of bin densities while spreading
    the dynamic range across [0, 255].  Boundary regions are well-resolved:
    e.g. counts 9 and 10 map to distinct pixel values (~198 and ~200 for a
    distribution peaking at ~50 000 events/bin).

    Empty bins (count = 0) always map to pixel 0 (black), giving SAM2 a
    clean background to work from.

    Image layout
    ------------
    row 0            = rm_edges[-1]  (high RefMult = top of image)
    row n_rm_bins-1  = rm_edges[0]   (low  RefMult = bottom)
    col 0            = tof_edges[0]  (low  TOF = left)
    col n_tof_bins-1 = tof_edges[-1] (high TOF = right)

    Parameters
    ----------
    h2d       : float or int array, shape (n_tof_bins, n_rm_bins)
                h2d[i,j] = count in bin (tof_edges[i..i+1], rm_edges[j..j+1])
    tof_edges : 1D array, length n_tof_bins + 1
    rm_edges  : 1D array, length n_rm_bins  + 1

    Returns
    -------
    img_rgb : uint8 array, shape (n_rm_bins, n_tof_bins, 3)
              ready to pass directly to SAM2ImagePredictor.set_image()
    """
    log_h   = np.log1p(h2d.astype(float))   # log(1 + count); 0 for empty bins
    max_val = log_h.max()
    if max_val > 0:
        img_gray = (log_h / max_val * 255).astype(np.uint8)
    else:
        img_gray = np.zeros_like(log_h, dtype=np.uint8)

    # h2d is indexed [tof_bin, rm_bin]; transpose → rows=rm, cols=tof
    # flip rows so row 0 = rm_edges[-1] (high RefMult = top)
    img_2d  = img_gray.T[::-1]                              # (n_rm, n_tof)
    img_rgb = np.stack([img_2d, img_2d, img_2d], axis=-1)  # (n_rm, n_tof, 3)
    return img_rgb


# ── Claude vision backend ─────────────────────────────────────────────────────

_CLAUDE_SYSTEM = (
    "You are an expert heavy-ion physics data analyst. "
    "You identify particle detector correlation bands in 2D scatter plots. "
    "Respond with valid JSON only — no markdown, no prose."
)


def _build_claude_prompt(tof_lo: int, tof_hi: int, rm_hi: int) -> str:
    step      = 20
    tof_query = list(range(max(tof_lo, 10), min(tof_hi, 300) + 1, step))
    n         = len(tof_query)
    return f"""This 2D log-scale histogram shows nBTOFMatch (x-axis, {tof_lo}–{tof_hi}) vs RefMult \
(y-axis, 0–{rm_hi}) for Au+Au heavy-ion collisions (7.7 GeV center-of-mass energy).

The MAIN BAND of good physics events forms a diagonal correlation running \
from lower-left to upper-right.
Pileup events appear as a separate blob at low nBTOFMatch (<30) but high RefMult.

For each nBTOFMatch value x in {tof_query}, estimate:
  - upper_refmult : RefMult at the UPPER edge of the main band
  - lower_refmult : RefMult at the LOWER edge of the main band
  - mode_refmult  : RefMult at the peak/center of the main band

Rules:
  - If the main band is absent or ambiguous at a given x, use null
  - Extrapolate smoothly where the band is clear
  - Ignore the low-TOF pileup blob when drawing the upper boundary

Return ONLY valid JSON (no markdown fences):
{{
  "tof_values":    {tof_query},
  "upper_refmult": [<{n} floats or nulls>],
  "lower_refmult": [<{n} floats or nulls>],
  "mode_refmult":  [<{n} floats or nulls>],
  "notes": "<1–2 sentence description of band quality and visible pileup>"
}}"""


def query_claude_vision(
    image_bytes: bytes,
    tof_range: Tuple[int, int],
    rm_range: Tuple[int, int],
    model: str = "claude-sonnet-4-6",
) -> dict:
    """Send 2D scatter PNG to Claude vision API, return parsed JSON."""
    import anthropic

    client    = anthropic.Anthropic()
    image_b64 = base64.standard_b64encode(image_bytes).decode("utf-8")
    prompt    = _build_claude_prompt(tof_range[0], tof_range[1], rm_range[1])

    response = client.messages.create(
        model=model,
        max_tokens=2048,
        system=_CLAUDE_SYSTEM,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png",
                               "data": image_b64},
                },
                {"type": "text", "text": prompt},
            ],
        }],
    )

    text = response.content[0].text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        end   = -1 if lines[-1].startswith("```") else len(lines)
        text  = "\n".join(lines[1:end])
    return json.loads(text)


def claude_result_to_coeffs(
    result: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert Claude JSON → poly4 (mode_coeffs, high_coeffs, low_coeffs)."""
    tof_all = np.array(result["tof_values"], dtype=float)

    def _extract(key: str) -> Tuple[np.ndarray, np.ndarray]:
        raw  = result[key]
        vals = np.array([v if v is not None else np.nan for v in raw], dtype=float)
        ok   = np.isfinite(vals)
        return tof_all[ok], vals[ok]

    def _fit(t: np.ndarray, r: np.ndarray, label: str) -> np.ndarray:
        res = fit_poly4(t, r)
        if not res["success"]:
            raise ValueError(f"poly4 fit failed ({label}): {res['message']}")
        return res["coeffs"]

    tof_m, rm_m = _extract("mode_refmult")
    tof_h, rm_h = _extract("upper_refmult")
    tof_l, rm_l = _extract("lower_refmult")

    return (
        _fit(tof_m, rm_m, "mode"),
        _fit(tof_h, rm_h, "upper"),
        _fit(tof_l, rm_l, "lower"),
    )


# ── SAM2 backend ──────────────────────────────────────────────────────────────

def query_sam2(
    img_rgb: np.ndarray,
    seed_tof: float,
    seed_rm: float,
    tof_edges: np.ndarray,
    rm_edges: np.ndarray,
    checkpoint_path: str,
    model_cfg: str = "sam2_hiera_t",
    mask_threshold: float = 0.0,
) -> np.ndarray:
    """
    Segment the main correlation band using SAM2.

    img_rgb is the uint8 array from build_sam2_image() and is passed directly
    to SAM2 without any PNG encoding/decoding.

    Seed coordinates are converted to pixel indices using the bin edges so the
    mapping is exact regardless of bin width.

    Parameters
    ----------
    img_rgb   : uint8 (H, W, 3) from build_sam2_image()
    seed_tof  : TOF value of a point inside the main band (physics units)
    seed_rm   : RefMult value of that point (physics units)
    tof_edges : bin edges used to build img_rgb (length W+1)
    rm_edges  : bin edges used to build img_rgb (length H+1)

    Returns
    -------
    mask : bool (H, W) — True = inside main band (good events)
    """
    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError:
        raise ImportError(
            "SAM2 not installed.\n"
            "  pip install git+https://github.com/facebookresearch/sam2.git\n"
            "Download a checkpoint:\n"
            "  wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt"
        )

    import torch

    H, W = img_rgb.shape[:2]

    # Physics → pixel index
    # col: TOF bin; row: RefMult bin flipped (row 0 = rm_edges[-1])
    px_x = int(np.searchsorted(tof_edges, seed_tof, side="right") - 1)
    px_y = H - int(np.searchsorted(rm_edges, seed_rm, side="right"))
    px_x = max(0, min(px_x, W - 1))
    px_y = max(0, min(px_y, H - 1))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam2   = build_sam2(model_cfg, checkpoint_path, device=device)
    pred   = SAM2ImagePredictor(sam2)
    pred.mask_threshold = mask_threshold

    pred.set_image(img_rgb)   # pass numpy array directly — no PNG round-trip

    masks, scores, _ = pred.predict(
        point_coords=np.array([[px_x, px_y]]),
        point_labels=np.array([1]),   # 1 = foreground seed
        multimask_output=True,
    )
    return masks[np.argmax(scores)].astype(bool)   # (H, W)


def apply_sam2_mask(
    tof: np.ndarray,
    refmult: np.ndarray,
    mask: np.ndarray,
    tof_edges: np.ndarray,
    rm_edges: np.ndarray,
) -> np.ndarray:
    """
    Select events inside a SAM2 mask via direct bin-index lookup.

    No polynomial fitting.  Works for any mask shape — stripe, closed
    contour, or irregular 2D region.

    Parameters
    ----------
    tof, refmult : per-event arrays in physics units
    mask         : bool (H, W) from query_sam2()
    tof_edges    : same edges used in build_sam2_image()
    rm_edges     : same edges used in build_sam2_image()

    Returns
    -------
    keep : bool (n_events,) — True = event is inside the mask
    """
    H, W = mask.shape

    # Map each event to its histogram bin index
    col = np.clip(
        np.searchsorted(tof_edges, tof, side="right") - 1, 0, W - 1
    )
    # row 0 = rm_edges[-1] (high RefMult), so row = H - searchsorted(...)
    row = np.clip(
        H - np.searchsorted(rm_edges, refmult, side="right"), 0, H - 1
    )
    return mask[row, col]


# ── QA overlay ────────────────────────────────────────────────────────────────

def save_qa_overlay(
    tof_bin: np.ndarray,
    rm_bin: np.ndarray,
    vz_lo: float,
    vz_hi: float,
    tof_range: Tuple[int, int],
    rm_range: Tuple[int, int],
    out_path: Path,
    # Claude backend: poly4 coefficients
    mode_coeffs: Optional[np.ndarray] = None,
    high_coeffs: Optional[np.ndarray] = None,
    low_coeffs:  Optional[np.ndarray] = None,
    # SAM2 backend: mask + bin edges it was built from
    seg_mask:   Optional[np.ndarray] = None,
    tof_edges:  Optional[np.ndarray] = None,
    rm_edges:   Optional[np.ndarray] = None,
    contour_color: str = "lime",
) -> None:
    """
    Render 2D log-scale scatter with cut boundaries overlaid.

    Claude backend: draws poly4 upper/lower/mode curves.
    SAM2 backend  : draws the mask boundary as a contour line.
    Both can be combined (e.g. show mask contour + poly4 on same plot).
    """
    tof_lo, tof_hi = tof_range
    rm_lo,  rm_hi  = rm_range

    # Build scatter histogram for the background plot (always log-scale jet)
    plot_tof_edges = np.arange(tof_lo, tof_hi + 5, 5)
    plot_rm_edges  = np.arange(rm_lo,  rm_hi  + 5, 5)
    h2d, _, _ = np.histogram2d(tof_bin, rm_bin,
                                bins=[plot_tof_edges, plot_rm_edges])
    h2d_masked = np.ma.masked_where(h2d == 0, h2d)

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.pcolormesh(plot_tof_edges, plot_rm_edges, h2d_masked.T,
                  norm=mcolors.LogNorm(vmin=1), cmap="jet", rasterized=True)

    title_parts = []

    # ── SAM2 mask boundary ────────────────────────────────────────────────────
    if seg_mask is not None and tof_edges is not None and rm_edges is not None:
        H, W = seg_mask.shape
        # Bin centres in physics units (mask was built with these edges)
        t_centres = 0.5 * (tof_edges[:-1] + tof_edges[1:])  # (W,)
        r_centres = 0.5 * (rm_edges[:-1]  + rm_edges[1:])   # (H,)
        # mask row 0 = rm_edges[-1]; contour needs row 0 = rm_edges[0]
        mask_plot = seg_mask[::-1]   # flip so row 0 = low RefMult = origin
        ax.contour(
            t_centres, r_centres, mask_plot.astype(float),
            levels=[0.5], colors=[contour_color], linewidths=[2.0],
        )
        title_parts.append("SAM2 contour")

    # ── poly4 curves (Claude backend) ────────────────────────────────────────
    if high_coeffs is not None and low_coeffs is not None:
        t_plot = np.linspace(tof_lo + 5, tof_hi - 5, 400)
        ax.plot(t_plot, eval_poly4(t_plot, high_coeffs),
                "r-",  lw=2.0, label="upper cut", zorder=3)
        ax.plot(t_plot, eval_poly4(t_plot, low_coeffs),
                "b-",  lw=2.0, label="lower cut", zorder=3)
        if mode_coeffs is not None:
            ax.plot(t_plot, eval_poly4(t_plot, mode_coeffs),
                    "w--", lw=1.4, alpha=0.85, label="mode", zorder=3)
        ax.legend(fontsize=10, loc="upper left")
        title_parts.append("poly4 cuts")

    ax.set_xlim(tof_lo, tof_hi)
    ax.set_ylim(rm_lo,  rm_hi)
    ax.set_xlabel("nBTOFMatch", fontsize=12)
    ax.set_ylabel("RefMult",    fontsize=12)
    ax.set_title(
        (", ".join(title_parts) if title_parts else "boundaries") +
        f" — Vz [{vz_lo}, {vz_hi}] cm",
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"    QA overlay → {out_path.name}")


# ── main entry point ──────────────────────────────────────────────────────────

def run_step1_image(
    events: dict,
    config: dict,
    output_dir: Path,
    backend: str = "claude",
    sam2_checkpoint: Optional[str] = None,
    sam2_cfg: str = "sam2_hiera_t",
    sam2_mask_threshold: float = 0.0,
    render_dir: Optional[Path] = None,
    claude_model: str = "claude-sonnet-4-6",
    sam2_contour_color: str = "lime",
) -> dict:
    """
    Pileup rejection via image segmentation — parallel to sigma-clipping step 1.

    Claude backend outputs
    ----------------------
      step1_image.npz              filtered event arrays
      step1_image_meta.yaml        metrics
      step1_image_cut_params.yaml  per-Vz-bin poly4 coefficients

    SAM2 backend outputs
    --------------------
      step1_image.npz              filtered event arrays
      step1_image_meta.yaml        metrics
      step1_image_cut_params.yaml  per-Vz-bin mask metadata (coverage, seed, edges)
      step1_image_masks.npz        per-Vz-bin bool masks (key = Vz label)
      plots/sam2_input_Vz*.png     log1p uint8 images fed to SAM2 (for inspection)
      plots/overlay_Vz*.png        scatter + mask contour
    """
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    if render_dir is None:
        render_dir = output_dir / "segment_images"
    ensure_dir(render_dir)

    pileup_cfg   = config.get("pileup", {})
    vz_edges     = pileup_cfg.get("vz_bin_edges", [-145, -87, -29, 29, 87, 145])
    tof_ranges_l = pileup_cfg.get("tof_fit_ranges",
                                  [[10, 260], [10, 300], [10, 300], [10, 300], [10, 260]])
    vz_bins = list(zip(vz_edges[:-1], vz_edges[1:]))

    vz  = events["vz"]
    rm  = events["refmult"]
    tof = events["tof_match"]

    cut_params: Dict[str, dict] = {}
    sam2_masks: Dict[str, np.ndarray] = {}   # label → bool mask (SAM2 only)

    # keep array is filled per-Vz-bin for SAM2 (direct mask), or deferred for Claude
    keep = np.ones(len(rm), dtype=bool)
    per_bin = []

    for idx, (vz_lo, vz_hi) in enumerate(vz_bins):
        label    = f"Vz[{vz_lo},{vz_hi}]"
        tof_rng  = tof_ranges_l[idx] if idx < len(tof_ranges_l) else [10, 300]
        tof_range = (0, int(tof_rng[1]) + 50)

        print(f"\n  [{idx+1}/{len(vz_bins)}] {label}")

        mask_vz = (vz >= vz_lo) & (vz < vz_hi)
        rm_bin  = rm[mask_vz]
        tof_bin = tof[mask_vz]
        rm_max  = int(rm_bin.max()) + 10 if len(rm_bin) > 0 else 500
        rm_range = (0, rm_max)

        # ── Claude backend ────────────────────────────────────────────────────
        if backend == "claude":
            image_bytes = render_scatter_image(
                tof_bin, rm_bin, vz_lo, vz_hi,
                tof_range=tof_range, rm_range=rm_range,
            )
            img_name = f"scatter_Vz{int(vz_lo)}_{int(vz_hi)}.png"
            with open(render_dir / img_name, "wb") as fh:
                fh.write(image_bytes)
            print(f"    Rendered → {img_name}")

            print(f"    Querying Claude vision ({claude_model}) ...")
            vision_result = query_claude_vision(
                image_bytes,
                tof_range=tof_range, rm_range=rm_range, model=claude_model,
            )
            print(f"    Notes: {vision_result.get('notes', '—')}")
            mode_c, high_c, low_c = claude_result_to_coeffs(vision_result)

            overlay_name = f"overlay_Vz{int(vz_lo)}_{int(vz_hi)}.png"
            save_qa_overlay(
                tof_bin, rm_bin, vz_lo, vz_hi, tof_range, rm_range,
                render_dir / overlay_name,
                mode_coeffs=mode_c, high_coeffs=high_c, low_coeffs=low_c,
            )

            cut_params[label] = {
                "vz_lo": float(vz_lo), "vz_hi": float(vz_hi),
                "mode_coeffs": mode_c.tolist(),
                "high_coeffs": high_c.tolist(),
                "low_coeffs":  low_c.tolist(),
                "n_slices_fit": -1, "n_slices_failed": 0,
                "backend": backend,
            }
            # Event selection deferred — done after loop using poly4

        # ── SAM2 backend ──────────────────────────────────────────────────────
        elif backend == "sam2":
            if sam2_checkpoint is None:
                raise ValueError("sam2_checkpoint path required for sam2 backend")

            # Build histogram with 1-unit bins → one pixel per (TOF, RefMult) unit
            tof_lo_h, tof_hi_h = tof_range
            rm_lo_h,  rm_hi_h  = rm_range
            h_tof_edges = np.arange(tof_lo_h, tof_hi_h + 1, 1)
            h_rm_edges  = np.arange(rm_lo_h,  rm_hi_h  + 1, 1)
            h2d, _, _ = np.histogram2d(tof_bin, rm_bin,
                                        bins=[h_tof_edges, h_rm_edges])

            # Build log1p uint8 RGB — no matplotlib, no colormap
            img_rgb = build_sam2_image(h2d, h_tof_edges, h_rm_edges)
            H, W = img_rgb.shape[:2]
            print(f"    SAM2 input image: {W}×{H} px  (1 px = 1 unit)")

            # Save SAM2 input for inspection (as-is, no colormap applied)
            from PIL import Image as _PIL
            sam2_in_path = render_dir / f"sam2_input_Vz{int(vz_lo)}_{int(vz_hi)}.png"
            _PIL.fromarray(img_rgb).save(sam2_in_path)
            print(f"    SAM2 input saved → {sam2_in_path.name}")

            # Seed: median RefMult near TOF≈100 (well inside the main band)
            near     = (tof_bin >= 80) & (tof_bin <= 120)
            seed_tof = 100.0
            seed_rm  = float(np.median(rm_bin[near])) if near.any() else 150.0
            print(f"    SAM2 seed: TOF={seed_tof:.0f}, RM={seed_rm:.1f}")

            seg_mask = query_sam2(
                img_rgb, seed_tof, seed_rm,
                h_tof_edges, h_rm_edges,
                checkpoint_path=sam2_checkpoint, model_cfg=sam2_cfg,
                mask_threshold=sam2_mask_threshold,
            )
            coverage = float(seg_mask.mean())
            print(f"    Mask coverage: {coverage*100:.1f}%")

            if coverage < 0.005:
                raise ValueError(
                    f"SAM2 mask coverage {coverage*100:.2f}% too low — "
                    "seed point likely missed the main band. "
                    f"Inspect: {sam2_in_path}"
                )

            # Apply mask immediately via bin-index lookup (works for any shape)
            in_band        = apply_sam2_mask(tof_bin, rm_bin, seg_mask,
                                             h_tof_edges, h_rm_edges)
            keep[mask_vz]  = in_band
            n_in_bin       = int(mask_vz.sum())
            n_pass         = int(in_band.sum())
            per_bin.append({
                "vz_label": label,
                "n_in": n_in_bin, "n_pass": n_pass,
                "frac_cut": float((n_in_bin - n_pass) / max(n_in_bin, 1)),
                "n_slices_fit": -1, "n_slices_failed": 0,
            })

            sam2_masks[label] = seg_mask

            overlay_name = f"overlay_Vz{int(vz_lo)}_{int(vz_hi)}.png"
            save_qa_overlay(
                tof_bin, rm_bin, vz_lo, vz_hi, tof_range, rm_range,
                render_dir / overlay_name,
                seg_mask=seg_mask, tof_edges=h_tof_edges, rm_edges=h_rm_edges,
                contour_color=sam2_contour_color,
            )

            cut_params[label] = {
                "vz_lo": float(vz_lo), "vz_hi": float(vz_hi),
                "backend": backend,
                "coverage": coverage,
                "seed_tof": seed_tof, "seed_rm": seed_rm,
                "tof_bin_width": 1, "rm_bin_width": 1,
                "mask_shape": list(seg_mask.shape),
                "n_slices_fit": -1, "n_slices_failed": 0,
            }

        else:
            raise ValueError(f"Unknown backend '{backend}'. Use 'claude' or 'sam2'.")

    # ── Claude: deferred event selection via poly4 ────────────────────────────
    if backend == "claude":
        for label, cp in cut_params.items():
            mask_vz = (vz >= cp["vz_lo"]) & (vz < cp["vz_hi"])
            tof_f   = tof[mask_vz].astype(float)
            rm_f    = rm[mask_vz].astype(float)
            rm_high = eval_poly4(tof_f, np.array(cp["high_coeffs"]))
            rm_low  = eval_poly4(tof_f, np.array(cp["low_coeffs"]))
            in_band = (rm_f >= rm_low) & (rm_f <= rm_high)
            keep[mask_vz] = in_band
            n_in_bin = int(mask_vz.sum())
            n_pass   = int(in_band.sum())
            per_bin.append({
                "vz_label": label,
                "n_in": n_in_bin, "n_pass": n_pass,
                "frac_cut": float((n_in_bin - n_pass) / max(n_in_bin, 1)),
                "n_slices_fit": -1, "n_slices_failed": 0,
            })

    # ── Save results ──────────────────────────────────────────────────────────
    n_in  = len(rm)
    n_out = int(keep.sum())
    frac  = float((n_in - n_out) / n_in)

    arrays_out: dict = {k: v[keep] for k, v in events.items()}

    meta = {
        "metrics": {
            "n_in": n_in, "n_out": n_out,
            "frac_pileup_cut": frac,
            "per_vz_bin": per_bin,
        },
        "backend": backend,
    }

    save_step_result(arrays_out, meta, output_dir, "step1_image")
    save_yaml(cut_params, output_dir, "step1_image_cut_params")

    if sam2_masks:
        np.savez_compressed(
            output_dir / "step1_image_masks.npz",
            **{k.replace("[", "").replace("]", "").replace(",", "_"): v
               for k, v in sam2_masks.items()}
        )
        print(f"  Masks saved → {output_dir / 'step1_image_masks.npz'}")

    print(f"\n  Events: {n_in:,} → {n_out:,}  ({100*frac:.2f}% cut)")
    print(f"  Outputs written to: {output_dir}")

    return {
        "cut_params":   cut_params,
        "arrays":       arrays_out,
        "metrics":      meta["metrics"],
        "sam2_masks":   sam2_masks,
        "did_substep2": False,
    }
