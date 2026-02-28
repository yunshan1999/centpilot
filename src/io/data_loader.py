"""
Unified data loader: ROOT (via uproot) or space-delimited text files.
Returns a dict of column_name -> numpy array for all per-event quantities.

Standardized output keys:
  run_id, vz, vr, refmult, tof_match

Special handling:
  - vr is computed from vx/vy if a direct vr branch is absent
"""

import numpy as np
from pathlib import Path
from typing import Union, Dict

REQUIRED_COLUMNS = {"run_id", "vz", "refmult", "tof_match"}
# Optional rate columns for luminosity correction (Step 2)
RATE_COLUMNS = {"bbc_rate", "zdc_rate"}


def load_event_data(
    filepath: Union[str, Path],
    fmt: str,
    columns: dict,
    tree_name: str = "tree",
) -> Dict[str, np.ndarray]:
    """
    Load per-event data from ROOT TTree or text file.

    Parameters
    ----------
    filepath  : path to data file
    fmt       : "root" or "text"
    columns   : mapping of logical name → branch name in file.
                Supported logical names:
                  run_id, vz, vx, vy, vr, refmult, tof_match
                Set branch to null/None to skip (optional columns only).
    tree_name : TTree name (ROOT only)

    Returns
    -------
    dict with standardized keys. vr is always present (computed if needed).
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    fmt = fmt.lower()
    if fmt == "root":
        raw = _load_root(filepath, tree_name, columns)
    elif fmt == "text":
        raw = _load_text(filepath, columns)
    else:
        raise ValueError(f"Unknown format '{fmt}'. Use 'root' or 'text'.")

    # Compute vr from vx/vy if not loaded directly
    if "vr" not in raw or raw["vr"] is None:
        vx = raw.pop("vx", None)
        vy = raw.pop("vy", None)
        if vx is not None and vy is not None:
            raw["vr"] = np.sqrt(vx.astype(np.float32)**2 +
                                vy.astype(np.float32)**2)
        else:
            n = len(next(iter(raw.values())))
            raw["vr"] = np.zeros(n, dtype=np.float32)
            print("Warning: no vr/vx/vy found — vr set to 0 (no radial cut)")
    else:
        raw.pop("vx", None)
        raw.pop("vy", None)

    _validate(raw, filepath)
    return raw


def _load_root(filepath: Path, tree_name: str, columns: dict) -> dict:
    """Load from ROOT TTree using uproot."""
    try:
        import uproot
    except ImportError:
        raise ImportError("uproot is required for ROOT files: pip install uproot")

    with uproot.open(filepath) as f:
        if tree_name in f:
            tree = f[tree_name]
        else:
            # Find any TTree automatically
            trees = [k for k, v in f.items()
                     if hasattr(v, "keys") and hasattr(v, "arrays")]
            if not trees:
                raise ValueError(f"No TTree found in {filepath}")
            tree = f[trees[0]]
            print(f"Note: using tree '{trees[0]}' (requested '{tree_name}')")

        branch_names = set(tree.keys())
        result = {}
        n = tree.num_entries

        for logical, branch in columns.items():
            # null branch in config → skip this column
            if branch is None:
                continue

            if branch in branch_names:
                arr = tree[branch].array(library="np")
                result[logical] = arr.astype(_dtype_for(logical))
            else:
                if logical in REQUIRED_COLUMNS:
                    raise ValueError(
                        f"Required branch '{branch}' (for '{logical}') "
                        f"not found in tree.\nAvailable: {sorted(branch_names)}"
                    )
                # Optional — fill with zeros
                result[logical] = np.zeros(n, dtype=_dtype_for(logical))

    return result


def _load_text(filepath: Path, columns: dict) -> dict:
    """
    Load from whitespace-delimited text file.
    Expects header line: # col1 col2 ...
    """
    with open(filepath) as f:
        header_line = f.readline().strip().lstrip("#").split()

    data = np.loadtxt(filepath, comments="#")
    if data.ndim == 1:
        data = data.reshape(1, -1)

    result = {}
    for logical, colname in columns.items():
        if colname is None:
            continue
        if colname in header_line:
            idx = header_line.index(colname)
            result[logical] = data[:, idx].astype(_dtype_for(logical))
        else:
            if logical in REQUIRED_COLUMNS:
                raise ValueError(
                    f"Required column '{colname}' (for '{logical}') "
                    f"not found in header.\nHeader: {header_line}"
                )
            result[logical] = np.zeros(len(data), dtype=_dtype_for(logical))

    return result


def _dtype_for(logical_name: str) -> type:
    int_cols = {"run_id", "refmult", "tof_match"}
    return np.int32 if logical_name in int_cols else np.float32


def _is_optional(logical_name: str) -> bool:
    """Return True if this column is optional (absent → zeros, not an error)."""
    return logical_name not in REQUIRED_COLUMNS


def _validate(events: dict, filepath: Path) -> None:
    for col in REQUIRED_COLUMNS:
        if col not in events:
            raise ValueError(
                f"Missing required column '{col}' after loading {filepath}"
            )
    lengths = {k: len(v) for k, v in events.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Column length mismatch: {lengths}")
    n = list(lengths.values())[0]
    print(f"Loaded {n:,} events from {filepath}")
