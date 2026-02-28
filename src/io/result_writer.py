"""
Save and load intermediate pipeline results.
Arrays → .npz, scalars/metadata → .yaml alongside.
"""

import numpy as np
import yaml
from pathlib import Path
from typing import Union, Dict, Any


def ensure_dir(path: Union[str, Path]) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_arrays(
    arrays: Dict[str, np.ndarray],
    output_dir: Union[str, Path],
    filename: str,
) -> Path:
    """Save dict of numpy arrays as compressed .npz."""
    output_dir = ensure_dir(output_dir)
    path = output_dir / f"{filename}.npz"
    np.savez_compressed(path, **arrays)
    return path


def load_arrays(
    output_dir: Union[str, Path],
    filename: str,
) -> Dict[str, np.ndarray]:
    """Load .npz file, returns dict of arrays."""
    path = Path(output_dir) / f"{filename}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Result file not found: {path}")
    return dict(np.load(path, allow_pickle=False))


def save_yaml(
    data: dict,
    output_dir: Union[str, Path],
    filename: str,
) -> Path:
    """Save Python dict (scalars, lists, strings) as YAML."""
    output_dir = ensure_dir(output_dir)
    path = output_dir / f"{filename}.yaml"
    # Convert numpy scalars to native Python for YAML serialization
    data_clean = _clean_for_yaml(data)
    with open(path, "w") as f:
        yaml.dump(data_clean, f, default_flow_style=False, sort_keys=False)
    return path


def load_yaml(
    output_dir: Union[str, Path],
    filename: str,
) -> dict:
    """Load YAML file as Python dict."""
    path = Path(output_dir) / f"{filename}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"YAML file not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f)


def save_step_result(
    arrays: Dict[str, np.ndarray],
    metadata: dict,
    output_dir: Union[str, Path],
    step_name: str,
) -> None:
    """
    Convenience: save arrays + metadata for one pipeline step.
    Creates output_dir/{step_name}.npz and output_dir/{step_name}_meta.yaml
    """
    if arrays:
        save_arrays(arrays, output_dir, step_name)
    if metadata:
        save_yaml(metadata, output_dir, f"{step_name}_meta")


def load_step_result(
    output_dir: Union[str, Path],
    step_name: str,
) -> dict:
    """Load arrays + metadata for one step, merged into one dict."""
    result = {}
    arr_path = Path(output_dir) / f"{step_name}.npz"
    meta_path = Path(output_dir) / f"{step_name}_meta.yaml"
    if arr_path.exists():
        result.update(load_arrays(output_dir, step_name))
    if meta_path.exists():
        result.update(load_yaml(output_dir, f"{step_name}_meta"))
    return result


def load_step_arrays(
    output_dir: Union[str, Path],
    step_name: str,
) -> Dict[str, np.ndarray]:
    """Load only the numpy arrays for one step (no scalar metadata)."""
    return load_arrays(output_dir, step_name)


def _clean_for_yaml(obj: Any) -> Any:
    """Recursively convert numpy types to native Python for YAML."""
    if isinstance(obj, dict):
        return {k: _clean_for_yaml(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_for_yaml(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj
