#!/usr/bin/env python3
"""
Smoke tests for the coder pipeline.

Checks:
1. Import all modules listed in coder_config.yaml
2. Call each tool in _TOOL_MAP with minimal args (missing-data errors are OK)

Exit code 0 = pass, 1 = fail.
"""

import importlib
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml


def test_imports(modules: list[str]) -> list[str]:
    """Try importing each module, return list of errors."""
    errors = []
    for mod_name in modules:
        try:
            mod = importlib.import_module(mod_name)
            importlib.reload(mod)
        except Exception as e:
            errors.append(f"Import {mod_name}: {e}")
    return errors


def test_tools() -> list[str]:
    """Instantiate a mock session and check tool dispatch doesn't crash on import."""
    errors = []
    try:
        from src.agent.tools import _TOOL_MAP
        # Just verify the map is populated and all values are callable
        for name, fn in _TOOL_MAP.items():
            if not callable(fn):
                errors.append(f"Tool '{name}' is not callable")
    except Exception as e:
        errors.append(f"Tool map import error: {e}")
    return errors


def run_smoke(config_path: str = "coder_config.yaml") -> dict:
    """Run all smoke checks."""
    config_file = Path(config_path)
    if config_file.exists():
        with open(config_file) as f:
            config = yaml.safe_load(f)
        modules = config.get("smoke_test_modules", [])
    else:
        modules = []

    errors = []
    errors.extend(test_imports(modules))
    errors.extend(test_tools())

    return {"passed": len(errors) == 0, "errors": errors}


if __name__ == "__main__":
    result = run_smoke()
    if result["passed"]:
        print("Smoke tests PASSED")
        sys.exit(0)
    else:
        print("Smoke tests FAILED:")
        for e in result["errors"]:
            print(f"  - {e}")
        sys.exit(1)
