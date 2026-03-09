"""
Lightweight session state for the conversational orchestrator.

No event arrays in memory — only metadata, config, and conversation history.
"""

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


STEP_ORDER = ["step1", "step2", "step3", "step4", "step5"]

STEP_DESCRIPTIONS = {
    "step1": "Data loading + bad run + vertex cuts + pileup rejection",
    "step2": "BBC/ZDC luminosity correction",
    "step3": "Vz correction (h-ratio + bin-by-bin reweighting)",
    "step4": "Glauber MC fitting (grid search or MCMC)",
    "step5": "Centrality definition + trigger efficiency",
}


@dataclass
class Session:
    energy: str
    config: dict
    output_dir: Path
    completed_steps: list = field(default_factory=list)
    step_metrics: dict = field(default_factory=dict)
    messages: list = field(default_factory=list)
    cancel_flag: threading.Event = field(default_factory=threading.Event)
    active_methods: dict = field(default_factory=dict)  # step -> method name
    _log_path: Optional[Path] = field(default=None, repr=False)

    @classmethod
    def create(cls, energy: str, config: dict, fresh: bool = False) -> "Session":
        output_dir = Path(config["output_dir"]) / energy
        output_dir.mkdir(parents=True, exist_ok=True)

        session = cls(
            energy=energy,
            config=config,
            output_dir=output_dir,
            _log_path=output_dir / "conversation_log.jsonl",
        )
        # fresh=True: treat all steps as pending regardless of what's on disk
        session.completed_steps = [] if fresh else detect_completed_steps(output_dir)
        session._fresh = fresh
        # Auto-detect active step1 method from files on disk
        session._detect_active_methods()
        return session

    def _detect_active_methods(self):
        """Detect active method per step from newest file on disk."""
        step1_dir = self.output_dir / "step1"
        if step1_dir.is_dir():
            best_method, best_mtime = None, 0.0
            for method, fname in STEP1_METHODS.items():
                p = step1_dir / fname
                if p.exists() and p.stat().st_mtime > best_mtime:
                    best_method = method
                    best_mtime = p.stat().st_mtime
            # Legacy: if only step1.npz exists (old pipeline)
            if best_method is None:
                legacy = step1_dir / "step1.npz"
                if legacy.exists():
                    best_method = "sigma_clip"
            if best_method:
                self.active_methods["step1"] = best_method

    def step1_npz_name(self) -> str:
        """Return the npz filename for the active step1 method."""
        method = self.active_methods.get("step1", "sigma_clip")
        return STEP1_METHODS.get(method, "step1_sigma_clip.npz")

    @property
    def energy_gev(self) -> float:
        return self.config.get("energy_gev", self.energy)

    @property
    def next_step(self) -> Optional[str]:
        for step in STEP_ORDER:
            if step not in self.completed_steps:
                return step
        return None

    def refresh_completed_steps(self):
        # In fresh mode we still detect newly-written steps (only skip initial pre-existing ones)
        self.completed_steps = detect_completed_steps(self.output_dir)
        self._detect_active_methods()

    def get_step_metrics(self, step: str) -> dict:
        if step in self.step_metrics:
            return self.step_metrics[step]
        metrics = load_step_metrics(self.output_dir, step)
        if metrics:
            self.step_metrics[step] = metrics
        return metrics

    @property
    def notes_path(self) -> Path:
        return self.output_dir / "agent_notes.md"

    def load_notes(self) -> str:
        """Load persistent notes from disk. Returns '' if none yet."""
        if self.notes_path.exists():
            return self.notes_path.read_text().strip()
        return ""

    def save_notes(self, content: str) -> None:
        """Overwrite notes file with new content."""
        self.notes_path.write_text(content.strip() + "\n")

    def log_message(self, role: str, content: str):
        if self._log_path is None:
            return
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "role": role,
            "content": content[:2000],
        }
        with open(self._log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")


# Known method variants per step (method_name → npz filename)
STEP1_METHODS = {
    "sigma_clip": "step1_sigma_clip.npz",
    "image_seg":  "step1_image_seg.npz",
}

# Step-specific completion indicators (any one present = step done)
_STEP_INDICATORS = {
    "step1": list(STEP1_METHODS.values()) + ["step1.npz"],  # legacy compat
    "step2": ["step2.npz"],
    "step3": ["step3.npz"],
    "step4": ["step4.npz", "glauber_table.npz", "best_fit_params.yaml"],
    "step5": ["step5.npz", "centrality_table.yaml"],
}


def _newest_indicator_mtime(step_dir: Path, indicators: list) -> float:
    """Return the newest mtime among existing indicator files, or 0."""
    mtimes = []
    for f in indicators:
        p = step_dir / f
        if p.exists():
            mtimes.append(p.stat().st_mtime)
    return max(mtimes) if mtimes else 0.0


def detect_completed_steps(output_dir: Path) -> list:
    """Scan output_dir for completed step results.

    A step is only marked complete if its indicator files exist AND are
    newer than the previous step's indicators.  This prevents stale
    results from an earlier pipeline run from showing as "done".
    """
    completed = []
    prev_mtime = 0.0
    for step in STEP_ORDER:
        step_dir = output_dir / step
        indicators = _STEP_INDICATORS.get(step, [f"{step}.npz"])
        mtime = _newest_indicator_mtime(step_dir, indicators)
        if mtime > 0 and mtime >= prev_mtime:
            completed.append(step)
            prev_mtime = mtime
        else:
            # Once a step is missing or stale, all downstream steps are stale
            break
    return completed


def load_step_metrics(output_dir: Path, step: str) -> dict:
    """Load step metadata YAML from disk. Returns {} if not found."""
    patterns = [f"{step}_meta.yaml", f"{step}_metrics.yaml"]
    # step1 uses method-named files — also check those
    if step == "step1":
        for method_npz in STEP1_METHODS.values():
            stem = method_npz.replace(".npz", "")
            patterns.insert(0, f"{stem}_meta.yaml")
    for pattern in patterns:
        path = output_dir / step / pattern
        if path.exists():
            with open(path) as f:
                return yaml.safe_load(f) or {}
    return {}
