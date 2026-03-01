"""
Lightweight session state for the conversational orchestrator.

No event arrays in memory — only metadata, config, and conversation history.
"""

import json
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
        return session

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


# Step-specific completion indicators (any one present = step done)
_STEP_INDICATORS = {
    "step1": ["step1.npz"],
    "step2": ["step2.npz"],
    "step3": ["step3.npz"],
    "step4": ["step4.npz", "glauber_table.npz", "best_fit_params.yaml"],
    "step5": ["step5.npz", "centrality_table.yaml"],
}


def detect_completed_steps(output_dir: Path) -> list:
    """Scan output_dir for completed step results."""
    completed = []
    for step in STEP_ORDER:
        step_dir = output_dir / step
        indicators = _STEP_INDICATORS.get(step, [f"{step}.npz"])
        if any((step_dir / f).exists() for f in indicators):
            completed.append(step)
    return completed


def load_step_metrics(output_dir: Path, step: str) -> dict:
    """Load step metadata YAML from disk. Returns {} if not found."""
    # Try common naming patterns
    for pattern in [f"{step}_meta.yaml", f"{step}_metrics.yaml"]:
        path = output_dir / step / pattern
        if path.exists():
            with open(path) as f:
                return yaml.safe_load(f) or {}
    return {}
