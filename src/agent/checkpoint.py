"""
Pipeline checkpoint: LLM QA analysis + human approval gate.

Flow:
  1. Build step-specific prompt from metrics
  2. Query LLM (or skip if disabled)
  3. Display analysis to user
  4. Prompt for [A]pprove / [R]eject / [O]verride / [J]ust adjust
  5. Log decision + LLM response to JSONL file
  6. Return decision string

Decisions:
  "approve"   → continue pipeline
  "reject"    → halt pipeline (user investigates)
  "override"  → continue despite LLM concerns (logged)
  "adjust"    → user adjusts config, step reruns (handled by orchestrator)
"""

import json
import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

from .llm_client import BaseLLMClient
from .prompts import SYSTEM_PROMPT, PROMPT_BUILDERS


class Decision(str, Enum):
    APPROVE   = "approve"
    REJECT    = "reject"
    OVERRIDE  = "override"
    ADJUST    = "adjust"


class PipelineCheckpoint:
    def __init__(
        self,
        client: BaseLLMClient,
        agent_config: dict,
        energy_gev: float,
        log_path: Optional[Path] = None,
    ):
        self.client = client
        self.cfg = agent_config
        self.energy_gev = energy_gev
        self.log_path = log_path
        self._enabled = agent_config.get("enabled", True)
        self._require_approval = agent_config.get("require_approval", True)
        self._non_interactive = agent_config.get("non_interactive", False)

    def run(self, step_name: str, metrics: dict) -> Decision:
        """
        Run a checkpoint for the given step.

        Parameters
        ----------
        step_name : "step0" ... "step4"
        metrics   : dict of numerical results from the pipeline step

        Returns
        -------
        Decision enum value
        """
        # Build prompt
        builder = PROMPT_BUILDERS.get(step_name)
        if builder is None:
            print(f"Warning: no prompt builder for '{step_name}', auto-approving.")
            return Decision.APPROVE

        user_message = builder(metrics, self.energy_gev)

        # Query LLM
        if self._enabled:
            try:
                llm_response = self.client.query(SYSTEM_PROMPT, user_message)
            except Exception as e:
                llm_response = f"[LLM query failed: {e}]"
        else:
            llm_response = "[Agent disabled]"

        # Display
        self._display(step_name, user_message, llm_response)

        # Parse LLM recommendation (for non-interactive auto mode)
        llm_recommends_reject = "INVESTIGATE" in llm_response.upper()

        # Get decision
        if self._non_interactive:
            decision = Decision.REJECT if llm_recommends_reject else Decision.APPROVE
            print(f"[Non-interactive] Auto-{'rejecting' if decision == Decision.REJECT else 'approving'}.")
        elif not self._require_approval:
            decision = Decision.APPROVE
        else:
            decision = self._prompt_user()

        # Log
        self._log(step_name, metrics, user_message, llm_response, decision)

        return decision

    def _display(self, step_name: str, user_message: str, llm_response: str) -> None:
        width = 70
        print("\n" + "=" * width)
        print(f"  CHECKPOINT: {step_name.upper()}")
        print("=" * width)
        if self._enabled:
            print("\n[LLM Analysis]")
            print(llm_response)
        print("=" * width)

    def _prompt_user(self) -> Decision:
        import sys
        if not sys.stdin.isatty():
            print("  (non-interactive: auto-approving)")
            return Decision.APPROVE
        options = {
            "a": Decision.APPROVE,
            "r": Decision.REJECT,
            "o": Decision.OVERRIDE,
            "j": Decision.ADJUST,
        }
        while True:
            try:
                raw = input(
                    "\nDecision: [A]pprove / [R]eject / [O]verride / "
                    "[J]ust adjust config? "
                ).strip().lower()
            except (EOFError, OSError):
                print("  (non-interactive: auto-approving)")
                return Decision.APPROVE
            if raw in options:
                return options[raw]
            print("  Please enter A, R, O, or J.")

    def _log(
        self,
        step_name: str,
        metrics: dict,
        user_message: str,
        llm_response: str,
        decision: Decision,
    ) -> None:
        if self.log_path is None:
            return
        entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "step": step_name,
            "decision": decision.value,
            "llm_response": llm_response,
            "metrics_summary": _summarize_metrics(metrics),
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")


def _summarize_metrics(metrics: dict) -> dict:
    """Strip large arrays from metrics for concise logging."""
    skip_keys = {"centrality_table", "per_vz_bin", "ratios", "flat_chain"}
    return {k: v for k, v in metrics.items()
            if k not in skip_keys and not isinstance(v, (list, dict))}
