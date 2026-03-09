"""
4-stage coder pipeline: Planner -> Coder -> Reviewer -> Tester.

All LLMs via Groq (free tier, OpenAI-compatible).
Tester is pure Python (import + smoke test, no LLM).
"""

import ast
import datetime
import fnmatch
import importlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Optional

import yaml


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_coder_config(path: str = "coder_config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# LLM call (Groq via OpenAI SDK)
# ---------------------------------------------------------------------------

_PROVIDER_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "deepseek": "https://api.deepseek.com",
}


def _call_llm(messages: list[dict], config: dict, max_retries: int = 3) -> str:
    """Call an OpenAI-compatible LLM with simple retry on 429."""
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ[config["api_key_env"]],
        base_url=_PROVIDER_URLS[config["provider"]],
    )

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=config["model"],
                messages=messages,
            )
            text = response.choices[0].message.content
            # Strip <think>...</think> tags from reasoning models (qwen)
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
            return text
        except Exception as e:
            if "429" in str(e) and attempt < max_retries - 1:
                time.sleep(5)
                continue
            raise

    return ""


# ---------------------------------------------------------------------------
# Prompts — shared preamble
# ---------------------------------------------------------------------------

def _build_preamble(config: dict) -> str:
    frozen = config.get("frozen_files", [])
    allowed = config.get("allowed_dirs", [])
    return (
        "You are working on a Python physics analysis pipeline (STAR Au+Au centrality).\n"
        "The codebase uses numpy, scipy, matplotlib, uproot, emcee.\n\n"
        f"FROZEN FILES (never modify): {frozen}\n"
        f"ALLOWED DIRECTORIES: {allowed}\n"
    )


# ---------------------------------------------------------------------------
# Stage 1: Planner
# ---------------------------------------------------------------------------

_PLANNER_INSTRUCTIONS = """\
Analyze the user's request and produce a structured plan.

Output ONLY valid JSON (no markdown fences, no prose outside JSON):
{
  "summary": "Brief description of what needs to change",
  "files": [
    {
      "path": "relative/path/to/file.py",
      "action": "edit" or "create",
      "description": "What changes to make in this file"
    }
  ],
  "constraints": "Any important constraints or risks",
  "order": "Suggested order of changes"
}

Rules:
- Never include FROZEN files in your plan
- Only plan changes in ALLOWED directories
- Be specific about what to change in each file
- Minimal changes only — do not refactor beyond what's needed
"""


def plan_changes(description: str, context_files: list[str], config: dict) -> dict:
    preamble = _build_preamble(config)

    file_blocks = []
    for fpath in context_files:
        path = Path(fpath)
        if not path.is_absolute():
            path = Path.cwd() / path
        if path.exists():
            content = path.read_text()
            file_blocks.append(f"--- {fpath} ---\n{content}\n")
        else:
            file_blocks.append(f"--- {fpath} --- (file not found)\n")

    context_str = "\n".join(file_blocks) if file_blocks else "(no context files)"

    messages = [
        {"role": "system", "content": preamble + "\n" + _PLANNER_INSTRUCTIONS},
        {"role": "user", "content": f"Context files:\n\n{context_str}\n\nRequest:\n{description}"},
    ]

    raw = _call_llm(messages, config["models"]["planner"])
    return _parse_json(raw)


# ---------------------------------------------------------------------------
# Stage 2: Coder
# ---------------------------------------------------------------------------

_CODER_INSTRUCTIONS = """\
Generate exact code changes based on the planner's spec.

Output ONLY valid JSON (no markdown fences):
{
  "summary": "Brief description of changes made",
  "changes": [
    {
      "file": "relative/path/to/file.py",
      "action": "edit" or "create",
      "description": "What this change does",
      "edits": [
        {
          "old_string": "exact text currently in the file (verbatim, including whitespace)",
          "new_string": "replacement text"
        }
      ]
    }
  ]
}

Rules for edits:
- Each edit replaces one exact substring with another
- old_string MUST match the file content EXACTLY (character-for-character, including indentation and newlines)
- Include enough surrounding context in old_string to be unique (at least 2-3 lines)
- old_string must appear exactly ONCE in the file — if it's ambiguous, include more context
- To delete code, set new_string to ""
- To insert code, include the line before and after the insertion point in old_string, and include them plus the new code in new_string
- Multiple edits per file are applied sequentially (each edit sees the result of prior edits)

Rules for creates:
- Omit the "edits" field
- Add a "content" field with the complete file content

General:
- Follow the spec exactly — no extra changes
- Never touch FROZEN files
- If retry feedback is provided, fix those specific issues
"""


def generate_code(
    spec: dict,
    context_files: list[str],
    config: dict,
    previous_feedback: Optional[str] = None,
) -> dict:
    preamble = _build_preamble(config)

    file_blocks = []
    for fpath in context_files:
        path = Path(fpath)
        if not path.is_absolute():
            path = Path.cwd() / path
        if path.exists():
            content = path.read_text()
            file_blocks.append(f"--- {fpath} ---\n{content}\n")

    context_str = "\n".join(file_blocks) if file_blocks else "(no context files)"

    user_msg = f"Planner spec:\n{json.dumps(spec, indent=2)}\n\nContext files:\n\n{context_str}"
    if previous_feedback:
        user_msg += f"\n\nPREVIOUS ATTEMPT FAILED. Fix these issues:\n{previous_feedback}"

    messages = [
        {"role": "system", "content": preamble + "\n" + _CODER_INSTRUCTIONS},
        {"role": "user", "content": user_msg},
    ]

    raw = _call_llm(messages, config["models"]["coder"])
    return _parse_json(raw)


# ---------------------------------------------------------------------------
# Stage 3: Reviewer
# ---------------------------------------------------------------------------

_REVIEWER_INSTRUCTIONS = """\
Review code changes for quality and safety.

Output ONLY valid JSON:
{
  "passed": true/false,
  "feedback": "Explanation if failed, or 'LGTM' if passed",
  "checklist": {
    "security": true/false,
    "minimal": true/false,
    "style": true/false,
    "correctness": true/false,
    "imports": true/false
  }
}

Reject for real issues only:
- Security vulnerabilities (injection, unsafe eval, etc.)
- Clearly broken logic
- Touching files that should not be changed
- Missing imports or syntax errors

Do NOT reject for:
- Style nitpicks
- Missing docstrings
- Minor formatting
"""


def _format_change_for_review(c: dict) -> str:
    if c["action"] == "create":
        return f"--- {c['file']} (create) ---\n{c['content']}"
    edits = c.get("edits", [])
    lines = [f"--- {c['file']} (edit, {len(edits)} replacement(s)) ---"]
    for j, e in enumerate(edits, 1):
        lines.append(f"  [{j}] REPLACE:\n{e['old_string']}\n  WITH:\n{e['new_string']}")
    return "\n".join(lines)


def review_changes(changes: dict, config: dict) -> dict:
    """Review changes through hard gates + LLM review."""
    change_list = changes.get("changes", [])
    frozen = config.get("frozen_files", [])
    allowed = config.get("allowed_dirs", [])

    # Gate 1: FROZEN_FILES
    for change in change_list:
        fpath = change.get("file", "")
        for pattern in frozen:
            if fnmatch.fnmatch(fpath, pattern):
                return {
                    "passed": False,
                    "feedback": f"FROZEN_FILES violation: {fpath} matches pattern '{pattern}'",
                }

    # Gate 2: ALLOWED_DIRS
    for change in change_list:
        fpath = change.get("file", "")
        if not any(fpath.startswith(d) for d in allowed):
            return {
                "passed": False,
                "feedback": f"ALLOWED_DIRS violation: {fpath} not in {allowed}",
            }

    # Gate 3: File existence check (edits must target existing files)
    for change in change_list:
        fpath = change.get("file", "")
        action = change.get("action", "edit")
        if action == "edit" and not Path(fpath).exists():
            return {
                "passed": False,
                "feedback": f"File not found: {fpath} — cannot edit a file that doesn't exist. "
                            "Check the actual project structure.",
            }

    # Gate 4: Syntax check for .py files
    for change in change_list:
        fpath = change.get("file", "")
        if not fpath.endswith(".py"):
            continue
        action = change.get("action", "edit")
        if action == "create":
            try:
                ast.parse(change["content"])
            except SyntaxError as e:
                return {
                    "passed": False,
                    "feedback": f"Syntax error in new file {fpath}: {e}",
                }
        elif action == "edit":
            orig_path = Path(fpath)
            if orig_path.exists():
                edits = change.get("edits", [])
                if not edits:
                    return {"passed": False, "feedback": f"No edits provided for {fpath}"}
                try:
                    patched = _apply_edits_to_string(orig_path.read_text(), edits)
                    ast.parse(patched)
                except ValueError as e:
                    return {
                        "passed": False,
                        "feedback": f"Edit failed for {fpath}: {e}",
                    }
                except SyntaxError as e:
                    return {
                        "passed": False,
                        "feedback": f"Syntax error after edits to {fpath}: {e}",
                    }

    # Gate 5: LLM review
    if config["models"].get("reviewer"):
        preamble = _build_preamble(config)
        diff_text = "\n\n".join(_format_change_for_review(c) for c in change_list)
        messages = [
            {"role": "system", "content": preamble + "\n" + _REVIEWER_INSTRUCTIONS},
            {"role": "user", "content": f"Review these changes:\n\n{diff_text}"},
        ]
        try:
            raw = _call_llm(messages, config["models"]["reviewer"])
            result = _parse_json(raw)
            if not result.get("passed", True):
                return result
        except Exception:
            # LLM review failure is non-fatal — pass through
            pass

    return {"passed": True, "feedback": "All gates passed"}


# ---------------------------------------------------------------------------
# Stage 4: Tester
# ---------------------------------------------------------------------------

def test_changes(config: dict) -> dict:
    """Import check + smoke test. No LLM."""
    errors = []

    # Import check
    for module_name in config.get("smoke_test_modules", []):
        try:
            mod = importlib.import_module(module_name)
            importlib.reload(mod)
        except Exception as e:
            errors.append(f"Import error ({module_name}): {e}")

    # Smoke test
    smoke_path = Path("tests/smoke.py")
    if smoke_path.exists():
        try:
            result = subprocess.run(
                ["python3", str(smoke_path)],
                capture_output=True, text=True, timeout=60,
            )
            if result.returncode != 0:
                errors.append(f"Smoke test failed:\n{result.stderr or result.stdout}")
        except subprocess.TimeoutExpired:
            errors.append("Smoke test timed out (60s)")

    return {"passed": len(errors) == 0, "errors": errors}


# ---------------------------------------------------------------------------
# Diff application + rollback
# ---------------------------------------------------------------------------

def apply_edits(changes: list[dict]) -> list[str]:
    """Apply search-and-replace changes to disk. Returns list of changed file paths."""
    changed_files = []
    for change in changes:
        fpath = change["file"]
        changed_files.append(fpath)
        if change["action"] == "create":
            Path(fpath).parent.mkdir(parents=True, exist_ok=True)
            Path(fpath).write_text(change["content"])
            subprocess.run(["git", "add", fpath], check=False)
        else:
            edits = change.get("edits", [])
            original = Path(fpath).read_text()
            patched = _apply_edits_to_string(original, edits)
            Path(fpath).write_text(patched)
    return changed_files


def rollback(changed_files: list[str]):
    """Revert changed files via git checkout."""
    if changed_files:
        subprocess.run(
            ["git", "checkout", "--"] + changed_files,
            check=False, capture_output=True,
        )


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _log_dir(session) -> Path:
    return session.output_dir / "coder_logs"


def _save_log(session, log_data: dict):
    log_dir = _log_dir(session)
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    log_path = log_dir / f"{ts}.json"
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2, default=str)


def _cleanup_old_logs(session, max_age_days: int = 3):
    log_dir = _log_dir(session)
    if not log_dir.exists():
        return
    cutoff = time.time() - max_age_days * 86400
    for p in log_dir.glob("*.json"):
        if p.stat().st_mtime < cutoff:
            p.unlink()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_coder_pipeline(
    description: str,
    context_files: list[str],
    session,
) -> dict:
    """
    Run the 4-stage coder pipeline.

    Returns {"success": bool, "summary": str, "changes": [...], "attempts": int}
    """
    config = load_coder_config()
    max_retries = config.get("max_retries", 3)
    log_data = {
        "timestamp": datetime.datetime.now().isoformat(),
        "description": description,
        "attempts": [],
        "success": False,
    }

    _cleanup_old_logs(session)

    # Stage 1: Planner (runs once)
    try:
        spec = plan_changes(description, context_files, config)
    except Exception as e:
        summary = f"Planner failed: {e}"
        log_data["error"] = summary
        _save_log(session, log_data)
        return {"success": False, "summary": summary, "changes": [], "attempts": 0}

    n_files = len(spec.get("files", []))
    stage_msgs = [f"Planner — {n_files} file(s) to modify"]

    # Collect all context files (user-provided + planner-identified)
    all_context = list(context_files)
    for f in spec.get("files", []):
        p = f.get("path", "")
        if p and p not in all_context:
            all_context.append(p)

    previous_feedback = None

    for attempt in range(max_retries):
        attempt_log = {"attempt": attempt + 1}

        # Stage 2: Coder
        try:
            changes = generate_code(spec, all_context, config, previous_feedback)
            attempt_log["coder_changes"] = changes
        except Exception as e:
            msg = f"Coder failed: {e}"
            attempt_log["coder_error"] = msg
            log_data["attempts"].append(attempt_log)
            previous_feedback = msg
            continue

        change_list = changes.get("changes", [])
        n_edits = sum(len(c.get("edits", [])) for c in change_list if c.get("action") == "edit")
        n_creates = sum(1 for c in change_list if c.get("action") == "create")
        stage_msgs.append(f"Coder — {n_edits} edit(s), {n_creates} create(s) (attempt {attempt + 1})")

        # Stage 3: Reviewer
        try:
            review = review_changes(changes, config)
            attempt_log["reviewer_result"] = review
        except Exception as e:
            review = {"passed": False, "feedback": f"Review error: {e}"}
            attempt_log["reviewer_result"] = review

        if not review["passed"]:
            stage_msgs.append(f"Reviewer REJECTED: {review['feedback']}")
            previous_feedback = review["feedback"]
            log_data["attempts"].append(attempt_log)
            continue

        stage_msgs.append("Reviewer — passed all gates")

        # Apply diffs
        changed_files = []
        try:
            changed_files = apply_edits(change_list)
        except Exception as e:
            stage_msgs.append(f"Diff application failed: {e}")
            previous_feedback = f"Diff application failed: {e}"
            rollback(changed_files)
            attempt_log["apply_error"] = str(e)
            log_data["attempts"].append(attempt_log)
            continue

        # Stage 4: Tester
        try:
            test_result = test_changes(config)
            attempt_log["tester_result"] = test_result
        except Exception as e:
            test_result = {"passed": False, "errors": [str(e)]}
            attempt_log["tester_result"] = test_result

        if not test_result["passed"]:
            error_msgs = "\n".join(test_result.get("errors", []))
            stage_msgs.append(f"Tester FAILED: {error_msgs}")
            previous_feedback = error_msgs
            rollback(changed_files)
            log_data["attempts"].append(attempt_log)
            continue

        stage_msgs.append("Tester — imports clean, smoke passed")

        # Success
        log_data["attempts"].append(attempt_log)
        log_data["success"] = True
        _save_log(session, log_data)

        summary = "\n".join(stage_msgs) + "\nApplied changes."
        return {
            "success": True,
            "summary": summary,
            "changes": change_list,
            "attempts": attempt + 1,
        }

    # All retries exhausted
    log_data["attempts"].append(attempt_log)
    _save_log(session, log_data)

    summary = "\n".join(stage_msgs) + f"\nFailed after {max_retries} attempts."
    return {
        "success": False,
        "summary": summary,
        "changes": changes.get("changes", []) if changes else [],
        "last_feedback": previous_feedback,
        "attempts": max_retries,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_json(text: str) -> dict:
    """Extract JSON from LLM response text."""
    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try markdown JSON block
    match = re.search(r"```(?:json)?\s*\n({.*?})\s*\n```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Try finding first { ... } block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return {"summary": "Could not parse LLM response", "files": [], "changes": []}


def _apply_edits_to_string(original: str, edits: list[dict]) -> str:
    """Apply a list of {old_string, new_string} edits to a string.
    Raises ValueError if any old_string is not found or is ambiguous.
    """
    result = original
    for i, edit in enumerate(edits):
        old = edit["old_string"]
        new = edit["new_string"]
        count = result.count(old)
        if count == 0:
            raise ValueError(
                f"Edit {i+1}: old_string not found in file. "
                f"First 80 chars: {old[:80]!r}"
            )
        if count > 1:
            raise ValueError(
                f"Edit {i+1}: old_string appears {count} times (ambiguous). "
                f"Include more context. First 80 chars: {old[:80]!r}"
            )
        result = result.replace(old, new, 1)
    return result
