"""
Claude Sonnet coding agent for proposing code changes.

Single-turn: description + context files → proposed changes.
User must approve before any changes are applied.
"""

import os
from pathlib import Path

import anthropic


SYSTEM_PROMPT = """\
You are a Python developer working on a physics analysis pipeline for the STAR
experiment (Au+Au centrality determination). The codebase uses numpy, scipy,
matplotlib, uproot, and emcee.

When asked to make a code change:
1. Read the provided context files carefully.
2. Propose specific, minimal changes — only what's needed.
3. Format your response as a JSON object with this structure:
   {
     "summary": "Brief description of what the change does",
     "changes": [
       {
         "file": "relative/path/to/file.py",
         "action": "edit",  // "edit" or "create"
         "description": "What this change does",
         "content": "Full new file content (for create) or unified diff (for edit)"
       }
     ]
   }
4. For edits, show a unified diff (--- a/file, +++ b/file, @@ lines).
5. For new files, provide the complete file content.
6. Do not make changes beyond what was requested.
"""


class Programmer:
    def __init__(self):
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set. Set it in .env or environment."
            )
        self.client = anthropic.Anthropic(api_key=api_key)

    def propose_change(
        self,
        description: str,
        context_files: list[str] | None = None,
    ) -> dict:
        """
        Propose code modifications based on a description.

        Returns: {"summary": str, "changes": [...], "raw_response": str}
        """
        # Read context files
        file_blocks = []
        for fpath in (context_files or []):
            path = Path(fpath)
            if not path.is_absolute():
                path = Path.cwd() / path
            if path.exists():
                content = path.read_text()
                file_blocks.append(f"--- {fpath} ---\n{content}\n")
            else:
                file_blocks.append(f"--- {fpath} --- (file not found)\n")

        context_str = "\n".join(file_blocks) if file_blocks else "(no context files)"

        user_message = (
            f"Context files:\n\n{context_str}\n\n"
            f"Requested change:\n{description}"
        )

        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )

        raw = response.content[0].text

        # Try to parse JSON from response
        result = _parse_response(raw)
        result["raw_response"] = raw
        return result


def _parse_response(text: str) -> dict:
    """Extract JSON from the model's response text."""
    import json

    # Try direct JSON parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find JSON block in markdown
    import re
    match = re.search(r"```(?:json)?\s*\n({.*?})\s*\n```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Fallback
    return {"summary": "Could not parse structured response", "changes": []}
