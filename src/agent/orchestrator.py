"""
Gemini-based orchestrator agent with tool-use loop.

Uses google-generativeai 0.8.x SDK with function calling.
Conversation history is persisted to disk and resumed on reconnect.
Context is trimmed to the last MAX_HISTORY_TURNS to keep responses fast.
"""

import json
import os
import time

import google.generativeai as genai
from google.generativeai import protos

from .session import Session
from .system_prompt import build_system_prompt
from .tools import TOOL_DECLARATIONS, dispatch_tool


# Keep the last N real user turns in the active Gemini chat.
# Each turn = one user text message + all its tool calls + model reply.
# Lower = faster responses; higher = more context retained.
MAX_HISTORY_TURNS = 20

# Type string → proto enum
_TYPE_MAP = {
    "STRING": protos.Type.STRING,
    "NUMBER": protos.Type.NUMBER,
    "INTEGER": protos.Type.INTEGER,
    "BOOLEAN": protos.Type.BOOLEAN,
    "ARRAY": protos.Type.ARRAY,
    "OBJECT": protos.Type.OBJECT,
}


# ---------------------------------------------------------------------------
# History serialization helpers
# ---------------------------------------------------------------------------

def _to_plain(obj) -> object:
    """Recursively convert proto-plus MapComposite/ListComposite to plain Python."""
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def _serialize_history(history: list) -> list:
    """Convert Gemini chat history to a JSON-serializable list."""
    result = []
    for content in history:
        parts = []
        for part in content.parts:
            text = part.text
            fc = part.function_call
            fr = part.function_response

            if text:
                parts.append({"text": text})
            elif fc and fc.name:
                parts.append({"function_call": {
                    "name": fc.name,
                    "args": _to_plain(dict(fc.args)),
                }})
            elif fr and fr.name:
                parts.append({"function_response": {
                    "name": fr.name,
                    "response": _to_plain(dict(fr.response)),
                }})

        if parts:
            result.append({"role": content.role, "parts": parts})
    return result


def _deserialize_history(data: list) -> list:
    """Convert a serialized list back to protos.Content objects."""
    contents = []
    for item in data:
        parts = []
        for p in item.get("parts", []):
            if "text" in p:
                parts.append(protos.Part(text=p["text"]))
            elif "function_call" in p:
                fc = p["function_call"]
                parts.append(protos.Part(
                    function_call=protos.FunctionCall(
                        name=fc["name"],
                        args=fc.get("args", {}),
                    )
                ))
            elif "function_response" in p:
                fr = p["function_response"]
                parts.append(protos.Part(
                    function_response=protos.FunctionResponse(
                        name=fr["name"],
                        response=fr.get("response", {}),
                    )
                ))
        if parts:
            contents.append(protos.Content(role=item["role"], parts=parts))
    return contents


def _trim_history(history: list, max_turns: int) -> list:
    """
    Keep only the last `max_turns` real conversational turns.
    A turn starts at a user Content whose parts contain text (not a function response).
    Everything from that point onwards is kept intact.
    """
    turn_starts = [
        i for i, c in enumerate(history)
        if c.role == "user" and any(p.text for p in c.parts)
    ]
    if len(turn_starts) <= max_turns:
        return history
    cutoff = turn_starts[-max_turns]
    return history[cutoff:]


# ---------------------------------------------------------------------------
# Tool schema builder
# ---------------------------------------------------------------------------

def _build_schema(pdef: dict) -> protos.Schema:
    raw_type = pdef.get("type")
    if raw_type is None:
        ptype = protos.Type.TYPE_UNSPECIFIED
    else:
        ptype = _TYPE_MAP.get(raw_type.upper(), protos.Type.STRING)
    kwargs = dict(type_=ptype, description=pdef.get("description", ""))
    if "enum" in pdef:
        kwargs["enum"] = pdef["enum"]
    if ptype == protos.Type.ARRAY:
        item_def = pdef.get("items", {})
        item_type = _TYPE_MAP.get(
            item_def.get("type", "string").upper(), protos.Type.STRING
        )
        kwargs["items"] = protos.Schema(type_=item_type)
    return protos.Schema(**kwargs)


def _build_gemini_tools(declarations: list) -> list[protos.Tool]:
    """Convert tool declaration dicts → protos.Tool list."""
    fn_decls = []
    for decl in declarations:
        props = decl["parameters"].get("properties", {})
        required = decl["parameters"].get("required", [])
        schema_props = {pname: _build_schema(pdef) for pname, pdef in props.items()}

        params = protos.Schema(
            type_=protos.Type.OBJECT,
            properties=schema_props,
            required=required,
        ) if schema_props else None

        fn_decls.append(protos.FunctionDeclaration(
            name=decl["name"],
            description=decl["description"],
            parameters=params,
        ))

    return [protos.Tool(function_declarations=fn_decls)]


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class Orchestrator:
    def __init__(self, session: Session, resume_history: bool = True):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set in environment.")

        genai.configure(api_key=api_key)
        self.session = session
        self.system_prompt = build_system_prompt(session)
        self.tools = _build_gemini_tools(TOOL_DECLARATIONS)
        self.history_path = session.output_dir / "conversation_history.json"

        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=self.system_prompt,
            tools=self.tools,
        )

        # Try to resume prior conversation from disk
        history = []
        if resume_history and self.history_path.exists():
            try:
                with open(self.history_path) as f:
                    data = json.load(f)
                history = _deserialize_history(data)
                history = _trim_history(history, MAX_HISTORY_TURNS)
                print(f"[orchestrator] Resumed {len(history)} history items "
                      f"({len([c for c in history if c.role == 'user' and any(p.text for p in c.parts)])} turns)")
            except Exception as e:
                print(f"[orchestrator] Warning: could not load chat history: {e}")
                history = []

        self.chat = self.model.start_chat(history=history)

    def send(self, user_message: str, status_cb=None) -> dict:
        """
        Send a user message, execute tool loop, return final response.

        Returns dict with:
          - "text": final text response
          - "images": list of {"mime_type", "data"} for inline images
          - "timing": list of {"phase", "detail", "duration_s"} entries
        """
        def _emit(event: dict) -> None:
            if status_cb:
                try:
                    status_cb(event)
                except Exception:
                    pass

        self.session.log_message("user", user_message)
        images = []
        kb_refs = []
        timing = []
        t_total = time.monotonic()

        t0 = time.monotonic()
        _emit({"phase": "llm", "state": "start", "detail": "initial"})
        response = self.chat.send_message(user_message)
        _emit({"phase": "llm", "state": "end", "detail": "initial"})
        timing.append({"phase": "llm", "detail": "initial", "duration_s": round(time.monotonic() - t0, 2)})

        # Tool-use loop
        for loop_i in range(10):
            candidate = response.candidates[0]
            # Handle MALFORMED_FUNCTION_CALL (finish_reason 6) — Gemini
            # generated a tool call that doesn't match the declared schema.
            # Feed the error back so the model can retry.
            fr = getattr(candidate, 'finish_reason', None)
            if fr == 6:  # MALFORMED_FUNCTION_CALL
                t0 = time.monotonic()
                _emit({"phase": "llm", "state": "start", "detail": f"retry_malformed_{loop_i}"})
                response = self.chat.send_message(
                    "Your previous function call was malformed. "
                    "Please retry with correct parameter types."
                )
                _emit({"phase": "llm", "state": "end", "detail": f"retry_malformed_{loop_i}"})
                timing.append({"phase": "llm", "detail": f"retry_malformed_{loop_i}", "duration_s": round(time.monotonic() - t0, 2)})
                continue

            fn_calls = [
                p for p in (candidate.content.parts or [])
                if p.function_call
            ]
            if not fn_calls:
                break

            # Execute each tool call, collect responses
            fn_response_parts = []
            for part in fn_calls:
                fc = part.function_call
                t0 = time.monotonic()
                _emit({"phase": "tool", "state": "start", "detail": fc.name})
                result = dispatch_tool(fc.name, dict(fc.args), self.session)
                dt = round(time.monotonic() - t0, 2)
                _emit({"phase": "tool", "state": "end", "detail": fc.name, "duration_s": dt})
                timing.append({"phase": "tool", "detail": fc.name, "duration_s": dt})

                # Handle image results from view_plot (single image)
                if isinstance(result, dict) and "data" in result:
                    images.append({
                        "mime_type": result["mime_type"],
                        "data": result["data"],
                        "path": result.get("path", ""),
                    })
                    result_payload = {
                        "result": f"[Image displayed: {result.get('path', 'plot')}]"
                    }
                # Handle multi-image results from step tools
                elif isinstance(result, dict) and "images" in result:
                    displayed = []
                    for img in result["images"]:
                        images.append(img)
                        displayed.append(img.get("path", "plot"))
                    text = result.get("text", "")
                    img_list = "\n".join(f"  [Image displayed: {p}]" for p in displayed)
                    result_payload = {"result": f"{text}\n{img_list}"}
                elif isinstance(result, dict) and "kb_references" in result:
                    kb_refs.extend(result.get("kb_references", []))
                    result_payload = {"result": result.get("text", str(result))}
                elif isinstance(result, dict):
                    result_payload = {"result": str(result)}
                else:
                    result_payload = {"result": result}

                fn_response_parts.append(protos.Part(
                    function_response=protos.FunctionResponse(
                        name=fc.name,
                        response=result_payload,
                    )
                ))

            t0 = time.monotonic()
            _emit({"phase": "llm", "state": "start", "detail": f"after_tools_{loop_i}"})
            response = self.chat.send_message(fn_response_parts)
            _emit({"phase": "llm", "state": "end", "detail": f"after_tools_{loop_i}"})
            timing.append({"phase": "llm", "detail": f"after_tools_{loop_i}", "duration_s": round(time.monotonic() - t0, 2)})

        # Extract final text
        text_parts = [
            p.text
            for p in (response.candidates[0].content.parts or [])
            if p.text
        ]
        final_text = "\n".join(text_parts) if text_parts else "(no response)"

        self.session.log_message("assistant", final_text)

        # Persist full history to disk for reconnect resumption
        self._save_history()

        total_s = round(time.monotonic() - t_total, 2)
        timing.append({"phase": "total", "detail": "end_to_end", "duration_s": total_s})

        # Log timing summary
        print(f"[orchestrator] Timing ({total_s}s total):")
        for t in timing:
            print(f"  {t['phase']:5s}  {t['duration_s']:6.2f}s  {t['detail']}")

        return {"text": final_text, "images": images, "kb_references": kb_refs, "timing": timing}

    def _save_history(self):
        try:
            data = _serialize_history(self.chat.history)
            with open(self.history_path, "w") as f:
                json.dump(data, f)
        except Exception as e:
            print(f"[orchestrator] Warning: could not save chat history: {e}")
