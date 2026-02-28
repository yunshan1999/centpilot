"""
Gemini-based orchestrator agent with tool-use loop.

Uses google-generativeai 0.8.x SDK with function calling.
Conversation history is managed internally by Gemini's Chat object.
"""

import os

import google.generativeai as genai
from google.generativeai import protos

from .session import Session
from .system_prompt import build_system_prompt
from .tools import TOOL_DECLARATIONS, dispatch_tool


# Type string → proto enum
_TYPE_MAP = {
    "STRING": protos.Type.STRING,
    "NUMBER": protos.Type.NUMBER,
    "INTEGER": protos.Type.INTEGER,
    "BOOLEAN": protos.Type.BOOLEAN,
    "ARRAY": protos.Type.ARRAY,
    "OBJECT": protos.Type.OBJECT,
}


def _build_schema(pdef: dict) -> protos.Schema:
    ptype = _TYPE_MAP.get(pdef.get("type", "string").upper(), protos.Type.STRING)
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


class Orchestrator:
    def __init__(self, session: Session):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set in environment.")

        genai.configure(api_key=api_key)
        self.session = session
        self.system_prompt = build_system_prompt(session)
        self.tools = _build_gemini_tools(TOOL_DECLARATIONS)

        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=self.system_prompt,
            tools=self.tools,
        )
        self.chat = self.model.start_chat()

    def send(self, user_message: str) -> dict:
        """
        Send a user message, execute tool loop, return final response.

        Returns dict with:
          - "text": final text response
          - "images": list of {"mime_type", "data"} for inline images
        """
        self.session.log_message("user", user_message)
        images = []

        response = self.chat.send_message(user_message)

        # Tool-use loop
        for _ in range(10):
            fn_calls = [
                p for p in (response.candidates[0].content.parts or [])
                if p.function_call
            ]
            if not fn_calls:
                break

            # Execute each tool call, collect responses
            fn_response_parts = []
            for part in fn_calls:
                fc = part.function_call
                result = dispatch_tool(fc.name, dict(fc.args), self.session)

                # Handle image results from view_plot
                if isinstance(result, dict) and "data" in result:
                    images.append({
                        "mime_type": result["mime_type"],
                        "data": result["data"],
                    })
                    result_payload = {
                        "result": f"[Image displayed: {result.get('path', 'plot')}]"
                    }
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

            response = self.chat.send_message(fn_response_parts)

        # Extract final text
        text_parts = [
            p.text
            for p in (response.candidates[0].content.parts or [])
            if p.text
        ]
        final_text = "\n".join(text_parts) if text_parts else "(no response)"

        self.session.log_message("assistant", final_text)
        return {"text": final_text, "images": images}
