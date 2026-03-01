"""
FastAPI server for the conversational orchestrator.

Usage:
    python server.py
    # or: uvicorn server:app --reload --port 8000

Opens http://localhost:8000
"""

import asyncio
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from run_pipeline import load_config
from src.agent.session import Session
from src.agent.orchestrator import Orchestrator

app = FastAPI(title="Centrality Pipeline Agent")

# Thread pool for blocking Gemini calls
executor = ThreadPoolExecutor(max_workers=2)

# Global state (single-user server)
_session: Optional[Session] = None
_orchestrator: Optional[Orchestrator] = None
_pending_code_change: Optional[dict] = None


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class SessionRequest(BaseModel):
    energy: str = "7p7"
    fresh: bool = False   # if True, ignore existing output — all steps treated as pending


class ChatRequest(BaseModel):
    message: str


class ApproveChangeRequest(BaseModel):
    approved: bool


class SavePlotRequest(BaseModel):
    src: str        # path to source file (absolute or relative to output_dir)
    dest_dir: str   # destination directory
    dest_name: str  # destination filename


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/session")
def create_session(req: SessionRequest):
    global _session, _orchestrator
    warnings = []

    # Check energy-specific config exists
    energy_cfg_path = Path(f"configs/energy_{req.energy}.yaml")
    if not energy_cfg_path.exists():
        warnings.append(
            f"No config found for energy '{req.energy}' "
            f"(expected configs/energy_{req.energy}.yaml). "
            f"Using base defaults — analysis will likely fail without an energy-specific config."
        )

    config = load_config(req.energy)

    # Check that the configured input data file actually exists
    input_file = config.get("input_file")
    if not input_file:
        warnings.append(
            "No input_file configured. "
            "Add 'input_file' to the energy config or place data in data/ and update the config."
        )
    else:
        data_path = Path(input_file)
        if not data_path.is_absolute():
            data_path = Path(__file__).parent / data_path
        # Also check under data/
        data_alt = Path(__file__).parent / "data" / Path(input_file).name
        if not data_path.exists() and not data_alt.exists():
            warnings.append(
                f"Input data file not found: '{input_file}'. "
                f"Searched: {data_path} and {data_alt}. "
                f"Place the file in data/ and update input_file in the energy config."
            )

    _session = Session.create(req.energy, config, fresh=req.fresh)
    _orchestrator = Orchestrator(_session, resume_history=not req.fresh)
    return {
        "energy": _session.energy,
        "energy_gev": _session.energy_gev,
        "completed_steps": _session.completed_steps,
        "next_step": _session.next_step,
        "fresh": req.fresh,
        "warnings": warnings,
    }


@app.get("/api/status")
def get_status():
    if _session is None:
        raise HTTPException(400, "No session. POST /api/session first.")
    _session.refresh_completed_steps()
    return {
        "energy": _session.energy,
        "energy_gev": _session.energy_gev,
        "completed_steps": _session.completed_steps,
        "next_step": _session.next_step,
    }


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if _orchestrator is None:
        raise HTTPException(400, "No session. POST /api/session first.")

    async def generate():
        loop = asyncio.get_event_loop()
        try:
            # Run blocking Gemini call in thread pool
            result = await loop.run_in_executor(
                executor, _orchestrator.send, req.message
            )
            # Send text
            yield f"data: {json.dumps({'type': 'text', 'content': result['text']})}\n\n"

            # Send images if any
            for img in result.get("images", []):
                yield f"data: {json.dumps({'type': 'image', 'mime_type': img['mime_type'], 'data': img['data'], 'path': img.get('path', '')})}\n\n"

            # Check for pending code changes
            global _pending_code_change
            if "request_code_change" in result.get("text", ""):
                # Code change proposals are embedded in the response text
                pass

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/plots/{step}")
def list_plots(step: str):
    if _session is None:
        raise HTTPException(400, "No session.")
    plot_dir = _session.output_dir / step / "plots"
    if not plot_dir.exists():
        return {"plots": []}
    pngs = sorted(plot_dir.rglob("*.png"))
    return {
        "plots": [
            {
                "name": p.name,
                "path": str(p.relative_to(_session.output_dir)),
            }
            for p in pngs
        ]
    }


@app.get("/api/plots/file/{path:path}")
def serve_plot(path: str):
    if _session is None:
        raise HTTPException(400, "No session.")
    full_path = _session.output_dir / path
    if not full_path.exists() or not str(full_path).endswith(".png"):
        raise HTTPException(404, f"Plot not found: {path}")
    return FileResponse(full_path, media_type="image/png")


@app.post("/api/save-plot")
def save_plot(req: SavePlotRequest):
    src = Path(req.src)
    if not src.is_absolute():
        # Path is relative to project root (already includes output/energy prefix)
        src = Path(__file__).parent / src
    if not src.exists():
        raise HTTPException(404, f"Source not found: {src}")
    if not str(src).endswith(".png"):
        raise HTTPException(400, "Only PNG files can be saved.")
    dest = Path(req.dest_dir) / req.dest_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy2(src, dest)
    return {"saved": str(dest)}


@app.post("/api/approve-change")
def approve_change(req: ApproveChangeRequest):
    global _pending_code_change
    if _pending_code_change is None:
        raise HTTPException(400, "No pending code change.")
    change = _pending_code_change
    _pending_code_change = None

    if not req.approved:
        return {"status": "rejected"}

    # Apply changes
    applied = []
    for ch in change.get("changes", []):
        fpath = Path(ch["file"])
        if ch.get("action") == "create":
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(ch["content"])
            applied.append(f"Created {fpath}")
        # For edits, we'd need to apply patches — simplified for now
        else:
            applied.append(f"Edit for {fpath} (manual apply needed)")

    return {"status": "applied", "details": applied}


# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    html_path = Path(__file__).parent / "frontend" / "index.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text())
    return HTMLResponse("<h1>Frontend not found</h1>")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
