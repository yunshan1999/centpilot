# CentPilot

An AI-assisted centrality determination pipeline for Au+Au heavy-ion collisions at STAR (BES-II program).

## Overview

CentPilot combines a deterministic Python analysis pipeline with an LLM assistant (Gemini) that reviews results at key QA checkpoints. The agent asks questions, presents options, and shows data — but **human approval is always required** before proceeding.

This is **not** a batch pipeline. Every step involves physics judgment: choosing methods, evaluating fits, adjusting parameters. The agent guides the user through these decisions.

## Analysis Steps

| Step | Name | What it does |
|------|------|--------------|
| 1 | **Pileup Rejection** | Remove pile-up events using RefMult vs nBTOFMatch correlation. Two methods: sigma-clip (statistical) or SAM2 (computer vision). |
| 2 | **Luminosity Correction** | Check and correct for luminosity-dependent efficiency via BBC/ZDC coincidence rates. |
| 3 | **Vz Correction** | Remove vertex-z dependence of RefMult using shoulder-position fitting and reweighting. |
| 4 | **Glauber Fit** | Fit corrected RefMult distribution with Monte Carlo Glauber model (grid search or MCMC) to extract `npp`, `k`, `x`, `eff`. |
| 5 | **Centrality Definition** | Define RefMult boundaries for centrality percentile bins (0-5%, 5-10%, ..., 75-80%) and compute `Npart`/`Ncoll`. |

## Architecture

```
User  <──>  Web UI (chat)  <──>  FastAPI Server
                                      │
                              Gemini Orchestrator
                             (tool-calling agent)
                                      │
                    ┌─────────────────┼─────────────────┐
                    │                 │                  │
             Analysis Tools    RAG Knowledge Base   Coder Pipeline
           (22 tools, run       (48 papers/talks,    (4-stage LLM
            pipeline steps)      ChromaDB + local     code modifier)
                                 embeddings)
```

- **Orchestrator**: Gemini 2.5 Flash — interprets user intent, calls tools, explains results
- **Analysis tools**: Deterministic Python (numpy, scipy, uproot) — all computation is reproducible
- **RAG**: 48 ingested PDFs/slides, sentence-transformer embeddings, two-stage retrieval
- **Coder pipeline**: Groq-hosted LLMs (Planner → Coder → Reviewer → Tester) for self-modification

## Quick Start

### Prerequisites

- Python 3.10+
- Input ROOT file with event tree (e.g., `event_tree_7GeV.root`)
- API keys: `GEMINI_API_KEY` (required), `GROQ_API_KEY` (optional, for coder)

### Setup

```bash
pip install -r requirements.txt

# Create .env with API keys
echo "GEMINI_API_KEY=your_key_here" > .env
echo "GROQ_API_KEY=your_key_here" >> .env

# Place input data
mkdir -p data
cp /path/to/event_tree_7GeV.root data/
```

### Run

```bash
python3 server.py
# Open http://localhost:8000
```

The agent will detect completed steps and guide you through the remaining analysis.

### Configuration

Energy-specific settings are in `configs/base_config.yaml`. The agent can modify these via the `update_config` tool during a session.

## Key Features

- **Decision-driven**: Agent presents data and options, never auto-approves physics decisions
- **Method choice**: Multiple methods per step (e.g., sigma-clip vs SAM2 for pileup)
- **Persistent memory**: Agent notes survive across sessions (`output/{energy}/agent_notes.md`)
- **Knowledge base**: Query 48 published analyses and talks for reference values and methods
- **Self-modifying**: Coder pipeline can add new methods or modify pipeline code (with guardrails)
- **Weight chain**: Cumulative event weights (Vz correction × trigger efficiency) tracked through all steps

## Project Structure

```
├── server.py                  # FastAPI + SSE server
├── frontend/index.html        # Chat UI
├── run_pipeline.py            # CLI entry point (legacy)
├── configs/base_config.yaml   # Per-energy configuration
├── bad_runs/                  # Bad run lists per energy
├── src/
│   ├── agent/
│   │   ├── orchestrator.py    # Gemini tool-calling loop
│   │   ├── tools.py           # 22 analysis tools
│   │   ├── session.py         # Session state management
│   │   ├── system_prompt.py   # Decision framework per step
│   │   └── coder_pipeline.py  # 4-stage code modification
│   ├── pipeline/              # Deterministic analysis steps
│   │   ├── step1_pileup_rejection.py
│   │   ├── step1_pileup_image.py   # SAM2-based pileup
│   │   ├── step2_lumi_correction.py
│   │   ├── step3_vz_correction.py
│   │   ├── step4_glauber_fit.py
│   │   └── step5_centrality.py
│   ├── physics/               # Glauber MC, Woods-Saxon, NBD
│   └── qa/plots.py            # Plotting utilities
├── kb/                        # RAG knowledge base
├── rag/                       # RAG manifests
├── docs/                      # Flowcharts (draw.io)
└── tests/                     # Smoke tests
```

## Physics Context

- **System**: Au+Au (Z=79, A=197) at RHIC
- **Energies**: BES-II: 7.7, 11.5, 14.5, 19.6, 27, 39, 54.4, 62.4, 200 GeV
- **Observable**: RefMult (charged particle multiplicity in TPC)
- **Goal**: Map RefMult → centrality percentile → Npart/Ncoll

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Pipeline | Python, NumPy, SciPy, uproot, awkward |
| Fitting | iminuit, emcee (MCMC) |
| Plots | matplotlib |
| LLM (orchestrator) | Gemini 2.5 Flash (free tier) |
| LLM (coder) | Groq: qwen3-32b, llama-3.3-70b (free tier) |
| Image segmentation | SAM2 (local) |
| RAG | ChromaDB, sentence-transformers |
| Server | FastAPI + uvicorn |
