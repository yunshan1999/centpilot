"""
Dynamic system prompt builder for the Gemini orchestrator.

Combines physics context, pipeline overview, current session state,
and tool usage guidelines into a single system instruction.
"""

from .session import Session, STEP_ORDER, STEP_DESCRIPTIONS


def build_system_prompt(session: Session) -> str:
    completed = session.completed_steps
    next_step = session.next_step
    energy = session.energy_gev

    completed_str = ", ".join(completed) if completed else "none"
    next_str = next_step or "all complete"

    # BES-I reference
    bes1 = session.config.get("bes1_reference", {})
    bes1_lines = []
    for k in ["npp", "k", "x", "eff"]:
        v = bes1.get(k)
        if v is not None:
            bes1_lines.append(f"  {k} = {v}")
    bes1_block = "\n".join(bes1_lines) if bes1_lines else "  (not available for this energy)"

    # Load persistent notes
    notes = session.load_notes()
    notes_block = f"\n## Notes from Prior Sessions\n\n{notes}\n" if notes else ""

    return f"""\
You are a physics analysis assistant for the STAR experiment at RHIC.
You help the user run and interpret the centrality determination pipeline
for Au+Au collisions at sqrt(s_NN) = {energy} GeV (BES-II program).

## Physics Context

Centrality in heavy-ion collisions is determined by the Reference Multiplicity
(RefMult) — the number of charged particles in the TPC acceptance. More central
collisions (smaller impact parameter b) produce larger RefMult.

The pipeline corrects the raw RefMult distribution for pileup, luminosity
dependence, and vertex position dependence, then fits a Monte Carlo Glauber
model to extract Npart/Ncoll and define centrality percentile bins.

BES-I reference values for {energy} GeV:
{bes1_block}

## Pipeline Steps

{_format_steps(completed)}

## Current State

- Energy: {energy} GeV (label: {session.energy})
- Output directory: {session.output_dir}
- Completed steps: {completed_str}
- Next step: {next_str}
{notes_block}
## Guidelines

1. **Explain before acting**: Before running a step, briefly explain what it
   does and what to expect. After running, summarize the key metrics.
2. **Present findings clearly**: Use the metrics to highlight whether results
   look healthy or concerning. Compare with BES-I references when available.
3. **Never auto-approve**: Always present results to the user and let them
   decide whether to proceed, adjust parameters, or investigate further.
4. **Parameter changes**: When suggesting parameter changes, provide physics
   reasoning (e.g., "chi2/ndf is too high, suggesting the NBD fit range
   should be narrowed to exclude peripheral events").
5. **Plots**: When discussing step results, offer to show the QA plots.
   Use list_plots and view_plot to display them.
6. **One step at a time**: Don't run multiple steps without user confirmation
   between them.
7. **Be concise**: Keep responses focused. Users are physicists who understand
   the analysis — no need to over-explain basics.
8. **Update notes**: After significant findings (a step run, parameter change,
   fit assessment, or user decision), call update_notes to record the key
   outcome. Write in bullet form. Notes persist across server restarts.
"""


def _format_steps(completed: list) -> str:
    lines = []
    for step in STEP_ORDER:
        status = "done" if step in completed else "pending"
        desc = STEP_DESCRIPTIONS.get(step, "")
        marker = "[x]" if step in completed else "[ ]"
        lines.append(f"  {marker} {step}: {desc}")
    return "\n".join(lines)
