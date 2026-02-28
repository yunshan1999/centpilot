"""
Step-specific prompt builders for LLM QA checkpoints.

Each function takes a metrics dict and returns a formatted user message.
The system prompt is shared across all steps.
"""

SYSTEM_PROMPT = """You are a physics analysis assistant for the STAR experiment at RHIC.
You are reviewing quality assurance (QA) results for Au+Au heavy-ion collision
centrality determination using the Reference Multiplicity (RefMult) observable.

You have expertise in:
- Glauber model fitting for centrality determination
- RefMult-based centrality definitions (BES-I and BES-II programs)
- Common data quality issues: pileup, Vz dependence, trigger inefficiency
- Expected parameter ranges across BES energies

Format your response in exactly three sections:
1. SUMMARY: 2-4 sentences summarizing the results
2. ISSUES: bullet list of any concerns (write "None" if all looks good)
3. RECOMMENDATION: one of APPROVE / ITERATE / INVESTIGATE, with a 1-sentence reason

Be concise. Physics expertise > verbose text."""


def _fmt_pct(v: float) -> str:
    return f"{100*v:.1f}%"


# ---------------------------------------------------------------------------
# Step 0
# ---------------------------------------------------------------------------

def build_step0_prompt(metrics: dict, energy_gev: float) -> str:
    m = metrics
    return f"""
STEP 0 QA REPORT — Au+Au @ {energy_gev} GeV

Event statistics:
  Raw events:             {m['n_raw']:,}
  After bad run cut:      {m['n_after_bad_run_cut']:,}  (cut {_fmt_pct(m['frac_cut_bad_run'])})
  After vertex cut:       {m['n_after_vertex_cut']:,}   (cut {_fmt_pct(m['frac_cut_vertex'])})
  Total kept:             {_fmt_pct(m['frac_total_kept'])}
  Bad runs in list:       {m['n_bad_runs_in_list']}

Filtered event distributions:
  Vz:      mean = {m['vz_mean']:.2f} cm,  std = {m['vz_std']:.2f} cm
  RefMult: mean = {m['refmult_mean']:.1f}, std = {m['refmult_std']:.1f}, max = {m['refmult_max']}

Please assess whether the event statistics look reasonable for Au+Au at {energy_gev} GeV.
Flag if the fraction cut by any single step seems anomalously large or small.
""".strip()


# ---------------------------------------------------------------------------
# Step 1
# ---------------------------------------------------------------------------

def build_step1_prompt(metrics: dict, energy_gev: float) -> str:
    m = metrics
    per_bin = m.get("per_vz_bin", [])
    bin_lines = "\n".join(
        f"  {b['vz_label']:20s}: {b['n_pass']:>8,} pass / {b['n_in']:>8,}  "
        f"({_fmt_pct(b['frac_cut'])} cut)  "
        f"slices: {b['n_slices_fit']} ok / {b['n_slices_failed']} failed"
        for b in per_bin
    )
    anomalous = m.get("anomalous_vz_bins", [])

    # Preselection stats (loaded from data + bad run + vertex cuts)
    presel_lines = ""
    if "n_raw" in m:
        frac_cut_br  = 1.0 - m.get("n_after_bad_run_cut", m["n_raw"]) / max(m["n_raw"], 1)
        frac_cut_vtx = 1.0 - m.get("n_after_vertex_cut", m["n_raw"]) / max(m.get("n_after_bad_run_cut", m["n_raw"]), 1)
        presel_lines = f"""
Preselection:
  Raw events:          {m['n_raw']:,}
  After bad run cut:   {m.get('n_after_bad_run_cut', '?'):,}  (cut {_fmt_pct(frac_cut_br)})
  After vertex cut:    {m.get('n_after_vertex_cut', '?'):,}  (cut {_fmt_pct(frac_cut_vtx)})
  Bad runs in list:    {m.get('n_bad_runs_in_list', '?')}
"""

    return f"""
STEP 1 QA REPORT — Data Loading + Pileup Rejection @ {energy_gev} GeV
{presel_lines}
Pileup rejection:
  Events in:   {m['n_in']:,}
  Events out:  {m['n_out']:,}
  Pileup cut:  {_fmt_pct(m['frac_pileup_cut'])}

Per Vz bin results:
{bin_lines}

Anomalous bins (>30% cut): {anomalous if anomalous else 'None'}

Please assess:
- Are the preselection yields and cut fractions reasonable for this energy?
- Is the total pileup fraction reasonable?
- Are there Vz bins with suspiciously high or low cut fractions?
- Were there bins where the polynomial fits failed?
""".strip()


# ---------------------------------------------------------------------------
# Step 2 — Luminosity correction
# ---------------------------------------------------------------------------

def build_step2_prompt(metrics: dict, energy_gev: float) -> str:
    m = metrics
    bbc = m.get("bbc", {})
    zdc = m.get("zdc", {})
    return f"""
STEP 2 QA REPORT — Luminosity Correction @ {energy_gev} GeV

Events: {m.get('n_events', '?'):,}

BBC rate correction:
  slope        = {bbc.get('a', float('nan')):.5g} ± {bbc.get('a_err', float('nan')):.2g}
  chi2/ndf     = {bbc.get('chi2_ndf', float('nan')):.2f}
  variation    = {bbc.get('variation', float('nan')):.2f} counts
  applied      = {bbc.get('correction_applied', False)}

ZDC rate correction:
  slope        = {zdc.get('a', float('nan')):.5g} ± {zdc.get('a_err', float('nan')):.2g}
  chi2/ndf     = {zdc.get('chi2_ndf', float('nan')):.2f}
  variation    = {zdc.get('variation', float('nan')):.2f} counts
  applied      = {zdc.get('correction_applied', False)}

Please assess:
- Are the linear slopes consistent with zero (no luminosity dependence)?
- If variation > 5 counts: was the correction correctly applied?
- For 7.7 GeV, BBC correction is typically not needed (sparse rate).
""".strip()


# ---------------------------------------------------------------------------
# Step 3 — Vz correction
# ---------------------------------------------------------------------------

def build_step3_prompt(metrics: dict, energy_gev: float) -> str:
    m = metrics
    return f"""
STEP 3 QA REPORT — Vz Correction @ {energy_gev} GeV

h(Vz=0):
  Before sub-step 1: {m.get('h_at_zero_s1', float('nan')):.3f}
  After  sub-step 1: {m.get('h_at_zero_s2', float('nan')):.3f}

Bins fitted:
  Sub-step 1 (original refmult): {m.get('n_bins_fitted_s1', '?')} / {m.get('n_bins_total', '?')}
  Sub-step 2 (after h-scaling):  {m.get('n_bins_fitted_s2', '?')} / {m.get('n_bins_total', '?')}

Weight summary:
  weight_vz1 (h-ratio, baked into refmult_corr):
    min={m.get('weight_vz1_min', float('nan')):.4f}, max={m.get('weight_vz1_max', float('nan')):.4f},
    mean={m.get('weight_vz1_mean', float('nan')):.4f}
  weight_vz2 (bin-by-bin, pure event weight):
    min={m.get('weight_vz2_min', float('nan')):.4f}, max={m.get('weight_vz2_max', float('nan')):.4f},
    mean={m.get('weight_vz2_mean', float('nan')):.4f}

RefMult after correction:
  mean = {m.get('refmult_corr_mean', float('nan')):.1f}
  max  = {m.get('refmult_corr_max', 'N/A')}

Please assess:
- Is h(Vz=0) stable before/after? (should be same if correction well-behaved)
- Are the weight_vz2 values close to 1? (large spread → residual Vz dependence)
- Should we proceed to Glauber fitting or investigate Vz bins further?
""".strip()


# ---------------------------------------------------------------------------
# Step 4 — Glauber MCMC
# ---------------------------------------------------------------------------

def build_step4_prompt(metrics: dict, energy_gev: float) -> str:
    m = metrics
    method = m.get("method", "mcmc")
    bp = m.get("best_params", {})
    bes1 = m.get("bes1_reference", {}) or {}
    devs = m.get("deviations_from_bes1", {}) or {}

    def param_line_grid(name: str) -> str:
        val = bp.get(name, float("nan"))
        ref = bes1.get(name)
        dev = devs.get(name)
        ref_str = f"  [BES-I ref: {ref}, {dev:.1f}σ]" if (ref is not None and dev is not None) else \
                  (f"  [BES-I ref: {ref}]" if ref is not None else "")
        return f"  {name:5s} = {val:.4f}{ref_str}"

    def param_line_mcmc(name: str) -> str:
        val = bp.get(name, float("nan"))
        p   = (m.get("posterior") or {}).get(name, {})
        lo  = p.get("lo", float("nan"))
        hi  = p.get("hi", float("nan"))
        ref = bes1.get(name)
        dev = devs.get(name)
        ref_str = f"  [BES-I ref: {ref}, {dev:.1f}σ]" if (ref is not None and dev is not None) else \
                  (f"  [BES-I ref: {ref}]" if ref is not None else "")
        return f"  {name:5s} = {val:.4f} +{hi:.4f}/-{lo:.4f}{ref_str}"

    chi2_ndf = m.get("chi2_ndf", float("nan"))
    chi2     = m.get("chi2", float("nan"))
    ndf      = m.get("ndf", "?")

    if method == "grid_search":
        param_block = "\n".join(param_line_grid(n) for n in ["npp", "k", "x", "eff"])
        top = m.get("top_results", [])
        n_grid = m.get("n_grid", "?")
        top_lines = []
        for i, r in enumerate(top[:5], 1):
            top_lines.append(
                f"  #{i:2d}  npp={r['npp']:.3f}  k={r['k']:.3f}  "
                f"x={r['x']:.3f}  eff={r['eff']:.4f}  χ²/ndf={r['chi2_ndf']:.2f}"
            )
        top_block = "\n".join(top_lines) if top_lines else "  (none)"
        return f"""
STEP 4 QA REPORT — Glauber Grid Search @ {energy_gev} GeV

Grid: {n_grid}^4 = {n_grid**4 if isinstance(n_grid, int) else '?'} combinations

Best-fit parameters (lowest χ²/ndf):
{param_block}

Fit quality:
  chi2/ndf = {chi2_ndf:.3f}
  chi2 = {chi2:.1f},  ndf = {ndf}

Top 5 grid points:
{top_block}

Please assess:
- Is the chi2/ndf acceptable (target: ~1–2)?
- Are the best-fit parameters at the boundary of the search grid? (if so, expand range)
- Are deviations from BES-I reference physically motivated or concerning?
- Should we accept this fit, refine the grid, or run MCMC for uncertainty quantification?
""".strip()

    else:  # mcmc
        param_block = "\n".join(param_line_mcmc(n) for n in ["npp", "k", "x", "eff"])
        return f"""
STEP 4 QA REPORT — Glauber MCMC Fit @ {energy_gev} GeV

Best-fit parameters (MAP ± 16/84th percentile):
{param_block}

Fit quality:
  chi2/ndf = {chi2_ndf:.3f}
  chi2 = {chi2:.1f},  ndf = {ndf}
  MCMC acceptance fraction: {m.get('acceptance_fraction', float('nan')):.3f}  (healthy: 0.2–0.5)
  Effective MCMC samples:   {m.get('n_effective_samples', '?')}

Please assess:
- Is the chi2/ndf acceptable (target: ~1–2)?
- Are parameters well-constrained (narrow posteriors)?
- Are deviations from BES-I reference physically motivated or concerning?
- Is the acceptance fraction in a healthy range?
- Should we accept this fit, adjust MCMC priors, or recheck upstream steps?
""".strip()


# ---------------------------------------------------------------------------
# Step 5 — Centrality definition
# ---------------------------------------------------------------------------

def build_step5_prompt(metrics: dict, energy_gev: float) -> str:
    m = metrics
    table = m.get("centrality_table", [])
    table_lines = "\n".join(
        f"  {r['centrality']:>10}  RefMult {r['refmult_low']:>4}–{r['refmult_high']:<4}  "
        f"Npart={r['npart_mean']:>6.1f}±{r['npart_err']:>4.1f}  "
        f"Ncoll={r['ncoll_mean']:>6.1f}±{r['ncoll_err']:>4.1f}"
        for r in table
    )
    return f"""
STEP 5 QA REPORT — Centrality Definition @ {energy_gev} GeV

Centrality bins ({m.get('n_centrality_bins')} bins, {m.get('data_fraction_pct')}% from data):
{table_lines}

Physics sanity check:
  Npart (0-5%): {m.get('npart_0_5pct', float('nan')):.1f}   [expect ~336 for Au+Au]
  Ncoll (0-5%): {m.get('ncoll_0_5pct', float('nan')):.1f}   [expect ~780 for Au+Au @ 7.7 GeV]
  RefMult cut (0-5% low boundary): {m.get('refmult_0_5pct_low', 'N/A')}

Trigger efficiency correction:
  Fit success: {m.get('trigger_eff_fit_success')}
  chi2/ndf:    {m.get('trigger_eff_chi2_ndf', float('nan')):.2f}

Please assess:
- Are the Npart/Ncoll values physically reasonable?
- Do the RefMult bin boundaries look consistent with BES-I expectations?
- Is the trigger efficiency correction well-behaved?
""".strip()


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

PROMPT_BUILDERS = {
    "step0": build_step0_prompt,
    "step1": build_step1_prompt,
    "step2": build_step2_prompt,
    "step3": build_step3_prompt,
    "step4": build_step4_prompt,
    "step5": build_step5_prompt,
}
