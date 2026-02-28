# Centrality Agent — Project Context

## Overview

This project automates centrality determination for Au+Au heavy ion collisions at STAR (BES-II program). The analysis is multi-step, experience-dependent, and currently tedious to repeat across energies. The goal is a **hybrid agent**: a deterministic Python pipeline for all computation, with an LLM assistant at key QA checkpoints to summarize results, flag issues, and suggest actions — but human approval is always required before proceeding.

## Tech Stack

- **Language**: Python
- **Data I/O**: `uproot`, `awkward`, `numpy`
- **Input**: Clean ROOT files or text files with event-level info (Vz, RefMult, ToFMatch, etc.) — NOT raw PicoDst
- **Fitting**: `scipy`, `iminuit`, or similar for curve fitting; `emcee` for MCMC Glauber fitting
- **Plots**: `matplotlib`
- **LLM**: Claude API (claude-sonnet-4-6 or newer) for QA checkpoint summaries

## Physics Context

- **System**: Au+Au collisions (Z=79, A=197)
- **Energies**: Multiple BES-II energies (e.g. 7.7, 11.5, 14.5, 19.6, 27, 39, 54.4, 62.4, 200 GeV); each energy is a separate analysis run
- **Experiment**: STAR at RHIC (BNL)
- **Reference multiplicity (RefMult)**: Number of charged particles detected by TPC in a specific pseudorapidity range. More central collisions → larger RefMult.
- **Centrality**: Geometric quantity (impact parameter b) estimated via RefMult. Defined as percentile bins of the RefMult distribution (0–5% = most central, 70–80% = peripheral).

## Full Analysis Workflow

### Step 0: Dataset & Basic Cuts

- Input: clean ROOT/text files with per-event: `Vz`, `Vr`, `RefMult`, `nBTOFMatch`, `runId`, trigger IDs
- **Bad run rejection**: filter events whose `runId` is in the per-energy official bad run list
- **Basic event cuts**:
  - `|Vr| < 2 cm`
  - `|Vz| < 145 cm` (may vary by energy)
  - Minbias trigger requirement (trigger IDs are energy-dependent)

*Example (7.7 GeV, Run 21, P22ib)*: 64374 PicoDst files, ~530M events, 139 bad runs, triggers: 810010/810020/810030/810040.

**Confirmed branch names for `event_tree_7GeV.root` (tree: `tr`)**:
| Logical name | Branch | Notes |
|---|---|---|
| run_id | `Run` | for bad run matching |
| vz | `pVz` | collision z vertex |
| vx | `pVx` | used to compute vr = sqrt(vx²+vy²) |
| vy | `pVy` | used to compute vr |
| refmult | `RefMult` | primary observable |
| tof_match | `Ntofmatch` | for pileup rejection |
| — | `NumCharge` | alternative to RefMult (not used for now) |
| — | `VPDvz`, `BBCco`, `ZDCcoin` | auxiliary; not used in current workflow |
| trigger_id | null | no trigger branch in this file |

---

### Step 1: Pileup Rejection

**Goal**: Remove pile-up events using the 2D correlation of RefMult vs nBTOFMatch.

**Method**:
- Good events: RefMult and nBTOFMatch are correlated (diagonal band)
- Pile-up events: anomalously high RefMult for a given nBTOFMatch (vertical blob at low TOF)
- Analysis is done **per Vz bin** (5 broad bins for 7.7 GeV: [-145,-87], [-87,-29], [-29,29], [29,87], [87,145] cm)

**Procedure** (for each Vz bin):
1. Slice nBTOFMatch into narrow windows
2. For each TOFMatch slice, project the RefMult distribution
3. Fit projected RefMult with **two NBDs**:
   - Narrow NBD: peak = good events (mode, σ)
   - Broad NBD: tail at high RefMult = pile-up
4. Extract mode `μ` and width `σ` (and skewness `S`) as a function of TOFMatch
5. Fit `mode(x)`, `high(x)`, `low(x)` as **4th-degree polynomials** in nBTOFMatch `x`:
   ```
   mode(x) = a0 + a1*x + a2*x^2 + a3*x^3 + a4*x^4
   high(x) = b0 + b1*x + b2*x^2 + b3*x^3 + b4*x^4
   low(x)  = c0 + c1*x + c2*x^2 + c3*x^3 + c4*x^4
   ```
6. Apply cuts:
   - **Upper cut**: `μ + 3.5*(σ + S)`
   - **Lower cut**: `μ - 3*σ`
7. Events outside the band are rejected as pile-up

**TOFMatch fitting ranges** (7.7 GeV example):
- `87 < |Vz| < 145`: TOFMatch 10–260
- `29 < |Vz| < 87`: TOFMatch 10–300
- `-29 < Vz < 29`: TOFMatch 10–300

**QA checkpoint**: Plot 2D RefMult vs TOFMatch with cut lines overlaid for each Vz bin. Also plot 1D RefMult before/after cut.

---

### Step 2: Vz Correction

**Goal**: Remove Vz dependence of RefMult so that events at all Vz positions are consistent with Vz=0.

**Fitting function** (per 10-cm Vz bin, fitting range 200 < RefMult < 300):
```
f(x) = (A/10.0) * (Erf(-B * (x - h)) + 1)
```
where `h` = **shoulder/edge position** = location of the sharp RefMult cutoff. This is the key parameter extracted from each Vz bin. `erf` is the standard error function.

**Procedure**:
1. Fit RefMult distribution in each 10-cm Vz bin → extract `h(Vz)`
2. Plot `h` vs `Vz` — should be symmetric around Vz=0
3. Compute **point-wise scale factor** per Vz bin:
   ```
   ScaleFactor(Vz) = h(Vz=0) / h(Vz=X)
   RefMult_corr = RefMult_original * ScaleFactor
   ```
4. Re-fit corrected distributions → get new `h(Vz)`
5. Check `h(Vz)/h(Vz=0) ≈ 1` across all bins (flat)
6. If not flat: apply **bin-by-bin reweighting** using ratio directly on `RefMult_original`
7. Iterate until flat

**QA checkpoint**:
- Plot all Vz-bin RefMult distributions overlaid (scaled), ratio panel below — should all collapse to ~1
- Plot `h(Vz)` before and after correction — after should be flat

*Note*: The Vz range and bin structure may differ by energy. This needs to be handled as a configurable parameter.

---

### Step 3: Glauber Model Fitting

**Goal**: Fit the corrected 1D RefMult distribution with a Monte Carlo Glauber model to extract model parameters.

**Glauber MC** (to be re-implemented in Python from STAR's `StFastGlauberMcMaker`):
- Reference: `star-bnl/star-sw`, `StRoot/PWGTools/CentralityCalibration/Glauber/star_glauber/Makers/StFastGlauberMcMaker/StFastGlauberMcMaker.cxx`, ~line 850
- For each MC event: sample impact parameter `b`, compute `(Npart, Ncoll)` using Woods-Saxon nuclear density + inelastic nucleon-nucleon cross section (`σNN`)
- Then sample RefMult from **Negative Binomial Distribution (NBD)**:
  ```
  RefMult_MC ~ NBD(μ = npp * (Npart/2 + x*Ncoll), k)
  ```
  with efficiency factor `eff` applied

**4 fit parameters**:
| Parameter | Description | 7.7 GeV range (grid search) | 7.7 GeV best fit |
|---|---|---|---|
| `npp` | Mean multiplicity per participant pair | [0.8, 1.0] | 0.822 |
| `k` | NBD width parameter | [2, 4] | 3.556 |
| `x` | Npart/Ncoll mixing fraction | [0.10, 0.20] | 0.178 |
| `eff` | Trigger efficiency parameter | [0.00, 0.05] | 0.039 |

**Current method**: Grid search (10 steps × 4 params = 10,000 points), 1M MC events per point, minimize χ²/ndf.

**Improved method (to implement)**: **MCMC using `emcee`** — gives posterior distributions on all 4 parameters, proper uncertainty quantification, faster convergence than grid search.

**Fitting range**: `30 < RefMult < 500` (covers 0–50% centrality, from very-central to mid-central).

**QA checkpoint**:
- Overlay MC distribution on data (log scale)
- Plot MC/data ratio — should be ≈1 in fit range
- Report χ²/ndf, posterior distributions (corner plot for MCMC)
- Compare with BES-I reference values if available

*If fitting is poor* (large χ², flat posterior, poor MC/data ratio): recheck Vz correction, adjust fitting range, or adjust MCMC priors. LLM checkpoint should flag this.

---

### Step 4: Centrality Definition

**Goal**: Define RefMult boundaries for each centrality percentile class.

**Method** (hybrid data+MC integration):
- **0–20% (most central)**: integrate experimental data directly (trigger is ~100% efficient here)
- **20–80% (peripheral)**: integrate Glauber MC distribution (corrects for trigger inefficiency)

**Output**: Table of RefMult cuts per centrality bin, e.g.:
```
0-5%:   RefMult > 201
5-10%:  164 < RefMult ≤ 201
...
75-80%: 4 < RefMult ≤ 6
```
Standard bins: 5%-wide from 0–80% (16 bins), and coarser 9-bin version.

**Trigger efficiency correction (event weight)**:
- For 20–80% centrality: fit MC/data ratio with:
  ```
  w(x) = p0 + p1/(p2*x+p3) + p4*(p2*x+p3) + p6/(p2*x+p3)^2 + p5*(p2*x+p3)^2
  ```
  in range `4 < RefMult < 112`
- Apply this weight when analyzing peripheral events

**Final outputs**:
- Centrality bin RefMult boundaries
- `Npart` and `Ncoll` per centrality bin (with systematic errors)
- Systematic error study: vary `σNN ± 1mb`, `R ± 2%`, `d ± 10%`, `npp ± 5%`, `x ± 0.02`, `± 5%` total cross section

---

## Agent Architecture: Hybrid

**Decision**: Hybrid pipeline + LLM assistant.

### Principles
- All computation is **deterministic Python** — reproducible, auditable, publishable
- LLM acts as **QA reviewer at checkpoints** — summarizes numerical metrics, flags issues, suggests actions
- **Human approves** every checkpoint before pipeline proceeds
- LLM never autonomously accepts a fit or applies a cut

### Checkpoint Map

| Step | Pipeline does | LLM checkpoint does |
|---|---|---|
| Bad run filter | Apply list, count rejected | Report event yield before/after |
| Pileup rejection | NBD fits, polynomial cuts, apply | "X% events cut; cut lines look [good/suspicious] based on band metrics; flag any Vz bin with anomalous cut fraction" |
| h(Vz) fitting | Fit per bin, extract h, compute scale factors | "h(Vz)/h(Vz=0) flat to X%; outlier bins at Vz=[...]; suggest proceed / reweight / investigate" |
| Glauber MCMC | Run sampler, get posteriors | "χ²/ndf=X, posteriors [well-constrained/degenerate]; npp=X±Y consistent with BES-I; suggest accept / adjust priors / recheck upstream" |
| Centrality table | Compute bins, Npart/Ncoll | "Cuts consistent with BES-I within Z counts; systematic band looks reasonable" |

### Module Structure (planned)

```
agent/
├── CLAUDE.md                    # This file — project context
├── config/
│   │── energy_7p7.yaml          # Per-energy config: Vz range, trigger IDs, bad run list path, ...
│   └── energy_11p5.yaml
├── data/                        # Input ROOT/text files go here
├── glauber/
│   └── glauber_mc.py            # Python re-implementation of StFastGlauberMcMaker
├── pipeline/
│   ├── step0_bad_run.py
│   ├── step1_pileup.py
│   ├── step2_vz_correction.py
│   ├── step3_glauber_fit.py
│   └── step4_centrality.py
├── qa/
│   └── checkpoints.py           # LLM checkpoint logic (calls Claude API, formats summaries)
├── plots/                       # Output plots go here
├── results/                     # Output tables, parameter files
└── run_pipeline.py              # Main entry point
```

## Key References

- STAR StFastGlauberMcMaker: `star-bnl/star-sw`, `StRoot/PWGTools/CentralityCalibration/Glauber/star_glauber/Makers/StFastGlauberMcMaker/StFastGlauberMcMaker.cxx`
- Example slides: `ZuowenLiu_Centrality_7p7GeV_20230718.pdf` (in this folder) — contains full 7.7 GeV worked example including all polynomial coefficients and best-fit parameters
- BES-I 7.7 GeV reference: npp=0.89, k=2, x=0.12

## Notes / Open Questions

- Vz range and bin structure differs by energy — needs to be a configurable parameter per energy
- Bad run QA (auto-defining bad runs from data) is a future feature — not in scope for now
- Luminosity correction not included in current workflow (slides note "w/o luminosity correction")
- The `h(Vz)` fitting function assumes a symmetric Vz distribution — need to verify this holds for all energies
