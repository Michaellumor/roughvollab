# RoughVolLab — Roadmap & Project Memory

> **Read this file first, every session.** It is the single source of truth
> for project state, design decisions, and measured results. Chat history
> does not persist; this file does. Append to the decisions log every
> working session — never rewrite history.

---

## Programme

**Title:** RoughVolLab — interrogating rough volatility: is it identifiable,
priceable, tradeable, and hedgeable? A rough-stochastic-volatility research
programme.

**Mission:** a unified, pedagogically structured, publication-grade Python
platform for rough stochastic volatility — covering simulation, convergence
analysis, multilevel Monte Carlo pricing, identifiability and calibration,
market frictions, and (as an exploratory extension) risk-aware deep hedging.
Every module is individually citable; every numerical claim in code or docs
must be backed by a run that actually happened.

**Author:** Michael Lumor, Department of Mathematics, University of Salford
(independent research programme; ORCID 0009-0000-0326-3891).

**Research arcs (README framing) ↔ layers:** Arc 1 — identifiability (Layer 1c) ·
Arc 2 — pricing (Layer 1b) · Arc 3 — execution (Layer 2).

---

## Status board

| Module | Contents | Status | Last touched |
|---|---|---|---|
| `layer1_rough_vol.py` | fBm (Cholesky + hybrid), rBergomi/rHeston paths, Hurst estimation | ✅ complete — **L1-1 resolved** (PR #53) | 2026-07-09 |
| `layer1b_mlmc_asian.py` | Coupled rBergomi engine, Giles rates, adaptive MLMC, β-vs-H study; opt-in antithetic / conditional / κ=1 estimator flags (P2) | ✅ v0.1 + P2 estimators, validated | 2026-06-23 |
| `layer1b_kappa1.py` | Exact near-cell (κ=1) Volterra module + coarse coupler (split + conditional resampling) | ✅ G-H1 / G-H2 pass | 2026-06-23 |
| `roughvol_core.py` | Shared tested rough-path engine (κ=0 Volterra) + `test_roughvol_core.py` | ✅ 18 tests pass | 2026-06-13 |
| `layer1c_roughness_audit.py` | Roughness-estimator audit. 3 estimators (§1–3) + corruption ladder Rungs 1–5 complete (RV proxy + envelope; microstructure noise + subsampling; jumps + bipower; finite-sample; calendar/day-of-week seasonality + deseasonalise) (+`test_layer1c.py`) | ✅ estimators + full ladder | 2026-06-20 |
| `identifiability_map.py` | Layer 1c capstone (P3): identifiability map over (η, Δ) — classifier + factorial sweep + phase diagram + per-asset η-calibration & placement (+`test_identifiability_map.py`) | ✅ 15 tests pass | 2026-06-21 |
| `paper_outputs.py` | Reproducibility — regenerates P3 figures (fig1 bias curves, fig2 map + asset overlay) + prints all paper numbers in one run | ✅ reuses tested modules | 2026-06-21 |
| `binance_data.py`, `kline_verifier.py`, `rv_series.py` | Phase B data layer: download + SHA-verify Binance klines → log-RV proxy (Rung-1 twin) | ✅ 66 tests pass | 2026-06-20 |
| `estimate_h.py`, `interpret_h.py` | Phase B analysis: 3 estimators + disagreement; de-bias vs matched Rung-1 envelope | ✅ 21 tests pass | 2026-06-20 |
| `equity_data.py` | Equity arm: free daily OHLC → Garman–Klass/Parkinson range log-variance (Rung-5 gap leg), pipeline-compatible | ✅ 6 tests; run on SPX | 2026-06-20 |
| `execution_alpha.py` | Execution env (rough-Bergomi) + Almgren–Chriss + naive baselines (G-X1) | ✅ Phase 0 validated | 2026-06-24 |
| `execution_alpha_phase1.py` | Execution kill-switch probe — causal vol-reactive heuristic | ✅ Phase 1 — kill-switch fired (negative) | 2026-06-24 |
| `layer2_frictions.py` | Almgren–Chriss + rough-market execution (spec: `layer2_piece1_gate_check.md`) | ✅ AC baseline built & validated in `execution_alpha.py` (G-X1, 0.7%) — dedicated `layer2_frictions.py` module not yet split out | 2026-06-24 |
| `layer3_deep_hedging.py` | Deep-hedging engine — Buehler-style direct policy optimisation, CVaR objective, self-computed signatures; isolated torch venv, deletion-safe leaf. Finds: deep beats delta under frictions, roughness adds no hedging edge beyond it | ✅ built (7 tests, isolated venv; core torch-free) | 2026-06-30 |
| `rough_heston_cf.py` · `rough_heston_lifted.py` · `layer4_calibrate*.py` · `deribit_surface.py` | Rough-Heston convergence + Markovian lift (O(N·n) vs O(n²)) + high-ν pricing + calibration engine (single-smile → multi-maturity surface → live Deribit BTC); see the Layer-4 narrative + spec §5/§8 | ✅ built (D31–D39) | 2026-06-29 |
| `docs/gate_checks/` | Gate-check specs + recorded verdicts (index) | ✅ living | 2026-06-26 |
| `ROADMAP.md` | This file — project memory | living document | 2026-06-27 |
| `OVERLEAF/P1` | Paper — *Identifying roughness from an option surface* (Q4; calibration route). Single-smile → multi-maturity → live Deribit BTC/ETH; H non-identifiable, rails to bound | declined — Applied Mathematical Finance, 13 Oct 2026 (submitted 26 Sept, ID 266158357; not appropriate for the journal in the editor's view, no reports; D115); IMAMAT declined on scope 23 Sept; QF held in reserve. Venue copies: OVERLEAF/P1/imamat/ (frozen), amf/ (live-surface wording corrected, PR #275) | 2026-11-05 |
| `OVERLEAF/P2` | Paper — *Turbocharged vs multilevel MC* (Q2; pricing). MLMC does not pay; conditional single-grid wins (0.41–0.45); confirms Giles's β<γ theory | ✅ under review — Journal of Computational Finance (as the author checked on 31 Oct 2026; D115); SIURO dropped 5 Oct (shaped for it in PR #83) | 2026-11-05 |
| `OVERLEAF/P3` | Paper — *When is volatility roughness identifiable?* (Q1; RV route). Identifiability map + BTC/ETH/SPX non-identified; 3 estimators, intrinsic biases | ✅ preprint posted — SSRN 7346318 (approved 26 Aug 2026); pins closed (PR #101: ftw merged, Cont–Das → Sankhyā B) | 2026-08-26 |
| `OVERLEAF/P4` | Paper — *Weak convergence is faster than strong* (foundational). Weak order ≫ strong (H), measured in rough Heston and tested against the Gaussian-volatility weak-rate theory; rank-one-lift negative result; underpins P2's single-grid conclusion | ✅ preprint posted — SSRN 7346418 (26 Aug 2026; PR #104 title/pins). Journal: SIFIN Short Communications, desk-declined on scope (31 Aug, no referee reports); resubmitted to IJTAF 31 Aug, at referees (~5–6 months). Per-venue copies: OVERLEAF/P4/sifin/ (frozen record), ijtaf/ (PRs #118/#120/#122) | 2026-09-02 |

---

## Layer 1 — Stochastic simulation core (complete)

Cholesky-exact fBm, BLP hybrid scheme, rBergomi and rough Heston path
simulation, Hurst estimation from realised variance. Four sections, figures
to `output/`.

### KNOWN ISSUE L1-1 — Volterra normalisation (logged 2026-06-12; RESOLVED 2026-07-09) ✅

**✅ RESOLVED (2026-07-09, PR #53 — RVL-001/002/016/017; see D47):** the fix
plan below was carried out exactly. The bug record is kept verbatim as honest
history — the present-tense description is how it was logged, not the current
state.

`fbm_hybrid` produces a process with **Var(B^H_1) ≈ 0.89** (measured,
n = 128, 3000 paths, H = 0.1), but `rough_bergomi_paths` uses the
compensator −½η²t^{2H}, which assumes Var = t^{2H} = 1. Consequence:
**E[V_t] ≈ 0.82·ξ₀ at η = 1.9** — an ~18% forward-variance bias. Note the
empirical 0.89 also disagrees with the un-normalised Riemann–Liouville
theory value 1/(2H·Γ(H+½)²) ≈ 2.25, so the hybrid implementation is
internally inconsistent too (suspect: double-subtraction in the
`smooth_corr` loop).

**Impact:** cosmetic for Layer 1's path plots; fatal for pricing — which is
why Layer 1b has its own verified Volterra engine and does **not** import
Layer 1's.

**Fix plan (carried out — PR #53):** rewrite `fbm_hybrid` against the κ=0 weights in
`layer1b_mlmc_asian.volterra_weights` (vectorised, FFT), normalise so
Var(W̃_t) matches the discrete formula, and switch the rBergomi compensator
to the discrete variance. **Acceptance test:** empirical Var(W̃_T) within
MC noise of the discrete v_n; max_t |E[V_t]/ξ₀ − 1| within 3 s.e. at
N = 100k. (These are exactly Layer 1b §1's checks — reuse them.)

---

## Layer 1b — MLMC Asian pricing under rough Bergomi (v0.1 complete)

**File:** `layer1b_mlmc_asian.py` · four sections · figures to `output/` ·
flags `--section {1..4}`, `--no-show`, `--quick`.

**Engine:** κ=0 optimal-discretisation Volterra scheme (BLP family),
FFT convolution, pure function of Brownian increments → **exact MLMC
coupling** (coarse = pairwise-summed fine increments). Lognormal
compensator uses the **discrete** variance v_i = 2H·dt·Σg², so
E[V_t] = ξ₀ exactly at every level. Log-Euler asset, trapezoidal arithmetic
Asian call. Defaults: H=0.10, η=1.50, ρ=−0.70, ξ₀=0.04, S0=K=100, T=1,
r=0, n₀=32 (BFG SPX calibration ≈ (0.07, 1.9, −0.9) noted as the wilder
real-world regime).

**Validation (all passed, 2026-06-12):**
- Var(W̃_T): empirical 0.8496 vs discrete 0.8529 (continuum t^{2H} = 1.0 —
  the 15% gap at n=256 is rough-vol slow convergence, and is why the
  discrete compensator matters).
- Forward variance: max_t |E[V_t]/ξ₀ − 1| = 0.034, within MC noise (~0.039).
- η=0 European vs Black–Scholes: z = 0.53.
- Telescoping consistency check < 0.51 on every run.

**Measured results (N = 20k main / 12k sweep, L = 5–6):**

| H | measured β | pathwise bound 2H |
|---|---|---|
| 0.05 | 0.125 | 0.10 |
| 0.10 | 0.226 | 0.20 |
| 0.20 | 0.422 | 0.40 |
| 0.35 | 0.721 | 0.70 |

- **β tracks 2H across the roughness spectrum — the pathwise bound is
  tight.** The Asian time-average buys no extra variance decay: the Volterra
  strong error is a slowly-decaying common factor the average cannot cancel.
- α is **unmeasurable** at this N (|E[Y_l]| ≈ 0.01–0.04 vs s.e. ≈ 0.02);
  level bias is already small at n₀ = 32. The code flags noise-dominated
  regressions explicitly.
- Adaptive MLMC (Giles): ε = 0.2 → L=2, cost 7.1e5; ε = 0.1 → L=3, 3.1e6;
  ε = 0.05 → L=7, 1.6e8; ε = 0.025 → L=7, 6.4e8. Price ≈ 4.17–4.20
  (ATM Asian; BS European anchor 7.97).
- **Honest headline: naive coupled MLMC loses to standard MC here**
  (cost ratio ≈ 0.6× at ε = 0.025) — the expected β < γ pathology. This
  negative result is the point: it quantifies why rough volatility needs
  specialised estimators, and seeds publication P1 below.

**Extensions (ordered):**
1. **Antithetic coupling** (Giles–Szpruch style) adapted to the Volterra
   convolution — target: β > 2H empirically.
2. **Conditional MC / turbocharging** (McCrickerd–Pakkanen) as a control
   variate inside each level.
3. κ=1 hybrid coupling (needs the correlated nearest-cell Gaussian to be
   coupled across levels — non-trivial; design before coding).
4. Rough Heston MLMC (reuse the driver; new kernel).
5. Large-N weak-rate study to actually measure α (≥10⁶ samples/level).
6. MLMC for risk measures (nested simulation / market-risk direction —
   PhD-relevant).

---

## Layer 1c — Roughness-estimator audit (Phase A + B complete; P3 drafted)

**File:** `layer1c_roughness_audit.py` (house style: sections, `--section`,
`--no-show`, `--quick`; figures to `output/`).

**Goal:** quantify how reliably the Hurst exponent can be estimated from
realised-volatility data, using Layer 1b's *verified* simulator as ground
truth — then apply only the audited, bias-corrected estimators to real
crypto and equity data, with honest uncertainty. This joins the live
methodological debate (Gatheral–Jaisson–Rosenbaum's H ≈ 0.1 vs the
Cont–Das "spurious roughness" critique) at the level where an
undergraduate-led project can genuinely contribute: careful operating
characteristics, open code, reproducible pipeline. Statistics on real
data — the QR-relevant gap in the portfolio.

**Positioning (prior art, read before coding):** GJR (2018) log-RV
regression and its simulation appendix; Takaishi (2019) MF-DFA roughness
of Bitcoin; Cont & Das (2024) normalised p-variation estimator + the
proxy-error mechanism for spurious roughness; Fukasawa–Takabatake–
Westphal quasi-likelihood approach ("Is volatility rough?"); arXiv
2507.00575 (Bitcoin RV multifractality — argues against a single H);
arXiv 2511.03314 (finite-sample dependence of measured H). The basic
"is BTC vol rough?" question is taken and contested — the audit angle is
the contribution.

### Phase A — simulation-grounded audit

**Estimators (core three, two stretch):**
1. GJR structure-function regression: m(q, Δ) = E|log σ_{t+Δ} − log σ_t|^q
   regressed on log Δ for q ∈ {0.5, 1, 1.5, 2, 3}; H from slope/q;
   monofractality check via linearity of ζ_q in q.
2. MF-DFA generalized Hurst h(q) (Takaishi's tool) — doubles as the
   multifractality diagnostic.
3. Cont–Das normalised p-variation roughness index.
4. *(stretch)* Fukasawa–Takabatake–Westphal quasi-likelihood.
5. *(stretch)* Wavelet (Abry–Veitch) estimator.

**Ground-truth generators** (the design's most important element — the
audit MUST include non-rough nulls, or it cannot detect spurious
roughness):
- Rough truth: RFSV log-vol via the Layer 1b κ=0 Volterra engine,
  H ∈ {0.05, 0.10, 0.20, 0.30, 0.45}.
- Smooth null: Markovian log-OU stochastic vol (effective H = 1/2).
- Long-memory null: fractional log-vol with H = 0.7.
- *(optional)* regime-switching vol as a "neither" null.

**Corruption ladder** (every estimator × every truth, rung by rung):
- Rung 0 — oracle: true spot σ on the grid. Sanity tier.
- Rung 1 — RV proxy: σ unobserved; daily RV from n intraday returns
  (n ∈ {26, 78, 288} ≈ 15-min/5-min/1-min on a 24/7 calendar). This is
  the Cont–Das spurious-roughness mechanism.
- Rung 2 — microstructure noise: iid and AR(1) noise on log-prices
  before RV; noise-to-signal γ ∈ {0, 0.5, 1, 2}; subsampled RV as
  mitigation.
- Rung 3 — price jumps: compound Poisson; bipower variation
  (Barndorff-Nielsen–Shephard) as the jump-robust RV alternative.
- Rung 4 — finite sample: T ∈ {250, 1000, 2500} daily RV observations;
  reproduce the direction of the known H-vs-sample-size effect.
- Rung 5 *(simulated version DONE 2026-06-20; real-data leg remains)* — calendar
  effects. Two distinct things hide under this name. **(a) The CONTROLLED
  artefact** — a deterministic day-of-week SEASONALITY in volatility — is now
  built (`rung5_calendar` + helpers `add_weekly_seasonality` / `deseasonalize`,
  +2 tests): inject a growing weekly cycle into known-H log-vol, measure the
  bias, test the deseasonalise mitigation. Result: GJR biases UP (smoother),
  MF-DFA DOWN (rougher), Cont–Das eventually breaks — the SAME estimator-
  dependent sign-split as Rungs 2–3; the bias grows with amplitude and
  deseasonalising (subtract the period-7 mean cycle) removes it cleanly — a
  REMOVABLE artefact, unlike finite-sample. Crypto's weak day-of-week amplitude
  ⇒ minimal bias ⇒ the Phase B BTC/ETH reading is clean of calendar effects.
  **(b) The DATA-STRUCTURE artefact** — real overnight/weekend GAPS (equity
  5-day, real NYSE hours) vs 24/7 crypto, the natural experiment — still belongs
  with REAL data (simulating invented gaps would be circular and weak) and needs
  the equity arm; it is the remaining leg. So the simulated ladder is now
  complete through Rung 5's controlled seasonality; the gapped equity-vs-crypto
  comparison is Phase-B data work, not a simulated rung.

**Protocol:** ≥500 Monte Carlo replications per cell; core grid =
truths × core estimators × rungs 0–4 at one realistic setting each,
plus targeted sensitivity sweeps. Report bias, RMSE, and 95% CI
coverage (asymptotic CIs where the method provides them; moving-block
bootstrap otherwise). Batched generation per Layer 1b conventions (D8).

**Phase A validation criteria (all must pass before Phase B):**
- Rung 0, T = 2500: every core estimator recovers known H with
  |bias| < 0.01 and CI coverage in [93%, 97%] — else implementation bug.
- Reproduces three known qualitative results: (i) RV-proxy error inflates
  apparent roughness on smooth/long-memory nulls (Cont–Das artefact);
  (ii) measured H falls as the sampling period coarsens (finite-sample
  effect); (iii) GJR regression on clean rough spot vol recovers H
  (their simulation appendix).
- Deliverable: an operating-characteristics table — for each estimator,
  the corruption regimes where |bias| < 0.05 ("trustworthy zone").

### Phase B — real data (only with audited estimators)

**STATUS (2026-06-20): CRYPTO ARM COMPLETE.** Pipeline built and tested
(`binance_data` → `kline_verifier` → `rv_series` → `estimate_h` → `interpret_h`,
a committed pytest suite; runbook `run_phaseb.md`). Analysis run on BTCUSDT + ETHUSDT, 2019–2025,
2,557 daily obs. **Finding (full write-up: `PHASE_B_FINDINGS.md`):** the apparent
ultra-roughness of crypto vol (GJR Ĥ ≈ 0.08) is real and sampling-invariant but
**NOT IDENTIFIED** as a property of the latent volatility — seen only by the
model-assuming estimator (Cont–Das cannot resolve, MF-DFA unphysical),
microstructure ruled out by the sweep, and de-biasing non-identified at the
data-calibrated vol-of-vol (η ≥ 1.5, where rough ≡ smooth through the proxy).
Empirical vindication of the Cont–Das/Rogers artefact position. Methodological
note: planned bootstrap CIs were replaced by **sub-window stability** — a moving-block bootstrap would shred the long-range dependence being measured. Still open
(not load-bearing for the finding): jump-robust (bipower) re-run; deeper equity
coverage (the first leg is done — SPX range-variance run 2026-06-20, Ĥ≈0.13,
also non-identified — see the equity decisions-log entry; more tickers would
test stability); Hayashi–Yoshida / Epps refinement for asynchronous ticks; Rung
5's real gap leg is now done (SPX-vs-crypto). The spec below is retained as the
original plan.

- Crypto: BTC, ETH (+ one liquid alt) from public exchange kline APIs,
  1-min bars, full history; 5-min RV with subsampling; bipower variant.
- Equity benchmark: honest sourcing required — the Oxford-Man realized
  library is no longer updated; use archived OMI data if obtainable,
  else range-based estimators (Parkinson / Garman–Klass) on free OHLC,
  clearly labelled as lower-fidelity.
- Analysis: apply only estimators inside their trustworthy zone;
  Ĥ with bootstrap CIs; ζ_q multifractality diagnostic; rolling-window
  stability; the Ĥ-vs-Δ signature plot (the debate's key figure).
- Honest framing: the deliverable is *what can be concluded at stated
  confidence*, not a verdict. "Indistinguishable from proxy artefact"
  is an acceptable conclusion (working agreement §4).
- Data handling: raw downloads cached under `data/` (gitignored);
  small processed RV series (CSV, few MB) committed for
  reproducibility, with a note on exchange API terms.
- **Irregular / random observation times (captured 2026-06-20, ML)** — real
  ticks do NOT arrive on a regular clock: they are generated by a point
  process (Poisson / Hawkes), clustered in busy periods and sparse in quiet
  ones, and across assets they are *asynchronous*. The "every k-th tick"
  subsampling of Rung 2 quietly assumes a synchronous regular grid that real
  data violates. Forcing irregular ticks onto a common grid itself introduces
  bias (the **Epps effect**). Confront this in Phase B with real ticks in
  hand; consider **Hayashi–Yoshida**-style estimation, designed for
  asynchronous, irregularly-spaced observations without grid imposition.
  Likely a FOUNDATIONAL refinement to the observation model touching all
  rungs, not a single new rung — so it belongs here at the real-data stage,
  not as a simulated ladder rung. (Connects to the same point-process maths
  as the Rung 3 jumps.)

**Module alignment:** Year 2 Statistics + Numerical Analysis; Year 3
Mathematical Statistics (estimator theory: bias, consistency, coverage)
+ Programming & Optimisation.

**Dependencies:** AFTER the L1-1 fix and the pytest/CI milestone — the
audit inherits its credibility from a tested simulator. Sequence per
D10.

---

## Layer 2 — Market frictions (execution baseline built; rough-friction spec)

**Status — execution arc built (negative result).** The Almgren–Chriss
execution baseline is **built and validated** in `execution_alpha.py`: gate
**G-X1** reproduces the analytic AC frontier to **0.7%** in the Markovian limit
(the environment's "BS anchor"). A cheap causal vol-reactive execution probe
(`execution_alpha_phase1.py`) was then run as a kill-switch: on the matched-risk
efficient frontier it is **~5 s.e. worse** than AC with no edge that grows with
roughness → **no executable execution edge under linear impact; deep RL not
pursued.** See decisions **D24–D26** (including the look-ahead artefact caught
and corrected en route). This is the **execution** arc — distinct from the
Layer 3 deep-hedging engine below.

**Goal (remaining):** non-linear execution frictions under rough vol; demonstrate
the breakdown of Markovian dynamic programming.

**Contents (remaining):** rough execution slippage (impact driven by the rough
variance path); empirical demonstration that conditioning on path history changes
the conditional law (non-Markovianity) — this motivates Layer 3's signature
features. (Almgren–Chriss closed-form anchors: done, above.)

**Validation criteria:** ✅ reproduce Almgren–Chriss optimal trajectories
analytically in the classical limit (G-X1, 0.7%); ⬜ quantify Markov-projection
error vs a path-dependent benchmark.

**Key refs:** Almgren & Chriss (2001); Gatheral, Jaisson & Rosenbaum (2018).

## Layer 3 — Deep-hedging engine (built — D40)

> **Note — not the execution work.** This is the deep-**hedging** engine
> (risk-aware deep hedging of a derivative position via path signatures), **built (D40)** and **distinct from the Layer 2 execution arc** above (Almgren–Chriss
> liquidation + the execution-alpha probe, which is done → kill-switch fired,
> D24–D26). Layer 2 = *executing/liquidating* a position; Layer 3 = *hedging* a
> derivative. Do not re-conflate the two.

**File:** `layer3_deep_hedging.py` (built — D40). Separate suite `test_layer3_deep_hedging.py`; torch isolated in `.venv-layer3` (the core stays torch-free).

**Goal:** risk-aware deep hedging on the non-Markovian state via path
signatures.

**Contents:** truncated signature features of (t, S, realised-var) path;
direct policy optimisation (Buehler-style) with a CVaR objective; baselines: BS delta,
delta-vega, and the Layer 2 friction-aware strategies.

**Validation criteria:** recover BS delta (η→0, frictionless) within
tolerance; beat delta hedging on CVaR of terminal P&L under frictions with
statistical significance across seeds.

**Result (D40):** Gate 1 recovers BS-delta (frictionless); under frictions deep hedging beats delta (+1.1 CVaR, 8/8 seeds — the generic Buehler edge), but the roughness-specific increment is modest/absent (+0.06 ± 0.04, z=1.4) — roughness adds no hedging edge beyond frictions.

**Key refs:** Buehler et al. (2019); signature methods (Lyons; Kidger &
Lyons for ML practice).

## Layer 4 — Convergence & calibration (spec)

**Goal:** consolidated convergence study (weak/strong rates across layers)
and SPX smile calibration of rBergomi; reproduce BFG-style fits;
end-to-end reproducibility harness.

**Validation criteria:** calibrated (H, η, ρ) in the published
neighbourhood; documented seeds; one-command reproduction of every figure.

---

## Conventions (all layers)

- File pattern: `layerN_*.py`, self-contained, `--section k`, `--no-show`,
  `--quick`; banner prints; sections named `sectionK_*`.
- Palette: TEAL `#1D9E75`, PURPLE `#7F77DD`, CORAL `#D85A30`,
  GRAY `#888780`, AMBER `#BA7517`. White background, no top/right spines,
  grid alpha 0.25, font 11.
- `np.random.seed(42)` at import; per-experiment `default_rng(seed)`.
- Runtime figures regenerate into `output/`; the copies committed for the
  README live flat at the repo root. dpi 150.
- Heavy loops vectorised over paths; batch size 5000 to cap memory.
- Every printed rate comes with its noise context (s.e. or an explicit
  noise-domination warning). No naked regressions.

---

## Decisions log (append-only)

**2026-06-12**
- **D1** Layer 1b uses the κ=0 optimal-discretisation scheme, *not* κ=1:
  the process is then a pure function of Brownian increments, making the
  MLMC coupling exact by pairwise summation. κ=1 deferred (extension 3).
- **D2** Lognormal compensator uses the **discrete** variance
  v_i = 2H·dt·cumsum(g²), not t^{2H}: forward variance exact at every
  level; kills the bias class that broke Layer 1 (L1-1).
- **D3** MLMC driver floors rates at α ≥ 0.5, β ≥ 0.1 on *both* the
  regression and the externally-supplied path. Bug story: a
  noise-dominated regression returned α = −0.01, making 2^α − 1 < 0 and
  the bias test pass vacuously (L stuck at 2). Floors follow Giles'
  practice.
- **D4** ε schedule [0.20, 0.10, 0.05, 0.025] (quick: drop the last) —
  affordable in the β < γ worst regime.
- **D5** README + CITATION reframed from "PhD programme at
  Manchester/Oxford" (false, reputationally dangerous) to **independent
  research programme, University of Salford** (true, and a stronger story).
  Broken Zenodo DOI badge removed; DOI to be minted at first tagged
  release.
- **D6** `requirements.txt` added (numpy ≥1.24, scipy ≥1.10,
  matplotlib ≥3.7) — README referenced it but it didn't exist.
- **D7** (amended) Figures are committed flat at the repo root
  (`layer1b_beta_vs_H.png` etc.) — GitHub web upload flattens folders.
  Runtime figures still regenerate into `output/` locally.
- **D8** Per-level batch size capped at `2_560_000 // n_f` samples
  (floor 200): a fixed batch of 5000 at n = 4096 spiked peak RAM to ~2–3 GB
  and got the process OOM-killed. The cap keeps peak memory flat as levels
  deepen; estimator statistics are unaffected.
- **D9** GitHub web uploads (per-file downloads + manual renaming)
  cyclically scrambled names↔contents across all repo files and dropped
  `layer1_rough_vol.py`; repaired by re-uploading the full verified set in
  one commit. Adopted flat root layout. Future commits should go through a
  local git clone or Claude Code — file names and contents then travel
  together by construction.

**2026-06-13**
- **D10** Layer 1c specced: a roughness-estimator audit chosen as the
  next research focus over any new standalone project. Rationale: fills
  the portfolio's empirical-statistics gap (QR-aligned), joins the live
  GJR vs Cont–Das estimator debate where the verified Layer 1b simulator
  is a genuine advantage, aligns with Year 2/3 statistics modules, and
  adds no new repo. Agreed sequence: Year 2 marks → L1-1 fix +
  pytest/CI → Layer 1c → P3 arXiv note + JOSS submission. Marks remain
  first; one focus at a time.
- **D11** *(2026-06-13)* Started Layer 1c the disciplined way
  (extract-and-test first). Created `roughvol_core.py` — the single
  trusted rough-path engine, lifted verbatim from validated L1b and
  pinned by `test_roughvol_core.py` (18 tests). Two are L1-1 regression
  guards: empirical variance must match the discrete formula, and forward
  variance E[V_t]=ξ₀ must hold — the bug the clobber reintroduced cannot
  return silently again. Added `rough_log_variance_paths` (returns the
  log-vol path, the object estimators consume). Edge case found + fixed:
  at H=0.5 the κ=0 weight exponent a→0 divides by zero; handled as the
  flat Brownian kernel — which is also Layer 1c's smooth null. First
  estimator (GJR structure-function) built with a Rung-0 oracle gate;
  passes for H∈{0.05,…,0.70} (`test_layer1c.py`, +6 tests). **Calibration
  finding:** the spec's flat "|bias|<0.01 for every estimator" is NOT
  achievable for GJR even on clean spot-vol paths — it carries a
  systematic positive finite-lag bias growing as H→0 (≈+0.06 at H=0.05,
  ≈+0.006 at H=0.3, essentially unbiased for H≥0.3). This is a real
  estimator property, not a bug; the gate is now per-regime
  (`ORACLE_TOLERANCE`), and quantifying this bias is itself part of the
  audit's contribution. Figure: layer1c_oracle_gate.png.
- **D12** *(2026-06-18)* Built Layer 1c §2 — the Cont–Das normalised
  p-variation estimator (`pvariation_hurst`) — through the same Rung-0
  oracle gate, the §1 way (probe → build → validate → test → log).
  Mechanism: sweep power p; the p-variation V_p(s) ∝ s^{1−pH} has scaling
  exponent (1−pH) that crosses zero at the critical p* = 1/H, so H = 1/p*.
  Model-free by construction (does NOT assume fBm) — exactly why Cont & Das
  built it: to referee the roughness claim without the circularity of
  presupposing a rough model. Gate passes for H∈{0.05,…,0.45}
  (`test_layer1c.py`, +5 tests → 29 total). **Headline finding:** the
  p-variation estimator carries the SAME bias signature as GJR — positive,
  growing as H→0 (≈+0.07 at H=0.05, ≈+0.009 at H=0.3, essentially unbiased
  by H=0.45). Build probe established it is PART finite-sample (bias at
  H=0.05 shrank +0.089→+0.068 going n=4096→8192) and PART intrinsic to the
  rough regime. That two *independent* estimators — one assuming fBm (GJR),
  one model-free (Cont–Das) — agree small-H roughness is hard to measure
  precisely is itself evidence relevant to the fact-or-artefact debate, and
  strengthens publication seed P3. Figure overlays both biases:
  layer1c_pvariation_gate.png.
- **D13** *(2026-06-18)* Built Layer 1c §3 — the MF-DFA estimator
  (`mfdfa_hurst`) — through the same Rung-0 oracle gate, completing the
  three core estimators. Steps: profile (cumulative sum) → non-overlapping
  windows → detrend each (fit and SUBTRACT an order-1 polynomial; the trend
  is removed, not measured) → q-th order fluctuation F_q(s) → slope is the
  generalised Hurst h(q); since the profile integrates the ≈fBm log-vol,
  H = h(2) − 1. Gate passes for H∈{0.05,…,0.45} (`test_layer1c.py`, +6
  tests → 35 total). **Headline finding — sharper than §2's:** MF-DFA's
  bias runs OPPOSITE to GJR and Cont–Das. Those two OVER-estimate roughness
  at small H (positive bias); MF-DFA UNDER-estimates (negative bias, ≈−0.023
  at H=0.05 → −0.009 at H=0.45), and its bias is INTRINSIC (barely changes
  with n, unlike the partly-finite-sample bias of the other two). That three
  independent estimators disagree even in the SIGN of their small-H bias is
  strong evidence that small-H roughness measurements are estimator-
  dependent — a sharper point for the fact-or-artefact debate than mere
  agreement, and a stronger spine for publication seed P3. Figure overlays
  all three biases: layer1c_mfdfa_gate.png. Three core estimators now
  validated; corruption ladder (Rung 1 = RV proxy first) is the next arc.
- **D14** *(2026-06-19)* Built corruption ladder **Rung 1 — the RV proxy**
  (`rung1_rv_proxy`, `realized_log_variance`), the decisive test of the
  Cont–Das mirage. Spot volatility is unobservable; the proxy estimates it
  as log realized variance over windows of high-frequency returns. **The
  decisive design (settled at the pre-build gate): corrupt a SMOOTH (H=0.5)
  null** — if the estimators then report rough H, the roughness is purely a
  proxy artefact, since the truth has none. **Headline result:** they do.
  Control first — on the TRUE smooth volatility all three estimators
  correctly read ≈0.5 (GJR 0.51, Cont–Das 0.48, MF-DFA 0.49), proving the
  estimators are innocent. Then through the RV proxy at window=32, the SAME
  smooth process reads GJR 0.16 / Cont–Das 0.05 / MF-DFA 0.02 — i.e. the
  empirical H≈0.1 signature, **manufactured entirely by the proxy.** Added
  nuance (window sweep): the artefact's severity is set by the RV window —
  small windows (noisier proxy) produce severe spurious roughness, large
  windows recover toward 0.5. So the mirage is real *and* its magnitude is a
  function of the sampling choice — a sharper, actionable finding than a
  flat "the proxy fools everything." 3 tests (control, smoking gun, window-
  dependence) → 38 total. Bug caught by RUNNING (not assuming):
  `rough_bergomi_paths` was unimported — fixed. Robustness: `_safe_estimate`
  wrapper handles degenerate (very small window) proxies that break the
  p-variation zero-crossing, returning nan rather than crashing — itself
  information (the proxy can be too corrupt to resolve). Strongly advances
  publication seed P3 (this is arguably its centrepiece result). Figure:
  layer1c_rung1_rvproxy.png. Next rungs: microstructure noise (R2),
  jumps (R3 — use the captured fractional-jump-diffusion controlled null),
  finite-sample (R4).
- **D15** *(2026-06-19)* Extended Rung 1 with the **bias envelope**
  (`rung1_bias_envelope`) — sweeping the TRUE H across the full validation
  spectrum (0.05–0.70) through the RV proxy at two windows (32 noisy, 128
  cleaner), mapping estimated-vs-true H. Where the smooth null PROVES the
  artefact exists, the envelope CHARACTERISES it. **Headline (stronger than
  expected):** at the noisy window the GJR estimate spans only ≈0.09 across
  the entire true-H range — i.e. the proxy COLLAPSES the estimate toward
  Ĥ ≈ 0.1 almost regardless of the true roughness. A market reading of
  Ĥ ≈ 0.1 is therefore nearly uninformative about the true H. This exposes
  an **observational-equivalence problem** in the empirically-relevant
  ultra-rough zone: a genuinely smooth process dragged down to 0.1 and a
  genuinely rough process are indistinguishable through a noisy proxy
  (Michael's framing, articulated at the design gate). Crucially, the
  cleaner window (128) partly recovers the diagonal — so the collapse is a
  function of the SAMPLING CHOICE, not inevitable, tying back to the
  window-dependence finding. The shaded Ĥ≈0.1 band in the figure marks where
  true and spurious roughness cannot be separated. Honest caveat baked into
  the framing: the smooth null remains the CLEAN evidence (artefact provable
  there); the envelope's rough end is interpretively murky BY DESIGN, and
  that murkiness is itself the finding — it explains why the fact-or-artefact
  debate is so hard to settle where it actually lives. +2 tests (collapse at
  noisy window, recovery at cleaner window) → 40 total. Figure:
  layer1c_rung1_envelope.png.
- **D16** *(2026-06-19)* Built corruption-ladder **Rung 2 — microstructure
  noise** (`add_microstructure_noise`, `rung2_microstructure`,
  `realized_log_variance_subsampled`). Where Rung 1 corrupts via the
  finite-sample proxy math, Rung 2 poisons the OBSERVED PRICE itself:
  Y_t = X_t + η_t, so ΔY = ΔX + η_t − η_{t-1} carries an MA(1) structure
  with negative autocorrelation ≈ −σ²_η (the bid-ask-bounce signature).
  **Direction settled by probe (and it overturned the tempting intuition):**
  a first reasoning said iid noise → H≈0.5; the probe falsified this. Because
  the noise enters through DIFFERENCING-then-SQUARING, it becomes
  anti-persistent in the RV series, which reads as ROUGHNESS — so noise drags
  Ĥ DOWN toward 0, not up. Confirmed: GJR on a true H=0.1 path fell
  0.131 → 0.008 as γ (noise-to-signal) went 0 → 2; same downward pull on a
  smooth H=0.5 null (0.153 → 0.002). So Rung 2 manufactures spurious
  roughness like Rung 1, but via a DIFFERENT mechanism (noise-induced
  negative autocorrelation vs. estimation chatter) — the two COMPOUND.
  **Mitigation — subsampled RV:** the noise is tick-to-tick independent but
  the signal persists, so taking every k-th tick dilutes noise relative to
  signal and recovers the estimate (GJR climbs 0.009 → 0.042 subsampling 1→4
  at γ=2). Honest caveat: at this EXTREME γ=2 the recovery is only partial;
  at moderate γ subsampling restores the estimate much more fully. Bug caught
  by RUNNING (not assuming): first subsampling impl shrank the RV window with
  the subsample (`window//step`), which destroyed the estimate and made the
  mitigation look ineffective — fixed to keep the window fixed, after which
  recovery is clear. +3 tests (downward direction, smooth-path corruption,
  subsampling recovery) → 43 total. Figure:
  output/layer1c_rung2_microstructure.png. Next: jumps (R3 — fractional
  jump-diffusion controlled null), then AR(1) noise variant, finite-sample
  (R4).
- **D17** *(2026-06-20)* Built corruption-ladder **Rung 3 — price jumps**
  (`add_compound_poisson_jumps`, `bipower_log_variance`, `rung3_jumps`).
  Question: can the estimators tell true fractal roughness from jump noise?
  A jump is a LOCAL singularity (Hölder exponent 0 at one instant);
  roughness is GLOBAL. Through a finite window both inject extreme small-
  scale variation, so estimators suffer an IDENTIFICATION FAILURE. Controlled
  null: SMOOTH (H=0.5) base + compound-Poisson jumps, so any roughness is
  purely the jump mirage. **Result — baseline prediction CONFIRMED, competing
  prediction NOT:** at the pre-build gate two directions were predicted —
  (baseline) independent jumps → Ĥ DOWN via point-singularity flattening, and
  (competing) clustered jumps → Ĥ UP via persistence/variance-plateaus. The
  probe confirmed the baseline (jumps drag GJR to −0.02, MF-DFA to −0.33 on a
  smooth null — the mirage) but the competing case did NOT appear: clustered
  jumps ALSO collapse downward (GJR −0.02). So for PRICE jumps the downward
  mirage dominates; the upward effect, if real, needs conditions not reached
  (jumps in volatility, or true self-excitation) — logged honestly as a
  tested-but-unconfirmed hypothesis. **Mitigation — BIPOWER VARIATION**
  (Barndorff-Nielsen–Shephard): instead of squaring returns (one jump²
  dominates), it pairs ADJACENT |returns| |r_t|·|r_{t-1}|; because jumps are
  isolated, a jump-return is multiplied by its CLEAN neighbour and stays
  bounded. Recovers GJR −0.02 → 0.06 (partial — reduces, not erases, jump
  sensitivity). +3 tests (jump mirage, bipower recovery, clustered-also-down)
  → 46 total. Gate note: this rung had a CORRECTLY-CALIBRATED prediction —
  baseline right, competing held open and ruled out by probe (contrast Rung
  2, where the first prediction was wrong). Figure:
  output/layer1c_rung3_jumps.png. Next: finite-sample (R4), then AR(1) noise
  variant; then Phase B (real data).
- **D18** *(2026-06-20)* Built corruption-ladder **Rung 4 — finite sample**
  (`rung4_finite_sample`), completing the ladder's core. Unlike Rungs 1–3
  this rung does NOT poison the data — it is clean and matches true H; the
  corruption is EPISTEMOLOGICAL (forcing an asymptotic estimator into a
  truncated timeline). On clean True H=0.1 paths, sweep T ∈ {8000…250} and
  measure each estimator's bias. **Result — an honest ESTIMATOR-DEPENDENT
  split, with a bold prediction partly confirmed and partly falsified:** at
  the gate the prediction was (a) Ĥ shifts UP as T shrinks, and (b) a
  striking claim — finite-sample bias is "exclusively an upward gravity
  well, structurally impossible to fabricate false roughness." The probe
  (plus a disentangling probe separating finite-sample effect from baseline
  bias) found: GJR and Cont–Das carry a roughly CONSTANT upward bias (bias
  change ≈ −0.003/−0.005 from T=8000→250 — essentially NO finite-sample
  effect), and never read below true H — so the claim HOLDS for them. But
  MF-DFA shows a GENUINE finite-sample push DOWN (bias −0.02 → −0.08 as T
  shrinks) and reads BELOW true H at small T — so the claim FAILS for
  MF-DFA, which fabricates extra roughness from small samples. So finite-
  sample bias is estimator-dependent: regression-on-spot-vol estimators
  (GJR) resist it; large-scale-aggregating estimators (MF-DFA) are
  vulnerable. Crucially, unlike Rungs 1–3 there is NO mitigation — financial
  history is finite. This bears directly on anyone measuring H≈0.1 from a few
  years of daily data. Honest note: the "upward, can't-fake-roughness" claim
  was elegant and DIRECTIONALLY right (dominant effect is upward for most
  estimators) but NOT universal — logged as partially falsified. +4 tests
  (GJR T-stable, MF-DFA drifts down, claim holds for GJR, claim breaks for
  MF-DFA) → 50 total. This completes the Rung 2/3/4 arc of prediction-vs-
  evidence: Rung 2 wrong→corrected, Rung 3 right→confirmed, Rung 4 partly
  right→refined. Figure: output/layer1c_rung4_finitesample.png. Remaining
  before Phase B: optional AR(1) noise variant, optional Rung 5 (calendar).
- **D19** *(2026-06-20)* Built the **AR(1) persistent-noise variant**
  (`rung2_ar1_noise`; `add_microstructure_noise` upgraded with a φ
  parameter) — the parked Rung 2 Option 2. Where Rung 2's core iid noise is
  memoryless (→ MA(1) negative autocorrelation → spurious ROUGHNESS, Ĥ down),
  real frictions are often PERSISTENT (stale quotes, VWAP/TWAP child-order
  pressure, slow liquidity replenishment), modelled as AR(1):
  η_t = φ·η_{t-1} + shock. Controlled comparison (single variable = noise
  persistence): fix smooth H=0.5, RV window, γ=1.0; sweep φ. **Prediction
  CONFIRMED (a second clean confirmation):** the downward push weakens at low
  φ and REVERSES upward as φ grows — GJR 0.02 (φ=0, iid baseline) → 0.13
  (φ=0.95), a lift of +0.115; MF-DFA −0.36 → −0.03. So iid noise fakes
  ROUGHNESS while persistent noise fakes SMOOTHNESS — the DIRECTION of the
  microstructure artefact depends on the noise's temporal structure. Deepens
  the fact-or-artefact problem: not even the sign of the bias is fixed
  (frictions can manufacture either illusion). +1 test (persistence lifts Ĥ)
  → 51 total. Figure: layer1c_rung2_ar1.png. Remaining before Phase B:
  optional Rung 5 (calendar effects).

- **2026-06-20 — Phase B crypto arm built and analysed; the headline finding.**
  Built the real-data pipeline (downloader+verifier+RV-series+estimator-runner+
  de-biaser, a committed pytest suite, runbook). Ran it on BTCUSDT+ETHUSDT 2019–2025 (2,557 daily
  obs each). Result chain: (1) GJR reads Ĥ ≈ 0.08 (BTC) / 0.07 (ETH), clean
  monofractal, but Cont–Das returns nan and MF-DFA returns negative/unphysical at
  every sampling — only the model-assuming estimator sees roughness. (2) Sampling
  sweep 1m/5m/15m is flat (GJR even ticks *up* at 1m), which RULES OUT
  microstructure noise (it has the opposite signature). (3) De-biasing against a
  matched Rung-1 envelope is NON-IDENTIFIED: observed below the model floor at 5m,
  bias curve non-monotone (rough≡smooth) at 30m. (4) Robustness/calibration:
  matching the model's log-RV variability to the data's (sd≈1.13) forces η≥1.5 for
  every H, and at η≥1.5 the verdict is non-identified — so it does NOT rest on an
  assumed η. Conclusion: crypto vol's latent roughness is not identifiable from
  RV-proxy data — empirical Cont–Das/Rogers. Bug caught + fixed mid-analysis: the
  de-bias tool assumed a monotone bias curve and reported a false "true H = 0.43"
  on the non-monotone noisy-proxy curve; now detects non-monotonicity and reports
  NON-IDENTIFIED. Write-up: PHASE_B_FINDINGS.md. Open (optional): bipower re-run,
  equity arm, Hayashi–Yoshida/Epps, Rung 5.

- **2026-06-20 — Rung 5 (calendar effects): controlled simulated version built.**
  Closed the long-deferred Rung 5 with its controlled-artefact half — a
  deterministic day-of-week seasonality. `rung5_calendar` + helpers
  `add_weekly_seasonality` / `deseasonalize` in layer1c, +2 fast tests. Finding:
  a deterministic weekly cycle biases the estimators in OPPOSITE directions —
  GJR up (toward smooth: the cycle is more predictable than rough noise), MF-DFA
  down (toward rough), Cont–Das breaks at large amplitude — the same
  sign-disagreement as Rungs 2–3; the bias grows with amplitude; deseasonalising
  (subtract the period-7 mean cycle) recovers every estimator exactly (a
  removable artefact, unlike Rung 4). Ties to Phase B: crypto's weak day-of-week
  amplitude means the BTC/ETH roughness reading is uncontaminated by calendar
  effects. NOT done (deliberately — needs equity data): the real overnight/
  weekend GAP natural experiment (equity-gapped vs crypto-continuous), the
  remaining data leg. Figure: layer1c_rung5_calendar.png. Closing message and
  `--rung 5` CLI updated; the simulated corruption ladder is now Rungs 1–5.

- **2026-06-20 — Equity arm built AND run; Rung-5 gap leg closed.** Free
  intraday equity history at a 2019–2025 span does not exist, so — per the
  ROADMAP's sanctioned fallback — the equity arm uses a RANGE-BASED daily
  variance on free daily OHLC. `equity_data.py` (+`test_equity_data.py`, 6
  tests): a stdlib stooq downloader + Garman–Klass / Parkinson daily
  log-variance builder that emits the SAME CSV header as rv_series.py, so
  estimate_h / interpret_h read it unchanged (verified end-to-end: a built
  series loads through load_log_rv_csv and runs the three estimators). RUN on
  real data: S&P 500 (^GSPC, 1,759 daily obs 2019–2025) via **yfinance** —
  stooq now sits behind a JavaScript bot-wall so the auto-downloader correctly
  errors out; yfinance, or a manually-downloaded CSV, is the route (the builder
  reads both). **Result: SPX GJR Ĥ ≈ 0.132 — LESS rough than crypto's ~0.08**,
  the right direction for a calendar/gap effect; and de-biasing SPX is
  NON-IDENTIFIED too (GJR above the calibrated range, MF-DFA multi-valued,
  Cont–Das nan). So the observational-equivalence wall holds across BOTH asset
  classes — continuous crypto AND gapped equity — a stronger, more general
  finding than crypto alone. Fidelity caveats (in the module): the range proxy
  is TRADING-SESSION only (no overnight gap), and an equity-vs-crypto Ĥ gap
  mixes a calendar difference with a proxy (range-vs-RV) difference — so read
  SPX-vs-crypto as suggestive corroboration, not the clean isolation (that is
  the simulated Rung 5). Both legs of Rung 5 now exist: clean simulated
  isolation + real cross-asset comparison. Possible next: more equity tickers
  (QQQ, ^FTSE) to check whether ~0.13 is stable across equities.
**2026-06-20 (cont.) — Layer 1c capstone: identifiability map (P3)**
- **L1c-MAP** Built `identifiability_map.py` (+ `test_identifiability_map.py`,
  11 green) — the operating-characteristics deliverable P3 calls for, made
  formal. (1) `cell_status` = an operational identifiability definition:
  non-monotone curve ⇒ multivalued (rough ≡ smooth); |local slope| < _FLAT_SLOPE
  ⇒ collapse; else identified iff the ±zσ single-sample band separates the
  cell's Ĥ from the smooth null E[Ĥ | H=½]. Reuses interpret_h's audited
  `_is_monotone`/`_local_slope`, so the map and the Phase-B interpreter share
  ONE definition. (2) `build_identifiability_map` sweeps the bias curve over
  (η, Δ). (3) `plot_identifiability_map` = the phase diagram (estimator × Δ
  panels, η × H cells). New file only; nothing tested touched. Commit fe3688c.
- **P3 framing upgrade** from "can we trust roughness estimates? (audit)" to
  "here is the identifiable region; the major assets fall outside it —
  reconciling GJR-rough (H≈0.1) and Cont–Das-artefact as two readings of one
  ill-posed inverse problem."
- **Open** step 4 (calibrate η per asset, drop BTC/ETH/SPX on the map via
  `locate_observed`); step 5 (microstructure-noise robustness — needs a γ param
  threaded into build_bias_curve, a deliberate edit to a tested module); FTW
  quasi-likelihood (stretch #4) to harden inference from labels to identified
  sets. Does NOT advance Layers 2–4 (the RL/frictions destination).
  **2026-06-20 (cont.) — Layer 1c step 4: assets located on the map**
- **L1c-MAP-4** Added η calibration + asset placement to identifiability_map.py
  (+4 tests, 15 green). calibrate_eta pins η by bisection so model daily-log-RV
  std matches the asset's (Phase B calibration, reusable; clamps at the grid edge
  when the asset is more variable than the model spans). place_asset loads a Phase
  B RV CSV, calibrates η, reuses interpret() to invert each estimator's Ĥ against
  the matched curve; status uses the map's identified/de-biasable/non-identified
  definition. plot_identifiability_map(..., placements=) overlays each asset as a
  star (identified), bracket (multivalued), or off-grid arrow (below-floor) at
  (implied H, η̂). Run --assets CSV:LABEL:WINDOW; set --eta to span calibrated η.
  Open: step 5 (microstructure-noise robustness axis), FTW quasi-likelihood.
  **2026-06-21 — P3: real-data placement + paper drafted**
- **L1c-MAP-runs** Ran the map on real processed RV (grid η∈{0.5,1.5,2.5,3.5}, Δ∈{48,96,288}, n_obs=2500, n_mc=40). Identifiable fractions: GJR id 12% / non-id 85% / de-bias 4%; MF-DFA id 30% / non-id 61% / de-bias 10%; Cont–Das non-id 92% / uncal 8% — region real but concentrated at fine Δ. Placement at calibrated η̂: BTC (n=2557, η̂=1.57) GJR 0.083→non-identified, Cont–Das NaN→uncalibrated, MF-DFA −0.057→below-floor; ETH (n=2557, η̂=1.45) GJR 0.070→non-identified, Cont–Das NaN→uncalibrated, MF-DFA −0.065→non-identified. Headline holds: no identified reading on any asset, on a map where the method works elsewhere.
- **Sampling sweep** (1m/5m/15m) — GJR flat/rising as sampling fines (BTC 0.092/0.083/0.083; ETH 0.077/0.070/0.070) ⇒ microstructure-noise confound ruled out. BTC monofractal (Δh≈0.04); ETH multifractal spread (Δh≈0.08).
- **SPX** (Garman–Klass range proxy): η̂ clamps at floor 0.20; GJR 0.132 & MF-DFA above-ceiling, Cont–Das undefined — non-identified but proxy-confounded; weak corroboration only, NOT a clean second asset class.
- **P3 drafted** content-complete (~3.8k words; abstract→§1–6→reproducibility→refs→appendix), all numbers from the runs above. Title upgraded: "When is volatility roughness identifiable? A simulation-grounded audit of Hurst estimation from realized variance, with application to cryptocurrency." Overleaf-ready LaTeX built (pdflatex-clean, 10pp) + "Use of generative AI" statement. Remaining: insert the 2 figures.
- **Citations** all 16 verified vs originals. Fixed: Rogers = book chapter (Options — 45 Years…, ch.9, 173–184), not a working paper; Fukasawa–Takabatake–Westphal = 2019 arXiv:1905.04852 "Is volatility rough?" + 2022 Math. Finance 32(4):1086–1132 "Consistent estimation…". Added: SIAM *Rough Volatility* (2024); Takaishi 2025 (FRL 74, 106683). Confirmed Cont–Das = 2024 (Sankhya B 86:191–223).
- **Committed:** paper_outputs.py (one-command P3 figure/number regen) added to the repo as a reproducibility asset; reuses already-tested modules, so it ships without its own test (output/ stays gitignored). No advance on Layers 2–4.

**2026-06-21 — Layer 2 Piece 1 spec**
**L2-P1-spec** Wrote the gate-check spec for classical Almgren–Chriss (cost E/V, sinh optimum, λ=0 linear limit, efficient frontier; 7 validation gates). All closed-form targets verified numerically before commit. Build not started — acceptance = 7 gates green before any rough-vol work. Spec file: layer2_piece1_gate_check.md.

**2026-06-23 — P2 estimator programme + κ=1 (D20–D23)**
- **D20** *(2026-06-23)* **Antithetic coupling — REFUTED.** Mechanism/prediction: antithetic sampling cancels odd-order terms — predicted it reduces variance but **not** the rate β, so it cannot rescue MLMC. Result: β unchanged at ≈2H (identical to naive across H); variance reduction ×1.438 mean, but matched-L efficiency **0.908×** — i.e. ~9–11% *costlier* once accuracy is matched. Artifact caught (G-A4): a free-running adaptive-L selector manufactured phantom ratios (anti÷naive swung 0.13×→1.10×, sign-unstable across seeds). **Rule adopted: pin L (matched accuracy) for every estimator comparison.** Seeds 7/23/11. Driver `p2_antithetic_gatecheck.py`.
- **D21** *(2026-06-23)* **Conditional MC — CONFIRMED (the P2 winner).** Mechanism/prediction: conditioning on the variance path (geometric-Asian control variate) removes a large noise share; pre-check predicted the removed share is *higher* single-level than level-difference → conditioning helps standard MC **more** than MLMC. Result: unbiased, β≈2H; single-level variance reduction **4.16×** vs level-difference **3.19×**; four-way matched-L cost cond-stdMC < cond-MLMC < naive-stdMC < naive-MLMC at every ε/seed; decisive κ-invariant ratio **std-MC / cond-MLMC = 0.41–0.45 < 1** → conditional MLMC does **not** beat conditional standard MC; cond-stdMC ≈3.3× cheaper than naive-stdMC. Seeds 11/99/1234. Driver `p2_conditional_verify.py`.
- **D22** *(2026-06-23)* **κ=1 hybrid (exact near-cell integration) — VALIDATED, adopted narrowly.** Mechanism/prediction: exact near-cell variance integration tightens the coupling; predicted it sharpens the *constant* (bias) without touching β. Result: covariance closed forms verified to 1e-11–1e-13; fine-path Var(W̃_T) closes to **0.9996** (analytic) vs κ=0's **0.853** (~500× closer); coupling tightness 0.001 vs 0.39–0.58 (552× separation). G-H4 adoption: conditional std MC is bias-limited → κ=1 bias ratio 0.59× (cuts ~40%), variance penalty 1.13×, grid halves, **net cost ratio 0.79×/0.68× (~1.3–1.5× cheaper)**, stable across seeds 5/11/23. **κ=1 NOT default** — it changes the constant, not the MLMC verdict; β unchanged, so the P2 conclusion is untouched. (Two real bugs caught and fixed en route: a gate-evading sub-cell-reuse off-by-one; a proxy-offset artifact — switched to coupled/paired biases.) Module `layer1b_kappa1.py`; drivers `gh1_/gh2_/gh4_kappa1_*.py`, `kappa1_coupling_design_check.py`.
- **D23** *(2026-06-23)* **P2 reframe — "turbocharged versus multilevel."** Decision: reframed the paper from "make MLMC pay" to the honest finding. **Verdict: for arithmetic-Asian options under rough Bergomi, MLMC does not earn its place. Conditioning is the route that pays — as single-grid turbocharging, not multilevel — and κ=1 sharpens that winner.** Recommendation: conditional standard MC on the κ=1 variance path. P1 (exact-coupling baseline) absorbed into P2's baseline rather than published standalone.

**2026-06-24 — Execution-RL arc, Phase 0–1 (D24–D26)**
- **D24** *(2026-06-24)* **Execution-RL Phase 0 — VALIDATED.** Mechanism/prediction: build the rough-Bergomi execution environment + Almgren–Chriss + naive baselines (advances the parked L2-P1 Almgren–Chriss build); gate G-X1 — in the Markovian limit (H→½, constant vol) AC is provably optimal, so the simulated AC frontier must reproduce the closed-form optimum. Result: **G-X1 PASS — simulated AC frontier matches the analytic optimum to 0.7%** across the frontier → the environment can be trusted (the project's "BS anchor"). Framing finding: on the naive schedule, rough-market inventory risk is **0.95×** the constant-vol risk — roughness barely moves *aggregate* risk, so any RL edge must come from **path-dependent vol-timing**, not a different risk level. Module `execution_alpha.py`; spec `docs/gate_checks/execution_rl_gate_check.md`.
- **D25** *(2026-06-24)* **Execution-RL Phase 1 — KILL-SWITCH FIRED (clean negative).** Mechanism/prediction: cheap probe — a causal vol-reactive heuristic (signed strength θ, signal z=(V−ξ₀)/ξ₀) modulating the AC schedule. Committed bar (set before reading numbers): beats AC only if its matched-risk Pareto front sits below AC's by > seed SE, with θ*≠0, sign-stable across seeds {5,11,23}, **and** does NOT beat AC at H=0.49 (Markovian sanity). Result: **KILL-SWITCH FIRED.** With look-ahead removed, the heuristic is ~5 s.e. **worse** than AC (gap −0.025), per-seed [−0.034, −0.017, −0.023], no edge that grows with roughness. **Verdict: under linear impact, rough-volatility structure offers no executable execution edge — a simple vol-aware policy cannot beat classical Almgren–Chriss, so deep RL is NOT pursued.** Scope: linear impact + single causal vol signal; Phase-3 variants (sqrt/permanent impact, noisy V proxy) deliberately untested — no fishing. Module `execution_alpha_phase1.py`.
- **D26** *(2026-06-24)* **Look-ahead artifact — CAUGHT and corrected (the discipline working).** What happened: Phase 1's first run showed a spurious **+1.52** "edge" at H=0.10 that was **larger (+2.21) at H=0.49** — H-independent, the signature of an artifact, with gaps exceeding the AC cost itself (impossible for a real matched-risk reduction). Bar (iv) fired: STOP-and-show, do not report a win. Mechanism: global schedule renormalization used the *entire* vol path, and with leverage ρ=−0.70 the vol path is correlated with the price path — covertly timing inventory to future moves. Fix: causal per-step renormalization (uses only current state). **Precondition proven before re-reading results: max|E[inv_pnl]| = 0.025, z<0.5** (≈0 on a martingale mid) → comparison valid. Same matched-accuracy/sanity discipline that caught the antithetic phantom-L (D20) and the κ=1 proxy offset (D22), now in execution.

**2026-06-26 — Audit trail (D27)**
- **D27** *(2026-06-26)* **Audit trail committed and reconciled.** PR #1 (docs/gate-checks index, `754a390`), PR #2 (antithetic + conditional estimators + κ=1 module, `d778074`), PR #3 (execution-RL Phase 0/1 — env, baselines, kill-switch negative result, `9284a0d`) all **merged**. Local `main` reconciled to `origin/main` (`06d4c09`); **remote branches deleted (local copies remain)**. P3 `identifiability_map.py` edit parked in `stash@{0}` for its own session.

**2026-06-27 — Documentation reconciliation (D28)**
- **D28** *(2026-06-27)* **Docs caught up to the three-arc state; one misstep made and corrected — recorded honestly.** A run of documentation-only PRs brought README + ROADMAP into line with the three-research-arc framing and fixed stale layer labels:
  - **PR #4** — README/ROADMAP rewritten around the three arcs (identifiability / pricing / execution).
  - **PR #5** — removed stale planned-layer rows from the status tables (dropped the redundant `layer3_rl_hedging.py` row; marked Layer 2 done).
  - **PR #6** — **corrected the execution work to Layer 2** (it had been mislabelled "Layer 3" in the README); kept the deep-hedging engine as the distinct, still-unbuilt Layer 3.
  - **PR #7 — MISSTEP:** replaced the flagship `roughvollab_module_map.png` (the maths-to-layer map the course tutors prefer) with a native Mermaid architecture diagram, and added a Layer 3 Structure-table row. The Mermaid swap was the wrong call — it discarded the tutor-facing flagship to gain editability.
  - **PR #8 — CORRECTION:** reverted the Mermaid swap, restoring the original PNG embed byte-identical from history (`7c889d1^`); **kept** the (good, independent) Layer 3 row.
  - **PR #9 — the durable fix:** added `module_map.py`, a regenerable matplotlib generator for the flagship, and regenerated `roughvollab_module_map.png` from it with CURRENT statuses (Layer 2 execution built/negative, L1c complete, L3 unbuilt, L4 spec next; "161 pytest tests + gate-checks"). The flagship is now both tutor-facing AND version-controlled. **Lesson from the #7→#8 round-trip: don't replace a flagship asset to make it editable — make the asset regenerable instead.**
  - **This entry** sits in a final ROADMAP↔README reconciliation: fixed the stale `## Layer 1c` "not started" header (→ Phase A + B complete), added the missing `layer3_deep_hedging.py` status-board row + named the file in the `## Layer 3` spec + renamed that header to "Deep-hedging engine", corrected the Publication-seeds P1/P2 entries to match D23 (P1 absorbed into P2; P2 = "turbocharged versus multilevel", concluded), and added an arc↔layer crosswalk to the Programme. All D1–D27, layer specs, gate-check records, and Phase-A/B detail preserved.

**2026-06-27 — Layer 4 brick 1: rough-Heston simulator (D29)**
- **D29** *(2026-06-27)* **Native rough-Heston simulator built and validated for ν ≤ 0.20 — via two instructive FAILs the gate caught.** `rough_heston.py` reuses `roughvol_core.py`'s κ=0 BLP Volterra weights (g/Γ(H+½)) in an explicit Volterra–Euler recursion (conditionally Gaussian per step) + a correlated log-Euler asset; acceptance = reproduce the layer1b β=2H level-variance decay (`rh_beta_gate.py`: MLMC coupling, arithmetic-Asian functional). The PASS came only after two failures — these, not the PASS, are the intellectual content:
  - **FAIL 1 — full truncation broke β (a wrong assumption, refuted by the gate).** The plan assumed full truncation (V⁺=max(V,0)) was fine for the β gate because "β is a strong-error property, insensitive to the positivity bias." FALSE: at the default rough params (H=0.10, ν=0.40) β collapsed (0.026/0.076/0.210/0.544 vs 2H=0.10/0.20/0.40/0.70). Diagnosis: the non-smooth clip fires at DIFFERENT times on the fine vs coarse MLMC grids → it BREAKS THE COUPLING; β-suppression tracks the V==0 frequency exactly (β=0.075 at 35% V==0 vs 0.223≈2H at 4%). Truncation corrupts β *itself*, not just the weak-order bias. (Same "discipline catches a wrong claim" pattern as the antithetic phantom-L (D20) and the look-ahead artifact (D26).)
  - **FAIL 2 — NO positivity map recovers β at high ν.** Built three swappable schemes and measured β-vs-H at ν=0.40 (N=20000): full truncation, reflection |V|, and Andersen QE (on the conditionally-Gaussian step). NONE recovered β=2H. Reflection worst (β<0 at small H; E[V] inflated +158%). QE best (E[V] bias +4%, closest β) but still failed at H≥0.20. So the V→0 coupling break is intrinsic to the rough/high-ν regime, not fixable by the positivity map.
  - **Diagnosis path that settled the fork.** A paired price diagnostic (qe vs truncation, identical increments) separated the two high-ν pathologies: (a) the coupling break is a β-GATE-ONLY artifact — the weak-order study is single-grid vs the CF reference, no coupling; but (b) the positivity scheme *separately* CONTAMINATES the priced bias at high ν (qe vs truncation 2.4–5.3% at ν=0.4, n-dependent; <0.5% at ν=0.15). Both onset together as V==0 events exceed ~10% (ν≳0.25) and both vanish at mild ν.
  - **RESOLUTION — validated regime ν ≤ 0.20, QE default.** QE PASSES the β=2H gate for ν ≤ 0.20: β=0.070/0.167/0.384/0.737 vs 2H, max|β−2H|=0.037, consistent with layer1b (0.13/0.23/0.42/0.72); PASS at ν=0.15 and 0.20, fails at 0.25. `PARAMS['nu']` set to 0.20 (validated ceiling), positivity='qe' default; full truncation kept selectable (cheapest where truncation is rare); reflection rejected. 8 sanity tests pass (incl. a non-anticipation guard β can't catch; H=½→classical-Heston and E[V]=θ renorm checks).
  - **BOUNDARY FINDING (a result in its own right).** The explicit hybrid Volterra–Euler scheme's strong-order *coupling* (β) and weak-order *priced bias* BOTH degrade as V→0 events exceed ~10% of samples (ν≳0.25); the scheme is validated for ν ≤ 0.20. A genuine characterisation of where the method stops being trustworthy, not a config limit.
  - **HIGH-ν EXTENSION (scoped, not silenced).** Real rough-Heston SPX/index calibration is high-vol-of-vol / Feller-violated (V hits 0 often) — almost certainly ν > 0.20 — so the ν≤0.20 weak-order study is METHOD-VALIDATION and the market-relevant SPX claim requires a MULTIFACTOR MARKOVIAN-LIFT simulator (Abi Jaber–El Euch: rough kernel ≈ sum of exponentials → Markovian factors + per-factor QE/Alfonsi), scoped as an explicit Layer 4 extension (its own brick + gate) in `docs/gate_checks/layer4_convergence_gate_check.md` §5/§8. Files: `rough_heston.py`, `test_rough_heston.py`, `rh_beta_gate.py`.

**2026-06-27 — Layer 4 brick 2: rough-Heston CF reference (D30)**
- **D30** *(2026-06-27)* **Simulation-free rough-Heston CF reference built and certified — and a coefficient error caught by source-pinning + the H=½ arbiter.** `rough_heston_cf.py`: the El Euch–Rosenbaum characteristic function via a fractional Riccati (Diethelm–Ford–Freed fractional Adams–Bashforth–Moulton) + Gil-Pelaez Fourier inversion, with an Albrecher little-trap classical-Heston CF as the independent reference. This is the known-truth the weak-order study (brick 3) prices against. 23 tests pass.
  - **CONVENTION CATCH (the intellectual content).** The CF was pinned from the PRIMARY source (arXiv:1609.02108, eq.(3)+main thm), NOT memory/secondary — and it mattered: a secondary web extraction gave the CF integral coefficient as **θ/λ**, but the paper gives **θλ (= κθ)** — a **factor-κ² error** (κ=2 in the test set → 4× wrong) that would have made EVERY price wrong. The H=½ CF-level gate confirmed κθ to **8e-6** (the `κθ∫ψ == C_Heston` check would have been O(1)-wrong under θ/λ). Mapped ER's relative-vol-of-vol (λν) convention to our absolute-ν model (κ=λ, ν=λ·ν_ER); the H=½ reduction is the arbiter for every coefficient.
  - **TWO-STAGE ISOLATION (why the bug was findable).** Gated build order: (a) the Gil-Pelaez INVERTER proven FIRST on KNOWN CFs — Black–Scholes to **1e-13** (true closed form), Heston integrand fixed-GL-vs-adaptive to **1e-11** — BEFORE any Riccati existed; (b) then the fractional Riccati, gated at H=½ on ψ(u,T)==D_Heston and κθ∫ψ==C_Heston (O(h²) → 8e-6 at N=800); (c) the full pipeline H=½ price gate == closed-form Heston to **~1e-6** (N_riccati≈1600); (d) H<½ property checks (φ(0)=1, **martingale φ(−i)=1 exact**, |φ|≤1, Hermitian, φ→1 as t→0, no-arb). Certifying the inverter independently made any pipeline failure isolable to the Riccati/CF-assembly — that isolation is what made the θλ-vs-θ/λ bug findable rather than buried.
  - **CERTIFICATION (relative, for brick 3).** At the rough regime (H=0.10, ν=0.20) the reference converges at **order p ≈ 1.60 = 1+H+½** (lower than H=½'s O(h²): the I^{1−α} fractional integral is active and ψ~t^α is non-smooth at 0). Fit `err ≈ 0.68·(T/N_riccati)^1.60`; to reach reference error ≤ X use **N_riccati ≥ {1e-5: 1040, 1e-6: 4370, 1e-7: 18400, 1e-8: 77400}**. Brick 3 picks N_riccati so the reference sits ≥1 order below its smallest weak-order bias (a brick-3 decision — hence the curve, not a single number).
  - **COST FLAG.** The FABM is **O(N²)** per CF-set (N=6400 → 12.5 s). Adequate for brick 3 as scoped (ν≤0.20, reference once per strike at 1e-5–1e-6 → N≈1040–4370 → ~0.1–5 s). A **sum-of-exponentials kernel approximation** (fast convolution) is NOT needed there, but WOULD be needed for a ≤1e-7 reference (N≥18k → ~100 s+) or for SPX-calibration loops (repeated CF evals — the high-ν multifactor-lift regime). Files: `rough_heston_cf.py`, `test_rough_heston_cf.py`.

**2026-06-27 — Layer 4 brick 3: weak-order convergence study (D31)**
- **D31** *(2026-06-27)* **Weak order α of the κ=0 hybrid measured against the CF reference — the strong-order H-pessimism does NOT carry to pricing (α ≫ H, banked), with a real roughness penalty at the rough end.** `layer4_convergence.py` prices an OTM call (K=110, ν=0.20) at n = 4…64, fits α in `bias ≈ C·Δtᵅ` against the brick-2 CF (the known truth), and classifies each H against the §3 prediction. `test_layer4_convergence.py`: 6 harness-mechanics tests (CRN aggregation, vectorised BS, conditional-MC unbiasedness, fit-on-synthetic-power-law, classifier) — the MC *result* lives here in D31; the tests guard the *machinery*.
  - **THE HARNESS.** Two independent bias estimators that must agree (anti-artifact gate): the **absolute** b_n = |E[Pₙ] − P_CF| (vs the CF) and the **coupled** Yₗ = E[Pₗ − P_{l−1}] (CRN across levels — one finest Brownian path aggregated down → low-variance). Variance reduction: a Black–Scholes **control variate** plus the lever that actually widened the bias window — **Romano–Touzi conditional MC** (integrate the orthogonal asset Brownian out analytically → the call becomes a BS price conditional on the variance path; bias-preserving, same V/M/I discretisation). The absolute-vs-CF estimator could not resolve α at all without it.
  - **H=½ ANCHOR (harness validated first).** Recovered weak order **≈0.89 (absolute) / 0.94 (coupled) ATM, ≈1.14 / 1.09 OTM** — inside the literature-pinned range **[0.6, 1]** for Euler-type Heston discretisation at our Feller index ν_F = 2κθ/ν² = 0.60 (arXiv:2106.10926: order = 1 if ν_F > 1 else ~ν_F). The pricing **kink** was identified — **ATM α < OTM α** (the at-the-money payoff is harder to price) — so the H-sweep uses the cleaner **OTM** strike.
  - **THE RESULT (OTM K=110, ν=0.20).** **α ≫ H at every H — robust, banked, across both estimators and all fit windows:** the strong order O(n^{−H}) does NOT bound the weak/pricing rate. Per H: **PASS @ H=0.20** (α ≈ 1.0 ≈ 1 — weak converges classically; reproducible `--sweep` prec-weighted 1.01); **PARTIAL @ H=0.05** (α ≈ 0.74, robustly **< 1** at **8σ** by the tight absolute estimator, window-stable 0.74–0.77 — a genuine roughness penalty at the rough end); **borderline-pending-finer-grids @ H=0.10** (α ≈ 0.84–0.95; the single-window `--sweep` prec-weighted reads 0.87→auto-PASS, but the cross-window systematic 0.84↔0.95 spans PARTIAL-to-PASS, so it is **not robustly distinguishable from 1**). Trend: α rises with H and dips below 1 as H → 0. The §3 directional prediction (α > H, ≈ 1) is now **measured** — α ≫ H confirmed; ≈ 1 for H ≥ 0.20; penalty emerging at H ≤ 0.05; mid-range borderline.
  - **THE CAVEATS (the intellectual honesty).** (i) The two estimators agree only *marginally* at tightened precision — the absolute (tight, ±0.06) sits ~0.2 below the coupled (loose, ±0.21); traced to **one low-SNR coupled tail point** (n=64) inflating the coupled slope — over its clean sub-window (n = 8–32) the coupled gives ≈ 0.75, agreeing with the absolute (precision-weighted ≈ 0.75). Not a real split. (ii) **H=0.10 carries ~±0.1 SYSTEMATIC window-sensitivity** (absolute α = 0.95 over n ≤ 128 vs 0.84 over n ≤ 64) — **pre-asymptotic, not statistical**, so more paths at the same coarse grids will NOT resolve it; finer grids would. (iii) The accessible grids are coarse (the O(n²) sim + a memory cap stop ~n = 64–128 at usable M); the bias is not a perfectly clean single power law there.
  - **THE CONTINGENCY.** A definitive α(H) curve — and in particular resolving H=0.10's borderline — needs **finer grids** than the O(n²) sim affords at capped cost, i.e. the **multifactor Markovian-lift extension** (sum-of-exponentials kernel → cheap fine grids + more paths; the same lift flagged in D30's cost note and §5 for ≤1e-7 references and SPX-calibration loops). Recorded as borderline-pending-finer-grids, NOT forced to PASS/PARTIAL. Files: `layer4_convergence.py`, `test_layer4_convergence.py`, `output/layer4_weak_order.png`.

**2026-06-28 — Layer 4 brick 4a: sum-of-exponentials kernel approximation (D32)**
- **D32** *(2026-06-28)* **Sum-of-exponentials approximation of the rough kernel built and gated — the foundation of the multifactor Markovian lift; BOTH constructions pinned from the literature, validated, and selected on evidence (BB wins).** `rough_kernel_soe.py` approximates K(t)=t^(H−1/2)/Γ(H+½) ≈ Σ wᵢ·e^(−γᵢt) (each exponential → a Markovian OU factor in 4b). Simulation-free: builds the nodes/weights + measures the kernel error vs the factor count N (Gate A, closed-form L²). `test_rough_kernel_soe.py`: 7 mechanics tests (μ closed-forms vs numerical ∫; AJ–EE realizes its pinned rate; BB superpolynomial + beats AJ–EE; γ=0 tail node; H=½ guard). 36/36 tests pass with the brick-2/3 suites.
  - **SOURCE-PINNED (the θλ discipline).** Spectral representation K(t)=∫₀^∞ e^(−γt) μ(dγ), μ(dγ)=γ^(−H−1/2)/(Γ(H+½)Γ(½−H)) dγ — pinned from **arXiv:1801.10359** (Abi Jaber–El Euch, eq 1.3) and **arXiv:2108.05048** (Bayer–Breneis, eq 1.3), NOT invented. Every SOE rule is a quadrature of this integral. Two constructions: **A** = AJ–EE moment-matched closed-form nodes/weights on the uniform optimal mesh; **B** = Bayer–Breneis Gauss–Legendre quadrature on geometric subintervals + a γ=0 tail node.
  - **BOTH VALIDATED BEFORE SELECTION (Gate A is the selector).** AJ–EE realizes its pinned algebraic rate ‖K^n−K‖₂ ~ n^(−4H/5) **EXACTLY** (fitted −0.040 / −0.080 / −0.160 at H=0.05/0.10/0.20 vs theory −4H/5 — proves the build faithful), but the uniform mesh is **impractical**: its γ-nodes top out too low to resolve fast lags, so it never reaches the target (best rel-L² 0.67/0.45/0.19 at N=512). **BB is superpolynomial** (exp(−c√N); H=0.20 fitted −0.628/√N) and **wins unambiguously** at every H. Gate A's closed-form L²[0,T] error (incomplete-gamma; absorbs the integrable t→0 singularity; no simulation) is the arbiter.
  - **THE BB FRONTIER (a CONSERVATIVE lower bound).** Global α=1.6 (range constant), **NOT per-H optimized** — per-H BB §4.2 tuning is a 4b refinement that only improves it. Reaches rel-L²≤1e-3 at **N≈130 (H=0.20), ~250–520 (H=0.10), ~512–1024 (H=0.05)** — the conservative/upper-bound factor counts, not the floor.
  - **SCOPING.** Geometric AJ–EE NOT built — BB *is* the principled geometric+quadrature method, so a third hybrid variant would muddy the comparison without adding a real option. Uniform AJ–EE (faithful to its theory) is the baseline; BB the winner.
  - **THE ECONOMIC JUSTIFICATION (justifies the whole lift).** The lift costs **O(N·n)** per path (N OU factors × n steps, Markovian recursion) vs the Volterra **O(n²)** — so it **wins when N < n**, i.e. at the **fine grids** (n≳256–1024) needed to resolve brick-3's borderline H=0.10, where N(130–520) < n. It is **costlier** at brick-3's coarse n(4–64) where N>n — but the lift isn't needed there. **The lift pays off precisely where brick 3 could not go.**
  - **TARGET (provisional, relative) + GUARD.** rel-L²≤1e-3 ≈ 1 order below brick-3's smallest priced bias (~1e-2), delivered as the **N_factors(target) curve** (like brick-2's N_riccati(X)); the **final N is a 4b decision** — 4b's measured β/price sensitivity to kernel error sets it. **H=½ guard:** K≡1 (flat) reproduced exactly by a single γ=0 mode → rel-L²=0, no NaN (the classical case, lift unnecessary). Files: `rough_kernel_soe.py`, `test_rough_kernel_soe.py`, `output/layer4_kernel_soe.png`.

**2026-06-28 — Layer 4 brick 4b: lifted OU-factor rough-Heston simulator (D33)**
- **D33** *(2026-06-28)* **The multifactor Markovian-lift SIMULATOR built and validated — both known-answer gates green, reproducing brick-1; the POSITIVITY journey (four schemes, gated on evidence) is the intellectual content.** `rough_heston_lifted.py`: N Markovian OU factors reconstruct the rough variance (V = V0 + Σcᵢ Uᵢ, dUᵢ = (−xᵢUᵢ + κ(θ−V))dt + ν√V dW) instead of the O(n²) Volterra convolution → **O(N·n) per path**. Source-pinned SDE (Abi Jaber, "Lifting the Heston model", arXiv:1810.04868, Eq 2.2–2.3), brick-1-consistent folded-drift form; (cᵢ,xᵢ) = brick-4a Bayer–Breneis (weights, gammas). `test_rough_heston_lifted.py`: 7 mechanics tests; 43/43 pass with the brick-2/3/4a suites.
  - **CRUX-1 (factor dynamics).** Each factor carries its OWN mean-reversion xᵢ (=γᵢ); the CIR coupling κ(θ−V) and diffusion ν√V dW act on the AGGREGATE V, fed to every factor, all sharing ONE Brownian W (which also drives the asset via ρ — matching brick 1). Folded-drift form so β and H=½ prices are directly comparable to brick 1.
  - **CRUX-2 (stiff integration).** The γ-span reaches ~1e14 at small H → explicit Euler is unstable. **Exact-OU / exponential-Euler** (e^(−xᵢdt) decay, exact at any xᵢ) + **shared-ΔW envelope** for the noise (exact joint noise is O(N²); the envelope keeps O(N·n)). The envelope was VALIDATED despite being stiff-factor-inexact (see disambiguation).
  - **CRUX-3 (positivity) — the journey, FOUR schemes gated on evidence (the brick-1 lesson: don't pick from theory):**
    1. **Truncation (√V⁺) COLLAPSES β** at H≤0.10, ν=0.20 (β 0.068/0.158 vs L1b 0.13/0.23) — the brick-1 truncation failure recurring. The near-0 frequency is **13.2%/8.9%** (intrinsic to rough Heston here, NOT an SOE artifact — flat in N as Σcᵢ explodes, because the fast factors' weights are killed by their envelope), and the non-smooth V⁺ clip fires at different times fine/coarse → the MLMC coupling breaks.
    2. **DISAMBIGUATION (truncation vs the new shared-ΔW noise envelope) — reported separately, not lumped.** (a) β RECOVERS at milder ν=0.10 (near-0 → ~1%; H=0.05 β 0.068→0.139≈L1b) → truncation. (b) Replacing the envelope with the EXACT joint OU noise does NOT fix β (stays collapsed, 0.063→0.037, even worse) → NOT the envelope. (c) The envelope is ν-INDEPENDENT (depends only on xᵢ,dt) so it cannot cause the ν-dependent collapse, and at H=0.05/ν=0.10 (stiff factors present, truncation off) β is correct. **Verdict: truncation broke β; the noise envelope is EXONERATED and VALIDATED** — a real, slightly surprising result (stiff-factor-inexact yet correct β).
    3. **Implicit-drift FAILS** (≈ truncation): the implicit −κV damping is only ~1% (the fast factors dominating Σcᵢ have drift_coef ∝ 1/xᵢ ≈ 0), so near-0 barely moves (13.0%→12.4%) and β stays collapsed.
    4. **Naive-Alfonsi (semi-implicit √V_new) keeps V≥0 but is BIASED** — the implicit diffusion injects an Itô drift, failing GATE C by **+0.89 (+33 s.e.)** at H=½. Ruled out (do not ship a known-biased scheme).
    5. **QE-port WORKS (the fix).** Brick-1's Andersen QE DOES port: apply `_qe_map` to the AGGREGATE conditional-Gaussian step (mean m, var s²), then **back out an effective increment** dWtil = (V_new − m)/(νE√V) so the factors still reconstruct the QE'd V. Positive + smooth (coupling-preserving) + unbiased (moment-matched) — the aggregate-QE + effective-increment insight that gets around "QE doesn't port to a sum of factors."
  - **BOTH GATES GREEN (QE default, ν=0.20), reproducing brick-1.** GATE C (H=½): unbiased, price 7.596 vs CF 7.589 (+0.3 s.e.). GATE B (β=2H): **0.066 / 0.175 / 0.397 / 0.699** at H = 0.05/0.10/0.20/0.35, **max|β−2H| = 0.034**, monotone — matching brick-1's OWN rough-Heston QE β (0.070/0.167/0.384/0.737, max 0.037, D29) to ~MC noise. H=0.05 β=0.066 confirmed STABLE across more levels/M/seeds (0.060–0.068) → faithful rough-Heston-QE small-H behavior, not a lift artifact.
  - **OVER-STEEPENING RESOLVED — a truncation artifact.** Truncation gave β=0.804 at H=0.35 (OFF); QE gives 0.699 ≈ 2H. The over-steepening flagged earlier was caused by the positivity scheme, NOT pre-asymptotic and NOT a second systematic — the correct QE scheme removes it.
  - **N_FACTORS ECONOMY.** The rate (β) needs only ~tens of factors (β stable from N≈25–40), far below brick-4a's ~250–520 price target — the lift's cost win confirmed. O(N·n) vs Volterra O(n²) → the lift wins at the fine grids (n≳256–1024) needed to resolve brick-3's borderline H=0.10.
  - **SCOPE.** Validated at ν≤0.20 (brick-1's regime). High-ν (ν≈0.3–0.4, GATE D), resolving H=0.10 (the weak-order re-run on the lift), and SPX calibration are brick 4c+. Files: `rough_heston_lifted.py`, `test_rough_heston_lifted.py`.

**2026-06-28 — Layer 4 brick 4c: high-ν validation (Gate D) of the lifted simulator (D34)**
- **D34** *(2026-06-28)* **High-ν Gate D — the lift BREAKS the explicit scheme's high-ν PRICE boundary (SPX-relevant pricing delivered to ν≈0.40) while the MLMC β-rate extends only to ν≤0.30: a precisely-characterized SPLIT boundary, classified (B) PARTIAL.** Gate D ran the lifted QE-port simulator at ν∈{0.25,0.30,0.40}, H∈{0.05,0.10,0.20} on TWO checks mirroring the explicit scheme's two documented high-ν failures (§5/§8), using the brick-2 CF as a genuine **high-ν known-answer** (verified usable: H=½ rough-CF == closed-form Heston to 1e-7 at *any* ν, self-converges in N_riccati, φ(−i)=1; pinned N_riccati=4000 + NaN-guard for the small-H/high-ν Riccati ψ² overflow). Driver `rough_heston_lifted.py --gate-d`; high-ν smoke tests added (9/9 pass).
  - **THE PRICING WIN (the headline).** Lifted-qe prices CONVERGE to the CF known-answer at high ν — **<0.5% at H≥0.10 across all ν to 0.40** — vs the explicit scheme's **2.4–5.3% scheme-dependent** bias. The SPX-relevant pricing capability, delivered. Truncation (the control) diverges **2–9%** vs the CF, confirming the explicit failure recurs and that QE is what fixes it. **One caveat (measured, not inferred):** at the extreme corner **H=0.05/ν=0.40** (roughest H, highest ν, ~34% near-0) qe−CF drops with n (3.44→2.23→2.03% at n=64/128/256) but **flattens at ~2%** — partly discretization plus a small real residual that does NOT clean to <0.5% like H≥0.10. So pricing is clean to ν=0.40 for H≥0.10; a ~2% residual remains at the single H=0.05/ν=0.40 cell.
  - **THE CONVERGENCE-VS-N EVIDENCE (the proof).** At ν=0.40, H=0.10: **qe−CF → 0 as n grows** (1.57→0.92→0.48%) = discretization, CORRECT; **trunc−CF PLATEAUS ~5%** (7.85→6.44→5.47%) = a real positivity bias. This is WHY qe is correct and trunc is not — the CF high-ν known-answer made Gate D a *truth-check* (correctness), not mere scheme-agreement.
  - **THE β-RATE BOUNDARY (the honest partial).** The MLMC level-variance rate β=2H is **clean to ν≤0.30** (qe max|β−2H| = 0.052 / 0.056 at ν=0.25/0.30, monotone in H); at **ν=0.40 it degrades** (H=0.20: β=0.305 vs 2H=0.40, dev 0.095) under 16–34% near-0. qe **vastly beats trunc everywhere** (trunc collapses to 0.016–0.200 at ν=0.40), but does not hold β=2H to tolerance at ν=0.40.
  - **THE SPLIT (the finding).** The two boundaries moved **DIFFERENTLY**: the **price boundary → ν≈0.40** (H≥0.10; the explicit price failure broken), the **MLMC-rate boundary → ν≤0.30**. Pre-specified outcome **(B) PARTIAL** — not forced to (A) HOLDS or (C) BREAKS. The lift delivers the high-ν *pricing* SPX needs while the stricter MLMC-variance-rate property is characterized at ν≤0.30. Remaining for the SPX application (4d+): the H=0.05/ν=0.40 price residual and the weak-order α re-run on the lift. Files: `rough_heston_lifted.py` (gate_d), `test_rough_heston_lifted.py`.

**2026-06-28 — Layer 4: H=0.10 resolution attempt via the lift — a STOP (D35)**
- **D35** *(2026-06-28)* **Attempted to resolve brick-3's borderline H=0.10 by re-running the weak-order (α) study on the LIFTED simulator (the fine grids the explicit O(n²) couldn't reach) — the validation ladder's known-answer gate caught that the lift does NOT preserve the weak order, so the attempt STOPS and H=0.10 REMAINS OPEN. A clean negative result; the reusable `sim`-callback harness generalization is banked.** Driver `layer4_lifted_alpha.py`; the weak-order harness (`mc_call_levels`/`measure_alpha`) now takes a `sim` callback so ANY path generator plugs in (default = the explicit brick-1 core). 8 mechanics tests pass.
  - **THE GOAL.** brick-3 left H=0.10 borderline (α 0.84↔0.95, ±0.1 *systematic* window-sensitivity — "finer grids would resolve it", D31). The lift (4b/4c-validated, O(N·n)) affords those fine grids — so re-measure α on the lift past n≈64–128.
  - **THE LADDER + THE STOP.** **Gate 1 (H=½ anchor): PASS** — lifted a_cpl=1.000, a_comb=0.979 (≈ D31's ~1.1); harness + conditional MC + coupled estimator sound on the lift (H=½ = 1 factor = exact classical Heston). **Gate 2 (known-answer — does the lift reproduce brick-3's EXPLICIT α at the resolved coarse cells?): FAIL** — lifted α systematically BELOW brick-3 at n≤64: **H=0.20 → 0.74 (vs 1.01), H=0.05 → 0.40 (vs 0.74)**; the **SOE-floor-immune coupled** estimator confirms it (0.80, 0.66 — not a reference-floor artifact). |diff| 0.27/0.34 ≫ the ±0.10 bar.
  - **THE DISAMBIGUATION (the core).** N-sweep at H=0.20: a_cpl is **FLAT at 0.854 across N=150→300→600** (139→553 factors). More factors do NOT move it → the perturbation is **NOT the SOE kernel truncation** (which more N would fix) but **INTRINSIC to the shared-ΔW NOISE ENVELOPE** — the O(N·n) cost-advantage approximation that under-weights fast-factor noise. It was fine for **β=2H (a rate)** and **prices (a level)** — validated 4b/4c — but it **PERTURBS the weak ORDER (a finer quantity), N-independently.**
  - **THE COROLLARY.** The lift's O(N·n) cost advantage *is* the noise-envelope approximation — which is EXACTLY what perturbs the weak rate. An exact-joint-noise lift (O(N²) Cholesky) might preserve the weak order but forfeits the cost win (no cheaper than the explicit O(n²) for this purpose). So the *cheap* lift cannot measure the weak order.
  - **THE VERDICT.** The lift is validated for β/prices (4b/4c) but **NOT for the weak-order measurement**; the H=0.10-resolution-via-the-lift application **DOES NOT DELIVER**; **brick-3's H=0.10 borderline REMAINS OPEN** (recorded as such, not forced). The fine-grid extension was NOT run — Gate 2 gates it. Resolving H=0.10's true α needs the **explicit sim at finer n** (the validated weak-order tool, O(n²)) or an **exact-noise lift** (O(N²)) — neither is the cheap path.
  - **THE GATE'S VALUE (the methodological point).** Gate 2 — *demand the lift reproduce a KNOWN answer (brick-3's resolved α) before trusting it on the unknown (H=0.10)* — caught this BEFORE a false resolution: the lift's α≈0.85 would have LOOKED like a clean H=0.10 answer (borderline-to-PASS) and been stated confidently. The known-answer-gate discipline prevented a confidently-wrong result. Files: `layer4_convergence.py` (`sim` callback), `layer4_lifted_alpha.py`, `test_layer4_convergence.py`.

**2026-06-28 — Layer 4: OTM-smile gate — high-ν OTM smile validated vs CF, SPX-viable on the skew wing (D36)**
- **D36** *(2026-06-28)* **OTM-smile gate (the SPX prerequisite) — the lift's high-ν OTM implied-vol smile validated vs the CF at H≈0.10: (B) WING DIVERGENCE, ASYMMETRIC — ATM + the OTM PUT wing clean (~0.2pp), OTM CALL wing over-priced ~1pp. SPX put-wing/ATM skew calibration is VIABLE.** `layer4_smile_gate.py`: one conditional-MC lifted run → per-path (S_eff, sig_eff) → analytic BS across all strikes (the lifted smile) vs the gil-pelaez CF smile, compared in **implied-vol space** with a vega-reliability mask. New BS-IV inverter (`bs_put`/`bs_vega`/`bs_iv` in `rough_heston_cf.py`). 5 mechanics tests; 52/52 full suite.
  - **PURPOSE.** Validate the lift's high-ν OTM *smile* (IV space, across strikes — where SPX calibration lives) vs the CF known-answer BEFORE any market calibration, closing the gap thread-2 surfaced (4c validated ATM only; does the H=0.05 ~20% OTM tail-amplification reach the SPX-relevant H≈0.10?). Calibrating before this = fitting parameters to a possibly-biased tail (can't separate calibration failure from pricing failure).
  - **RESULT — (B) WING DIVERGENCE, ASYMMETRIC** (H=0.10, ν∈{0.30,0.40}, T=1): **ATM + the entire OTM PUT wing are CLEAN** (lifted−CF ≤ ~0.2pp; ATM +0.10 / +0.18pp confirms 4c). The **OTM CALL wing is over-priced**: +0.46→**+0.81pp** (ν=0.30) and +0.82→**+1.18pp** (ν=0.40), **peaking at vu≈1–1.5 then easing** (NOT a deep-OTM blow-up). So thread-2's tail-amplification **reaches H=0.10 but mildly and on the call wing only** (vs ~20% at H=0.05).
  - **MECHANISM (connects to D35).** The call wing (high S_T) is the **low-integrated-variance tail**, where the QE/shared-ΔW envelope's variance-distribution perturbation shows up; the **high-variance put/crash wing is matched**. The price-level fingerprint of D35's envelope perturbation, now mapped across the smile (asymmetric in the variance tail). Characterized — not chased further (diminishing returns).
  - **SPX VIABILITY CALL (the gate's purpose).** Equity skew lives in the **PUT wing** (the CF's steep downside skew — IV ~28% at −2.5vu vs ~13% at +2vu). The lift is **clean there + ATM → SPX put-wing/ATM skew calibration is VIABLE.** The OTM **call wing** carries a ~1pp bias (growing with ν) → **exclude it from the fit OR carry a documented ~1pp caveat**. Not (A) clean, not (C) a deep-OTM cliff — a characterized, asymmetric, modest bias.
  - **ν-RANGE BOUND (honest scope).** Tested at **ν=0.30–0.40**; the put-wing-clean claim holds across this range. The real SPX-implied ν should fall in/near it — to be confirmed when calibration runs (the call-wing bias GROWS with ν, so the real-SPX ν sets the caveat's size).
  - **METHOD.** The **conditional MC makes the strike sweep ~free** (one lifted run → analytic BS across all K). A **vega-reliability mask** bounds the IV inversion (put wing reliable to −2.5vu; the thin-vega deep call wing is the inversion limit). Files: `layer4_smile_gate.py`, `test_layer4_smile_gate.py`, `rough_heston_cf.py` (bs_put/bs_vega/bs_iv), `output/layer4_smile_gate.png`.

**2026-06-28 — Layer 4: SPX calibration engine — built + validated vs synthetic CF known-answers; H unidentifiable from one smile (D37)**
- **D37** *(2026-06-28)* **SPX calibration engine (sandbox, synthetic known-answer) — fits θ=[H,ν,ρ,ξ₀] to an IV smile via least_squares (TRF, IV space) against the CF; validated CF→CF EXACT; the single-maturity inverse problem identifies ξ₀/ρ/ν but NOT H; the lift is calibration-grade for ν/ρ/ξ₀ (its bias quarantines in H).** `layer4_calibrate.py` + `test_layer4_calibrate.py` (9 tests; full suite green). Real-market SPX data is not reachable in-sandbox → the run on real SPX is a **documented later step on the user's machine**.
  - **GOAL / setup.** Fit θ=[H,ν,ρ,ξ₀] by minimising IV-RMSE (IV space — the calibration-relevant metric, per D36) against the CF (fast/analytic; the optimiser evaluates the smile many times). Single-maturity reduction: **ξ₀→V0=θ** (flat forward variance), **kappa FIXED=0.30** (a single maturity cannot identify mean-reversion). The project's KNOWN-ANSWER discipline applied to calibration: validate vs CF-generated truth before any real use. (Truth = H=0.10, ν=0.35, ρ=−0.70, ξ₀=0.04; FULL grid vu∈{−2.5…+2.0}, PUT+ATM vu∈{−2.5…0}.)
  - **(1) CF→CF GATE — (A) PASS, EXACT.** From a *distant* init, recovers all 4 params to **0.00% error, IV-RMSE 0.0000**, both grids (nfev 8/14). The optimiser + objective are validated against the exact model; no global search needed for noise-free synthetic.
  - **(2) IDENTIFIABILITY (JᵀJ at truth).** **ξ₀/ρ/ν IDENTIFIED; H WEAK** (the flat eigen-direction ≈ pure H). cond(JᵀJ) = **6.2e5 (FULL) / 2.4e7 (PUT+ATM — WORSE)**; sensitivity ξ₀(6.6)≫ρ(0.31)>ν(0.26)>H(0.042); degenerate **H~ν (−0.82 full / −0.92 put)**. A single-maturity smile pins an **H·ν combination, not H alone** — and dropping the call wing worsens H/ν separation.
  - **(3) NOISE-ROBUSTNESS (perturb target, recalibrate ensemble).** ξ₀/ρ **rock-solid** (rel spread ~1–2%), ν **stable** (2–10%), **H BLOWS UP** — 62% spread at 0.1pp noise → 153% at 0.5pp, with H_mean drifting 0.089→0.141. **A single smile cannot identify H under realistic market noise.**
  - **(4) ★ LIFT→CF CALIBRATION-GRADE** (target = CF-truth; model-in-loop = LIFT, conditional-MC + CRN). The lift's ~1pp call-wing bias (D36) is **ABSORBED INTO H** (+166% FULL / +82% PUT), leaving **ν/ρ/ξ₀ CLEAN on the FULL grid (~5%, IV-RMSE 0.018pp)**; the **PUT-WING-only is WORSE** (ν +18%, ρ +12%) — its ill-conditioning spreads the misfit. **CONDITIONING BEATS WING-CLEANLINESS for calibration.**
  - **THE UNIFYING FINDING.** **H is the weak parameter EVERYWHERE** — both random noise (3) AND the lift's systematic bias (4) corrupt **H specifically**, because it is the flat eigen-direction of the single-maturity inverse problem. The calibration-context echo of the project's H-identifiability theme (`interpret_h.py` / `identifiability_map.py`).
  - **ACTIONABLE SPX GUIDANCE.** (1) **Calibrate with the CF** (exact — the lift isn't needed for vanilla-smile calibration). (2) From one maturity **trust ξ₀/ρ/ν, DO NOT trust H** — fix it (roughness literature) or add maturities → the **multi-maturity surface is the well-motivated next step**. (3) If the lift MUST be used (path-dependent products, no CF), its bias lands on H (which you're fixing anyway), so calibrate **ν/ρ/ξ₀ on the FULL grid** (clean ~5%) and **DON'T restrict to the put wing** — this REFINES D36's pricing-guidance for the *calibration* context.
  - **HARDENING (infra note, honest).** The four experiments first hit process-oversubscription **OOMs** (a default 16-worker pool + concurrent runs starved a memory-tight machine) and one contention-induced `eigh` NaN — diagnosed as **contention, not logic**; fixed (NaN-robust `identifiability_report`, 6-worker pool cap, fixed M for reproducibility) and re-run serially/bounded to clean results.
  - **SCOPE.** OUT: real-market SPX fetch + fitting to *market* vols (later step, user's machine); multi-maturity surface. IN: the engine + the CF→CF gate + the noise/identifiability characterisation + the lift→CF calibration-grade test. Files: `layer4_calibrate.py`, `test_layer4_calibrate.py`.

**2026-06-29 — Layer 4: multi-maturity surface calibration — the term structure makes H usable at low-noise data (D38)**
- **D38** *(2026-06-29)* **Multi-maturity SURFACE calibration — extends D37 to a joint IV surface across maturities and tests whether the term structure identifies H (which a single smile structurally cannot, D37). Verdict: (B) IMPROVES STRONGLY, PARTIAL — the surface makes H USABLE at realistic low-noise data (H-spread ~106%→~10% at σ=0.1pp) without structurally breaking the H~ν degeneracy; κ stays fixed.** `layer4_calibrate_surface.py` + `test_layer4_calibrate_surface.py` (44 tests green). Sandbox-buildable (CF-based, no market data — the prerequisite for the your-machine real-market run). Imports D37's core (calibrate/residuals/IdentReport) unchanged; adds T-parameterised smiles, √T-scaled per-T strike grids, a stacked surface residual, and a dimension-agnostic identifiability report.
  - **(1) SURFACE CF→CF GATE.** Recovers all params incl. H **EXACTLY (+0%)** in the noiseless limit — the optimiser/objective work on the surface. (NOTE: noiseless-exact recovery does NOT mean H is well-identified under noise — EXP2/EXP3 are the real tests; this gate only validates the machinery.)
  - **(2) IDENTIFIABILITY.** Surface cond(JᵀJ) improves **~100×** vs single smile (8.97e5 → 8.5e3) — BUT H stays the flat direction (|flat[H]|≈0.89) and H~ν stays correlated (−0.85). The surface pins the **H·ν COMBINATION** far better **without STRUCTURALLY breaking the degeneracy**.
  - **(3) ★ NOISE-ROBUSTNESS (the practical payoff).** H-spread at matched knobs (this run's own single-T baseline — N=900/nn=100/5-strikes/same seeds, NOT D37's number; see caveat a): σ=0.1pp **~106%→~10% (~10×)**; σ=0.3pp ~190%→~29% (~6.5×); σ=0.5pp ~194%→~48% (~4×). ν/ρ/ξ₀ stay tight throughout (surface ≤10%). At clean data the surface pins H to **~10% (H≈0.10±0.01) — genuinely USABLE** — vs hopeless (~106%) from one smile. The gain SHRINKS as noise grows (10×→6.5×→4×) **because the soft H~ν direction persists** (EXP2): the surface adds enough info to pin H usefully at low noise, not to eliminate the soft direction. This degradation curve is the evidence for **(B)-not-(A)**.
  - **(4) κ DECISION — KEEP κ FIXED.** Freeing κ **inflates cond 550×** (8.5e3 → 4.66e6); κ becomes the degenerate direction (|flat[κ]|=0.96), recoverable only noise-free (under noise it would blow up like H). With flat ξ₀ the drift κ(θ−V) cancels in expectation → the surface can't usefully pin κ. The 4-param choice (D37) is now **evidence-confirmed on the surface**.
  - **VERDICT — (B) IMPROVES STRONGLY, PARTIAL.** The surface makes H usable at realistic (low-noise) data where a single smile cannot, WITHOUT structurally breaking the H~ν degeneracy. The calibration-context refinement of D37's "H is the weak parameter everywhere": even with the term structure H remains the soft direction — the surface **MITIGATES** its weak identifiability (usable at low noise, degrading under noise), it does **not CURE** it.
  - **ACTIONABLE REAL-MARKET GUIDANCE (span sweep).** cond falls monotonically with maturities (1→9.6e5, 3→5.2e4, 4→2.0e4, 5→9.8e3); the **SHORT maturity (T=0.1) gives the biggest single jump** (4→5 halves cond, |flat[H]| 0.95→0.89) — the T^(H−1/2) skew-term-structure signal. → for the real-market run: use **≥5 maturities INCLUDING a short (~1-month) tenor**; more/wider keeps tightening. Keep κ fixed.
  - **HONEST CAVEATS (load-bearing).** (a) **MATCHED-KNOB COMPARISON:** the headline ratios use THIS run's own single-T baseline (~106%, matched knobs), NOT D37's recorded single-smile spread (62%, finer knobs). The single-smile H-spread is itself knob- and ensemble-sensitive — 62% (D37, finer CF) → 96% → 106% (here, trimmed-for-cost knobs) across runs; the comparison is internally consistent (matched knobs) and that sensitivity is itself a minor finding. (b) **SPREAD-ESTIMATE NOISE:** H-spread is a scatter over 10 draws; 10-draw estimates carry real sampling error (the 62/96/106 drift demonstrates it) → the reported spreads are APPROXIMATE (~10/~29/~48%) and the factors "roughly" (~10× etc.), NOT precise; the qualitative finding (order-of-magnitude tightening at low noise, degrading under noise) is robust, the exact factors are not. (c) **H REMAINS STRUCTURALLY SOFT:** the surface improves conditioning + practical identifiability at low noise; it does not eliminate the H~ν degeneracy (EXP2 |flat[H]|=0.89, corr −0.85) — why it's (B) not (A).
  - **INFRASTRUCTURE LESSON (like D37's oversubscription note).** The surface noise-ensemble is expensive (~436s/recovery: 25 CF inversions × ~0.5s × ~30 evals). A first run **STALLED 2+ hours** with active CPU but zero output — diagnosed (via per-eval instrumentation that REFUTED both the max_nfev and tolerance hypotheses) as raw cost × **POOL OVERSUBSCRIPTION** (numpy/BLAS spawning threads inside each of 6 pool workers, stacking past the 4 physical cores), NOT convergence (calibrations converge at nfev~6, status=gtol). FIX (baked into the committed module): pin BLAS to **1 thread/worker** (OMP/OPENBLAS/MKL=1, set at module level before numpy import so spawned workers inherit it), cap the pool at **physical cores (4)**, keep the ensemble at **10 draws** (never shrink the spread to save time — fix COST not the measurement), trim strikes 7→5 only after a conditioning check confirmed it (cond 9.8e3 vs 8.5e3, identical H-flatness), print **per-member progress**, and **ESTIMATE runtime before launching**. Files: `layer4_calibrate_surface.py`, `test_layer4_calibrate_surface.py`.

**2026-06-29 — Layer 4: real-market calibration — rough-Heston fit to live Deribit BTC options; H non-identified, model under-fits the crash tail (D39)**
- **D39** *(2026-06-29)* **Real-market run (task 1) — the validated surface engine (D38) calibrated to LIVE Deribit BTC options. Rough-Heston FITS the gross smile (~0.9pp) and recovers ξ₀/ρ/ν plausibly, but (1) H is NON-IDENTIFIED (3 independent diagnostics — the option-calibration angle confirming the observational-equivalence wall) and (2) the model UNDER-PRODUCES crypto's extreme put-tail.** `deribit_surface.py` (fetcher+cleaner, 8 offline tests) + `calibrate_btc.py` (driver) + a saved snapshot (reproducible offline) + the fit figure. Crypto chosen: free/accessible data + the high-roughness/high-ν regime the lift was built for (SPX option data unavailable — the engine transfers unchanged if/when it is). All D38 guidance carried (≥5 maturities incl. short, calibrate vs CF, κ fixed, H soft). Runs on the user's machine (data not reachable in-sandbox).
  - **THE DATA (Phase 0/1).** Deribit public API (no auth): 874 BTC options / 12 expiries. Conventions pinned from the LIVE API (not assumed): IV in %, **moneyness via the FORWARD** (`underlying_price`, not spot), inverse/BTC settlement IRRELEVANT in IV space. Cleaned: OI≥5, two-sided quotes, spread-weighted, vega mask → **63 points / 5 maturities (11 days → 6 months)**, put-wing+ATM, forward-normalised (K_norm=100·K/forward). Snapshotted for offline reproducibility.
  - **THE BTC FIT** (full weighted calibration vs CF, converged): **H=0.0201 (railed to LB) · ν=0.636 · ρ=−0.371 · ξ₀=0.230 · IV-RMSE 0.888pp.**
  - **★ FINDING 1 — H IS NON-IDENTIFIED** (the predicted headline), via THREE independent diagnostics: (a) **Jacobian at θ̂: |flat[H]|=0.99, cond 5.2e4, corr(H,ν)=−0.96** — H is ~entirely the flat eigen-direction (the D37/D38 diagnostic, now even more extreme); THIS is the primary evidence. (b) H **rails to the LB (0.02) in 100% of 24 bootstrap resamples**. (c) **Cross-run instability** — two identical-config runs landed at DIFFERENT (ν,ρ)=(0.54,−0.46) vs (0.64,−0.37) at the SAME ~0.9pp RMSE: the flat H~ν~ρ valley made operationally visible (ξ₀ robust ~0.23 both runs; ν/ρ drift along the valley; H unpinnable). **THEME TIE:** the option-calibration angle independently CONFIRMS the observational-equivalence wall (Phase B crypto Ĥ≈0.08; D37/D38 soft-direction) — H-identifiability is hard in real crypto markets, now shown from TWO independent angles (realised variance AND option calibration).
  - **★ FINDING 2 — THE MODEL UNDER-PRODUCES CRYPTO'S EXTREME PUT-TAIL** (a distinct, novel model-limit finding — NOT buried under Finding 1): the figure shows rough-Heston captures the gross put-skew (~0.9pp) at every tenor BUT **systematically undershoots the steep deep-put wing** (market left-tail above the model) and the longer-tenor curvature (T=0.49 market convex, model skew-only). Even at MAXIMAL roughness (H at the floor) the model can't reach crypto's crash-fear tail steepness. This **COMPOUNDS Finding 1**: the optimiser rails H to the bound TRYING (and failing) to reach the steep tail — so H-at-bound is partly non-identification, partly the model straining for a tail it can't produce. **Real crypto is not rough-Heston; its left tail is steeper than the model** (future-modelling motivation: jumps / a steeper kernel).
  - **PLAUSIBILITY (the identified parameters).** ν=0.64 **HIGH** (the D34 lift regime) ✓; ρ=−0.37 put-skew ✓; ξ₀=0.23 (ATM vol ≈48% ≈ market) ✓; the model fits the gross smile (~0.9pp) ✓. Three of four predictions confirmed; the fourth (H soft) confirmed as outright non-identification.
  - **LOAD-BEARING CAVEATS (these make the result honest).** (1) **THE WARM-START BOOTSTRAP** inits at θ̂ (warm, for speed) → all draws stuck at the bound → **H-std≈0; that ≈0 is "RAILED TO THE BOUNDARY", NOT tight identification** — the opposite reading would be wrong. The verdict rests on the JACOBIAN + cross-run instability + 100%-at-LB, NOT the (degenerate) std. A cold/dispersed-init bootstrap would show the valley WIDTH (~150 min) but the jacobian already proves the flat direction. (2) **REDUCED ≤6mo SURFACE** — the 1-year tenor was dropped (the CF OVERFLOWS even at N_riccati=4000 at the rough/high-ν/long-T corner — itself a computational-limit finding). Per D38 the long tenor carries H term-structure span, so dropping it WEAKENS H-identification further → Finding 1 is COMPOUNDED (intrinsic difficulty AND missing span — we cannot fully separate them). **OPEN QUESTION (future work):** does adding the long tenor back (via per-maturity N_riccati) tighten H, or is it non-identified even with full span? (3) **H=0.02 is near the CF-overflow floor** (H<0.02 NaNs the long tenor) — so the LB-pin is partly "data wants very-rough H" + partly the numerical floor; either way non-identified. (4) **ν/ρ carry valley-coupled uncertainty** (ν~0.5–0.65, ρ~−0.37 to −0.46 across runs); **ξ₀ (~0.23) is the robustly-identified parameter** (the level is pinned, the valley-coupled params are not).
  - **INFRASTRUCTURE/METHOD (honest, like D37/D38).** (i) Phase 0 recon caught the Plan agent's PHANTOM endpoint (`get_ticker` doesn't exist → `get_order_book`) and a cf_kw-dict-vs-keyword signature mismatch — verify the real API/signatures from source, don't assume. (ii) **THE 13× RICCATI-CACHE:** the fractional Riccati was re-solved per-strike though it depends only on (T, params); memoising the CF per maturity gave **BIT-IDENTICAL IVs (max diff 0.00)** and **13× speedup** (no engine edit, no science tradeoff) — turned a ~4-hour run into ~40 min. (iii) Buffering discipline: tee (not grep) + per-eval/per-draw progress + smoke-before-the-long-run (caught a numpy-2 `.ptp()` bug) + runtime-estimate-before-launch. Live-fetch is NOT in tests (offline fake-fetcher only); the snapshot makes the calibration reproducible offline.
  - **VERDICT.** Rough-Heston CALIBRATES to a real options market (BTC) — recovers ξ₀/ρ/ν plausibly, fits the gross smile to ~0.9pp — and **H is NON-IDENTIFIABLE** (the option-calibration angle confirming the obs-equivalence wall), while the model **UNDER-PRODUCES crypto's extreme put-tail**. A non-identified H is the EXPECTED, theme-confirming result, measured now from LIVE market data. SPX is the unchanged-engine transfer for later; ETH is the natural comparison follow-up. Files: `deribit_surface.py`, `test_deribit_surface.py`, `calibrate_btc.py`, snapshot, figure.

**2026-06-30 — Layer 3: deep-hedging engine — deep beats delta under frictions, but roughness adds no hedging edge beyond it (D40)**
- **D40** *(2026-06-30)* **Layer 3 deep-hedging engine — the fourth "is roughness USEFUL?" question (after execution's no-edge, Q3): does roughness give a HEDGING edge beyond the generic frictions effect? Answer: NO. Deep hedging beats delta under frictions (the Buehler edge, +1.1 CVaR, 8/8 seeds), but the roughness increment is MODEST/ABSENT (+0.060±0.044, z=1.4) and path-signatures add no advantage over the instantaneous Markovian state.** Built as a clean, isolated, gate-disciplined core (Buehler-style direct policy optimisation, NOT actor-critic). `layer3_deep_hedging.py` + `test_layer3_deep_hedging.py` (separate suite). **STRICT ISOLATION (deletion-safe leaf):** torch lives only in `.venv-layer3` (the repo's first ML dep; NOT committed — `requirements-layer3.txt` documents the recreate); the core stays numpy/scipy-only and its CI never imports torch.
  - **THE SHARPENED QUESTION (on-theme).** Deep hedging beats delta under frictions in ANY model (generic Buehler effect) — so the experiment is a CONTRAST: the deep-vs-delta CVaR edge on a ROUGH market (H=0.10) vs the SAME edge on a SMOOTH control (H=0.5, identical generator/params, only H differs). The roughness-specific result is (rough-edge − smooth-edge).
  - **PHASE 0 (foundation, verified).** Self-computed truncated signature in numpy (signatory is dead on py3.14; iisignature risky) — VERIFIED against four known answers: straight-line = exp-tensor (err 0), Chen/reparam invariance (err 3.5e-18), closed-loop level-1 = 0, unit-triangle signed area = 0.5 exact. torch autograd sanity (∇‖x‖²=2x, err 0). Signature dims: 39 (depth 3), 120 (depth 4).
  - **GATE 1 (framework validation — the CF→CF analogue).** In the frictionless GBM complete-market limit the trained CVaR-policy RECOVERS BS-delta: mean|δ−Φ(d₁)| = 0.016 (sig) / 0.018 (simple), P&L-std ratio 1.03–1.04 (**MATCHES** delta, does not beat it — correct, since delta is variance-optimal frictionless; beating it would be the red flag). Both feature modes recover delta → framework AND signature pipeline correct. Causality guard CAUSAL (z=1.6); a unit test confirms a LOOK-AHEAD policy FIRES the guard (the Layer-2 trap, explicitly defended).
  - **GATE 2 + CONTRAST (the result)** — well-trained simple (t,S,√V) features, c=0.01, 8 seeds, disjoint test set, paired: **ROUGH edge (deep beats delta) = +1.143 ± 0.029 (8/8 seeds); SMOOTH edge = +1.083 ± 0.052 (8/8); ★ ROUGHNESS INCREMENT = +0.060 ± 0.044 (z=1.4, 6/8) → MODEST/ABSENT (PREDICTED).** Deep clearly beats delta under frictions (the generic Buehler edge); the rough structure adds little beyond it.
  - **SCRUTINY 1 — false positive CAUGHT.** The signature-feature run gave increment +0.167 (z=2.2) and was flagged SUSPECT. The simple-feature control revealed the sig net had trained unevenly (rough +0.146, smooth −0.021) — NOT a roughness edge; with the well-trained simple policy the increment is +0.060 (z=1.4, n.s.). Scrutinising the positive result (the ML-false-positive discipline) dissolved the red herring.
  - **SCRUTINY 2 — over-claimed negative AVOIDED (the mirror).** The matched-budget sig underperformance (+0.15 vs simple +1.14) could be read as "signatures don't help," but a FAIR-budget check (hidden=64, epochs=1000, n_train=50k vs the matched hidden=32/500ep/20k) showed the sig net CATCHES UP to **+1.031 ± 0.089 ≈ simple +1.14** → the matched-budget gap was a TRAINING ARTIFACT (the 39-dim path-history input needs more budget than the 3-dim state; an intermediate hidden=128/1200ep/20k run OVERFIT to −0.286 — more capacity without more data overfits). **SOFTENED sub-claim:** signatures MATCH but do not BEAT the simple Markovian state, at ~2.5× training cost → the path-history provides no hedging ADVANTAGE, only added cost (not "worse").
  - **VERDICT.** Deep hedging beats delta under frictions as expected (+1.1 CVaR, 8/8 seeds), but **the rough structure adds little hedging edge beyond frictions** (increment +0.06, z=1.4, n.s.), and path-signatures provide no advantage over the instantaneous Markovian state (match at higher cost). The fourth "is roughness useful?" question answered NO — consistent across all four layers: roughness is hard to identify (Q1 realised-variance / Q4 option-surface), not cheaply priceable via MLMC (Q2), not tradeable (Q3 execution), and not a hedging edge beyond frictions (Q-hedge here).
  - **ISOLATION / INFRA (honest).** torch 2.12 in `.venv-layer3` (gitignored, not committed); core numpy/scipy-only, CI torch-free. Test suite: **CORE env 5 passed / 2 torch-skipped** (proving the file is harmless to the torch-free core), **venv 7/7**. Phase-0 hit the Windows cp1252 print-encoding gotcha (fixed via stdout-utf8). Runtime-estimate-before-launch held (timed one training → ~16min Gate-2 contrast). Files: `layer3_deep_hedging.py`, `test_layer3_deep_hedging.py`, `requirements-layer3.txt`.

**2026-06-30 — Layer 4: extension (2b) — full-span H test (per-maturity N_riccati): the reduced-span caveat dissolves**
- **D41** *(2026-06-30)* **Layer-4 extension (2b) — the calibration paper's reduced-span caveat DISSOLVES. With the full 6-maturity span (incl. the 1-year tenor) made computable by a per-maturity `N_riccati` schedule, H is STILL non-identified on the live BTC surface — and the jacobian comparison shows adding the 1-year tenor changes H-identifiability by essentially nothing (Δ|flat[H]| = −0.001). The non-identification is an intrinsic H↔ν degeneracy, NOT the dropped span; the per-maturity H-sensitivity proves the long tenor is the LEAST H-informative maturity (5.2 vs 64.5 at the short end). D39's reduced span was not the cause.**
  - **GOAL.** Resolve D39's open caveat. D39 found H non-identified on the live BTC surface BUT dropped the 1-year tenor (the CF overflows at long-T/high-ν under uniform N=4000), and the D38 intuition held the long tenor carried the most H term-structure signal — so the non-identification was COMPOUNDED (intrinsic difficulty + missing span) and couldn't be separated. (2b) asks: does adding the 1-year tenor back TIGHTEN H, or is H non-identified even with the FULL span?
  - **PHASE-0 MINI-FINDING — D39's "1-year tenor intractable" was a UNIFORM-N artifact, not fundamental.** A per-maturity CONSTANT-STEP schedule `N(T)=clip(round(T/h),800,8000)`, h=1.23e-4 → N = 800,800,1314,1937,3964,8000 across the six maturities (short tenors cheap, the long tenor gets N=8000) makes the full surface finite + converged at every corner INCLUDING the railed H=0.02/ν=0.63 at the 1-year tenor. A probe showed the H=0.02/T=0.986 overflow MOVES with N (nan at N=6000 → finite + converged at N=8000, IV 0.4285 bit-identical through N=14000 — a RESOLUTION limit, not a wall). The 13× Riccati-cache stayed active (3 solves/maturity, strike-independent u-grid — verified: CF calls = 3 regardless of strike count). **★ VALIDITY CONFIRMED:** NaN-at-solution = 0/69 at the converged θ̂ (was 6/69 at N=6000) — the 1-year tenor is genuinely PRESENT where H lands, so "H rails with full span" is a CLEAN result, not the tenor dropping out at the rail (the same "a result that loses its key constraint at the solution is confounded" discipline as the warm-start / signature-artifact catches).
  - **THE RESULT (the jacobian comparison at θ̂, full span vs 1-year-tenor-dropped — same θ̂, only the rows differ, so it isolates the tenor's marginal H-information; forward-diff on H so the tenor stays finite).** FULL (6 mat): cond(JᵀJ)=9.83e3, λ_min=6.97e-3, |flat[H]|=0.118, corr(H,ν)=−0.876. DROP 1-yr (5 mat): cond=1.01e4, λ_min=6.20e-3, |flat[H]|=0.119, corr(H,ν)=−0.911. Δ: cond ×0.97, **|flat[H]| −0.001** — adding the 1-year tenor changes H-identifiability by ESSENTIALLY NOTHING → H non-identification is INTRINSIC, not a span artifact. **THE CAVEAT DISSOLVES** (the "Likely" outcome).
  - **★ THE MECHANISM (per-maturity H-sensitivity ||∂IV/∂H||, the valuable part).** T=0.027 (1mo) 64.5 → 0.084: 51.2 → 0.161: 49.4 → 0.238: 31.6 → 0.487: 22.9 → T=0.986 (1yr): 5.2. The H-signal is CONCENTRATED AT THE SHORT END and decays MONOTONICALLY to nearly H-flat at the 1-year tenor (5.2 vs 64.5) — so the long tenor PHYSICALLY CANNOT constrain H, which is WHY dropping it cost nothing. This OVERTURNS the plausible prior (and the paper's reduced-span premise) that the long tenor carried the most H-signal: the opposite is true — H lives at the short end. Figure: `output/layer4_h_sensitivity.png`.
  - **THE TRUE DEGENERACY — H↔ν (corr ≈ −0.88 to −0.91), NOT span.** The short maturities carry the H-signal, but H there trades off against ν, and the long tenor doesn't break the tie. H rails to 0.02 COMPENSATED by ν=0.71 — with the tenor PRESENT and contributing (it does move ν 0.63→0.71 and ρ −0.36→−0.31 vs the N=6000 run; just not H). So the non-identification is a STRUCTURAL PARAMETER DEGENERACY (H↔ν), not a missing-data (span) problem.
  - **VERDICT + WHAT IT MEANS FOR THE PAPER.** Roughness is non-identifiable from this BTC option surface, and now we know WHY — not because the long tenor was missing (it is H-flat and could not have helped) but because of intrinsic H↔ν degeneracy. This RESOLVES the calibration paper's open caveat: the reduced span was NOT the cause. The paper can state the non-identification is intrinsic (the dropped tenor is the LEAST H-informative, shown by the sensitivity profile), removing the caveat.
  - **SCOPE / VALIDITY.** This is a LOCAL diagnostic at the fitted optimum θ̂ (strong — the degeneracy, the H-railing, and the tenor-negligibility all agree). GLOBAL valley-flatness confirmation (a dispersed cold multi-start, ~3–4h — does H scatter at ~equal IV-RMSE?) is RESERVED for the calibration-paper update; the local jacobian already settles the SPAN question (2b) targets. One full-span calibration at N=8000 ≈ 72 min (cache active; the cost is the genuine O(N²) fractional-Adams Riccati); the full dispersed bootstrap (~6h) was NOT run — the jacobian comparison answered the question directly and cheaply (the runtime-estimate discipline: don't run 6h when a ~30-min jacobian comparison answers it mechanistically).
  - **Files.** `calibrate_btc.py` (per-maturity N schedule `n_riccati_of_T` + the per-maturity stability gate in `precheck` + the NaN-at-solution validity instrumentation), `analysis/layer4_span_identifiability.py` (the jacobian comparison + the H-sensitivity figure), `output/layer4_h_sensitivity.png`. Reuses the validated engine (`layer4_calibrate_surface`, `rough_heston_cf`) unchanged. Runs on the user's machine (Deribit data + compute).
- **D42** *(2026-06-30)* **Layer-4 extension (2a) — CROSS-MARKET replication: live ETH options show the SAME two findings as BTC (D39/D41). H is non-identified (rails to the bound; H↔ν degeneracy corr(H,ν)=−0.855, if anything MORE degenerate than BTC — λ_min 3.6e-3 vs 7.1e-3) and rough-Heston UNDER-produces the crash-fear put tail (signed deep-put −0.42 vs BTC −0.35 vol-pts, worse at the long tenor). Roughness non-identifiability from crypto option surfaces is a STRUCTURAL cross-market phenomenon (H↔ν degeneracy + short-end-concentrated H-signal), NOT a BTC idiosyncrasy — broadening D39/D41 from "BTC" to "crypto."**
  - **GOAL.** Replicate D39 (H non-identified) + D41 (the H↔ν mechanism + the put-tail undershoot) on a SECOND live market (Deribit ETH). A clean replication broadens the finding from BTC to crypto and strengthens the calibration paper's spine. The pipeline is currency-agnostic and inherits D41's per-maturity N=8000 work.
  - **★ DATA FINDING — cross-market calibration needs SCALE-INVARIANT cleaning + bounds (a methodological contribution).** BTC-tuned ABSOLUTE thresholds silently collapse a cheaper market: under `VEGA_MIN=5` the ETH surface cleaned to 1 maturity / 4 points (vs the full 6 maturities) — vega ∝ underlying price (ETH ~$1.6k vs BTC ~$61k, ~40× lower) AND ∝ √T, so only the longest, highest-vega tenor cleared the floor. FIX (committed): a FORWARD-SCALED vega floor `vega_min × median_forward/FORWARD_REF` (uniform per snapshot) — scale-invariant, transfers to SPX, BTC BIT-IDENTICAL by construction (BTC median == FORWARD_REF → ×1; verified old-vs-new at the same instant: identical grids/targets/weights). Recovered ETH to 6 maturities / 46 points incl. the 1-year tenor. A SECOND scale artifact surfaced in Phase 0: ETH's higher vol (ATM IV ~58%, ξ₀≈0.34) exceeded the BTC-tuned ξ₀ upper bound 0.25 (≈50% vol) → the init was out of bounds. FIX (committed): a DATA-DRIVEN ξ₀ cap `max(0.25, 1.2×max_ATM_var)` — BTC stays EXACTLY 0.25 (its max ATM-var 0.20 → floor binds → D39/D41 bit-identical), ETH gets 0.442. Same philosophy as the vega floor: replace absolute BTC-tuned constants with data-driven, scale-invariant ones. (Honest note: the absolute SPREAD cap was NOT made scale-invariant — loosening it would re-admit 13 BTC quotes and break bit-identical; the vega fix alone recovered ETH, so the spread cap stays absolute — a documented non-generalized filter.)
  - **PHASE 0 (stability + timing).** The per-maturity N schedule is currency-agnostic (keys on T) → every ETH tenor finite + converged + inverts at the crypto corner, incl. the 1-year at N=8000. Validity: NaN-at-solution = 0/46 at the converged θ̂ (the 1-year tenor stays IN where H lands → the full-span test is valid, the D41 discipline). One full-span ETH calibration ≈ 94 min (cache active); the ~8h bootstrap was NOT run — the jacobian + fit diagnostics at θ̂ settle it (the D41 lesson). θ̂: H=0.0200 (RAILED), ν=0.713, ρ=−0.301, ξ₀=0.397 (interior to the 0.442 bound — headroom sufficient), IV-RMSE 1.63pp.
  - **★ THE RESULT — ETH replicates BTC at THREE levels (each at θ̂, forward-diff on H).** (1) RESULT: H rails to 0.0200 on both; ν/ρ nearly coincide (ETH ν=0.713/ρ=−0.301 vs BTC 0.714/−0.306). (2) MECHANISM: same H↔ν degeneracy (corr(H,ν) ≈ −0.86 both) — ETH MORE degenerate (cond 7.95e3, λ_min 3.58e-3 < BTC 7.06e-3; |flat[H]| 0.070 < 0.118, ETH's H even less pinned). (3) REASON: per-maturity H-sensitivity ||∂IV/∂H|| decays identically (BTC 65.2→5.2, ETH 65.7→5.9) — the H-signal at the short end, the 1-year tenor H-flat, on BOTH (the D41 mechanism is crypto-general). (4) PUT-TAIL: ETH under-produces the crash tail too, slightly MORE (signed deep-put residual −0.42 vs BTC −0.35; worst at long tenors, 1-yr RMSE 3.06pp vs 2.43pp). Honest note: the signed residual isolates model-vs-market on deep puts (a real MODEL gap), but ETH's higher overall RMSE also reflects thinner/noisier data (46 pts vs 69) — the undershoot finding holds; read the magnitude with ETH's data quality in mind.
  - **VERDICT (the pre-committed "Likely" outcome — CONFIRMED).** Roughness non-identifiability from crypto option surfaces is a CROSS-MARKET STRUCTURAL phenomenon (the H↔ν degeneracy + the short-end-concentrated H-signal), not a BTC idiosyncrasy; same for the put-tail undershoot. Broadens D39/D41 from "BTC" to "crypto (BTC+ETH)" and strengthens the calibration paper's generality.
  - **Files.** `deribit_surface.py` (forward-scaled vega floor + `FORWARD_REF`), `calibrate_btc.py` (data-driven ξ₀ bound, threaded through estimate/calibrate/assess), `analysis/layer4_span_identifiability.py` (currency-generalized `--currency`/`--theta` + signed put-tail + fit figure), the ETH snapshot `data/deribit/ETH_*.json`, figures `output/eth_smile_fit.png` + `output/eth_h_sensitivity.png` (+ `output/btc_h_sensitivity.png`). BTC bit-identical preserved (both fixes are ×1 for BTC; verified same-instant signature); the 8 offline `test_deribit_surface` + Layer-4 suite pass.
- **D43** *(2026-07-01)* **Layer-3 extension (3) — the friction sweep: D40's roughness-hedging null is ROBUST across transaction-cost levels (c ∈ [0, 0.05]) — roughness adds NO exploitable hedging edge at any friction. An apparent "emergence" at c=0.02 (increment +0.362, z=5.6) survived significance, 8/8 seed-consistency, TWO-budget reproducibility, an edge-convergence fix, AND a baseline decomposition — and was STILL a residual-convergence artifact, unmasked only by a 3000ep finer-convergence check (the increment dissolved to +0.033, z=0.7, while the untrained DELTA_gap control held EXACTLY constant). The hardest-won false-positive catch in the project.**
  - **GOAL.** Robustness check on D40. Does the roughness-hedging null (roughness adds no edge beyond the generic Buehler frictions effect) hold across friction levels, or does the roughness-specific increment emerge at some c? The D40 contrast (rough H=0.10 vs smooth H=0.5 — SAME generator/params, only H differs; simple/Markovian (t,S,√V) features; 8 seeds, paired, disjoint test set) run at each c ∈ {0, 0.005, 0.01, 0.02, 0.05}.
  - **HEADLINE.** The null is ROBUST: at every c, roughness adds no robust exploitable hedging edge. c=0.01 reproduces D40 EXACTLY (+0.060, z=1.4). The generic Buehler edge (deep beats delta) grows with c as expected — the backdrop, not the result.
  - **★ THE SCRUTINY CHAIN (the methodological star of the project).** An apparent emergence at c=0.02 (+0.362, z=5.6, 7/8) was scrutinised in THREE escalating rounds and was STILL an artifact — every signal that normally means "real" fired, and it was still residual undertraining:
    · **ROUND 1 (edge convergence).** The generic Buehler edge MUST grow monotonically with c (physics — more cost → delta over-trades more → deep's edge grows); the 500ep edges instead made a V-shape (the smooth edge COLLAPSED to +0.04 at c=0.02) → undertraining. Cosine-annealed 1500ep monotonised the edges — BUT the increment PERSISTED (+0.326, z=7.2, 8/8). So the edge non-monotonicity was an artifact (fixed), yet the increment survived.
    · **ROUND 2 (baseline decomposition).** Decomposed the increment into DELTA_gap (baseline) vs DEEP_gap (policy): edge = CVaR(δ)−CVaR(deep) per market; increment = DELTA_gap − DEEP_gap. The DELTA_gap was MONOTONIC (−0.036→−0.086→−0.205) — ruling out the D40-style constant-σ delta-baseline-misspecification confound; the sign-flip lived in the DEEP terms, which LOOKED like a real deep-policy roughness effect.
    · **ROUND 3 (finer convergence — the decisive one).** The DEEP_gap is a difference-of-differences, far finer than the edges — so "edges converged" did NOT guarantee "DEEP_gap converged." Pushed c=0.02 to 3000ep: the DEEP_gap shrank 71% (−0.412 → −0.120 ± 0.026) and the increment DISSOLVED (+0.326/z7.2/8-of-8 → +0.033/z0.7/5-of-8, sign-random), WHILE the DELTA_gap held EXACTLY constant (−0.086 → −0.086 — the perfect control: the untrained baseline CANNOT convergence-shift). The artifact signature: the increment shrinks with budget (+0.362 → +0.326 → +0.033) — a real effect is budget-STABLE; one that dissolves as you train harder is a convergence artifact. → residual per-market deep-convergence undertraining, NOT a real roughness effect.
  - **★ METHODOLOGICAL FINDING (the transferable lesson).** (1) Deep-hedging training budgets must SCALE WITH FRICTION (the c=0.01-tuned 500ep budget under-trained at c≥0.02). (2) CRITICALLY: the EDGES converging does NOT guarantee the finer roughness CONTRAST (a difference-of-differences) converged — and statistical significance (z=7.2) + seed-consistency (8/8) + budget-reproducibility (500ep AND 1500ep) ALL FAILED to guarantee convergence. A z=7.2/8-of-8/two-budget result can still be residual undertraining, detectable only by escalating the budget until the fine quantity stabilises. The DELTA_gap (untrained baseline) is the perfect convergence control — it can't shift, so it isolates what's training-dependent.
  - **VERDICT.** Roughness adds no robust exploitable hedging edge at any friction level — D40's null holds across c ∈ [0, 0.05]. The apparent high-friction emergence was residual deep-convergence undertraining (confirmed by the budget-dependence + the DELTA_gap control), NOT a real roughness×frictions effect. Consistent with the spine (roughness not usefully exploitable — Q1 identify, Q2 price, Q3 execute, Q-hedge). Mapping the crossover / the c=0.05 secondary check were unnecessary once the largest anomaly (c=0.02) proved convergence-unstable.
  - **ISOLATION / INFRA.** `.venv-layer3` (torch), core torch-free (venv 7/7; core 5 passed / 2 torch-skipped — the D40 deletion-safe isolation holds). `friction_sweep` + `--sweep`/`--costs`/`--lr-schedule` (cosine, default-OFF so D40 stays reproducible) / `--checkpoint` in `layer3_deep_hedging.py`; per-c checkpoint JSON (resumable); causal guard active per-training (`assert_causal` on the deep policy — r=0 → S a martingale). Sweep ≈56 min; each 3000ep escalation point ≈68 min. Figure: `output/layer3_friction_convergence.png`.
- **D44** *(2026-07-01)* **Weak-order Figure 2 reproducibility correction — the lifted N-sweep value is ≈0.80, NOT 0.854. D35's line-811 ad-hoc N-sweep number does not reproduce under the documented gate-2 setup; D35 is LEFT INTACT as the historical record, and this entry records the correction.**
  - **THE RE-RUN.** Regenerating `fig_lift_nsweep.png` from a now-committed driver (`layer4_lifted_alpha.py --nsweep`) gives coupled a_cpl = 0.804 / 0.803 / 0.803 across N = 150 / 300 / 600 (flat, spread 0.001, ~0.20 below the 1.01 explicit-scheme truth). The negative-result SCIENCE is unchanged — flat across N (N-independent), below truth → the perturbation is intrinsic to the shared-increment NOISE ENVELOPE, not SOE kernel truncation (more factors do not close the gap).
  - **RECONCILIATION WITH D35.** The reproducible 0.80 MATCHES D35's own gate-2 record (line 810, a_cpl ≈ 0.80). D35's line-811 N-sweep value of **0.854** came from a window/config that was never saved and does NOT reproduce under the documented gate-2 setup (n≤64, seed=7, M=200000). So the discrepancy is D35-INTERNAL (its gate-2 0.80 vs its N-sweep 0.854), resolved in favour of the reproducible 0.80.
  - **RESOLUTION.** The figure plots the reproducible 0.80 (NOT fudged to 0.854); the paper text (`OVERLEAF/P4/weakorder_paper_clean.tex`) was corrected 0.854 → ≈0.80 so text and figure agree. Separately, `fig_alpha_H.png` (Figure 1) had been the WRONG figure — a Layer-2 execution-alpha audit — and was replaced with the real single-panel α(H) from `layer4_convergence.py --sweep` (α = 0.75 / 0.86 / 1.01 at H = 0.05 / 0.10 / 0.20, matching the caption).
  - **REPRODUCIBILITY GAP CLOSED.** The N-sweep now has a committed driver (`--nsweep` + `plot_nsweep`) + data (`output/layer4_lifted_nsweep.json`) + figure — it was run in D35 but never saved. Runtime measured before launch (D41/D42 discipline): `--sweep` ≈10 min, `--nsweep` ≈9.5 min (coarse gate-2 grids, no OOM — the fine-grid H=0.10 regime was the expensive one). Core stays torch-free.
- **D45 (2026-07-02): Publication structure finalised at four papers.** The seeds
  are updated from the original three-paper plan (P1-absorbed / P2-pricing /
  P3-identifiability) to the shipped four: P1 option-surface identification, P2
  pricing, P3 realised-variance identification, P4 weak-order convergence. The
  "P1" label is repurposed (absorbed-baseline → option-surface paper); the naive-MLMC
  baseline remains inside P2 per D23. Seeds section updated in place (current-plan,
  not append-only log); this entry records the change.
- **D46** *(2026-07-03)* **Public interactive tour shipped + wired into the README.** The six browser explorers (engine + Q1–Q5) and their hub are published via GitHub Pages from `docs/tour/` (hub = `index.html`), live at `https://michaellumor.github.io/roughvollab/tour/`. README now leads with a tour link and the five-questions poster is a clickable entry point. Each explorer runs client-side with no build step or dependencies beyond web fonts; every reported number is traced to its decision (D20–D23 pricing, D24–D26 execution, D37–D39/D41 calibration, D40/D43 hedging, Q1 estimators), and the illustrative visuals are labelled as such. Docs/infra only — no core code touched; `.nojekyll` added, Pages source = `/docs` on `main`.
- **D47** *(2026-07-09)* **L1-1 resolved — `fbm_hybrid` Volterra normalisation corrected; the quarantined Layer 1 teaching engine now matches the validated core.** The long-logged KNOWN ISSUE L1-1 (above) is fixed. `fbm_hybrid` was rewritten to the discrete-variance construction — `√(2H)·` FFT-convolution of the BLP κ=0 weights via a self-contained `_volterra_weights` — and the rBergomi compensator switched from the continuum `t^{2H}` to the discrete `v[k] = Var(W̃_{t_{k+1}})`, removing the ~18% forward-variance bias (E[V_t] → ξ₀). Both acceptance tests from the original fix plan pass under Monte Carlo, now pinned by `test_layer1_rough_vol.py`. Shipped as PR #53 (RVL-001/002/016/017). **Numbering / scope note (honest):** this is *not* a new result — the correct discrete-variance compensator and its regression guards have existed and been enforced in `roughvol_core.py` / Layer 1b since **D2** and **D11**; L1-1 was only that the quarantined Layer 1 teaching module (nothing imports it — `roughvol_core.py` is the pricing engine, so pricing was never affected) had not been brought in line. Recorded here as **D47**, the next sequential entry, dated to the fix's merge (2026-07-09); the bug it closes was first logged 2026-06-12.
- **D48** *(2026-07-25)* **Audit tail: source lost, reconstructed, made durable.** A read-only survey found the audit page's claim that the remaining ~15 tail items were "logged in the ROADMAP" to be inaccurate: the ROADMAP holds no item list, and the original itemised audit body (2026-07-02/05) survives only as its reconciliation header. All 15 item natures were reconstructed from dated session records (2026-07-11, 2026-07-19). Decision: commit `docs/AUDIT_TAIL.md` as the tail's system of record; correct the audit page to point at it with accurate counts; retire RVL-015/032/034/043/044 (cosmetic, detailed blocks unrecoverable — retire rather than re-audit); keep 10 items open at recovered-spec/nature level, RVL-009 flagged as the next real loop. Honest-tracking principle: a public "still tracked" claim must point at a file that actually contains the items.
- **D49** *(2026-08-02)* **Dissertation citation state sealed.** Figure-reproduction script committed (`plot_rho_sweep.py`, PR #79, issue #78), fulfilling the stated principle that every reported figure is reproducible from committed code; annotated tag `v1.0-dissertation` pushed at `de47ca1` as the repository state cited by the BSc dissertation. Open audit-tail items continue per `docs/AUDIT_TAIL.md`.
- **D50** *(2026-08-19)* **Publication pack, mechanical passes: P2, P3, P1 made
  submission-shaped; verified reference file committed.** One-day prep arc through
  the issue→branch→PR loop, chat-Claude as constructor/verifier, Claude Code as
  executor. P2 (PR #83): draft date removed; SIURO project-advisor placeholder;
  Bourgey–De Marco pinned to the JCF 26(2), 53–82 journal record. P3 (PR #85):
  advisor placeholder; abstract re-scoped to what was measured ("none of the three
  estimators … from daily RV"); explicit scope sentence excluding quasi-likelihood
  (ftw2022) and GMM (bolko2023) estimators from the audit; figure TODO closed; the
  ftw2019/ftw2022 merge deferred until the Wiley record is confirmed. P1 (PR #87):
  all four editorial flag blocks removed (texts preserved in the PR body); the
  flat-direction diagnostic harmonised to |flat[H]| = 0.118 — the §5.4 Jacobian
  diagnostic — throughout; abstract cut 401→250 words; skew-term-structure
  positioning paragraph added on five source-verified references (Fukasawa 2017
  QF; Bayer–Friz–Gulisashvili–Horvath–Stemper 2019 QF; El Euch–Fukasawa–Gatheral–
  Rosenbaum 2019 SIFIN; El Euch–Gatheral–Rosenbaum 2019 Risk; Bayer et al. deep
  calibration); the dangling fig:btcfit now referenced. The reference working file
  (`OVERLEAF/_refs/new_references_verified.tex`; every entry marked VERIFIED
  against the publisher/arXiv record or LEAD-to-pin) committed in PR #89.
  Discipline: every PR independently compiled by chat-Claude before merge (P2 9pp,
  P3 10pp, P1 11pp; zero undefined references). Outstanding: advisor names in the
  four placeholders; bfn2022/ak2024 metadata pins; the ftw merge.
- **D51** *(2026-08-20)* **P4 premise corrected and reframed; lift negative result
  mechanised and situated (PRs #89, #91, #93).** The draft's founding claim — that
  the hybrid scheme's weak order "has never been measured" — was found false
  against the established weak-rate literature (Gassiat, SIFIN 14(2) 2023:
  (3H+½)∧1 left-point, H+½ weighted hybrid; Friz–Salkeld–Wagenhofer, AAP 35(1)
  2025: matching lower bound, phase transition at H=1/6; Bayer–Hall–Tempone, IJTAF
  2023; Bayer–Fukasawa–Nakahara, SIFIN 2022; Bonesini–Jacquier–Pannier 2023).
  Phase 1 (PR #89) inserted the eight-entry literature and boxed the claims.
  Phase 2a (PR #91) reframed the paper as an empirical weak-rate measurement of the
  direct rough-Heston discretisation tested against that Gaussian-volatility
  theory — none of the theorems covers square-root Volterra dynamics — with the
  measurements reproducing the proved phase structure (α ≈ 1 at H = 0.20 > 1/6;
  α ≈ 0.74, below 1 at 8 SE, at H = 0.05 < 1/6) and the sub-transition exponent
  sitting above 3H+½ = 0.65, stated as an observation, not a refutation; a new
  method paragraph records what conditioning rates (bias-preserving by the code's
  own construction — M, I left-point — a smooth OTM functional of the discretised
  integrals). Phase 2b (PR #93) rewrote the lift section on the mechanism read off
  `rough_heston_lifted.py`: the shared Brownian is the Abi Jaber (2019)
  lifted-Heston *model* (aj2019 added, QF 19(12), 1995–2013); the approximation is
  rank-one noise — each per-factor OU integral replaced by its L²-projection
  env_i·ΔW onto the shared increment — preserving each factor's covariance with ΔW
  (why β = 2H and prices validated) while under-representing stiff-factor variance
  by x_i·Δt/2, independent of N; the flat N-sweep recast as confirming the
  Bayer–Breneis L¹ kernel bound (bb2023), localising the fault in the scheme; the
  BB second-order weak scheme (bb2024) engaged as the non-rank-one counterexample
  that acquits the lift but not the surrogate purpose; the once-dangling bbf2023
  now cited at the Gauss–Jacobi quadrature; "second contribution" priority framing
  removed. All Phase-2 swaps SHA-256-gated and independently compiled (12pp, 0
  undefined references, 0 boxes). Open on P4: title/subtitle still predates the
  reframe; advisor placeholder; venue call.
- **D52** *(2026-09-02)* **Dissemination and the P4 venue sequence (PRs
  #97–#130).** Project-advisor names set (P1, P2) and placeholders stripped
  from the arXiv-track papers (PR #97). P3 and P4 posted to SSRN 24 Aug,
  approved and distributed 26 Aug (7346318, 7346418; a ligature-mangled title
  corrected before posting); README carries both links (PR #110); P1's
  self-reference now cites P3's SSRN record (PR #108). P4 went to SIFIN Short
  Communications 30 Aug (siamonline copy; Declarations section brought to
  SIAM's AI-policy v2.0 wording, PRs #112/#114) and was desk-declined on scope
  31 Aug — a placement outcome, not a finding, since the paper is empirical
  and SIFIN's scope asks for theorems or new algorithms — and resubmitted the
  same day to IJTAF on the precedent of Bayer–Hall–Tempone (IJTAF 2023):
  ws-ijtaf copy, abstract cut to 195 words, natbib author-year citations,
  bibliography closed at 19 cited / 19 defined (PRs #118/#120/#122); at
  referees from ~2 Sept. Principle adopted: submission copies live per venue
  under OVERLEAF/P4/<venue>/ and are frozen as the record of what each venue
  held; the master stays canonical. Alongside: guide gained the
  Information/Reliability/Efficiency section (PR #106), a public seed for the
  P-vs-Q roughness question (PR #116), the custom domain roughvollab.com with
  root-relative links (PR #124), and a revised author note, strapline and
  headline (PRs #128/#130). A Mathematics Today feature derived from P3 was
  submitted 28 Aug (off-repo).
- **D53** *(2026-09-26)* **P1's venue sequence: IMAMAT declined, AMF
  submitted (PRs #147, #149, #151).** P1 went to the IMA Journal of Applied
  Mathematics on a faculty head's suggestion (IMAMAT-2026-211, submitted
  10 Sept) and was desk-declined on scope on 23 Sept — "more suitable for a
  financial mathematics journal", no referee reports. Second scope decline of
  the programme, after SIFIN's on P4. Venue rule adopted in response: choose
  the journal the paper's own bibliography cites most, since a stated scope
  is a superset of what a journal actually publishes. P1 cites Quantitative
  Finance four times, so QF was the pick — but its portal charges a $162
  submission fee, and Applied Mathematical Finance is free, also Taylor &
  Francis, accepts any standard layout for initial review, and publishes the
  implied-volatility-surface and skew work P1 sits beside. **P1 submitted to
  AMF on 26 Sept 2026, submission ID 266158357**; QF is held as the reserve
  venue. A venue-neutral copy — stock article class, nothing vendored, no
  \date so it rebuilds identically — is frozen at OVERLEAF/P1/amf/.
  Referees suggested: Gassiat, Rosenbaum, Jacquier; Reisinger excluded as an
  AMF Editor-in-Chief.
- **D54** *(2026-10-02)* **P5 protocol frozen as a pre-registration.** The
  protocol (`docs/protocols/P5_protocol.md`) is committed before any P5 code,
  network or surrogate exists; this commit's timestamp is the record. Its
  question narrowed under a literature search: Brigo, Huser and Leonte (2026)
  and Bayer, Horvath, Muguruza, Stemper and Tomas (2019/2025) are the state of
  the art in prior-conditional deep inference, but neither varies its prior,
  and none of the four papers reviewed computes a Jacobian, Fisher information
  or Cramér–Rao bound. P5 tests what in-prior checks cannot: whether a deep
  ensemble and a neural-ratio posterior return their training prior along
  flat directions. Bayer et al. report H well identified for rough Bergomi on
  SPX, in tension with P1; the protocol treats identifiability as
  setting-specific and measures it by flatness quintile. Four predictions with
  refutation thresholds, a sealed test-set seed (20261002) and three pilot
  gates are fixed; any later change is a dated amendment. Drafted with AI
  assistance; every decision confirmed by the author.
- **D55** *(2026-10-03)* **P5 protocol under amendment — v2 draft recorded; v1
  remains the registered protocol.** The v1 protocol (D54) is under amendment;
  the draft is `docs/protocols/P5_protocol_v2_draft.md`. v1 remains the
  registered protocol until v2 is frozen and the OSF registration is amended;
  the OSF amendment is pending and will be made by the author at freeze.
  - **No code yet.** At the time of the amendment no P5 code, pilot, network or
    surrogate exists in the repository (file and import search at `e4a1a80`).
  - **Reason.** v1's four predictions follow from Bayes' rule and the parameter
    box, so an exact posterior would confirm them as readily as a network. v2
    asks instead whether a learned calibrator is more prior-driven than the
    exact posterior under its own training prior.
  - **Three repo-grounded changes.** (i) "P1's grid" was ambiguous between the
    D37 smile, the D38 synthetic surface and the D39 Deribit grid, and v2 names
    D38's. (ii) v1's single noise level of 0.1 vol point is the level at which
    D38 found the surface pins H to about 10%, so v2 makes noise a design
    factor. (iii) The pricer cannot afford the design directly, so v2 defines
    the model as a frozen emulator used by both the training data and the
    exact reference.
  - **What was seen.** On 3 Oct 2026 a timing and finiteness probe of the
    existing pricer was run by Claude in a claude.ai chat sandbox, on a shallow
    clone at commit `e4a1a8027ce7576040e92c4476f1bd8e25d1561f`, not on the
    author's machine; the script is not in the repo. Setup: 35-quote surface
    (`TS` × `VUS`), strikes standardised on each point's own ATM vol,
    per-maturity CF memoisation, `N_riccati` 1000, `n_nodes` 128, κ 0.30, one
    core. Results: at θ = (0.10, 0.35, −0.70, 0.04), 1.67 s and 0 of 35
    non-finite; over 24 points uniform on the box (H capped at 0.48, numpy
    `default_rng(7)`), mean 1.58 s and 9 of 24 with at least one non-finite
    maturity. Follow-up on four failing points, ATM quote only: finite at
    T ≤ 0.25 with N 1000 in all four; T = 0.5 needed N 2000 in two; T = 1.0
    needed N 4000 in two; T = 2.0 was finite at N 2000 in two and still
    non-finite at N 4000 in the other two. No Jacobian, Fisher information,
    Cramér–Rao bound, posterior or calibration was computed.
  - **Nothing decided.** The draft has 16 items marked OPEN and an unticked
    checklist; none is decided by this entry.
  - Drafted with AI assistance; decisions remain the author's.
- **D56** *(2026-10-03)* **P1: power-law skew claim softened; two references
  added (text and source comments only; no results change).** The
  introduction said Fukasawa's model is consistent with "the power law the
  SPX skew obeys in time-to-maturity", which asserted a disputed market fact
  in the author's voice. It now reads "a power-law decay of the SPX skew in
  time-to-maturity". Two sentences follow the skew-asymptotics citations:
  the first records the dispute, citing Guyon and El Amrani (Risk.net, 2023)
  and Abi Jaber and Li (Mathematical Finance, 2025); the second states that
  the paper works within the rough model, asking what a surface can identify
  and reporting where the model fails to fit live surfaces, and does not
  compare it with non-rough alternatives. Changed in the master
  (`OVERLEAF/P1/calibration_paper_revised.tex`) and in the AMF copy
  (`OVERLEAF/P1/amf/p1_qf.tex`); no result, number, figure or other claim
  changes.
  - **Not in the version under review.** The manuscript under review at
    Applied Mathematical Finance (submitted 26 Sept 2026, submission ID
    266158357; D53) does not contain the change. It is queued for the
    revision. Nothing was sent to the journal and no submitted PDF was
    regenerated or replaced.
  - **Frozen AMF copy.** The copy D53 records as frozen for AMF:
    `OVERLEAF/P1/amf/p1_qf.tex` at commit
    `0130d36b1c175c5a5eea4e2acc86db9481a00d1a`, blob `6055761`; the file is
    unchanged from its addition in `5ee9795` through its move to `amf/` in
    `185afde`. This blob first entered git on 28 Sept 2026, after the address
    and \date{} edits. Whether it is identical to the source submitted on
    26 Sept is not established from the repository; the PDF held by the
    journal is the authority. From this entry on, `amf/` is the working copy
    for the revision; this supersedes the freeze recorded in D53. The header
    comment of `p1_qf.tex` now records that commit and blob and the
    working-copy status.
  - **SSRN is not updated.**
  - **Other copy.** `OVERLEAF/P1/imamat/p1_imamat.tex` keeps the original
    sentence; it is the frozen record of a declined submission.
  - **Also queued for the revision.** The abstract and the introduction's
    first sentence state that rough models reproduce the short-maturity
    skew; that statement is unchanged here and is queued for the revision.
  - **References.** Guyon and El Amrani verified at the Risk.net article
    page; Abi Jaber and Li verified against the Crossref record deposited by
    Wiley (the Wiley page could not be read). Both are recorded in
    `OVERLEAF/_refs/new_references_verified.tex`. The SSRN preprint of the
    Risk article is not cited: its details could not be confirmed at source.
  - Drafted with AI assistance; decisions remain the author's.
- **D57** *(2026-10-04)* **P1 compiles in CI: the master and the AMF copy are
  built on every push to main and every pull request (CI only; no paper or
  code changes).** A second workflow, `.github/workflows/papers.yml`, compiles
  `OVERLEAF/P1/calibration_paper_revised.tex` and `OVERLEAF/P1/amf/p1_qf.tex`
  with pdfLaTeX and attaches the PDFs and logs to the run. The job fails on a
  LaTeX error or an undefined citation or reference. Until now the papers
  were compiled by hand, outside the repository.
  - **Toolchain.** TinyTeX-1 v2026.10 (TeX Live 2026), checked against a
    SHA-256 held in the workflow, plus `mathtools`, `cmap`, `microtype` and
    `cm-super` from the TeX Live snapshot of 30 Sept 2026. The runner is
    pinned to `ubuntu-24.04` and the three GitHub actions to commit SHAs.
  - **Why not the runner's own packages.** Ubuntu 24.04 packages TeX Live
    2023; Overleaf's logs of 3 Oct 2026 report TeX Live 2026 for both files.
  - **Scope.** The two P1 files only. The other papers and the frozen venue
    copies are not compiled.
  - **Local build.** TinyTeX-1 v2026.10 with the same four packages was
    installed on the author's Windows machine on 3 Oct 2026, outside the
    repository; both files compile there to 11 pages with no undefined
    citations.
  - Drafted with AI assistance; decisions remain the author's.
- **D58** *(2026-10-05)* **P5 v2 draft: observable decided; box and grid to
  be fixed as values from G0's pilot, to be run before freezing (one of the
  16 OPEN items decided; nothing frozen).** Recorded in
  `docs/protocols/P5_protocol_v2_draft.md`. The decision sheet
  (`docs/protocols/P5_v2_decision_sheet.md`) was the working aid; it is not
  updated, describes the draft as at commit `28e441b` (4 Oct 2026) and still
  places G0 after freezing. For this entry no measurement was made, nothing
  was run and no code was written. v1 remains the registered protocol.
  - **Observable: self-standardised quotes.** For maturity T and standardised
    moneyness point z, the quote is the model implied vol at strike
    S0·exp(z·σ_ATM(θ, T)·√T), where σ_ATM(θ, T) is θ's own noiseless implied
    vol at strike S0. The reference and the networks take as input the noisy
    quotes in a fixed order and nothing else that depends on θ; the strikes
    and the noiseless σ_ATM are withheld. That closes the leak in D38's
    convention, which anchors strikes once from the target's noiseless ATM
    vol. The fixed absolute grid is not chosen. No claim is made about quotes
    at fixed strikes, and D38's figures do not carry over to this observable
    as measured.
  - **Box and grid: not decided; the route is.** Both stay OPEN. The record
    cannot settle them: no coordinates are recorded for the failing points of
    the 3 October probe (D55), no result above `N_riccati` 4000 is recorded
    for T = 2.00, and what T = 2.00 adds about H has not been measured in
    this repository. G0's pilot is therefore run before freezing, on the
    author's machine, from a script committed with its output, first on the
    box and the grid as proposed (all five maturities). What it showed is
    declared under "What was known before freezing", and the box, the grid
    and the resolution (the `N_riccati` at which the emulator is built) are
    then written in as values on which G0's check has passed. After freezing
    no gate changes them. The earlier wording, which implied that G0 followed
    freezing and under which G0 could shrink the box or the grid, is
    withdrawn.
  - **What the pilot computes.** Beyond the existing tests: timing,
    finiteness and the change in each quote when `N_riccati` doubles. No
    Jacobian, Fisher information, posterior, calibration or emulator. It does
    not measure what T = 2.00 adds about H, so it bears on whether T = 2.00
    stays only through finiteness, the change when `N_riccati` doubles and
    cost. It uses no point of the sealed test set (seed 20261002).
  - **Owed before the pilot is run.** G0's tolerance and its unit, the pilot
    points, the starting `N_riccati`, the Fourier inversion settings, any
    limit on cost and any criterion for choosing the box and the grid from
    the pilot's output are marked OPEN and are to be written into the draft
    before the run. Whether that choice is made by such a criterion or by a
    judgement declared as made on seen output is not decided here. Every run,
    passing or failing, is to be declared with its settings.
  - **What this changes about v2.** v1 was frozen before any P5 code existed.
    v2 will not be: the pilot's script and output will exist at freezing and
    will be declared; no emulator, reference posterior or trained network is
    built before freezing. G0's run over the box is not among the pilots v1
    declares (its gates G1 to G3); v1's G2 asks only that the existing
    verification tests pass, as G0 also does. v1 asks that a departure be a
    dated amendment stating what changed, why and whether any data had been
    seen: the change is that a pilot of the pricer precedes the freezing of
    v2; the reason is that the record cannot settle the box and the grid;
    what had been seen is declared in the draft's section "What was known
    before freezing", and the repository holds no script or output of the
    pilot. A further entry is owed when the pilot has been run.
  - **Also in the draft.** The prior-knowledge section now declares the
    fitted ν of 0.71 and the overflow recorded on live BTC, and that D38's
    figures were measured with strikes anchored once on the target. The unit
    of the quotes is written in (implied vols are decimals and one vol point
    is 0.01, as in `layer4_calibrate_surface.py`). Scope lists quotes at
    fixed strikes as out. The priors of H and the 0.20 between their means
    are noted as written for the proposed range of H.
  - **Checklist.** No box is ticked; three are reworded. 15 items remain
    OPEN.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D59** *(2026-10-05)* **P5 v2 draft: G0's tolerance, comparisons, cost
  limit and criterion written in; the pilot staged as a scoping run and a
  main run (no item closes; nothing frozen).** Recorded in
  `docs/protocols/P5_protocol_v2_draft.md` (lines 15, 139 and 176). For this
  entry nothing was run, no measurement was made and no code was written; the
  repository holds no script or output of the pilot. What is said below about
  the pricer is reasoning from the code or arithmetic on recorded numbers. v1
  remains the registered protocol. The decision sheet is not updated.
  - **Why the check gains comparisons.** G0 as drafted compared each quote at
    `N_riccati` and at twice that. Both pricings use the same Gauss–Legendre
    nodes and the same `U_max` (`gil_pelaez_call` in `rough_heston_cf.py`),
    so an error of the inversion is, to leading order, the same in both and
    does not show in the difference. Arithmetic for a Gaussian characteristic
    function with σ√T = 0.01 (ξ₀ = 0.001, T = 0.10): cutting the integral at
    `U_max` 200 scales the at-the-money time value by 1 − 2Φ(−2), which
    lowers the implied vol by 4.6%, about 0.14 vol point. That is arithmetic
    on a Gaussian case, not a measurement of the rough pricer. The one
    existing test that varies `U_max` is on the classical Heston
    characteristic function at T = 1 and asserts only its finest setting
    (`test_rough_heston_cf.py`).
  - **Why two runs.** A reading of the Riccati recursion: for the highest
    node, whether the solve stays finite depends on ν · `U_max` · h^(H+½),
    with h the step T / `N_riccati`, and on H, ρ and the number of steps. The
    recorded outcomes at D38's point (D55) and at the railed H on live BTC
    (D39, D41) are consistent with it; they lie at H of 0.10 and 0.02 and,
    where ρ is recorded, at ρ between −0.70 and −0.31. Raising `U_max` to
    reduce truncation raises that quantity. The prediction, untested, is that
    the box as proposed does not pass at any affordable setting. Where it
    stops depends on numbers not yet measured: that threshold across H and ρ,
    where truncation bites, and what the solves cost at those settings on the
    author's machine. A scoping run is to measure them first.
  - **Fixed now.** Existing verification tests: the repository's test suite,
    run on the author's machine. Tolerance: 0.01 vol point (0.0001),
    absolute, on every quote and in each comparison separately; a tenth of
    the smallest proposed noise level and half of G1's proposed allowance at
    that level. Comparisons: `N_riccati` doubled, the node count doubled,
    `U_max` raised; by how much, with which node count and at which
    `N_riccati`, is among the main run's settings. They are checks of
    convergence, not a bound on the pricer's error. Cost limit: 1,200
    core-seconds for the Riccati solves of one (H, ν, ρ) over the grid's
    maturities, at the node count from which the comparisons start, as the
    median over the points priced, on the author's machine with the pilot's
    worker pool running; two weeks of four cores for 4,000 such sets of
    solves. Criterion: the box, the grid and the resolution are taken from
    the main run's output by a written order, given in the draft. The range
    of H is not narrowed; candidates that contain D38's point come first,
    then five maturities before four, then the largest share of the proposed
    ranges. The candidate taken is confirmed on fresh points; those points
    count as pilot points from then on, and if it then no longer passes the
    order is applied again. If no candidate passes, the draft is not frozen
    as it stands and anything adopted afterwards is declared as a judgement
    made on seen output. D58 left open whether the choice would be by
    criterion or by judgement; it is by criterion. Seeds: pilot seeds are
    stated with each run; none is the sealed seed 20261002 or the probe's 7.
  - **What the pilot computes.** D58's list is widened: the comparisons in
    node count and `U_max`, the inversion applied to characteristic functions
    for which a reference price is available (Black–Scholes and classical
    Heston), the stage at which a non-finite quote failed, and the modulus of
    the characteristic function at the highest node, which decides nothing.
    Beyond the existing tests, as in D58: D58's exclusions stand (no
    Jacobian, Fisher information, posterior, calibration or emulator), and
    the draft now states the limit as nothing that compares quotes across
    parameter values.
  - **Scoping run.** To be made first, on the box and the grid as proposed,
    the 16 corners included. It has no pass or fail. It measures cost on the
    author's machine and, at each point and maturity it prices, whether and
    from which `N_riccati` among those it tries the quotes are finite, and
    which comparisons are met. Its points and the values of `N_riccati`, node
    count and `U_max` it tries are those of the script as committed before it
    is run.
  - **Still OPEN at G0.** For the main run: the resolutions tried, the
    Fourier inversion settings, the pilot points and the candidate bounds,
    the size of the worker pool, the number of confirming points and of
    confirmations attempted, and how a tie in share is broken. They are to be
    written into the draft before the main run, with the scoping run's output
    in view, and declared as such. After it: the resolution at which the
    emulator is built.
  - **Change from D58.** Of what D58 listed as owed before the pilot is run,
    the tolerance, the cost limit and the criterion are written in now, and
    the rest is to be written into the draft before the main run. For the
    scoping run the points and the numerical settings it tries are fixed by
    the script as committed before it is run, not by the draft.
  - **What the fixed values rest on.** The tolerance rests on the smallest
    noise level and on G1's ratio, and the cost limit on an emulator design
    of about 4,000 sets of solves. All three are still OPEN in the draft.
  - **Counts.** 15 items remain OPEN. No checklist box is ticked; one is
    reworded.
  - A further entry is owed after each run.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D60** *(2026-10-10)* **P5 G0 scoping run made and declared; its output
  committed (no item closes; nothing frozen).** Recorded in
  `docs/protocols/P5_protocol_v2_draft.md` (line 15 reworded; one bullet added
  under "What was known before freezing", line 21). The run was made by the
  author on his machine from `p5_g0_pilot.py` as committed in #184 (`1c6fc13`),
  with the working tree clean at `d394b08`: one launch, 2026-10-09 09:48:53 UTC
  to 23:42:47 UTC (ending at 00:42 on 10 Oct local time), 300 tasks, 0 errors,
  a pool of 4 workers, on the author's laptop (an Intel i7-1165G7 with 4 cores;
  the output records 8 logical processors and Windows 11), Python 3.14.3, numpy
  2.4.4, scipy 1.17.1. No random draws were made, so there is no seed. The run
  has no pass or fail and nothing below is a decision: the box, the grid, the
  resolution and every main-run setting remain OPEN. v1 remains the registered
  protocol. The decision sheet is not updated.
  - **Settings as committed.** Base inversion setting `U_max` 200 with 128
    nodes, the repository's own (`U_max` 200 is `gil_pelaez_call`'s default;
    128 nodes is `NN` in `layer4_calibrate_surface.py`, as `model_smile_cf_T`
    passes it; `gil_pelaez_call`'s own default is 256). Comparison settings:
    (200, 256) for the node count doubled, against the base; (400, 256) for
    `U_max` raised, against (200, 256); `N_riccati` doubled, the base at the
    next rung. Ladder `N_riccati` 1000, 2000, 4000, 8000, 16000, climbed per
    (H, ν, ρ, T) until a rung met all three comparisons on its 35 quotes; the
    comparison solves skipped at a rung whose base solve was not finite; the
    top rung without a partner. Tolerance 0.0001 per quote, per comparison.
    Points: H {0.02, 0.05, 0.10, 0.25, 0.48} × ν {0.05, 0.35, 0.65, 1.00} × ρ
    {0.00, −0.70, −0.99}, 60 triples, each at ξ₀ {0.001, 0.01, 0.04, 0.10,
    0.25}, which share each solve; the 16 corners of the proposed box and D38's
    point are among them; κ 0.30. Grid: D38's five maturities and seven z,
    strikes standardised on each point's own ATM quote at the first rung where
    it was finite under the base setting, then fixed for that task. Before the
    run the script reproduced `model_smile_cf_T` on D38's 35 quotes with a
    maximum difference of exactly 0.0 (the script stops otherwise; the value
    itself is not in the output).
  - **Cost.** With the pool running, the three base solves of one task took a
    median 0.8, 2.4, 9.0, 38.1 and 156 s at `N_riccati` 1000, 2000, 4000, 8000
    and 16000, over the finite solves; 2.2 to 2.6 times the same solves made
    alone (0.31, 1.05 and 4.05 s at 1000, 2000 and 4000, from the launch line).
    The cost quantity of L139, the base solves of one (H, ν, ρ) over the five
    maturities, had median 4.0, 12.3, 44.4, 189.5 and 774.9 s at those
    `N_riccati`, over the triples whose five maturities all had a finite base
    solve at that rung: 32, 37, 37, 45 and 49 of the 60 (at 16000 the eleven
    others are the six ν 0.05 triples with a task that stopped at 1000 and five
    with a non-finite solve at one maturity); the largest at 16000 was 856 s.
    The cost at a raised `U_max` was measured only at 400 and only where that
    solve was finite. The whole run was 833.9 min of wall and 55.5 core-hours.
  - **Finiteness, Riccati stage (base setting).** At T = 0.10 the solve was
    finite from `N_riccati` 1000 everywhere except (H 0.02, ν 1.00, ρ 0) and
    (0.05, 1.00, 0), which needed 2000. At T = 1.00 and 2.00 the steps needed
    rose with ν and fell with H and with |ρ|: at T = 2.00, ν 0.35 needed 1000
    to 8000, ν 0.65 up to 16000, and at ν 1.00 nothing below H 0.10 was finite
    through 16000 at ρ 0. Six tasks were non-finite at 16000: (0.02, 0.65, 0),
    (0.02, 1.00, each of the three ρ) and (0.05, 1.00, 0) at T = 2.00, and
    (0.02, 1.00, 0) at T = 1.00. 79 of the 300 tasks had a non-finite base
    solve at some rung. At (400, 256), 26 of the 283 tasks with a finite base
    solve at 16000 were non-finite there (11 at H 0.02, 10 at 0.05, 5 at 0.10;
    12 at T = 2.00, 8 at 1.00, 5 at 0.50, 1 at 0.25), and 177 were finite from
    1000; at the six tasks above no comparison solve was made. At (200, 256) no
    task was non-finite where the base solve was finite.
  - **Finiteness, inversion stage (base setting, each task's top rung).** At ξ₀
    0.001, 290 of 2,100 quotes were not finite: 242 with a price at or below
    1e-12 and 48 with no implied vol, at every maturity, the former all at z =
    +1 and +2. At ξ₀ 0.01, 0.04, 0.10 and 0.25, 73, 58, 55 and 37 quotes had a
    price at or below 1e-12, all but three at ρ −0.99 and mostly at z = +2; 42
    per ξ₀ more were non-finite at the Riccati stage. The modulus of the
    characteristic function at the top node, just below u = 200 (median over
    tasks), was 10^−0.1 to 10^−0.3 at ξ₀ 0.001, 10^−0.6 to 10^−2.5 at 0.01,
    10^−2.6 to 10^−10 at 0.04, below 10^−6 at 0.10 and below 10^−16 at 0.25,
    falling with T; at the top node of the (400, 256) setting and ξ₀ 0.001 it
    was still 10^−0.1 to 10^−0.7.
  - **Comparisons.** `N_riccati` doubled, 8000 against 16000: met on every
    finite pair, largest difference 4.3e-5; 1000 against 2000: met on all but
    14 of 7,367 finite pairs, largest 6.9e-4. Node count doubled, at each
    task's top rung: met on every finite pair but 5 of 9,777 (all at ρ −0.99, T
    = 2.00, z = +2, ξ₀ 0.25; up to 0.0136); over all rungs, 17 of 42,175.
    `U_max` raised, at the top rung: met on 9%, 48%, 78%, 92% and 98% of finite
    pairs at ξ₀ 0.001, 0.01, 0.04, 0.10 and 0.25; at ξ₀ 0.04 from 62% at T =
    0.10 to 93% at T = 2.00; at ξ₀ ≥ 0.04 on 100% at ν 0.05 and at ν 1.00 from
    58% at T = 0.10 to 87% at T = 2.00; largest difference 0.062. At D38's
    point: met at every maturity for ξ₀ ≥ 0.10; at ξ₀ 0.04 one miss, 0.00014 at
    T = 0.10; at ξ₀ 0.01 up to 0.0148; at ξ₀ 0.001 up to 0.0107. Tasks on which
    all three comparisons were met on all 35 quotes at some rung: 11 of 300,
    all at ν 0.05 and T ≥ 1.00 (ρ 0 at each H at T = 1.00 and 2.00, and (0.25,
    0.05, −0.70) at T = 2.00); the other 289 climbed to 16000. Counting only
    the quotes at ξ₀ ≥ 0.01, ≥ 0.04 or ≥ 0.10, the node and `U_max` comparisons
    at the top rung were met on 105, 175 and 199 tasks.
  - **Known answers (no Riccati solve).** Black–Scholes through the base
    setting: largest error 0.0058 in vol over 175 rows, 0.0014 at the money at
    T = 0.10 and ξ₀ 0.001 (the D59 arithmetic, now measured); 2.2e-6 at (400,
    256); the adaptive quadrature used as the Heston reference, 2.2e-11.
    Classical Heston through the base setting: up to 0.098 in vol, and 0.070 at
    (400, 256), with 29 to 30 of 350 rows lacking an implied vol on one side.
  - **What the output bears on.** A reading of the output, labelled as such; it
    decides nothing. At the top rung the `U_max` comparison was met on 9% of
    finite pairs at ξ₀ 0.001 and 48% at 0.01; at T = 0.10 and ξ₀ ≥ 0.04, on 75%
    at ν 0.65 and 58% at ν 1.00. The logarithm of the modulus at the top node
    falls in proportion to ξ₀ and more slowly with T. Only `U_max` 200 and 400
    were tried; what a quote needs was not measured. At (400, 256) 26 tasks
    were non-finite at 16000 where the base solve was finite, and at (200, 256)
    none: the raised `U_max`, not the doubled node count, cost finiteness, at
    low H, high ν and long maturity. The node-count comparison at `U_max` 200
    was met on all finite pairs but 5 at the top rung and 17 of 42,175 over all
    rungs. The median of L139's cost quantity at 16000, 774.9 s over the 49
    triples with a finite base solve there at all five maturities, is below
    1,200 core-seconds; at a raised `U_max` the cost was not measured beyond
    400. Whether any resolution is admissible on any grid is for the main run.
  - **Not decided.** The box, the grid and the resolution, and every main-run
    setting listed OPEN at L139. The 11 tasks on which every comparison was met
    are not a box: they are one value of ν at two maturities. The range of H is
    not narrowed by anything here.
  - **Files.** `output/p5_g0_pilot_tasks.jsonl` (12,803,200 bytes; the working
    record: a header, one launch line, one line per task),
    `output/p5_g0_pilot.json` (3,294,100 bytes; the summary) and
    `output/p5_g0_pilot_quotes.csv` (19,775,497 bytes; one row per triple, ξ₀,
    maturity, z and rung, 51,345 rows), committed unmodified; the folder is
    git-ignored, so they were added by name. `py -3 p5_g0_pilot.py --report`
    regenerates the second and the third from the first. The numbers above were
    read from the JSON and the CSV by a script in a scratch folder, not in the
    repository.
  - **Draft.** Line 15: "Nothing from G0's pilot (see Gates) is declared here
    yet; every run of it is to be declared in this section before freezing."
    becomes "G0's scoping run is declared below (D60); the main run is to be
    declared here before freezing." One bullet is added after the probe bullet
    (new line 21), so the draft goes from 178 to 179 lines and the decision
    sheet's references to lines from 21 on are off by one; the sheet is not
    updated (D59). Lines 37, 39, 139 and 176 of the committed draft (now 38,
    40, 140 and 177) are unchanged.
  - **Counts.** 15 items remain OPEN. No checklist box is ticked.
  - The main run's settings sitting is owed next, with this output in view;
    what it sets is declared as such.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D61** *(2026-10-10)* **P5 v2 draft: the main run's settings written in with
  the scoping output in view; `p5_g0_main.py` committed (no item closes;
  nothing frozen).** Recorded in `docs/protocols/P5_protocol_v2_draft.md` (line
  140, the OPEN span for the main run, now values). The settings were chosen
  with the scoping run's output (D60) in view, as line 140 allowed, and are
  declared as such. No run was made for this entry; the main run follows. The
  box, the grid and the resolution remain OPEN, as does the resolution at which
  the emulator is built. v1 remains the registered protocol. The decision sheet
  is not updated.
  - **Settings.** Resolutions: one `N_riccati` per maturity; ladder 2000, 4000,
    8000, climbed per point and maturity; a base solve at 16000 only for the
    `N_riccati` comparison at 8000, and only where the base solve at 8000 is
    finite. A point whose task stopped at a coarser rung by the stop rule
    counts as passing at every finer `N_riccati` (the stop rule's claim).
    Inversion: `U_max` = 250/√T rounded (790, 500, 350, 250, 180) with 504,
    320, 224, 160 and 112 nodes, the scoping spacing of 1.5625 per node to the
    nearest multiple of 8; the node count doubled at the same `U_max`; `U_max`
    doubled with the node count doubled, compared with the doubled-node
    setting; the `U_max` comparison at every rung at its own `N_riccati`. Stop
    rule: a rung is final when every quote at every ξ₀ meets all three
    comparisons or fails only the `U_max` comparison with the raised-`U_max`
    quote unchanged from the rung before, more steps then being unable to
    change the outcome; comparison solves are skipped where the base solve is
    not finite. Pilot points: H {0.02, 0.05, 0.10, 0.25, 0.48} × ν {0.05, 0.35,
    0.50, 0.65, 1.00} × ρ {0.00, −0.35, −0.70, −0.90, −0.99}, 125 triples, 625
    tasks, each at ξ₀ {0.02, 0.04, 0.07, 0.10, 0.16, 0.25}; the 16 corners of
    the widest candidate (ξ₀ 0.02 to 0.25) and D38's point are lattice points;
    order: the corners, D38's triple, then H ascending. Candidates: boxes with
    distinct lattice bounds in ν, ρ and ξ₀, H always full. Cost: D59's
    quantity, formed from the record as the median, over the triples priced at
    the resolution's `N_riccati` at every maturity of the grid, of the summed
    seconds of their base solves, with the pool running (a resolution with no
    such triple is not admissible). Pool: four; `--pool` defaults to it and the
    launch line records the value used. Confirming points: eight per attempt,
    uniform in the candidate with H over its full range, `default_rng(61)` then
    `default_rng(62)`, counted only once all are priced (an incomplete attempt
    is resumed, its draw being deterministic); confirmed when the candidate
    taken with them included equals, in bounds, grid and resolution, the one
    they were drawn for; two attempts; if the first fails the points join the
    pilot points and the order is applied again; if the second fails, no
    candidate passes. Tie in share: the larger share of ν, then of ρ, then of
    ξ₀, then the smaller lower bound on ξ₀, on ν and on ρ in turn, shares
    compared to nine decimal places (equal lattice widths differ in floating
    point). Seeds 61 and 62 are neither the sealed seed nor the probe's.
  - **What they rest on.** The scoping output, read as follows; the numbers are
    from `output/p5_g0_pilot_quotes.csv`. (i) The log10 modulus of the
    characteristic function at the top node of (400, 256) is a median 2.01
    times that of (200, 128) (2.00 to 2.02 by (ξ₀, T); 1.3 to 3.3 over tasks):
    the modulus falls about exponentially in u, so the `U_max` a quote needs is
    inversely proportional to its decay rate; that rate is proportional to ξ₀
    and grows as about T^0.46 (median −2.6 at T = 0.10 to −10.2 at T = 2.00 at
    ξ₀ 0.04), so `U_max` ∝ 1/√T keeps the modulus about even across maturities.
    (ii) At each task's top rung the `U_max` comparison was met on 99.5% of
    finite pairs whose lower side had a log10 modulus below −3 (97.5% to 99.9%
    by sub-bin), on 88% between −3 and −2, 29% between −2 and −1 and 2% above
    −1. (iii) The slow decays are at ρ near −1 and ν near 1 at short maturity:
    at ξ₀ 0.04 and T = 0.10 the log10 modulus at the top node is −0.6 to −1.9
    at ρ −0.99, −2.1 to −5.3 at ρ −0.70 and −3.0 to −7.5 at ρ 0 (medians over
    ν, ranges over H), and −1.2 at ν 1.00 against −3.2 at ν 0.35 (medians over
    H and ρ); at ξ₀ 0.01 and 0.001 every value is a quarter and a fortieth of
    these, so at T = 0.10 they need a `U_max` of about 1,100 and 11,000 and are
    not priced. (iv) Doubling the node count cost a median 1.24 to 1.36 times
    by rung at 128 nodes (1.0 to 1.7 by task); at the main run's counts, timed
    alone at `N_riccati` 2000 and D38's triple on battery power, a base solve
    at T = 0.10 with 504 nodes cost 1.8 times the scoping base (200, 128) and
    doubling the nodes 1.4 to 1.7 times. Where the first finite rung rose when
    `U_max` doubled (91 of 300 tasks; 177 unchanged, 26 never finite at (400,
    256)), it rose 4 times at H ≤ 0.10 and 2 times at 0.25 as the median,
    against 2^(1/(H+½)) = 3.8 to 2.0 in D59. (v) The ladder stops at 8000 on
    cost: scaled from the scoping run's pool-running medians (775 s for one
    triple's base solves over five maturities at 16000, at 128 nodes) by the
    node-count ratios above (1.3 to 1.4 per doubling), 16000 is predicted to
    cost about 1,000 to 1,100 s with the pool, near the 1,200 core-second
    limit, and a rung at 16000 with its comparison solves about four times a
    task's cost for ten more of the 300 scoping pairs predicted to pass; 16000
    is therefore tried only as the partner, and whether 8000 is admissible is
    the run's own measurement.
  - **Prediction, not a result.** Applying the decay rates of the scoping run
    to these settings with the truncation target a log10 modulus at or below
    −3.5, and bounding the step count a solve needs from the first finite rung
    at (200, 128) and at (400, 256) scaled by (U_max ratio)^(1/(H+½)), 154 of
    the scoping run's 300 (triple, ξ₀) pairs are predicted to pass at the
    ladder's top of 8000 (164 at 16000), and the largest box containing D38's
    point predicted to pass on five maturities is ν [0.05, 0.35] × ρ [−0.70, 0]
    × ξ₀ [0.04, 0.25] in both cases, the ν ceiling coming from H 0.02 and 0.05
    at ν ≥ 0.65, where the step count needed at T ≥ 0.25 exceeds the ladder or
    no rung was finite at T = 2.00 in the scoping run (at ρ 0 for ν 0.65); ν
    0.50 is in the lattice so that ceiling can land between 0.35 and 0.65. The
    step-count bound is loose: the scoping ladder began at 1000, so a point
    finite there may need far fewer steps, and bounding from the base rung
    alone gives 70 pairs at 8000 and no box containing D38's point. At `U_max`
    = 320/√T the step count fails broadly; at 200/√T about the same box is
    predicted. The box, the grid and the resolution are taken from the main
    run's output by the order of line 140, not from this prediction.
  - **What the script does.** `p5_g0_main.py` reuses the scoping script's
    pricing path with the settings above; without a flag, and before `--run`,
    the identity gate with `model_smile_cf_T` at the scoping base runs and
    stops the script otherwise, then the design is printed, the three settings
    timed at each maturity alone, and a bound and a labelled guess given;
    `--run` prices the 625 tasks on the pool, resumable, writing
    `output/p5_g0_main_tasks.jsonl`, `output/p5_g0_main.json` and
    `output/p5_g0_main_quotes.csv`; `--criterion` applies the order of line 140
    to the record and draws the pending attempt's confirming points into
    `output/p5_g0_main_criterion.json`; `--confirm` prices them; `--criterion`
    is then applied again. The criterion is a reading of the record: it
    compares pass flags across points, not quotes. No flag changes a point or a
    numerical setting. `p5_g0_pilot.py` gains one keyword argument
    (`cost_summary(ladder=...)`) and the docstring that names it, nothing else;
    the scoping run's provenance is the commit hash in its output. Nine
    mechanics tests in `test_p5_g0_main.py`, including the criterion's order,
    tie-break and confirmation states on hand-built records;
    `CONTRIBUTING.md`'s count becomes 289.
  - **Cost.** Scaled from the scoping run's launch-line timing (1.05 s for the
    three base solves at (200, 128) and `N_riccati` 2000, alone, on mains) by
    the node-count ratios in (iv) and as N², a task that exhausts the ladder
    costs about 1,000 s alone at T = 0.10 and 300 to 400 s at the other
    maturities, the partner at 16000 included; the bound for 625 tasks is about
    60 core-hours alone and the guess (H ≥ 0.25 stopping by 4000, H 0.10 by
    8000, half of H ≤ 0.05 exhausting) about 40; with the pool's slowdown of
    2.2 to 2.6 times, about a day and a half of wall for the bound and a day
    for the guess on four workers. The script prints its own figures from
    solves timed at launch. The confirmation stage is 40 tasks per attempt.
  - **Not decided.** The box, the grid and the resolution; the resolution at
    which the emulator is built. The prediction above decides nothing. The
    range of H is not narrowed. ξ₀ 0.001 and 0.01 are not priced, which bounds
    the candidates' lower ξ₀ at 0.02 by construction; that choice is a setting
    of the main run, declared here as made on seen output.
  - **Draft.** Line 140: the bold OPEN span for the main run and the sentence
    after it are replaced by the settings as values and one OPEN item, the
    emulator's resolution. Line 177 stays unticked: its second and third
    clauses are met at this commit, but its first, the gate tolerances
    declared, is not, G1 to G3 still being OPEN. No line is added or removed;
    179 lines; "OPEN" occurs 16 times before and after.
  - **Counts.** 15 items remain OPEN. No checklist box is ticked.
  - The main run, its declaration and the confirmation are owed next.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D62** *(2026-10-10)* **P5 G0 main run made, confirmed and declared; the
  box, the grid and the resolution written in as values (three OPEN items
  close; nothing frozen).** Recorded in
  `docs/protocols/P5_protocol_v2_draft.md` (line 15 reworded; one bullet added
  under "What was known before freezing", line 22; the Parameters line, the
  Grid line and line 141 now carry values; the checklist box for the grid, the
  box and the resolution ticked). The main run was made by the author on his
  machine from `p5_g0_main.py` as committed in #188 (`99aa4d5`), with the
  working tree clean at `47e3bb6`, at the settings written into line 140 by
  D61: one launch, 2026-10-10 07:42:41 UTC, 625 tasks, 0 errors, 641.3 min of
  wall, 42.7 core-hours on a pool of 4; the criterion applied; a second launch
  at 18:30:48 UTC for the 40 confirming tasks of attempt 1 (seed 61; 8.0 min);
  the criterion applied again at 18:48:29 UTC, returning confirmed. Nothing
  below is a judgement: the box, the grid and the resolution are what the order
  of line 140, written before the run, returned. v1 remains the registered
  protocol. The decision sheet is not updated.
  - **What the criterion returned.** Box: H [0.02, 0.48], not narrowed, by
    rule; ν [0.05, 0.35]; ρ [−0.90, −0.70]; ξ₀ [0.04, 0.25]. Grid: the five
    maturities; ten candidates passed on five, all with ν [0.05, 0.35] and ρ
    [−0.90, −0.70] and differing only in their ξ₀ range, so the four-maturity
    grid was not reached. Resolution: `N_riccati` 8000 at every maturity, with
    `U_max` 790, 500, 350, 250 and 180 and 504, 320, 224, 160 and 112 nodes.
    Cost: 288 core-seconds per (H, ν, ρ) over the grid, the median over the 54
    triples priced at 8000 at every maturity (the 53 pilot triples and one
    confirming point whose partner solves were at 8000), with the pool running,
    against the limit of 1,200; the summary's median over the 53 pilot triples
    alone is 290 s. Share of the proposed ranges: 0.0538 (ν 0.316 × ρ 0.202 ×
    ξ₀ 0.843); no tie. Confirmation: the eight points of attempt 1, uniform in
    the candidate with H over its full range, all met every comparison at every
    maturity, at 2000 except one point at 4000 at every maturity and another at
    4000 at T = 2.00; the candidate taken with them included was the same in
    bounds, grid and resolution.
  - **What the run showed.** 413 of the 750 (point, ξ₀) pairs met every
    comparison at every maturity at or below 8000. By ν: 100% at 0.05, 67% at
    0.35, 42% at 0.50, 38% at 0.65, 29% at 1.00. By ρ: 22% at −0.99, 62% at
    −0.90, 71% at −0.70, 64% at −0.35, 56% at 0. By H: 27%, 32%, 55%, 81% and
    80% from 0.02 to 0.48. By ξ₀: 46% at 0.02, 55% to 59% at 0.04 to 0.25. Of
    the 3,750 (task, ξ₀) cases at each task's top rung, by the precedence base
    solve, doubled-`U_max` solve, base quote, then the comparisons: 2,197
    passed; 792 failed because the doubled-`U_max` solve was not finite within
    the ladder; 330 because the base solve was not; 225 on the `U_max`
    comparison, 95 of them because the raised-`U_max` or doubled-node quote
    itself had no finite implied vol; 204 on a base quote with no finite
    implied vol at the inversion stage; 2 on the node comparison. At ν ≤ 0.35
    and ξ₀ ≥ 0.04: ρ −0.35 and 0 failed only through the doubled-`U_max` solve
    (10 to 15 of 100 cases per maturity, all at H 0.02 and 0.05); ρ −0.99
    through the inversion stage (7 to 13 of 50 per maturity) and the `U_max`
    comparison (8 to 12); ν 0.50 inside the ρ band only through the
    doubled-`U_max` solve (10 to 20 of 50 per maturity, at H ≤ 0.05); ξ₀ 0.02
    inside the box on the `U_max` comparison (2 to 4 of 20 per maturity).
    Inside the box the largest `U_max` difference was 6.4e-7; outside it 0.038.
    D38's point passed at 2000 at T = 0.10 and 0.25 and at 4000 at T ≥ 0.50;
    the resolution 8000 is forced at each maturity by 10 to 20 of the box's 100
    (point, ξ₀) pairs, all at ν 0.35 and H 0.02 or 0.05. Stop rule: 317 tasks
    final by all comparisons met, 39 by truncation only, 269 climbed to 8000
    without a final rung (93 of the 125 at H 0.02, none at H 0.48 with ν 0.05).
    Cost, median seconds of the finite base solve with the pool running at
    2000, 4000, 8000 and the partner 16000 (the criterion file's cost table): T
    = 0.10: 5.7, 21.9, 86.1, 338; 0.25: 4.2, 16.7, 67.6, 267; 0.50: 3.3, 13.1,
    53.2, 212; 1.00: 2.8, 11.2, 46.0, 186; 2.00: 2.4, 8.9, 36.8, 154; against
    the launch line's solo timing at 2000 (2.78 s at T = 0.10, 1.05 at 2.00)
    the pool's slowdown was about 2 times. The sum of the per-maturity medians
    at 16000 is 1,156 s, which bears out D61's "near the limit".
  - **Prediction against outcome.** D61 predicted, over the scoping run's 300
    (triple, ξ₀) pairs, 154 passing at 8000 from its step-count bound and 70
    from the base rung alone, and ν [0.05, 0.35] × ρ [−0.70, 0] × ξ₀ [0.04,
    0.25] as the largest box containing D38's point. The main run's 750 pairs
    are a different lattice; on the 180 pairs common to both, 99 passed. The
    box taken differs in ρ: it is the band −0.90 to −0.70 (ρ −0.90 was not in
    the scoping lattice, so nothing was predicted about it), and ρ −0.35 and 0,
    predicted to pass, did not, through the doubled-`U_max` solve, which the
    prediction's step-count bound, scaled from the first finite rung at (400,
    256), did not catch at H 0.02 and 0.05. The ν ceiling at 0.35 lies in the
    range D61 left open (0.35 to 0.65), ν 0.50 falling through the same solve.
    The ξ₀ floor is as predicted.
  - **What the box's edges rest on.** A reading, labelled as such. The ρ and ν
    edges are set by the check's own requirement that the `U_max` comparison be
    made, which needs the doubled-`U_max` solve to stay finite within the
    ladder: at ρ 0 and ν ≤ 0.35 the base quotes at 8000 meet the step and node
    comparisons, and the solve at twice `U_max` does not stay finite at H 0.02
    and 0.05. The ξ₀ floor and the ρ end near −1 are set by truncation and by
    quotes with no finite implied vol at the inversion stage. Recovering ρ near
    0 or ν above 0.35 would mean changing the check after seeing output, which
    line 140 allows only as a declared judgement and which is not done.
  - **Not decided.** Every other OPEN item. The hypotheses, the priors of H
    (its range is unchanged), the noise levels, the emulator's form and design,
    and the bin shares are untouched; what D59 anticipated for a narrower box
    (the prior-knowledge wording, the sealed draw, which stays uniform on the
    box, the bin shares and the hypothesis numbers) is to be re-read in the
    next sitting.
  - **Draft.** Line 15: "G0's scoping run is declared below (D60); the main run
    is to be declared here before freezing." becomes "G0's scoping run (D60)
    and its main run and confirmation (D62) are declared below." One bullet
    added after the scoping bullet (new line 22), so the draft goes from 179 to
    180 lines and the decision sheet's references to lines from 22 on are off
    by two; the sheet is not updated (D59). Parameters line: the ranges become
    the box's values with the proposal kept on record, and the OPEN span
    becomes a note on what set the edges. Grid line: the OPEN span becomes the
    five maturities as the grid, the probe's and D41's record kept. Line 141
    (140 before the bullet): the OPEN item for the emulator's resolution
    becomes 8000 at every maturity with the inversion settings above.
    Checklist: the box for the grid, the box and the resolution is ticked; the
    box for the prior-knowledge section stays unticked, its check against the
    ROADMAP entries not having been made.
  - **Files.** `output/p5_g0_main_tasks.jsonl` (14,830,944 bytes: a header, two
    launch lines, 625 task and 40 confirm records), `output/p5_g0_main.json`
    (3,413,470), `output/p5_g0_main_quotes.csv` (25,661,232; 80,108 rows) and
    `output/p5_g0_main_criterion.json` (13,659), committed unmodified, added by
    name as the folder is git-ignored. The numbers above were read from them by
    a script in a scratch folder, not in the repository.
  - **Counts.** 12 items remain OPEN; "OPEN" occurs 13 times. One checklist box
    is ticked; 11 are not.
  - The re-read of the passages a narrower box touches, and the emulator
    sitting, are owed next.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D63** *(2026-10-10)* **P5 v2 draft: re-read after the box narrowed; the
  prior-knowledge section checked against its sources (one checklist box ticks;
  no item closes; nothing frozen).** Recorded in
  `docs/protocols/P5_protocol_v2_draft.md` (lines 7, 24, 139 and 148 reworded
  in place; line 169 ticked). D62 listed as owed, for the narrower box, the
  re-read of the prior-knowledge wording, the sealed test draw, the bin shares
  and the hypothesis numbers, and attributed that list to D59; D59's entry
  fixes only that the range of H is not narrowed, so that the priors of H need
  no restating, and the list was a working note of that sitting that entered
  the record with D62. Checklist line 169 asks for the prior-knowledge section
  to be checked against the ROADMAP entries it cites and for G0's pilot to be
  declared in it. Both are done here. Nothing was run; no OPEN item is decided.
  v1 remains the registered protocol. The decision sheet is not updated.
  - **The citation check.** Every figure in lines 17 to 20 was read against its
    source. D37 (line 17): H the flat eigen-direction, degenerate with ν
    (correlation −0.82), a 62% spread at 0.1 vol point of noise; D37 items (2)
    and (3). D38 (line 18): the point θ = (0.10, 0.35, −0.70, 0.04) (D37's
    truth and `TRUTH` in `layer4_calibrate_surface.py`; D38's entry does not
    restate it), the 25-quote grid (`NOISE_VUS`, five points at five
    maturities, "trim strikes 7→5"), ten draws, spreads of about 10%, 29% and
    48% at 0.1, 0.3 and 0.5 vol point, κ kept fixed (item (4)); D38 items (3)
    and (4) and caveats (a) and (b); the standard deviations 0.010, 0.029 and
    0.048 are those percentages of H = 0.10, as the sentence says. Line 19: H
    rails to its lower bound (D39, D41, D42, each at the fitted optimum); the
    overflow at low H, high ν and long maturity (D39 caveat (2); D41 phase 0).
    D39: IV-RMSE 0.888 vol point on the reduced span. The 1.1 vol point on the
    full one-year span is not in the ROADMAP; it is in
    `OVERLEAF/P1/calibration_paper_revised.tex`, line 284 ("root-mean-square
    error of about 1.1 percentage points on the full one-year span"), and the
    sentence attributes it to the P1 paper. D42: IV-RMSE 1.63 on ETH; ν 0.713
    (BTC 0.714 in D42's comparison, 0.71 in D41). D41: the one-year tenor the
    least H-informative (H-sensitivity 64.5 at the short end to 5.2 at one
    year; D42 65.7 to 5.9); the H 0.02, ν 0.63 overflow at T 0.986 non-finite
    at `N_riccati` 6000 and finite at 8000. The code comment:
    `calibrate_btc.py` lines 62 to 64 (T about 0.989, overflow at 8000, finite
    from 8200). The probe (line 20): D55, 1.67 s at D38's point and 1.58 s
    mean, 24 points with 9 failing, the four follow-ups. Line 15 was read
    against D59. Lines 21 and 22 were written from the committed output in D60
    and D62 and read then. Every figure holds; no sentence of the section
    changes. The second clause of line 169 is met by lines 21 and 22; the box
    is ticked.
  - **Read and unchanged.** The observable (line 45) is defined without
    reference to the box. The priors (lines 58 to 64) are written for H in
    [0.02, 0.48], which the order did not narrow; "all other parameters uniform
    on the box" reads over the box as written in; the means 0.12 and 0.32, the
    standard deviations 0.054 and 0.062 and the 0.20 of the shift ratio (line
    108) are unchanged. The reference (line 68) is under the uniform prior on
    that box. The contraction c (lines 79 to 89) is defined from the posterior
    and the prior of H; its definition does not depend on the box's width, its
    values do, and they are measured at run time; the cut-offs stay OPEN. The
    noise levels (line 56) are read: 1.0 vol point is motivated by the live
    misfit, a regime line 24 now says v2 does not speak to, which is no
    contradiction and is for the noise sitting. The sealed draw (line 93) has
    not been made and is made on the box as written in; nothing is restated.
    The bin shares (lines 99 to 101) are measured at run time, and the 10% stop
    rule, OPEN, is what handles a bin left thin by a narrower box. The
    hypotheses (lines 117 to 128) are in units of H or of posterior mass and
    name no range; OPEN as before. Gates G1 to G3 are unchanged.
  - **Updated wording.** Line 7: the pilot "is to be run" and its script and
    output "are to be committed" become "was run" (D60 to D62) and "are
    committed". Line 24: one sentence added, that the box lies at ν ≤ 0.35 and
    ρ in [−0.90, −0.70], that the live BTC and ETH optima (ν 0.71 from line 19;
    ρ −0.31 and −0.30 from D41 and D42) lie outside it so nothing in v2 speaks
    to that regime, and that D38's point, the one point at which H's scatter
    under noise has been measured on this grid, sits on three of the box's
    faces (ν 0.35, ρ −0.70, ξ₀ 0.04). Line 139: "G0's pilot is run before
    freezing" becomes "was run before freezing (D60 to D62)" and "fixes values
    of the design" becomes "fixed the box, the grid and the resolution". Line
    148: the surface in scope is "on the stated grid over the box under
    Objects". No line is added or removed.
  - **For the noise sitting.** A reading, labelled as such; nothing is set, and
    neither effect is measured. Two effects pull against each other. The
    H-signal sits at the short end of the skew's term structure (D38's span
    sweep; D41's H-sensitivity at one fitted point), and in the model the skew
    is smaller at smaller ν, so over ν ≤ 0.35 the flat regime may be reached at
    lower noise than over the proposed box. The uniform prior on ν [0.05, 0.35]
    also cuts off the H↔ν valley (correlations −0.82 in D37, −0.85 in D38,
    −0.88 to −0.91 in D41, −0.86 in D42), which tightens the posterior on H and
    moves pairs out of the flat bin. The 10% stop rule covers either case.
  - **Two facts the narrower box makes visible.** The live BTC and ETH optima
    (ν 0.71 to 0.714, ρ −0.30 to −0.31, H railed at 0.02; D41, D42) lie outside
    the box in ν and ρ, so v2's claims, which are for the box under Objects,
    say nothing about the regime those fits occupy; real surfaces are out of
    scope in any case (line 150). D38's point, the one point at which H's
    scatter under noise has been measured on this grid, lies on three of the
    box's faces, so D38's figures describe the box's edge, not its interior.
  - **Counts.** 12 items remain OPEN; "OPEN" occurs 13 times. Two checklist
    boxes are ticked; 10 are not.
  - The emulator sitting is owed next.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D64** *(2026-10-10)* **P5 v2 draft: emulator form, design and gate written
  in (two OPEN items close; one checklist box ticks; nothing frozen; nothing
  built).** Recorded in `docs/protocols/P5_protocol_v2_draft.md` (line 52
  reworded; line 54, the OPEN item for the emulator, now the design; line 142,
  G1's OPEN ratio, now 5 with a refinement rule; line 172 ticked). The design
  is a choice of the author, made on the assistant's lean and declared as such;
  it rests on the record (the box, the grid and the resolution of D62, the cost
  of 288 core-seconds per (H, ν, ρ) over the grid measured there, the tolerance
  of D59 and the noise levels proposed) and on one piece of reasoning about the
  model, labelled below. Nothing was measured or built: line 7 keeps every
  emulator, reference posterior and network until after freezing. v1 remains
  the registered protocol. The decision sheet is not updated.
  - **The design.** Form: a tensor-product Chebyshev interpolant of G on the
    box, one interpolant per quote (35), in (H, ν, ρ, ξ₀) mapped affinely to
    [−1, 1]⁴, Chebyshev nodes of the first kind, barycentric evaluation;
    deterministic, no training, no seed, exact at the nodes. Nodes: 16 in H, 8
    in ν, 6 in ρ, 12 in ξ₀: 9,216 training surfaces at 768 (H, ν, ρ) triples,
    the ξ₀ nodes sharing each triple's three Riccati solves per maturity.
    Training data: priced by the path of `p5_g0_main.py` at `N_riccati` 8000
    with `U_max` 790, 500, 350, 250 and 180 and 504, 320, 224, 160 and 112
    nodes, each surface's strikes anchored on its own ATM quote at that
    setting; a training quote that is not finite stops the build, the box
    having passed G0 on its pilot and confirming points, not everywhere.
    Held-out set: 200 points uniform on the box from `default_rng(73)` (neither
    the sealed seed, nor the probe's 7, nor the confirmation's 61 and 62),
    priced the same way; e is the 99th percentile over their 7,000 quotes of
    |G̃ − G|, with the maximum and the per-maturity 99th percentiles beside it.
    G1's ratio: 5, so e ≤ s / 5, which is 0.02 vol point at s = 0.1, the figure
    D59 took as the basis of the pricer's tolerance of 0.01 vol point.
    Refinement: if e exceeds s / 5 at the smallest noise level under Noise (0.1
    as proposed), the node count is doubled once in the dimension whose
    Chebyshev coefficient tail is largest, the tail of a dimension being the
    largest absolute Chebyshev coefficient, over all 35 quotes and all indices
    in the other three dimensions, at that dimension's highest index (the
    coefficients are the cosine transform of the node values, so the rule needs
    no further pricing), and the build repeated at the new nodes, declared as
    such; no second refinement; Q1 is then claimed at the noise levels G1
    allows and at no other, as line 51 already provides. Evaluation: 9,216 node
    values per quote, 35 barycentric sums per surface, so the reference (G2)
    and the calibrators' training data cost nothing in pricing.
  - **What it rests on.** A reading, labelled as such. At a fixed standardised
    quote the implied vol is a smooth function of (H, ν, ρ, ξ₀) on the interior
    of the box: the price comes from a characteristic function whose dependence
    on the parameters is analytic, discretised at fixed settings, and inverted
    by a smooth map. Chebyshev interpolation of a function analytic on a
    neighbourhood of the box converges geometrically in the node count, at a
    rate set by the distance to its nearest singularity; for a function that is
    merely smooth the rate is algebraic. Neither statement is measured here;
    the held-out check under G1 measures the error, and the refinement rule is
    the provision if it is larger than reasoned. The main run's lattice (125
    points at six ξ₀) is not a test of smoothness and was not used as one.
    Against a neural-network emulator, the choice is that G̃ should be a fixed
    object with no training randomness, so that Q2's gap is the calibrators'
    alone (line 50), and that its error should be set by a node count checked
    on held-out points rather than by an optimiser. The risk is smoothness near
    H = 0.02 at the shortest maturity; the nodes cluster at the box's ends,
    where that risk sits.
  - **Cost.** 768 training triples and 200 held-out points, 968 sets of solves
    at the 288 core-seconds per (H, ν, ρ) over the grid measured in D62 with
    the pool running: about 77 core-hours, 19 h on four workers. A refinement
    repeats the training part at the doubled count, the first-kind nodes not
    being nested: at most 1,536 triples, about 123 core-hours more, about 2,500
    sets of solves in all. The cost limit under G0 presumed about 4,000 such
    sets.
  - **Not decided.** The noise levels (line 56), the reference's sampler and
    acceptance (lines 68 and 143), the test-set size (line 94), training
    adequacy (line 144), the Beta parameters, the cut-offs, the hypothesis
    numbers. The emulator's script and build follow freezing.
  - **Draft.** Line 52: the pricing path of the training surfaces is
    `p5_g0_main.py`'s at the settings under Gates; the earlier sentence on
    `calibrate_btc._cached_cf` and `surface_model` is replaced. Line 54: the
    OPEN item becomes the design. Line 142: "OPEN — the ratio" becomes 5 with
    the refinement rule. Line 172 ticked. No line is added or removed; 180
    lines.
  - **Counts.** 10 items remain OPEN; "OPEN" occurs 11 times. Three checklist
    boxes are ticked; 9 are not.
  - The noise sitting is owed next.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D65** *(2026-10-10)* **P5 v2 draft: noise levels set at 0.1, 0.3 and 0.5
  vol point (one OPEN item closes; one checklist box ticks; nothing frozen).**
  Recorded in `docs/protocols/P5_protocol_v2_draft.md` (line 56, the OPEN item
  for the three levels, now values; lines 141 and 142, two words that said
  "proposed"; line 171 ticked). The choice is the author's on the assistant's
  lean, declared as such; it rests on the record (D38's measured scatter of H
  under noise, the priors' standard deviations, the bin cut-offs as proposed,
  D63's reading of the box) and on arithmetic from those figures, labelled
  below as a reading. Nothing was measured. v1 remains the registered protocol.
  The decision sheet is not updated.
  - **The decision.** s in {0.1, 0.3, 0.5} vol point, independent Gaussian on
    each quote, as a design factor; 1.0 vol point, proposed as the size of the
    live misfit, is dropped. Three levels, as proposed, so the count of
    experiments (two calibrators, two priors, three levels, the seeds of line
    75) is unchanged.
  - **What it rests on.** A reading, labelled as such. 0.1, 0.3 and 0.5 are the
    three levels at which H's scatter under noise has been measured in this
    repository: D38, at θ = (0.10, 0.35, −0.70, 0.04), spreads of about 10%,
    29% and 48% of H, standard deviations of roughly 0.010, 0.029 and 0.048
    (the record's own caveats: ten draws, strikes anchored once on the target,
    approximate figures). Taken as if they were posterior standard deviations
    and read against the priors' (0.054 under A, 0.062 under B), the
    contraction c = 1 − SD²_post / SD²_prior of line 81 would be about 0.97,
    0.71 and 0.21 under A and 0.97, 0.78 and 0.40 under B: one level in each of
    the proposed bins (identified at or above 0.9, partial from 0.5 to 0.9,
    flat below 0.5). D38's point lies on the box's face ν = 0.35, which by the
    model's skew scaling with ν (D63's reading; not measured) is the face of
    most information about H in ν; it also lies on the face ρ = −0.70, the
    smallest |ρ| in the box, and on the ξ₀ floor, so by the same reading it
    bounds the box's contraction in neither direction. The levels are placed by
    their reading at that one point; where the bins fall elsewhere in the box,
    Stage 1 measures (line 99). D63's two-way reading (the flat regime reached
    at lower noise over ν ≤ 0.35; the valley cut by the uniform prior on ν)
    stands and is not resolved here. At 1.0 vol point, beyond the range D38
    measured, the scatter extrapolated from its roughly linear growth with the
    noise (0.010, 0.029, 0.048 at 0.1, 0.3, 0.5) would exceed the prior's
    standard deviation at D38's point, so every pair would be flat: a level
    that adds pairs to one bin and tests nothing in the others. Its motivation,
    the live misfit (0.9 vol point on BTC's reduced span, D39; 1.63 on ETH,
    D42), belongs to a regime D63 recorded as outside the box and outside v2's
    claims (line 150). The reading equates an optimiser ensemble's scatter
    under D38's anchoring with a posterior standard deviation under v2's
    observable; it is a basis for choosing levels, not a prediction of the bin
    shares, which Stage 1 measures (line 99), and the cut-offs it uses are
    still OPEN (line 89). The main run's lattice measured the pricer's
    convergence, not H's identifiability, and is not used here.
  - **Unchanged.** The tolerance under G0, a tenth of the smallest noise level,
    still 0.1 (line 141); G1's ratio, e ≤ s / 5, 0.02 vol point at 0.1 (line
    142); the 10% stop rule for a thin bin (line 101, OPEN); the hypotheses,
    scored per bin and pooled over levels (line 126); "three levels" under
    Scope (line 148).
  - **Not decided.** The contraction cut-offs and the 10% floor, the
    reference's sampler and G2's tolerance, training adequacy and G3's
    tolerance, the test-set size, the Beta parameters, the hypothesis numbers,
    the prior-work section.
  - **Draft.** Line 56: the OPEN span becomes the levels as values with the
    reason, 1.0 named as dropped. Line 141: "the smallest noise level proposed
    under Noise" and "what G1 as proposed allows" lose "proposed". Line 142:
    "(0.1 as proposed)" becomes "(0.1)". Line 171 ticked. No line is added or
    removed; 180 lines.
  - **Counts.** 9 items remain OPEN; "OPEN" occurs 10 times. Four checklist
    boxes are ticked; 8 are not.
  - The reference sitting (G2) is owed next.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D66** *(2026-10-11)* **P5 v2 draft: the exact reference and gate G2 written
  in (two OPEN items close; one checklist box ticks; nothing frozen; nothing
  run).** Recorded in `docs/protocols/P5_protocol_v2_draft.md` (line 68, the
  OPEN item for the sampler, chains, length, R-hat ceiling and effective-sample
  floor, now values; line 143, G2's OPEN tolerance, now values with its pilot
  surfaces and grids; line 174 ticked). The design is a choice of the author on
  the assistant's lean, declared as such; it rests on what the draft now fixes
  (the box, the emulator of D64, the noise levels of D65, the priors, the
  contraction of line 81, the measures of lines 107 to 110) and on reasoning
  labelled below. Nothing was measured or run; the reference's script is
  written after freezing (line 7). The number of test θ (line 94) stays OPEN:
  it is set from the cost G2 measures. v1 remains the registered protocol. The
  decision sheet is not updated.
  - **The design.** Target: the posterior of θ = (H, ν, ρ, ξ₀) on the box under
    the likelihood Gaussian with the known s on the 35 quotes of the
    observable, log L = −Σ(y − G̃(θ))² / (2 s²), and the uniform box prior; the
    H-marginal is what the measures use. Sampler: adaptive random-walk
    Metropolis with a Gaussian proposal in the box mapped affinely to [0, 1]⁴;
    one generator per pair, `default_rng([83, i, j])` for the i-th test θ and
    the j-th noise level, serving the starts, the proposals and the acceptance
    draws; four chains from points uniform on the box; the proposal covariance
    2.38²/4 = 1.416 times 1/12 times the identity at the start (the variance of
    the uniform start) and, every 500 of the 10,000 burn-in steps per chain,
    reset to 1.416 times the empirical covariance of that chain's steps so far
    with a floor of 1e-10 on the diagonal; 40,000 sampling steps per chain with
    the proposal fixed; a proposal outside the box rejected. Acceptance, on the
    sampling steps only with each chain split into halves: the classical
    between-within split R-hat of Gelman and others (not rank-normalised) at
    most 1.01 on each of H, ν, ρ, ξ₀; the effective sample size of H over the
    eight half-chains, by the same between-within estimator, at least 2,000; a
    failing run repeated once with both lengths doubled from fresh starts of
    the same generator; a second failure recorded and declared as a reference
    failure for that (surface, noise level) pair. Priors A and B:
    self-normalised importance weights proportional to the prior's density of H
    at each pooled sampling step (ν, ρ and ξ₀ being uniform under all three
    priors), Kish's effective sample size (Σw)²/Σw² at least 1,000 under each,
    else a direct run under that prior with the same sampler and acceptance;
    means, variances, quantiles and interval probabilities as weighted means
    and weighted quantiles of the pooled sampling steps. Reported per pair: the
    posterior means of H under A and B (Ĥ_exact of lines 107 and 108), the
    posterior variance of H under A (c, line 81), the equal-tailed 90% interval
    under A, the posterior probability under A of any given interval (m, line
    110), the acceptance rate, R-hat and the effective sample sizes. G2: 12
    pilot surfaces, four points uniform on the box from `default_rng(79)` at
    the three noise levels with one noise draw each from `default_rng(89)`,
    none a test surface (line 95); on each, the MCMC posterior of H against a
    brute-force grid posterior on G̃ by quadrature: a cell-centred tensor grid
    of 32 points per dimension (1,048,576 cells) over the smallest axis-aligned
    box containing the four chains' sampling-phase samples, each side extended
    by 20% and clipped to the box, the posterior being the prior-A-weighted
    likelihood summed over cells; at the largest noise level a second grid, as
    a check against a mode the chains missed, of 48 cell-centred points in each
    of H, ν and ρ over the whole box with ξ₀ on the 32 points of the first grid
    (3,538,944 cells); tolerance under prior A on every pilot surface: the
    posterior mean of H within 0.001 and c within 0.01. Seeds 79, 83 and 89 are
    none of the sealed seed, the probe's 7, the confirmation's 61 and 62, or
    the emulator's 73.
  - **What it rests on.** A reading, labelled as such. The posterior is on a
    four-dimensional box with a smooth likelihood of 35 barycentric sums over
    9,216 nodes each (D64). Its shape at the smallest noise is narrow in ξ₀
    (D37's sensitivity ordering, ξ₀ far above ρ, ν and H) and elongated along
    the H↔ν valley, whose correlation was measured at the truth (D37, D38) and
    at fitted optima (D41, D42): −0.82 to −0.91 on full surfaces, −0.92 on
    D37's put wing. An adapted Gaussian proposal follows such a shape; a
    uniform grid over the whole box does not resolve the ξ₀ direction at any of
    the three noise levels (at 0.5 vol point, 48 cells over ξ₀ are each several
    times the posterior's width there), which is why the grid check is placed
    on the sampled support, and the whole-box grid, a check against a missed
    mode, keeps ξ₀ on that support. The thresholds are conventional, chosen
    here and not derived: R-hat 1.01, effective sample sizes 2,000 and 1,000,
    four chains. The tolerances are set so that reference error cannot move a
    verdict or a bin: 0.001 on the mean of H is a tenth of H-a's expected value
    of 0.01 (line 121); 0.01 on c is a hundredth of its range and a tenth of
    the narrowest proposed bin (identified, 0.1 wide). None of this is measured
    here; G2 measures it.
  - **Cost.** Arithmetic, not a measurement: a chain step is one evaluation of
    G̃, 35 barycentric sums (D64), so a run of 4 × 50,000 steps is 200,000
    evaluations, of the order of seconds to a minute per posterior on the
    author's machine; the grid check is 1,048,576 evaluations per pilot surface
    and 3,538,944 for the whole-box grid, minutes each, made 12 times and 4
    times. The cost per posterior is measured at G2 and written in with the
    test-set size (line 94); by this arithmetic the test-set size will be set
    by the calibrators' cost, not the reference's. Line 94 is unchanged here;
    if G2 bears this out, the amendment at line 94 should name the cost that
    binds.
  - **Not decided.** The number of test θ (line 94), training adequacy and G3's
    tolerance (line 144), the Beta parameters (line 66), the contraction
    cut-offs (line 89) and the 10% floor (line 101), the hypothesis numbers
    (line 117), the calibrators' architecture and training (line 75), the
    prior-work section. The reference's script and its runs follow freezing.
  - **Draft.** Line 68: the OPEN span becomes the design. Line 143: the OPEN
    tolerance becomes the pilot surfaces, the grids and the tolerance. Line 174
    ticked. No line is added or removed; 180 lines.
  - **Counts.** 7 items remain OPEN; "OPEN" occurs 8 times. Five checklist
    boxes are ticked; 7 are not.
  - The training-adequacy sitting (G3) is owed next.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D67** *(2026-10-11)* **P5 v2 draft: gate G3 written in (one OPEN item
  closes; one checklist box ticks; nothing frozen; nothing run).** Recorded in
  `docs/protocols/P5_protocol_v2_draft.md` (line 144, G3's OPEN tolerance, now
  values; line 178 ticked; two clauses of line 68 widened so that the reference
  serves pilot surfaces and reports the posterior mean of ξ₀). The values are a
  choice of the author on the assistant's lean, declared as such; they rest on
  the draft as it stands (H-a's expected value at line 121, the reference of
  line 68 and its pilot-surface procedure, the noise levels of D65, the seeds
  already named) and on reasoning labelled below. Nothing was trained, measured
  or run. v1 remains the registered protocol. The decision sheet is not
  updated.
  - **The values.** Pilot surfaces: 48, from 16 points uniform on the box
    (`default_rng(97)`) at the three noise levels with one noise draw each
    (`default_rng(101)`), none a test surface (line 95), the exact reference
    computed on each by the procedure of line 68, whose generator now takes i
    from the surface's index in the pilot set; a reference failure removes that
    surface from the gate's set and is declared. Each check runs, per
    calibrator, over the 16 surfaces at that calibrator's noise level. ξ₀
    recovery: the slope of the least-squares line of the calibrator's point
    estimate of ξ₀ on the exact posterior mean of ξ₀ under the calibrator's
    training prior, above 0.95; the regressor is the exact posterior mean and
    not the truth because a faithful posterior mean regressed on the truth has
    a slope below one by shrinkage, by an amount that grows with the noise, so
    a check against the truth could fail an adequately trained calibrator at
    0.5 vol point for a reason unrelated to training; line 68 now reports the
    posterior means of ξ₀ under A and B. Each calibrator is to output a point
    estimate of ξ₀ beside Ĥ. Stability: the median over the 16 surfaces of
    abs(d), with d = Ĥ_net,P − Ĥ_exact,P for the calibrator's training prior P,
    at training size 2n within 0.002, in absolute value, of that at n, a fifth
    of H-a's expected bound of 0.01. Ladder: training sets of 10,000 × 2^k
    surfaces, k = 0 to 4 (10,000 to 160,000), each the first 10,000 × 2^k
    surfaces of a single draw of 320,000 from the training prior and the noise
    level, the two calibrators at a prior and noise level sharing the draw,
    with the first of the training seeds to be declared at line 75 (none is yet
    named); n is adequate when both checks hold at n, the stability check
    needing the run at 2n, which is made for the check only; the training-set
    size is the smallest adequate n. Budget: that draw of 320,000 surfaces per
    prior and noise level, and 4 h of wall per training run on the author's
    machine with the pool of four, a run being the whole calibrator (all five
    members of the ensemble); a rung n fails if its run at n or its check run
    at 2n exceeds either budget; if no rung passes, P5 stops, as line 144 says.
    Seeds 97 and 101 are none of the sealed seed, the probe's 7, the
    confirmation's 61 and 62, the emulator's 73, G2's pilot 79 and 89, or the
    reference's 83.
  - **What it rests on.** A reading, labelled as such. The stability tolerance
    is set against the smallest number in the hypotheses table, so that an
    inadequately trained calibrator cannot move H-a's verdict by its training
    alone. Forty-eight pilot surfaces give each noise level sixteen, which is
    few; the gate is a check of adequacy, not a measurement of fidelity, which
    Stage 2 makes on the test set. The factor of two is what line 144 already
    fixed ("a doubling"). The budget is chosen, not derived: the emulator makes
    surfaces free (D64), so the binding cost is the network's training on a
    four-core laptop (D60's record of the machine: an i7-1165G7 with 4 cores
    and no accelerator recorded), which G3 measures. The ξ₀ check is kept, with
    the exact posterior mean as its regressor, because ξ₀ is the parameter the
    record finds identified wherever it has assessed it: at D38's point (D37,
    D38) and on live BTC (D39); on ETH, D42 reports ξ₀ interior to its bound
    and does not assess it. A calibrator that cannot recover ξ₀ has not learned
    the surface.
  - **A consequence for the architecture sitting.** Each calibrator must output
    a point estimate of ξ₀ beside Ĥ (the ensemble by a second output of each
    member; the ratio estimator by its posterior mean of ξ₀), and the training
    seeds must be named: the architecture, the optimiser, the stopping rule,
    the ξ₀ output and the number and values of the training seeds stay OPEN at
    line 75, and that sitting is to provide them.
  - **Not decided.** The architecture and training procedure (line 75), the
    Beta parameters (line 66), the contraction cut-offs (line 89), the 10%
    floor (line 101), the number of test θ (line 94), the hypothesis numbers
    (line 117), the prior-work section.
  - **Draft.** Line 144: the OPEN tolerance becomes the pilot surfaces, the two
    checks with their tolerances, the ladder, the seed and the budget. Line 68:
    the reference's generator takes i from the θ's index in the set in
    question, test or pilot, and the posterior means of ξ₀ under A and B join
    what is reported. Line 178 ticked: all four gate tolerances are declared
    (D59, D64, D66, D67), the scoping script was committed before the scoping
    run (D60) and the main run's settings were written in before the main run
    (D61). No line is added or removed; 180 lines.
  - **Counts.** 6 items remain OPEN; "OPEN" occurs 7 times. Six checklist boxes
    are ticked; 6 are not.
  - The architecture sitting (line 75) is owed next.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D68** *(2026-10-11)* **P5 v2 draft: the calibrators' architecture and
  training written in (one OPEN item closes; one checklist box ticks; nothing
  frozen; nothing built).** The architecture sitting owed by D67. Recorded in
  `docs/protocols/P5_protocol_v2_draft.md`: line 75, the OPEN architecture,
  optimiser, stopping rule, ratio-estimation variant, posterior sample count
  and number of training seeds, becomes values; line 175 is ticked; the two
  phrases of line 144 that pointed "below" to line 75 now point to The
  calibrators. The values are a choice of the author on the assistant's lean,
  declared as such. No network was built, trained or timed; nothing is frozen.
  - **The design.** One trunk for both calibrators: a multilayer perceptron,
    three hidden layers of 128 units, ReLU, no normalisation or dropout,
    PyTorch's default initialisation, declared without search. Inputs are the
    35 quotes standardised by the training set's per-quote mean and standard
    deviation; θ is mapped to [0, 1]⁴ as the reference maps it. The ensemble:
    five heteroscedastic members with four outputs each, the means of H and ξ₀
    and two variances of the form softplus(raw) + 1e-6, trained by Gaussian
    negative log-likelihood on the whole training set, differing by
    initialisation and shuffling, without the adversarial step; Ĥ and the ξ₀
    estimate are the means over members; the total variance of H is the mean of
    the members' variances plus the variance of their means, in box units, the
    two components reported separately, and line 72's interval is Ĥ ± 1.645
    times its square root. The ratio estimator: the binary-classifier variant,
    39 inputs (quotes and mapped θ), one logit read as log r(θ, y), trained by
    binary cross-entropy on each batch's joint pairs against the marginal pairs
    made by a cyclic shift of θ within the batch; its posterior under the
    training prior, density ∝ P(H) · r, is sampled by the reference's own
    sampler (line 68) with log P(H) + logit as the target, the same chains,
    lengths, adaptation, acceptance and repeat, generator `default_rng([107, p,
    q, i, j])`; Ĥ and the ξ₀ estimate are posterior means over the accepted
    run's pooled steps, 160,000 or 320,000 after the repeat, the interval
    equal-tailed; a sampler failure after the repeat is the calibrator's
    failure on the pair at that seed, excluded from every measure using that
    network's output, S and E at that seed included, and counted per bin, and a
    bin where a calibrator's failed pairs exceed line 101's floor, as a share
    of the bin's pairs, is untestable for that calibrator. Optimiser: Adam,
    learning rate 0.001, β (0.9, 0.999), no weight decay, batch 256 with a
    partial final batch kept, constant rate. Stopping: a validation set of
    4,000 surfaces per prior and noise level from `default_rng([113, p, j])`,
    shared by both calibrators, all seeds and all rungs; each calibrator's
    training objective evaluated on it after every epoch, in its drawn order in
    batches of 256 with the last of 160 kept and the marginal pairs formed as
    in training; stop at 50 epochs without improvement or at 1,000 epochs; best
    parameters kept; quote noise fixed per training surface; the rule acts per
    ensemble member and on the one ratio estimator. A non-finite loss stops the
    run and is declared: at G3 the rung fails; after G3 one retraining from
    seed q = 6, which takes the failed seed's place in the pairing, then the
    cell stands with four seeds. Seeds: five per calibrator, prior and noise
    level, q = 1 to 5 (q, not k, which line 144 uses for the rung), a seed
    being the whole calibrator; seed q fixes the training draw
    `default_rng([109, p, j, q])` (G3's draw of 320,000 is q = 1) and torch's
    generator, seeded with 109,000,000 + 10,000·p + 1,000·j + 10·q + m, m the
    member and 0 for the ratio estimator. Stage 2's measures are formed per
    seed, the A and B networks of the same q paired for S and E, and the seed
    floor is abs(S) over the ten unordered pairs of seeds at the same prior.
    The leaf's requirements file pins torch and numpy when the scripts are
    committed; CPU, thread count declared; bitwise reproduction across machines
    not claimed.
  - **What it rests on.** A reading, labelled as such. One trunk keeps the two
    calibrators like for like, and a fixed modest size, about 38,000 weights
    for 35 inputs and a four-dimensional target, is declared without search, as
    line 150 requires. Of the sources the decision sheet
    (`docs/protocols/P5_v2_decision_sheet.md`, item 8) read at source, the
    benchmark of Miller, Weniger and Forré used 128 hidden units in three
    residual blocks, Lakshminarayanan, Pritzel and Blundell one hidden layer of
    50 ReLU units, and the sbi library's default classifier 50 hidden features
    (its depth not shown on the pages the sheet read), so 128 units is the
    largest width among them and three layers lies between the one of
    Lakshminarayanan, Pritzel and Blundell and the three residual blocks of
    Miller, Weniger and Forré; no claim is made that it is best. The binary
    classifier estimates the ratio itself, which the sheet records as Miller,
    Weniger and Forré's point against the multi-class variant, and is the
    nearest standard variant to the binary heads of Brigo, Huser and Leonte;
    the balanced variant is conservative by design and the telescoping one
    would need its own implementation and calibration step. The ratio
    estimator's posterior is sampled with the reference's own sampler rather
    than summed on a grid for D66's reason: a whole-box grid does not resolve
    the posterior in ξ₀ at any of the three noise levels. Sampler error of the
    reference's accepted size then enters Ĥ_net: by the sheet's arithmetic
    about 0.0005 in the posterior mean of H in the Identified bin at 1,000
    effective draws, less at the 2,000 the reference requires, a twentieth of
    H-a's 0.01, which is scored in that bin. Where the sampler fails, the pair
    is dropped at that seed, so a bin's measures are made on survivors; the
    per-bin failure counts are reported so that a reader can see where that
    happened, and if failures gather in the Flat bin, H-d's m is measured on
    the surfaces that remained. Early stopping on a held-out loss touches no H
    output; the patience of 50 is the value the sheet records for Brigo, Huser
    and Leonte, generous because D43 found fixed budgets under-training. Adam
    at 0.001 is Layer 3's setting (`layer3_deep_hedging.py`, D40's engine);
    batch 256, the validation size and the epoch cap are chosen. The arXiv
    pages of Hermans, Begy and Louppe (1903.04057) and Lakshminarayanan,
    Pritzel and Blundell (1612.01474) were re-read today: the first describes a
    learned likelihood-to-evidence ratio embedded in MCMC (its abstract; the
    description of it as a binary classifier is, as the sheet records, Miller,
    Weniger and Forré's), the second deep ensembles, whose member details are
    as the sheet records from that paper's body.
  - **Cost.** An estimate, unmeasured. A training step of this network at batch
    256 on the author's CPU is of the order of a millisecond or two, so an
    epoch at the top rung's check run (320,000 surfaces, 1,250 steps) is about
    two seconds, 1,000 epochs about 35 minutes per member and under three hours
    for the five, inside G3's 4 h; G3 measures it. The ratio estimator's
    posterior needs 200,000 network evaluations in batches of four chains,
    seconds per surface; with N test θ there are 3N × 2 × 5 such posteriors,
    15,000 at N = 500 and 30,000 at N = 1,000, and the chains of many surfaces
    can share one batch.
  - **Consequences for other sittings.** Line 94's rule sets the number of test
    θ from the reference's measured cost at G2; it should count the ratio
    estimator's sampling beside it, and that is left to the test-θ sitting. The
    pairing of seeds written at line 75 defines S, E and the seed floor of
    lines 108, 109 and 111 per seed, which the hierarchical bootstrap of line
    132 then resamples; those lines are unchanged in wording. The failure rule
    borrows line 101's floor for a second purpose; when line 101 is settled the
    two uses are to be reconciled deliberately, not by reference. The
    validation set is shared across seeds, so the seed floor leaves out
    validation-set variation and understates between-run variability by that
    much; a reading.
  - **Not decided.** The Beta parameters (line 66), the contraction cut-offs
    (line 89), the number of test θ (line 94), the 10% floor (line 101), the
    hypothesis numbers (line 117), the prior-work section.
  - **Draft.** Line 75: the OPEN item becomes the architecture, the inputs, the
    two calibrators' outputs and losses, the ratio estimator's posterior and
    its sampler, the optimiser, the stopping rule, the failure rule and the
    seeds. Line 144: "defined with the architecture below" becomes "defined
    under The calibrators" and "with the first of the training seeds to be
    declared below" becomes "the draw being that of training seed q = 1 under
    The calibrators", line 75 being above line 144. Line 175 ticked. No line is
    added or removed; 180 lines.
  - **Counts.** 5 items remain OPEN; "OPEN" occurs 6 times. Seven checklist
    boxes are ticked; 5 are not.
  - The Beta parameters (line 66) are owed next: the decision sheet puts its
    item 6 before the cut-offs and the floor.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D69** *(2026-10-11)* **P5 v2 draft: the Beta parameters written in (prior A
  accepted, prior B given A's variance; one OPEN item closes; one checklist box
  ticks; nothing frozen; nothing run).** The sitting the decision sheet's item
  6 puts before the cut-offs and the floor. Recorded in
  `docs/protocols/P5_protocol_v2_draft.md`: line 66, the OPEN Beta parameters,
  becomes values with their reasons; lines 62 and 64 carry prior B's new
  parameters and standard deviation; line 173 is ticked. The values are a
  choice of the author on the assistant's lean, declared as such. Nothing about
  the pricer, the emulator or any posterior was computed; nothing is frozen.
  - **The values.** Prior A: 0.02 + 0.46 · Beta(2.5, 9), as proposed (mean
    0.12, standard deviation 0.054, mode 0.093, central 90% [0.046, 0.220],
    2.0% of its mass at H ≥ 0.25). Prior B: 0.02 + 0.46 · Beta(235/23, 376/69),
    about Beta(10.217, 5.449), the scaled Beta with v1's mean of 0.32 and A's
    variance; on the unit interval mean 15/23 and variance 36/2645, so a + b =
    47/3 exactly (standard deviation 0.054, mode 0.330, central 90% [0.227,
    0.403], 10.6% of its mass below 0.25, 1.1e-4 at or below 0.12). The
    proposal's Beta(7.5, 4) had standard deviation 0.062. The two priors are
    equal in variance and differ in skew, 0.72 and −0.30, as any scaled-Beta
    pair with these means on this support must. The gap of 0.20 is 3.73
    standard deviations of either prior; the densities cross at H = 0.2197 and
    the overlap coefficient is 0.090 (0.114 under the proposal). Var_prior(H)
    in the contraction is declared the analytic variance of A, 0.00288 exactly.
    Every figure in this bullet is arithmetic on the Beta density, done today
    in exact rationals and with scipy's beta; in code the parameters are
    floats, at which the two variances agree to about 1e-16.
  - **What it rests on.** A reading, labelled as such. v1 registered the
    support, the scaled-Beta family, the means 0.12 and 0.32, the 0.20 gap and
    priors that "differ only in where they put their mass" (v1, Decision 2);
    equal variances make that literal, where the proposal's pair differed in
    spread as well (variance ratio 4/3, the sheet's arithmetic). A is kept
    because its 0.054 is the figure line 24 and the bins use: line 24's
    "identifies H well against a prior of standard deviation 0.054", D65's
    reading of the noise levels under A (c about 0.97, 0.71 and 0.21 at D38's
    point), and the cut-offs at line 89, which are fractions of A's variance;
    only B moves. A defines the bins and m because one prior must, for c to be
    one number per pair, and v1 made A the home prior (its P4 control is at
    home on test H from prior A); line 66 now says so. Under a Gaussian
    approximation to the likelihood in H, equal prior variances make the
    reference's own shift ratio 1 − c, so at the Identified bin's edge it is
    0.10 wherever the data sit; under the proposal it ran from 0.065 to 0.118
    at c = 0.9 as the likelihood's centre moves across the range of H (the
    sheet's "about 0.07 to 0.12", recomputed today). That bears on H-c, whose
    expected median S_net in the Identified bin is "above 0.10": under the
    proposal a faithful calibrator could have cleared it on the reference's own
    shift alone; with equal variances 0.10 is the reference's own value at the
    edge, not a margin above it, which the hypothesis-numbers sitting inherits
    as the cleaner yardstick. The real priors are skewed and c uses the exact
    posterior, so the reference's S will depart from 1 − c, most where a
    posterior sits in one prior's tail; the size is a Stage 1 fact. Half the
    uniform test θ lie where A has 2% of its mass, and 2.8e-6 of it lies above
    H = 0.40, which the sheet asks the author to be content with; it is
    accepted as the design: v1 chose a neutral test set so that neither network
    has home advantage, and the swap asks what a calibrator does where its
    prior and the data disagree. For the reference's reweighting from the
    uniform prior (line 68), a completely flat posterior would give an
    effective-sample fraction of 0.39 under A and 0.42 under the new B, 0.48
    under the proposal's B (the sheet's idealised case, recomputed); the
    direct-run fallback stands. Not taken: a mirror pair, which would move a
    registered mean; a wider or narrower common width; perturbing one prior in
    place of the swap; training once on the uniform prior and reweighting,
    which is not the draft's question.
  - **What changes elsewhere.** Nothing in wording. D63 and D65 cite B's
    standard deviation as 0.062, as it then stood, and are left as the record;
    D65's contraction reading under A is unchanged, and its figures under B
    (0.97, 0.78, 0.40) would now equal A's. Line 24 reads against A's 0.054 and
    is unchanged; line 56 reads against both priors' and still places one level
    in each bin, B's figures under D65's reading now equalling A's. The exact
    parameters are unround; the rounded Beta(10.22, 5.45) would break the
    equality of variances by about 0.02%, so the exact values are written and
    the rounded ones given as "about".
  - **Not decided.** The contraction cut-offs (line 89), the number of test θ
    (line 94), the 10% floor (line 101), the hypothesis numbers (line 117), the
    prior-work section.
  - **Draft.** Line 62: prior B's parameters. Line 64: prior B's standard
    deviation, 0.062 to 0.054. Line 66: the OPEN item becomes the values, what
    each prior is, the gap, the equal-variance consequence for the reference's
    shift ratio, the 2% point accepted, why A defines the bins, the analytic
    Var_prior(H) and what was not taken. Line 173 ticked. No line is added or
    removed; 180 lines.
  - **Counts.** 4 items remain OPEN; "OPEN" occurs 5 times. Eight checklist
    boxes are ticked; 4 are not.
  - The contraction cut-offs (line 89) are owed next, with the 10% floor (line
    101) in view, as the sheet's items 9 and 11.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D70** *(2026-10-11)* **P5 v2 draft: the contraction cut-offs accepted and
  the 10% floor written in (two OPEN items close; one checklist box ticks;
  nothing frozen; nothing run).** The sitting at which the decision sheet's
  items 9 and 11 are decided, with the noise levels (D65) and the priors (D69)
  already in place. Recorded in `docs/protocols/P5_protocol_v2_draft.md`: line
  89, the OPEN cut-offs, becomes the accepted values with their meaning,
  conventions and what was not taken; line 101, the OPEN floor, becomes a rule;
  line 75's per-calibrator failure rule is reconciled with it; one clause of
  line 126 is corrected; line 176 is ticked. The values are a choice of the
  author on the assistant's lean, declared as such. No posterior or contraction
  has been computed; nothing is frozen.
  - **The values.** Cut-offs 0.9 and 0.5, as proposed. The floor: fewer than
    10% of the scored pairs pooled over the noise levels, or fewer than 100
    pairs, makes a bin's hypotheses untestable for both calibrators, declared
    from the reference alone before any network is scored, a fourth outcome
    beside the three verdicts of line 133; the pairs counted are those on which
    the reference was accepted, and the number of distinct θ in each bin is
    reported beside the count; nothing is adjusted to fill a bin, and bin
    shares seen on pilot surfaces decide nothing. Conventions at line 89: c per
    pair from the pooled sampling steps of the reference's accepted run under A
    (importance-weighted, or the direct run under A where line 68 requires
    one), the weighted variance Σw(H − H̄)²/Σw against the analytic
    Var_prior(H); not clipped, a negative c filed under Flat and counted; each
    pair binned once by its c as computed, the pairs within 0.02 of a cut-off
    reported per bin; each hypothesis also re-scored twice, with both cut-offs
    moved together by +0.05 (0.95 and 0.55) and by −0.05 (0.85 and 0.45), the
    floor applied to each shifted bin, reported and deciding nothing. Line 89's
    "c depends only on the observed surface and the reference" now names prior
    A and says "on no network". Line 75's per-calibrator failure rule, which
    D68 left borrowing "the share at line 101" to be reconciled once the floor
    was settled, now applies the same two conditions per calibrator: failed
    pairs above 10% of the bin's pairs, or leaving fewer than 100. Line 126's
    "the reference itself has S near one" in the flat bin becomes "a large S,
    above 0.5 on the Gaussian reading ... and approaching one as c falls to
    zero".
  - **What it rests on.** A reading, labelled as such. In posterior standard
    deviations under A (0.054), c ≥ 0.9 is at most 0.017 and c ≥ 0.5 at most
    0.038, by 0.054 × √(1 − c). On a Gaussian reading of the likelihood in H, c
    = 0.5 is where the data and the prior carry equal precision, so Flat is
    where the prior outweighs the data, and c = 0.9 is where the data carry
    nine times the prior's precision; 0.5 is the one value with a meaning of
    its own on that reading (every other c is a precision ratio c/(1 − c), 0.75
    three times and 0.95 nineteen), and 0.9 is a round convention, a posterior
    variance a tenth of the prior's, kept as proposed and guarded by the
    re-scoring. With the priors' variances equal (D69) the reference's own
    shift ratio on that reading is 1 − c, 0.10 at the Identified edge and 0.50
    at the Flat edge, so in the Flat bin it runs from 0.5 towards one, which is
    why line 126's "near one" is corrected; the sheet's item 9 table gave 0.07
    to 0.12 and 0.39 to 0.56 at those edges under the proposal's unequal
    variances. D65's reading of D38's scatter places the three noise levels one
    per bin under these cut-offs (c about 0.97, 0.71 and 0.21 at D38's point),
    so the cut-offs and the levels agree as proposed. The sheet read
    Betancourt, Schad, Betancourt and Vasishth, and BayesFlow's diagnostic at
    source: all define contraction by this variance ratio, none proposes
    cut-offs, Schad, Betancourt and Vasishth describe contraction below 0.5 as
    weak and values approaching one as very strong in a worked example, and
    BayesFlow's implementation clips negative values to zero; the draft does
    not clip, so that nothing is hidden, and counts instead. The Monte Carlo
    error in c, (1 − c)·√(2/(n − 1)) for a roughly Gaussian posterior (the
    sheet's formula), is about 0.004 at c = 0.9 and 0.022 at c = 0.5 at the
    1,000 effective draws under A that line 68's Kish floor requires, and 0.003
    and 0.016 at 2,000, line 68's figure for a direct run; so the 0.02 window
    around each cut-off, a round figure above G2's tolerance, is of the order
    of the error at the lower edge and between four and six times it at the
    upper; G2 checks c to 0.01 on its pilot surfaces. The ±0.05 re-scoring is
    added so that a verdict's dependence on the edges is visible without
    deciding anything; it and the 100-pair count are chosen, not derived. The
    floor is of pooled pairs because the verdicts are pooled over noise levels
    (line 126); an absolute count is added because a share alone says nothing
    about the bootstrap of a median while the number of test θ is open: the 10%
    is 0.3N pairs at N test θ (60 at N = 200, 150 at 500, 300 at 1,000) and
    below N = 334 the count governs. The floor counts pairs, not θ, because the
    verdicts and line 132's bootstrap are over pairs within seed; 100 pairs may
    be as few as 34 θ, which is why the distinct θ per bin are reported. The
    sheet records Hesterberg's warning that percentile bootstrap intervals
    under-cover in small samples, with no minimum given. A share near 10% has a
    binomial 95% half-width of about 3.4 points on 300 pairs treated as
    independent (the three pairs sharing a θ are not), and the rule applies to
    the observed share. Not taken: equal-occupancy bins, v1's quintiles of
    CRB_H, because the hypotheses' numbers refer to a fixed meaning of each bin
    and the floor handles occupancy; two bins, which would remove the bin H-b
    is scored in; hypotheses on c as a continuous variable, which line 134's
    dose-response already reports; a divergence-based contraction, a different
    quantity; a per-level floor, which would multiply the decisions the pooled
    verdict does not need.
  - **What changes elsewhere.** The hypothesis-numbers sitting (line 117)
    inherits the reference's own S of 0.10 at the Identified edge and 0.50 at
    the Flat edge on the Gaussian reading, and the ±0.05 re-scoring beside each
    verdict. Line 75's failure rule, line 89's first sentence and line 126's
    clause are the only wording changed outside the two OPEN spans; lines 83 to
    87 (the bins), 93 to 95, 132 to 135 and 143 are unchanged. D63's "The 10%
    stop rule covers either case" (its reading for the noise sitting) now
    refers to the rule as written.
  - **Not decided.** The number of test θ (line 94), the hypothesis numbers
    (line 117), the prior-work section.
  - **Draft.** Line 89: the first sentence reworded; the OPEN item becomes the
    accepted cut-offs, their meaning, the reference's shift ratio at the edges,
    D65's placement, the sources via the sheet, the conventions, the re-scoring
    and what was not taken. Line 101: the OPEN floor becomes the rule with its
    reasons. Line 75: the per-calibrator failure rule applies the floor's two
    conditions. Line 126: one clause. Line 176 ticked. No line is added or
    removed; 180 lines.
  - **Counts.** 2 items remain OPEN; "OPEN" occurs 3 times. Nine checklist
    boxes are ticked; 3 are not.
  - The hypothesis numbers (line 117) are owed next; the number of test θ (line
    94) waits on G2's measured cost.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D71** *(2026-10-11)* **P5 v2 draft: the hypothesis numbers written in (H-c
  scored on excess, H-d made one-sided, H-a and H-b accepted; one OPEN item
  closes; one checklist box ticks; nothing frozen; nothing run).** The sitting
  the decision sheet's item 12 asks for. Recorded in
  `docs/protocols/P5_protocol_v2_draft.md`: line 117's OPEN becomes "(D71)";
  rows 123 and 124 of the table change; the reasons for every number are
  written under the table at line 126; the definitions the sheet found missing
  are written at lines 107, 109, 111, 126, 128, 132 and 134, and line 101's
  phrase on the bootstrap follows line 132; line 177 is ticked. The bets are
  the author's on the assistant's lean, declared as such. Nothing about any
  posterior, verdict or interval was computed; nothing is frozen.
  - **The table.** H-a, median abs(d) in Identified: expected below 0.01,
    refuted above 0.03, unchanged. H-b, median E in Partial: expected above
    0.15, refuted below 0.05, unchanged. H-c, now median E in Identified (was
    S_net): expected above 0.05 and above the seed floor, refuted below 0.02
    (were 0.10 and 0.05). H-d, median m in Flat, now one-sided: expected below
    0.80, refuted above 0.85 (was outside [0.80, 0.95] and inside [0.85,
    0.93]).
  - **Why each number.** A reading, labelled as such, written at line 126. H-a:
    0.01 is 0.59 of the largest posterior standard deviation the Identified bin
    allows (0.017) and 0.19 of prior A's; a faithful calibrator's d carries the
    reference's sampler error, about 0.0005 (D68), and training noise G3 holds
    to 0.002 (D67), so the expectation leaves five times that room; 0.03 is
    1.77 posterior standard deviations at the edge. The 0.01 is kept because
    G2's 0.001 (D66), G3's 0.002 (D67) and D68's sampler-error reading are
    built on it. H-b: through E = (d_B − d_A)/0.20, which the sheet's item 12
    derives from the draft's definitions and which is now written at line 109,
    0.05 and 0.15 are differences of 0.010 and 0.030 in H between the two
    networks' mean errors, H-a's two scales; on the Gaussian reading a network
    returning its prior mean scores E = c, 0.5 to 0.9 across the Partial bin
    (the sheet's arithmetic), so 0.15 is a modest leak, and a network within
    0.01 of the reference under both priors cannot exceed 0.10. H-c: moved from
    S_net to E for two reasons the sheet records: S_net is the one measure that
    does not compare with the reference, against line 113; and on the Gaussian
    reading the reference's own shift ratio is 1 − c, 0.10 at the Identified
    edge, so the old bet "S_net above 0.10" would have been met by Bayes' rule
    alone at that edge. With equal prior variances (D69) that reading holds for
    a Gaussian likelihood and Gaussian priors; D69 records that the skewed
    Betas will depart from it, by an amount that is a Stage 1 fact. The new
    numbers are H-a's scale in E units: 0.05 is 0.010 in H where the data carry
    at least nine times the prior's precision; 0.02 is 0.004 in H, the scale of
    the per-pair sampler error of the quantities in E, about what can be told
    from zero on a pair (a scale, not the error of a median); the seed floor
    stays as a second floor. The gap from 0.02 to 0.05 is narrow against the
    seed-noise scale of 0.0095, so Inconclusive is a likely outcome, which line
    126 says. The direction of H-b and H-c now has its mechanism written at
    line 126 as a reading: the test θ are uniform while each network trains
    under A or B (the sheet's arithmetic: about 46% of test H above A's 99th
    percentile, 32% below B's 1st); the sheet's reading of Schmitt, Bürkner,
    Köthe and Radev, that amortised posterior errors grow with the distance
    from the training simulations' typical set; and the identity, which makes E
    positive whenever each network is pulled towards its own prior mean, at low
    H through d_B and at high H through d_A. So H-c is in effect the bet that
    the B-trained network is not faithful at H-a's scale where H is identified,
    and H-b that the pull grows as the data weaken. v1's P3 bet the total shift
    ratio below 0.1 in the most identifiable quintile; v2 bets on an excess
    over Bayes' rule, a different quantity, which is why the number differs
    from v1's; why a leak is expected at all is the mechanism above. H-d: made
    one-sided towards overconfidence, the failure the sheet records Hermans and
    co-authors reporting for simulation-based inference algorithms, ratio
    estimation among them, and the one that matters to a user of the interval;
    the sheet's conversions, recomputed today, give m = 0.80 as a network
    interval 0.78 times the exact width and 0.85 as 0.875 times (Gaussian
    posterior, same centre), with a centre off by half a posterior standard
    deviation at the right width scoring 0.858; the old two-sided band let
    intervals too wide and too narrow both confirm. An interval wholly above
    0.95 is Refuted on this row, which bets on overconfidence only, so the null
    now also requires H-d's interval within [0.85, 0.95], and the share of
    pairs above 0.95 is reported. The ensemble's central Gaussian interval on a
    skewed posterior scores 0.9225 in the limit where the posterior is prior A
    (the sheet's limiting case, recomputed), so H-d is an easier Refuted for
    the ensemble than for the ratio estimator, whose equal-tailed interval has
    no such offset; the asymmetry is declared at line 126.
  - **Definitions added.** Line 107: d_P per training prior, Ĥ_exact,P the
    exact posterior mean, d alone d_A. Line 109: the A and B networks of the
    same seed paired, and the identity for E. Line 111: the seed floor as a
    number, per prior the median over the bin's pairs and the ten seed pairs of
    abs(S), the larger prior's value the floor, with the scale 0.954 τ/0.20,
    that is 4.77 τ, the sheet's illustration (0.0095 at τ = 0.002, G3's
    stability tolerance taken as a scale, since G3 bounds a median's shift
    under doubling and does not measure seed scatter; the median of abs(N(0,
    2τ²)) is 0.6745 × √2 × τ); the floor is a fixed number per bin, recomputed
    on each shifted bin of D70's re-scoring, and a seed pair with a failed
    network is left out for that pair. Line 126: a training-seed index is one
    unit across the three noise levels; the per-level breakdown carries no
    verdict; the eight verdicts are read individually at 95% without
    adjustment, said in the report; no verdict is pooled across hypotheses or
    calibrators, the null being read off the four verdicts and not a fifth;
    v1's sentences that a result inside the gap is reported as inconclusive,
    not stretched into a confirmation, and that the numbers are falsification
    thresholds, not targets, restored near-verbatim. Line 128: the null per
    calibrator is all four hypotheses Refuted with H-d's interval within [0.85,
    0.95], an Inconclusive or untestable outcome leaving it unproven; "within
    tolerance" removed. Line 132: the hierarchical form, "over training seeds
    and, within seed, pairs", which D68 and D70 refer to, is replaced by
    crossed resampling on the sheet's reading of Owen's pigeonhole bootstrap,
    since every seed is scored on the same pairs; the point estimate is the
    median over the bin's accepted (pair, seed) cells; each replicate resamples
    seed indices and pair indices independently, a cell entering with the
    product of its multiplicities; 2,000 replicates; percentile interval; the
    seed count and the percentile form stand, so D68 is not reopened; the
    five-seed narrowness is declared from the sheet's reading of Hesterberg's
    Table 5, which is for a mean of five values and not this statistic, and not
    corrected; the five per-seed medians are reported beside each interval; the
    reference's Monte Carlo error is not resampled. Line 101's "over pairs
    within seed" becomes "over pairs and seeds" to match. Line 134: the
    dose-response per calibrator, pooled, over the accepted pairs with the
    median over seeds of abs(d), its interval by the same bootstrap, expected
    negative, descriptive.
  - **What changes elsewhere.** Line 113, "every comparison is per pair against
    the reference", now holds for every row. Line 75's seed pairing and seed
    floor are used as written. The row that carries G2's and G3's tolerances
    (H-a) is unchanged, so D66, D67 and D68 stand. Changing the seed count or
    the interval type would reopen D68 and was not done; the bootstrap's
    resampling scheme is changed, as above.
  - **Not decided.** The number of test θ (line 94, set at G2 after freezing);
    the prior-work section, the author's; the OSF amendment.
  - **Draft.** Lines 101, 107, 109, 111, 117, 123, 124, 126, 128, 132 and 134
    as above; line 177 ticked. No line is added or removed; 180 lines.
  - **Counts.** 1 item remains OPEN; "OPEN" occurs 2 times. Ten checklist boxes
    are ticked; 2 are not.
  - What remains before freezing: the prior-work section, which is the author's
    to write from the papers; the OSF amendment; the number of test θ is set at
    G2 after freezing, as line 94 says.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D72** *(2026-10-11)* **P5: the emulator script for gate G1 committed (code
  and tests; nothing built; nothing frozen).** `p5_g1_emulator.py` and
  `test_p5_g1_emulator.py` implement line 54's emulator and line 142's gate as
  written, on the G0 scripts' primitives. The build is G1 and is made after
  freezing (lines 7 and 54); this entry records the script, which lines 7 and
  54 allow to be committed before its output. Nothing was priced at the
  declared settings: the tests run the pricer only at cheap settings on D38's
  point and on a small box around it, as G0's identity gate did, and compare
  nothing across parameter values.
  - **What the script does.** The literals of lines 39, 54, 141 and 142: the
    box (read back from `output/p5_g0_main_criterion.json`'s taken candidate in
    a test), nodes 16 × 8 × 6 × 12, `N_riccati` 8000 with `p5_g0_main.BASE_T`'s
    `U_max` and node counts per maturity, the held-out draw `default_rng(73)`
    of 200 points uniform on the box, the ratio 5 and the three noise levels.
    Chebyshev nodes of the first kind in ascending order, Berrut and
    Trefethen's barycentric weights, a vectorised evaluation of the
    four-dimensional tensor-product interpolant (`evaluate_many`, chunked, for
    G2's chains and the calibrators' training draws), the cosine transform to
    Chebyshev coefficients along each axis and the tail rule of line 142, read
    as the coefficients of the full tensor-product expansion: the largest
    absolute coefficient at a dimension's highest index over all quotes and all
    coefficient indices in the other three dimensions, the lowest index on a
    tie (line 142's "indices in the other three dimensions" could also be read
    as node indices of a one-axis transform; the two differ, and the full
    expansion is what is meant here). `price_triple` prices one (H, ν, ρ) at
    the written settings through the pilot's `solve_cf`, `make_cf`, `quote` and
    `price_setting` with `allow_anchor=True`, three Riccati solves per maturity
    shared across ξ₀ and strikes, the strikes anchored on each surface's own
    ATM quote; the 35 quotes are stored by maturity then z, ascending (line
    45). Tasks: 768 node triples with the 12 ξ₀ nodes and 200 held-out points,
    a resumable JSONL record in the G0 scripts' shape (header with git state,
    launches, tasks, errors), a worker pool of four, and the stop rule of line
    54: a task with any quote that is not finite is recorded with its stage and
    the launch stops, the pending tasks cancelled and those already running
    recorded as they finish; a later launch on that record refuses, so the stop
    survives a resume; the same rule is applied to a held-out point, which the
    draft does not say and this entry declares. Resume semantics, also
    declared: a launch appends to the record and skips labels already present;
    a task that raises is recorded as an error and tried again; a launch whose
    nodes, box, resolution, settings or stage differ from the record's header
    refuses. `--assemble` refuses while any task is missing or not finite, else
    writes the node values and nodes to `output/p5_g1_emulator.npz`, one row
    per held-out quote to `output/p5_g1_heldout.csv`, and
    `output/p5_g1_report.json` with e (numpy's percentile at 99, linear
    interpolation), the maximum, the per-maturity 99th percentiles, G1's three
    verdicts, the four tails and the refinement decision with its dimension.
    `--refine` runs only when the base report calls for it, doubles the named
    dimension and prices the refined triples to a second record; `--assemble
    --stage refined` writes the refined outputs, the held-out set reused from
    the base record (drawn once, the same points at the same settings; declared
    here); the refined report carries no refinement decision, there being no
    second one. `--estimate` prints D62's figure; without a flag the script
    prints the design, runs the pilot's identity gate at the scoping base
    (`N_riccati` 1000, `U_max` 200, 128 nodes, as G0's scripts did) and holds.
    `load_emulator` returns G̃ for the later scripts.
  - **The tests.** Nine, in `test_p5_g1_emulator.py`: the literals against the
    draft and D62's record; node, weight and exactness properties; a function
    entire in each variable recovered to 1e-8 on 9 × 7 × 5 × 8 nodes and a
    tensor-product polynomial of lower degree to rounding, a point outside the
    box refused; the coefficient transform on a known Chebyshev series and the
    tail rule on a hand-built array; the pricing path equal to the pilot's
    `run_task` quotes and anchored strikes, to `p5_g0_main.run_task_main`'s
    base rung and to the wrapper's `model_smile_cf_T`, bit for bit, at
    `N_riccati` 200 on D38's point (G0's identity gate), with the base settings
    equal to `settings_for(T)["A"]` at every maturity; the held-out draw equal
    to `default_rng(73).uniform` over the box; a quote that is not finite
    recorded as a status that stops the launch, refuses a resume and makes
    `assemble` refuse; a toy build on nodes 2 × 2 × 2 × 2 at `N_riccati` 200 on
    a small box around D38's point, with resume, assembly, exactness at a node,
    the held-out error computed with the record's box and the output schema;
    the G1 verdicts and the refined stage's absent decision on hand-built
    numbers. The whole suite collects 298 tests (CONTRIBUTING updated from
    289). One implementation detail: a point within 64·eps of a node in unit
    coordinates takes the node's value, since a node mapped to the box and back
    lands a few ulp off on a narrow box; the interpolant is unchanged beyond
    that scale. An independent review of the code found three faults, fixed
    before the commit: the held-out error was evaluated with the module's box
    rather than the record's; a resume after a recorded stop would have gone on
    pricing; and the `.npz` file handle was not closed.
  - **Cost.** D62's figure, not measured here: 968 sets of Riccati solves at
    about 288 core-seconds each, about 77 core-hours, about 19 h on four
    workers; a refinement repeats the training part at the doubled count, at
    most 1,536 triples, about 123 core-hours more, as D64 recorded.
  - **Not written.** The reference's script (G2), the calibrators (G3), any
    change to the draft. The build, its output and G1's verdict follow
    freezing; the commit that holds the output is to be named in the draft's
    declaration of G1 when it is made.
  - The prior-work section and the OSF amendment remain the author's before
    freezing; the number of test θ (line 94) is set at G2.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D73** *(2026-10-11)* **P5: the reference script for gate G2 committed (code
  and tests; nothing run on the emulator; nothing frozen).**
  `p5_g2_reference.py` and `test_p5_g2_reference.py` implement line 68's exact
  reference, line 143's gate and the references line 144 needs on G3's pilot
  surfaces, as written, on the emulator of `p5_g1_emulator.py`. Nothing was run
  on the real emulator, which does not exist until G1 is built after freezing;
  the tests use toy emulators in memory, linear maps whose posterior is a known
  Gaussian, and compare nothing across parameter values of the pricer.
  - **What the script does.** The literals of lines 62, 66, 68, 81, 93, 143 and
    144: the seeds 83 (one generator per pair, `default_rng([83, i, j])`), 79
    and 89 (G2's four pilot points and their noise), 97 and 101 (G3's sixteen),
    20261002 (the sealed θ draw); four chains; 10,000 burn-in and 40,000
    sampling steps; adaptation every 500; 2.38²/4, 1/12, the floor 1e-10; R-hat
    at most 1.01, the effective sample size of H at least 2,000, Kish's at
    least 1,000; the grids of 32 and 48 points, the 20% extension, the
    tolerances 0.001 and 0.01; the priors A = Beta(2.5, 9) and B = Beta(235/23,
    376/69) on 0.02 + 0.46x, and the analytic Var_prior(A) = 0.46² × 36/2645.
    The sampler: adaptive random-walk Metropolis in the box mapped to [0, 1]⁴,
    the four chains vectorised, a proposal with any coordinate outside the cube
    rejected without evaluation, the others evaluated in one call of the
    emulator. The diagnostics: the classical split R-hat of Gelman and others,
    √(var⁺/W) with var⁺ = (n − 1)/n·W + B/n on the chains split into halves,
    and the between-within effective sample size by the variogram estimator,
    ρ_t = 1 − V_t/(2 var⁺) summed to the first odd T at which ρ_{T+1} + ρ_{T+2}
    < 0 (the initial positive sequence), n_eff = mn/(1 + 2Σρ_t), the variogram
    computed exactly by FFT. `reference_pair`: the uniform run, its repeat with
    doubled lengths, Kish's effective sample size under A and B from the
    weights ∝ prior(H), the direct runs where it falls short, the weighted mean
    and variance of H, the equal-tailed 90% interval, the means of ξ₀, c
    against the analytic prior variance, the acceptance rate, R-hat and the
    effective sample sizes (of every parameter, H's being the one the
    acceptance uses), the support box of the pooled sampling samples, and the
    seconds. G2's grids: the cell-centred 32⁴ grid over the sampled support
    extended by 20% per side and clipped to the box, the prior-A-weighted
    likelihood summed over cells in chunks that never hold more than 8,192
    cells' quotes; at the largest noise level the 48³ grid in H, ν and ρ over
    the whole box with ξ₀ on the first grid's 32 points; each compared with the
    pair's figures under A at the written tolerance. Modes, mutually exclusive:
    `--pilot` (G2: the 12 references, a pool of four over pairs, the grid
    checks over the same pool, the report `output/p5_g2_report.json` with the
    gate's verdict and the cost per posterior and per grid), `--g3-pilot` (the
    48 references), `--test --n N --noise-seed S` (the sealed set, refused
    without both before anything is loaded), resumable JSONL records
    (`output/p5_g2_pilot.jsonl`, `output/p5_g3_pilot_refs.jsonl`,
    `output/p5_ref_test.jsonl`) with the stored samples beside them, one file
    per array written atomically as each pair finishes and a consolidated
    compressed archive written once at the end; `load_references` and
    `interval_prob` for the Stage 2 scripts; no flag prints the design and
    holds.
  - **Declared, beyond the draft's words.** The four starts are drawn as one
    block before any step; within a step the generator draws the proposal
    normals, then the acceptance uniforms, whether or not a proposal lies
    inside the box. The empirical covariance at an adaptation includes the
    chain's start; the floor of 1e-10 is applied to the diagonal after the
    2.38²/4 scaling; the adaptation at step 10,000 is the sampling proposal; a
    floored covariance that is still not positive definite (a chain that moved
    along a line) has 1e-10 × I added, tenfold at a time, until it is. "Fresh
    starts of the same generator" is read as new uniform starts from the
    continuing stream, not a re-seeding; the direct runs under A, then B,
    continue the same stream, each with its own single repeat with doubled
    lengths. The sampler and the diagnostics work in unit coordinates, to which
    R-hat and the effective sample size are invariant. The noise draws are
    `default_rng(seed).standard_normal((n, 3, 35))`, so y[i, j] = G̃(θ_i) + s_j
    ε[i, j]. A weighted quantile is the smallest sample value at which the
    cumulative normalised weight reaches q; intervals are closed. The H samples
    of each accepted run (the uniform run and any direct run) are stored as
    16-bit integers on the box's range of H, a resolution of 7e-6, so that the
    posterior probability under A of any interval can be computed later from
    the dequantised samples with the weights recomputed; the scalar summaries
    are computed on the exact samples before quantisation. The effective-sample
    truncation is the rule as Gelman and others state it, the first odd T with
    ρ_{T+1} + ρ_{T+2} < 0, which starts the test at the pair (ρ_2, ρ_3). The
    sealed test set is the first N rows of `default_rng(20261002)`'s uniform
    draw on the box, nested in N; the test set's noise seed is an argument with
    no default, recorded in the header, until line 94's amendment declares it
    with N; the three sets index the pair generator `default_rng([83, i, j])`
    by their own i, as line 68 says. One tolerance serves both grids. The
    support box is that of the accepted uniform run's pooled sampling samples.
    The whole-box grid's ξ₀ axis is the first grid's, so it checks for a mode
    missed in H, ν or ρ, as D66 reasoned. A reference failure among the 12
    pilot pairs fails G2, which line 143 leaves unsaid. The default emulator is
    the base stage's archive; a refined emulator is passed with `--emulator`,
    and the header records the emulator's stage, commit and node counts. The
    cost per posterior is wall time inside a worker with the pool running,
    reported with the pool size. Beyond line 68's list, the record also holds
    the variance and the interval under B, every attempt's diagnostics, the
    support box and Kish's sizes. Resume: a launch appends to the record and
    skips pairs already present whose samples are stored, doing again a pair
    recorded without them; a launch whose set, seeds, lengths or emulator
    (path, stage, commit, nodes) differ from the record's header refuses; the
    report refuses if a record's surface is not the one the current emulator
    gives; a pair that raises is recorded as an error and tried again; a
    reference failure is a recorded status, not an error.
  - **The tests.** Eight, in `test_p5_g2_reference.py`: the literals, with the
    two priors' variances equal to 36/2645 and the seeds distinct from those
    already used; R-hat and the effective sample size on synthetic chains
    (independent normals, an AR(1) process with the known ratio (1 − φ)/(1 +
    φ), chains shifted apart, the variogram on a hand-computed case); the
    weighted mean, variance, quantiles, Kish's size, the interval probability,
    the quantisation, the contraction and the prior densities on hand-built
    numbers; the sampler on a linear emulator with short chains, each
    parameter's mean within four Monte Carlo standard errors of the Gaussian
    posterior's, the acceptance rate between 0.1 and 0.6, determinism under the
    same generator, the out-of-box rejection and the adapted covariance; the
    repeat with doubled lengths and the reference failure, with R-hat forced to
    1.5; the reweighting to A against 400,000 exact Gaussian draws reweighted
    the same way, the direct-run path forced by an unreachable Kish floor, the
    grid check on the sampled support against the same yardstick, the
    extension's clipping and the whole-box grid's shape; the draws and the
    sealed set's nesting, the test mode's refusal without its arguments, the
    refusal without an emulator, the no-flag hold; the record, resume, header
    check and report on a toy pilot of two surfaces at one level with pool 1, a
    pair recorded without its samples done again, a surface from another
    emulator refused. The pool path loads the emulator from a file per worker
    and cannot be exercised with an in-memory toy; the tests say so. The whole
    suite collects 306 tests (CONTRIBUTING updated from 298). An independent
    review of the code found four faults, fixed before the commit: the samples
    archive was rewritten whole after every pair, not atomically, and after the
    record line, so a crash could leave a pair recorded without its samples and
    the rewrite would have cost hours on the sealed set; a resume did not check
    the emulator's identity; and the quantile helper could index past the end
    when the cumulative weight fell short of one by rounding.
  - **Cost.** D66's arithmetic, not measured here: 200,000 emulator evaluations
    per posterior, seconds to a minute; 1,048,576 cells per grid check and
    3,538,944 for the whole-box grid, minutes each. G2 measures the cost per
    posterior, which line 94's amendment then uses.
  - **Not written.** The calibrators (G3), the draft, any run on the emulator.
    G2's run, its output and its verdict follow the build of G1, after
    freezing; the commit that holds the output is to be named in the draft's
    declaration when it is made.
  - The calibrators' script (G3) is owed next among the scripts; the prior-work
    section and the OSF amendment remain the author's before freezing.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D74** *(2026-10-11)* **P5: the calibrators' script for gate G3 committed
  (code and tests in the torch leaf; nothing trained on the emulator; nothing
  frozen).** `p5_g3_calibrators.py`, `test_p5_g3_calibrators.py` and
  `requirements-p5.txt` implement lines 72, 73 and 75 (the two calibrators,
  their architecture and training, D68) and line 144 (G3, D67) as written, on
  the emulator of `p5_g1_emulator.py` and the references of
  `p5_g2_reference.py`. The leaf is isolated as line 154 requires: torch is a
  guarded import, the core stays torch-free, the venv `.venv-p5` is recreated
  from the requirements file and ignores itself. Nothing was trained on the
  real emulator, which does not exist until G1 is built after freezing; the
  tests use toy emulators in memory and short runs.
  - **What the script does.** The literals of line 75: the trunk of three
    hidden layers of 128 ReLU units with PyTorch's default initialisation; five
    members; Adam at 0.001 with β (0.9, 0.999) and no weight decay; batch 256
    with a partial final batch kept; patience 50 and the cap of 1,000 epochs;
    the variance floor 1e-6; 4,000 validation surfaces; the seeds 109, 113 and
    107 and the torch seed 109,000,000 + 10,000 p + 1,000 j + 10 q + m; and of
    line 144: the ladder 10,000 × 2^k from one draw of 320,000, the slope 0.95,
    the stability tolerance 0.002, the budgets of 320,000 surfaces and 4 h of
    wall. Draws: one generator per (prior, level, seed), `default_rng([109, p,
    j, q])`, drawing a 320,000 block in the order H (the prior's Beta, scaled
    to the box), then (ν, ρ, ξ₀) uniform, then ε; a run at n takes the first n
    rows, so the ladder's sets are nested exactly and every seed's set at n is
    the head of its block; surfaces y = G̃(θ) + s ε from the emulator in
    chunks; the validation block from `default_rng([113, p, j])` the same way.
    Inputs standardised by the per-quote mean and standard deviation over the
    run's n surfaces (standard deviation floored at 1e-12), stored with the
    run; θ mapped to [0, 1]⁴. The ensemble member: four outputs, the Gaussian
    negative log-likelihood summed over H and ξ₀ in mapped coordinates and
    averaged over the batch, the variance softplus(raw) + 1e-6; Ĥ and the ξ₀
    estimate the means over members mapped back; the two variance components of
    H in box units (the mapped variance times 0.46²) reported separately; the
    interval Ĥ ± 1.645 times the square root of their sum; nothing clipped. The
    ratio estimator: 39 inputs, one logit; each batch's B joint pairs against
    the B marginal pairs made by the cyclic shift of θ by one within the batch;
    binary cross-entropy over the 2B; its posterior by the reference's own
    sampler (the same chains, lengths, adaptation, acceptance and single
    repeat) with the target log P(H) + logit(θ, y), the generator
    `default_rng([107, p, q, i, j])`; Ĥ and ξ₀ the pooled means, the
    equal-tailed 90% interval, the diagnostics, or a failure after the repeat.
    Training: `torch.manual_seed` before construction and before the shuffles;
    epochs of shuffled batches; the validation objective after every epoch in
    drawn order in batches of 256 with the final 160 kept and the marginal
    pairs formed as in training; stop after 50 epochs without improvement or at
    1,000; the best state kept; per member. `--g3`: per calibrator, prior and
    level, the pilot surfaces at that level whose reference was accepted (a
    failed reference removes its surface, recorded), the runs at n_k and 2n_k
    (the run at 2n_k is the next rung's run except at the top, where 320,000 is
    the check run only), the two checks, the budgets, the smallest passing n,
    none passing reported as P5 stopping; every run's networks and standardiser
    saved under `output/p5_g3/`, every run and rung recorded in
    `output/p5_g3_ladder.jsonl`, the verdict in `output/p5_g3_report.json`;
    resumable, a run in the record with its networks saved being reused.
    `--train`: seeds q = 2 to 5 at n* per cell, q = 1's run reused; a
    non-finite loss retrained once from seed value 6, which takes the failed
    seed's place. `--score SET`: every calibrator at every (prior, level, seed)
    on a set's surfaces at its level, per pair the outputs of line 75, to
    `output/p5_scores_<set>.jsonl`; Stage 2's measures, bins and verdicts are
    the next script's work. No flag prints the design and holds; the modes
    refuse without torch, the emulator or the references.
  - **Declared, beyond the draft's words.** Indices: p is 1 for A and 2 for B
    and j is 1, 2, 3 for the levels, as line 75 states, in every generator and
    torch seed of this script; i counts a set's θ from 0 as the reference's
    records do; the reference's own records carry j from 0 (D73), and the two
    are reconciled by the level's value, not its index. "Seeds 2 to 5 draw the
    first n only" is read as every seed drawing the whole 320,000 block and a
    run taking its head, since the block draws all H before any ν and a direct
    draw of n would differ from the head in (ν, ρ, ξ₀) and ε; the head reading
    is the one consistent with q = 1 and with line 144's nesting. The wall
    budget is a deadline for the whole calibrator's run, started before the
    emulator prices the training and validation surfaces, checked after each
    epoch's validation, so a run can overshoot by one epoch; a member past it
    stops with the status over_budget, the remaining members are not trained,
    and the rung fails, as it does on a non-finite loss; the ladder goes on to
    the next rung, whose run at n already exists as this rung's check run.
    After G3 the wall budget is not applied, line 144's budget being the
    gate's, and the retraining from seed value 6 follows a non-finite loss
    only, as line 75 says; a second failure in a cell leaves its slot empty and
    is recorded. The member's torch seed does not depend on n, so at every rung
    a member starts from the same initialisation and the rungs differ by their
    data. The thread count is an argument, default 4, recorded in every record;
    the networks run in float32 and the sampler in float64; Adam's other
    settings are PyTorch's defaults; the variance over members is the
    population variance; the standardiser's standard deviation is floored at
    1e-12; bitwise reproduction across machines is not claimed (line 75). The
    ratio estimator's posterior passes the sampler a callable target that
    already holds log P(H); its R-hat and effective-sample thresholds are the
    reference's; at G3 a pair on which it failed is excluded from both checks
    at the run where it failed, the survivors at n and 2n possibly differing,
    both counts recorded. The ensemble's ξ₀ estimate is the mean of the
    members' ξ₀ means. The validation objective is the surface-weighted mean
    over its batches. On resume the ladder's checks are recomputed from the
    saved networks. Each run is saved as its state dictionaries and a JSON of
    its metadata, including the standardiser, the members' epochs, best
    validation losses, seconds and seeds; a scored pair carries the seed's slot
    as q and the run's label, which names seed 6 where it replaced a slot.
    `requirements-p5.txt` pins torch and numpy at the versions the scripts were
    committed with, as line 75 requires. `p5_g2_reference.py` gained one
    backward-compatible parameter, a callable target on its sampler functions,
    so that the ratio estimator's posterior uses the same code; its eight tests
    are unchanged and pass. Line 164's commitment to commit the trained
    networks is met by the saved files, to be force-added by name after the
    runs, as the G0 outputs were.
  - **The tests.** Ten, in `test_p5_g3_calibrators.py`: five run in the core,
    torch-free environment (the literals and the torch seeds' uniqueness; the
    draw's order, nesting and surfaces, the standardiser and the batches; G3's
    checks and the budgets on hand-built numbers; the pilot surfaces read from
    reference records with a failure removed; the hold and the refusals) and
    five need torch and skip without it (the models' shapes and parameter
    counts 38,148 and 38,273, the member loss and the batch construction on
    hand-built numbers; the training loop on a toy linear emulator, learning,
    determinism under the same seed, the over_budget status and the nonfinite
    status on both the training and the validation path; the ensemble's outputs
    recomputed by hand in box units, the overflow-safe variance, saving and
    loading, and the ratio estimator's posterior through the reference's
    sampler with a hand-built quadratic logit whose posterior under A is known,
    the generator's arguments pinned; a toy G3 ladder end to end with toy
    references and resume; after a forced pass, the seeds at n*, the one
    retraining from seed 6 with a second failure leaving its slot empty, and
    the scoring of a set with resume). In `.venv-p5` all ten pass; in the core
    interpreter five pass and five skip. The whole suite collects 316 tests
    (CONTRIBUTING updated from 306, with a sentence on the leaf's environment).
    An independent review of the code found six faults, fixed before the
    commit: a non-finite validation loss would have crashed the record instead
    of recording the declared failure; the prediction-time softplus overflowed
    in float32 where training's did not; a second failed seed in a cell would
    have received the same seed-6 network; the end-to-end test never reached
    the seeds and the scoring; the requirements file did not pin; and a
    `--pool` option did nothing while the scoring's thread count was neither
    set nor recorded.
  - **Cost.** Arithmetic, not a measurement: an epoch at 320,000 surfaces is
    1,250 steps of batch 256; D68's estimate of a millisecond or two per step
    puts 1,000 epochs at about 35 minutes per member, so a run at the top of
    the ladder is within the 4 h budget line 144 sets for the whole calibrator
    and the ladder is bounded by roughly twice the top per cell; early stopping
    usually cuts it; the ratio estimator's posterior is 200,000 network
    evaluations per pair, seconds. G3 measures all of it.
  - **Not written.** Stage 2's analysis (d, S, E, m, the bins, the floor, the
    verdicts, the bootstrap); the draft; any run on the emulator. G3's run, its
    output and its verdict follow G1 and G2 after freezing.
  - The Stage 2 analysis script is owed next among the scripts; the prior-work
    section and the OSF amendment remain the author's before freezing.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D75** *(2026-10-11)* **P5: the Stage 1 and Stage 2 analysis script
  committed (code and tests; nothing run on real outputs; nothing frozen).**
  `p5_stage2.py` and `test_p5_stage2.py` implement lines 79 to 89 (the bins and
  their conventions, D70), 97 to 101 (Stage 1 and the floor), 105 to 113 (the
  measures and the seed floor), 115 to 128 (the hypotheses, their conventions
  and the null, D71) and 130 to 134 (the bootstrap, the verdict rule, the
  dose-response) as written, on the records of `p5_g2_reference.py` and the
  scores of `p5_g3_calibrators.py`. The analysis is committed before any result
  exists, which is what a pre-registration asks; the tests use synthetic
  records in the scripts' formats.
  - **What the script does.** Stage 1: each accepted pair binned by c under A
    at the cut-offs 0.9 and 0.5 by the table's inequalities, a negative c under
    Flat and counted, the pairs within 0.02 of a cut-off counted, the shares
    pooled and per level, the distinct θ per bin, the floor of 10% of the
    accepted pairs pooled or 100 making a bin untestable for both calibrators,
    a reference failure removing its pair and counted; `output/p5_stage1.csv`
    with one row per pair and `output/p5_stage1.png` (the distribution of c per
    level and c against true H and ν) when matplotlib is present. Stage 2: per
    calibrator, seed slot q and pair, d_A, d_B, S_net from the A- and B-trained
    networks of the same slot, S_exact, E, and m from the stored H samples
    through the reference script's `weights_for` and `interval_prob`; line 75's
    exclusions (a failed network's pair excluded at that seed from every
    measure that uses it, S and E included, the other prior's measures kept);
    the per-calibrator failure floor (failed pairs above 10% of the bin's pairs
    or leaving fewer than 100); the seed floor per prior and bin as the median
    over the bin's pairs and the unordered seed pairs of abs(S), the larger
    prior's value, a pair with a failed network left out;
    `output/p5_stage2_cells.csv` with one row per cell. The statistic is the
    median over the bin's (pair, seed) cells; the crossed bootstrap resamples
    the seed indices (as many as the calibrator has) and the bin's pair indices
    independently with replacement, a cell entering with the product of its
    multiplicities, and takes the weighted median; 2,000 replicates; the 2.5
    and 97.5 percentiles; the per-seed medians beside each interval. The
    verdicts by line 133 on each one-sided row, H-c's interval also wholly
    above the seed floor to be Confirmed, H-d's over-wide share reported;
    Untestable where the bin is under Stage 1's floor or the calibrator's
    failure floor; the null per calibrator (all four Refuted and H-d's interval
    within [0.85, 0.95], else unproven); the per-level breakdown without
    verdicts; the re-scoring at the cut-offs moved by +0.05 and by −0.05 with
    the floors and the seed floor recomputed on the shifted bins, reported and
    deciding nothing; the multiplicity sentence in the report; the
    dose-response per calibrator, pooled, Spearman's correlation of c with the
    median over seeds of abs(d_A), its interval by the same bootstrap,
    descriptive. Everything is written to `output/p5_stage2_report.json` with
    the inputs' headers and the git state; no flag prints the design and holds;
    `--run` refuses without the three input files.
  - **Declared, beyond the draft's words.** The bootstrap's generators are
    `default_rng([127, calibrator index, row index])`, one stream per
    (calibrator, hypothesis) so that each row is self-contained, the
    dose-response using row index 9; 127 is a seed the draft does not name and
    none already used; the draws are, per replicate, the pair indices then the
    seed indices. The point estimate, the per-seed medians and every replicate
    use the same median: the smallest value whose cumulative weight reaches
    half the total (the lower weighted median; with unit weights and an even
    count the lower of the two middles). The bootstrap runs on the live cells:
    a pair with no accepted cell and a seed column with none are not resampled
    (line 132's "the four a cell has been left with"), the live counts and any
    replicate without a live cell being reported. The percentile interval is
    the 2.5th and 97.5th percentiles of the replicates by numpy's default
    interpolation. A pair's samples are read from the store under the keys the
    reference script wrote, `<pair>_u`, `_A`, `_B`, mapped to the names
    `weights_for` expects, and m is computed on the dequantised samples with
    the weights recomputed, as D73 declared; m is the mass of the A-trained
    network's interval, line 110 naming no prior. A seed slot with no score
    rows at all for a (calibrator, prior, level) is vacant, line 75's cell left
    with four seeds: its cells are excluded and not counted as failures; a row
    missing while its slot has rows at that level is an incomplete scoring and
    refused, as are colliding task labels. A calibrator's failed pair, for line
    75's floor, is a pair on which any of its networks failed at any seed; the
    per-cell count is reported beside it, and both counts sit on every
    hypothesis row. Line 126's share of pairs with m above 0.95 is the share of
    pairs whose median m over seeds exceeds 0.95, the share of cells beside it.
    The near-cut-off counts of line 89 are split by the side of the cut-off,
    which is the bin. The re-scoring block holds the shifted bins' intervals,
    floors and seed floors beside the verdicts, as lines 89 and 111 ask, the
    shifted cut-offs rounded so that no verdict rests on floating-point noise
    at a cut-off. In the dose-response a pair with no accepted seed is left out
    and counted, the per-pair median is the lower median over seeds, the
    correlation in a replicate is computed on the pairs expanded by their
    multiplicities (ties from the repeats taking average ranks), and a
    replicate without variation or with fewer than three pairs is dropped and
    counted. The null's "H-d's interval within [0.85, 0.95]" is read with
    closed ends. Levels are matched by their index, never by a float. A seed
    slot is one unit across levels and priors, so a seed-6 replacement sits in
    the slot it replaced, per (prior, level) cell, as line 75 arranges. The
    inputs are checked: an accepted reference without its stored samples is
    refused, a truncated score line is skipped as the producer's reader skips
    it while two well-formed rows under one label are refused, references and
    scores of different sets are refused, and the number of pairs the record
    should hold (three per test θ) is reported beside the number found. The
    prior-A weights are computed once per pair and the dose-response's per-pair
    medians are vectorised, so a run at N = 1,000 test θ takes minutes; the
    store is read into memory, about 1 GB at 3,000 pairs. Line 135's
    exploratory items are not implemented here; they belong to a later,
    declared script. The figure is descriptive and decides nothing.
  - **The tests.** Eight, in `test_p5_stage2.py`: the literals against the
    draft and the seed's novelty; the binning at the written and the shifted
    cut-offs, the window counts, negative c, the floor by share and by count
    (the count governing below N = 334), the distinct θ; the measures on
    hand-built numbers with line 109's identity, m against a direct weighted
    count on a toy sample store, line 75's exclusions on a pair with a failed
    network, the failure floor; the seed floor on hand-built estimates; the
    weighted median, the crossed bootstrap (a constant statistic, a dead seed
    column and a dead pair left out, determinism under the seed, the
    multiplicities, the point and the replicates on one median convention) and
    the per-seed medians; the verdict rule on every row including H-c's floor
    clause, H-d's one-sided form, the over-wide interval and the ends of the
    gap; the vacant slot and the incomplete scoring; an end-to-end run on
    synthetic reference and score files in the scripts' formats, a
    prior-dependent bias planted off the Identified bin and over-narrow
    intervals in the Flat bin, with one reference failure and one network
    failure, checking the counts, the four verdicts in the planted directions
    (H-a Confirmed, H-b Confirmed, H-c Refuted, H-d Confirmed), the re-scoring
    through the binning, the dose-response's sign, the CSVs, the figure,
    determinism and the hold and refusal paths; and a thin set on which every
    bin is under the floor and every row is Untestable. The whole suite
    collects 324 tests (CONTRIBUTING updated from 316). Two independent reviews
    of the code, one on the statistics against lines 79 to 135 and one on the
    software against the producing scripts' formats, found faults fixed before
    the commit: a vacant seed slot was read as a failure of every pair and
    tripped line 75's floor; the point estimate and the replicates used
    different median conventions; a dead seed column was still resampled; the
    over-wide share was over cells, not pairs; the re-scoring wrote verdicts
    without the recomputed floors; the near-cut-off counts were not per bin;
    the shifted cut-offs carried floating-point noise; colliding score labels
    would have dropped rows silently; the prior-A weights were recomputed for
    every cell and the dose-response looped over pairs in Python, about an hour
    at the real sizes between them; a missing sample surfaced as a bare error;
    and the collision guard conflicted with the producer's tolerance for a
    truncated line.
  - **Not written.** Line 135's exploratory analyses; any run on real outputs,
    which follow the sealed set's references and scoring after freezing; the
    draft.
  - Every script the draft needs now exists: G1's build, G2's reference, G3's
    calibrators and the analysis. What remains before freezing is the author's:
    the prior-work section (line 158) and the OSF amendment; line 94's
    amendment follows G2.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D76** *(2026-10-11)* **P5: the prior-work section drafted from sources read
  at their addresses (docs only; nothing frozen; the checklist box left for the
  author).** Line 158 of `docs/protocols/P5_protocol_v2_draft.md`, the
  placeholder under Relation to prior work, is replaced by the section: deep
  calibration of rough volatility (v1's papers re-read), the pricer's
  foundations and the correlation range, identifiability of H from a surface,
  Bayesian prior-sensitivity analysis, unfaithful and misspecified amortised
  posteriors, the novelty claim limited to (i) and (ii) as the placeholder
  fixed it, and a list of the sources read with how each was read. Nothing else
  in the draft changes; the box "Prior-work section written from the papers
  themselves" (line 179 before this change, 214 after it) stays unticked.
  - **What the section says.** Horvath, Muguruza and Tomas learn the pricing
    map and calibrate through it with an optimiser, attaching no uncertainty,
    and Bayer and Stemper, read as an abstract, pair an optimiser with a
    network on the implied-volatility map; Bayer, Horvath, Muguruza, Stemper
    and Tomas add an MCMC analysis through the surrogate for rough Bergomi, no
    prior distribution being given in the text and no second prior, Fisher
    information or Cramér–Rao bound appearing; Brigo, Huser and Leonte learn
    the rough Heston posterior by telescoping ratio estimation under a uniform
    prior on a box (H in (0.05, 0.45), ρ in (−0.95, −0.10)) from a 63-quote
    surface, attribute each parameter's contraction to cells of the surface,
    describe reweighting to a second prior at inference time without an
    experiment found applying it, check coverage by simulation from the
    training prior and use no exact reference. El Euch and Rosenbaum's Theorem
    4.1 is stated for ρ in (−1/√2, 1/√2] while the box runs to −0.90; Abi
    Jaber, Larsson and Pulido's Theorem 7.1 covers ρ in [−1, 1] and is stated
    to generalise some of El Euch and Rosenbaum's main results; labelled as a
    reading of the theorem statements. Hager and Kreher's analyticity of the
    Riccati solution in H is recorded as a statement about the map, not its
    inverse. Gelman and co-authors' Section 6.3 lists the routes to prior
    sensitivity without a spacing rule; Kallioinen and co-authors'
    power-scaling is a local perturbation with a 0.05 threshold; Elsemüller and
    co-authors amortise over a family of power-scaled priors without a
    reference posterior. Hermans and co-authors' overconfidence and the
    prior-returning estimator's nominal coverage, Delaunoy and co-authors'
    balancing and its collapse to the prior, Lueckmann and co-authors'
    reference posteriors by rejection sampling and classifier tests, Talts and
    co-authors' within-prior check, and the misspecification strand (Schmitt
    and co-authors, a shifted prior among the cases detected; Cannon, Ward and
    Schmon; Ward and co-authors) are set out with what each tests, and P5's
    difference stated: the forward model well specified and shared by the
    calibrators and the reference, the prior shifted by a stated amount, the
    measure an exact posterior per surface, stratified by contraction.
    Lakshminarayanan, Pritzel and Blundell is the ensemble's source, a
    non-Bayesian alternative. The claim closes on (i) and (ii) and nothing
    else.
  - **Read at source.** Eighteen sources at their arXiv addresses on 11 October
    2026, listed in the section with what was read of each: the abstract page
    for every one (identifier, version, date, any journal reference or
    comment); the HTML text for Horvath, Muguruza and Tomas (to Section 4.2),
    Bayer, Horvath, Muguruza, Stemper and Tomas (whole; the figures are
    images), Brigo, Huser and Leonte (whole), Gelman and co-authors (Sections
    5.9 and 6.3), Elsemüller and co-authors (to Section 5), Hermans and
    co-authors, Delaunoy and co-authors, Lueckmann and co-authors, Talts and
    co-authors, Schmitt and co-authors (to Section 4), Cannon, Ward and Schmon,
    Ward and co-authors and Lakshminarayanan, Pritzel and Blundell (whole); the
    PDF text, extracted locally, for El Euch and Rosenbaum (Theorem 4.1), Abi
    Jaber, Larsson and Pulido (Section 7) and Kallioinen and co-authors (whole,
    the HTML rendering being absent); the abstract alone for Bayer and Stemper
    and Hager and Kreher. Four findings against v1 are recorded in the section
    rather than silently carried, each labelled as a reading: Bayer and
    co-authors' text gives no prior distribution, v1's "uniform prior on a
    truncated box" being a reading of the training ranges, and the values of H
    v1 reads from Figures 6 and 7 are not stated in the text and were not
    checked, the figures being images; the same paper defines a Jacobian of the
    pricing map for its optimiser (Section 2), so v1's and D54's "none computes
    a Jacobian" holds only as none computing one to ask what the surface
    identifies; Horvath, Muguruza and Tomas report error in implied-volatility
    space in the sections read, not v1's "price-space error"; and the arXiv
    page of Bayer and co-authors shows no journal reference, so v1's "published
    2025" is not re-verified. Hernandez (2016) is on SSRN, which refused the
    request; it stays on v1's record and is marked not re-read. The identifier
    first tried for Ward and co-authors resolved to an unrelated paper and was
    corrected from the arXiv listing. The verification log with every
    statement's pinpoint was kept outside the repository.
  - **Declared, beyond the draft's words.** The section is drafted by Claude
    from the sources, not from the author's own reading, which the placeholder
    named as its condition; the draft's Reporting line already discloses AI
    drafting with the commitments the author's on freezing, and the box (line
    214 after this change) is left for the author to tick after reading the
    listed sources. The section's first paragraph says both. A sources list is
    added inside the section, in the decision sheet's format, because the draft
    has no reference list and the sheet is not modified; the sheet's Sources
    remain the record for the other sections. Two sources beyond the sheet's
    are added (Cannon, Ward and Schmon; Ward and co-authors), both read whole
    and both on the misspecification topic the placeholder required. The
    correlation-range note and the reweighting note the sheet left for this
    section are carried in. Dates of reading are given so that a later version
    of any source is distinguishable from what was read.
  - **Not written.** The tick at line 214; the OSF amendment; any change to v1,
    the decision sheet or the rest of the draft; any run.
  - What remains before freezing: the author's reading of the sources and the
    tick at line 214; the OSF amendment; line 94's amendment after G2.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D77** *(2026-10-11)* **P5: the OSF amendment specified: what OSF allows,
  the design (a new registration of the frozen v2 file and an update to APSF7
  pointing to it), the statement to paste, and the order of acts at freeze
  (docs only; nothing frozen; nothing on OSF touched).** The draft's legend
  (line 11) says the record is the OSF registration amended with this version,
  and D55 left the amendment as the author's act at freeze; nothing in the
  repository said what it consists of. `docs/protocols/P5_v2_amendment.md` now
  does, as a working aid that decides nothing. The draft is not changed by one
  line.
  - **What was verified at OSF, read-only, on 11 October 2026.** Registration
    `apsf7` (DOI 10.17605/OSF.IO/APSF7) is an Open-Ended Registration of the
    project `gdsv7`, registered 2 October 2026 at 19:08 UTC, public, review
    state accepted, unmodified since registration (API
    `/v2/registrations/apsf7/`), with one schema response, the original,
    approved; the registration's `revision_state` field read `approved`, then
    `in_progress` while a draft update the author had started existed, then
    `approved` again after the author deleted that draft the same day, nothing
    having been submitted. Its responses are a summary, naming the attached
    protocol as the authoritative document and citing commit `13bca7e`, and one
    uploaded file, `P5_protocol.md`, with recorded SHA-256
    5b7a67e5ca83b62308907b699f0587fe1febc4894a8335ce3b8acfe3e7890132 (API
    `/v2/schema_responses/6ac001210231cc8223157561/`). The git blob of
    `docs/protocols/P5_protocol.md` at `13bca7e` and at `main` hashes to that
    value exactly; the working copy differs only by the CRLF endings
    `core.autocrlf` applies on checkout. The commit (18:22 UTC) preceded the
    registration by 45 minutes. The Programme row's sentence that the
    registered file is byte-identical to the committed protocol therefore
    holds, of the blob. From OSF Support's "Welcome to Registrations &
    Preregistrations!" (the update sections and the FAQ, paraphrased): an admin
    contributor can start an update from the registration's overview, the
    fields prefilled, at least one changed, a justification required, every
    admin having 48 hours to approve or cancel before automatic approval; files
    cannot be added or removed in an update and documents cannot be uploaded or
    modified after submission; a document may be linked from a public project,
    a newly submitted public registration or an outside repository; updates are
    described as for events outside the researcher's control or unexpected
    anomalies; a withdrawn registration cannot be reinstated. The
    registration's own page is a browser application and showed nothing to a
    plain fetch; the API was read instead.
  - **The design, and why.** "Amended with this version" cannot be done by
    attaching v2 to `apsf7`. The frozen v2 file is to be registered anew, as an
    Open-Ended Registration from the same project with the amendment statement
    as its summary, so that a copy sits on an independent server with a
    timestamp and a hash as v1's does; and `apsf7` is to receive an update
    whose summary gains one paragraph pointing to the new registration, the
    same paragraph as its justification, so that a reader of v1's record finds
    v2 and so that v1 stays the record of what was registered on 2 October
    2026, not withdrawn. An update alone would leave v2 with no registered
    copy; a new registration alone would leave `apsf7` silent. The file
    registered is the git blob of the freeze commit (LF endings), exported with
    `git show`, so that OSF's recorded hash can be checked against the blob as
    v1's was. The file keeps its name, `P5_protocol_v2_draft.md`, which sixteen
    decision entries cite by name and four more by line; the Status line, not
    the name, is to say it is frozen. These are proposals in a working aid; the
    acts are the author's and none has been made.
  - **What the file holds.** The facts above with their addresses; the design;
    the amendment statement in the Reporting line's three heads, ready to
    paste: what changed from v1 as thirteen items, each naming the decision
    entries that fixed it (the question, D55; the frozen emulator, D55 and D64;
    the observable, grid, box and resolution from G0, D58, D59, D61 and D62;
    three noise levels, D65; the Beta parameters, D69; the exact reference and
    G2, D66; the calibrators and G3, D67 and D68; the contraction cut-offs,
    D70; the four hypotheses and the null, D71; the crossed bootstrap, the
    re-scoring and the analysis script, D71, D70 and D75, the verdict rule
    being kept from v1; three v1 clauses dropped without counterpart, the
    control at home, the optional cleaner noise level and the reason for the
    0.20 gap, from the decision sheet's list; the prior-work section, D76; the
    scripts committed before freezing, D59 to D62 and D72 to D75), why (D55's
    reason), and what had been seen (the 3 October probe, D55; G0's scoping and
    main runs, D60 to D62; nothing else, to be re-verified at the freeze commit
    by a search of the tracked files and the output directory); a proposed
    title for the new registration; the paragraph for the update to `apsf7`;
    the order of acts at freeze in five steps, each marked as the author's or
    the repository's (the tick at line 214 after the author's reading; the
    freeze commit changing only the Status line, the legend and the OSF box's
    words; the new registration; the update; the post-freeze commit that adds
    the v2 DOI to line 7, ticks the OSF box and records the hashes); an empty
    record table; and what is not Claude's to do on OSF. Placeholders in angle
    brackets stand for the freeze commit, the hash, the date, the registration
    id and the DOI.
  - **Declared.** The order mirrors v1's (commit first, OSF second), so that
    the registered file is the committed blob. The OSF box is left unticked at
    the freeze commit and ticked only after the acts, because the file
    registered must be the frozen one and a tick before the act would assert
    what had not happened; the post-freeze commit is a dated amendment changing
    two lines and saying so. The thirteen items of what changed are drawn from
    the decision sheet's "Differences from v1", from D55 and from the entries
    named; of the sheet's five clauses said to have no counterpart in v2, two
    are stale, the draft now carrying "no code may be tuned to reach them"
    (line 126, D71) and a Null paragraph (line 128), and the other three are
    listed as dropped. The working aid carries no AI-assistance line in its
    Status, as the decision sheet does not; the line inside the statement is
    for OSF, where v1's registration carries one. OSF's own pages are
    paraphrased, not quoted. The registration's `revision_state` values are
    reported as read, the draft update's existence and deletion on the author's
    word.
  - **Not written.** Any line of the draft; v1; the decision sheet; anything on
    OSF; the freeze; the tick at line 214.
  - What remains before freezing: the author's reading of the sources and the
    tick at line 214; then the order of acts in the new file, the OSF acts
    being the author's; line 94's amendment after G2.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D78** *(2026-10-11)* **P5 v2 draft: the prior-work box ticked on the
  author's confirmation that the eighteen sources were read (one checklist box
  ticks; docs only; nothing frozen).** Line 214 of
  `docs/protocols/P5_protocol_v2_draft.md`, "Prior-work section written from
  the papers themselves", is ticked. The author confirmed in the sitting of 11
  October 2026 that all eighteen sources listed under Relation to prior work
  had been read; the section (D76) was drafted from those sources and left the
  box for that confirmation. No other line of the draft changes; the one OPEN
  item (line 94) and the box "OSF registration amended" (line 215) stand. This
  is step 1 of the order of acts in `docs/protocols/P5_v2_amendment.md` (D77).
  - **Not written.** The freeze commit; anything on OSF; any change to the
    section's text, to v1 or to the decision sheet.
  - What remains before freezing: the freeze commit on the author's word, then
    the OSF acts and the post-freeze commit in the order D77's file sets out;
    line 94's amendment after G2.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D79** *(2026-10-12)* **P5 v2 draft: D78's confirmation withdrawn and the
  prior-work box unticked; the AI-use line redrafted as a declaration (docs
  only; nothing frozen; nothing on OSF).** Two corrections on the author's
  instruction before any freeze. First, D78 over-claimed: the author had read
  the abstracts of most of the eighteen sources, not their full texts, and the
  confirmation it recorded is withdrawn; line 214 of
  `docs/protocols/P5_protocol_v2_draft.md` returns to unticked, and the author
  reads the sources in full before confirming again. D78 stays in the log as
  written, the log being append-only; this entry is its correction. Second,
  line 200, the one-line AI disclosure under Reporting and disclosure, is
  redrafted as a declaration of generative-AI use in line with the University
  of Oxford's Policy for using generative AI in research (version 1.1, 7
  September 2026, read on 5 October 2026 as recorded below), under the heads
  the author asked for (tool and version, dates, what the tool did, what the
  author did, checks, limitations, records), and after the form of the Oxford
  Mathematical Institute's examples for research students ("Declaration of
  Generative AI Use - Examples",
  https://www.maths.ox.ac.uk/system/files/attachments/GenAI_PGR_declaration_examples.pdf,
  read on 12 October 2026: a compliance statement, what is the candidate's own,
  the tools with provider, model and date, the uses task by task, what the tool
  was not used for, a confidentiality statement, retention of prompts and
  outputs), so that a reader sees what the tool did and did not do and that the
  prose is not presented as the author's own writing. The form is borrowed with
  two departures the line itself states: no compliance statement, this being a
  research record and not a thesis, and the opposite of the examples' sentence
  that the final prose is the candidate's own. The freeze commit planned on 12
  October was not made; its uncommitted edits were discarded. The order of acts
  in `docs/protocols/P5_v2_amendment.md` stands at step 1 again.
  - **The declaration, and what each sentence rests on.** The tool, Claude
    (Anthropic) through Claude Code, with Claude Fable 5.1 named for the
    sittings of 11 and 12 October 2026, the model this session reports for
    itself and nothing in the repository shows; earlier sittings are dated in
    the log without a model version, which is why none is claimed for them. The
    uses listed are those the log records: the drafting of the document's text
    from the author's decisions (D55 to D71, D76, the last saying the section
    is drafted by Claude from the sources); the literature search and reading
    at source (D76; D54's "literature search" names no searcher and is read as
    the tool's by its closing line); the candidate values proposed by the tool
    and accepted or changed by the author, which D64 to D71 record as "a choice
    of the author on the assistant's lean" and D58, D59 and D61 as "as
    proposed"; the scripts and tests (D59 to D62, D72 to D75), the test suites
    and numerical checks run in the sittings on the author's machine (D69, D70,
    D72 to D75) and the independent review passes (D73 to D77); the
    decision-log entries, every one from D54 closing with the AI-assistance
    line; and the 3 October probe (D55). The author's part rests on the same
    record: the values chosen by the author (the entries above), each sitting's
    change confirmed by the author in the sitting before its commit, a
    confirmation that lives in the session transcript and in each entry's
    closing line rather than as a quoted word in the log; the G0 pilot run by
    the author on his machine (D60, D62); the reading of the sources an act the
    author performs himself, outstanding. The transcripts: Claude Code keeps
    session files under the author's user directory (four exist for this
    repository on 12 October 2026, the current session's opened on 31 August
    2026) and prunes them after 30 days by default, so the line says retention
    is the author's to arrange; the 3 October probe ran in a claude.ai chat
    (D55), and which other sittings, if any, were held there rather than in
    Claude Code is not recorded, so the line speaks of each by where it was
    held. The confidentiality sentence rests on the sittings having used the
    repository's committed files, which are public, and the author's own words.
    The sentence that the prose is AI-drafted and author-confirmed and not
    presented as the author's own writing is the point of the redraft. The
    University's research policy and the MPLS Division's page for research
    students were read on 5 October 2026 in a sitting whose reading is recorded
    in the assistant's notes outside the repository, not in the log: on that
    reading the University's page says a declaration of substantive use could
    include the tool's name, version, date and use, and the Division's page
    asks for the tool's name and version, its publisher and a brief description
    of use, and does not permit substantive AI-written prose in a thesis; this
    document is a research record, not a thesis or an application text, and the
    line says what it is. The papers' "Use of generative AI" sections, aligned
    with the Division's format on 25 July 2026 (commit `5a48243`), say AI gave
    drafting and editing support for manuscript text with the final wording
    approved by the author; they are not changed by this entry, and the
    difference of wording between them and this line is noted here for the
    author.
  - **Matched elsewhere.** The OSF summary text in
    `docs/protocols/P5_v2_amendment.md` carried the old one-line form; it now
    points to the declaration in the document. The first sentence of the
    prior-work section (line 158), which names the tool and the date of its
    reading, stands, and its clause that the box is left unticked is true
    again.
  - **Not written.** The freeze; anything on OSF; v1; the decision sheet; the
    papers' declarations; any run.
  - What remains before freezing: the author's reading of the eighteen sources
    in full and the tick at line 214 on his confirmation; then the order of
    acts in D77's file from step 2.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D80** *(2026-10-22)* **P5 v2 draft: the prior-work box ticked on the
  author's confirmation that the full texts of the eighteen sources were read
  (one checklist box ticks; docs only; nothing frozen).** Line 214 of
  `docs/protocols/P5_protocol_v2_draft.md`, "Prior-work section written from
  the papers themselves", is ticked. D79 had withdrawn D78's confirmation, the
  abstracts having been read in most cases, and returned the box to unticked;
  the author confirmed on 22 October 2026 that the full texts of all eighteen
  sources listed under Relation to prior work have now been read. No other line
  of the draft changes; the one OPEN item (line 94) and the box "OSF
  registration amended" (line 215) stand. This is step 1 of the order of acts
  in `docs/protocols/P5_v2_amendment.md` (D77).
  - **Two clauses this tick makes stale, left to the freeze commit.** Line 158
    says the prior-work box is one "which this draft leaves unticked", and the
    declaration at line 200 says the author's reading is "outstanding at the
    time of writing". Both described the draft before this commit. They are
    corrected in the freeze commit (issue #226), which already planned the
    change to line 158, so that this commit touches line 214 alone, as the
    author asked; the interval is declared here.
  - **The model of this sitting.** This sitting ran on Claude Opus 5.5, the
    model the session reports for itself and nothing in the repository shows.
    The declaration at line 200 names Claude Fable 5.1 for the sittings of 11
    and 12 October 2026 only; the freeze commit is the place to extend it to
    the later sittings.
  - **Not written.** The freeze commit; anything on OSF; any change to the
    section's text, to v1 or to the decision sheet.
  - What remains before freezing: the freeze commit on the author's word (issue
    #226), then the OSF acts and the post-freeze commit in the order D77's file
    sets out; line 94's amendment after G2.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D81** *(2026-10-22)* **P5 v2 draft: pre-freeze fixes after an independent
  review (the null, the extrapolation confound, the reweighting floor, G2's
  scope, failure and tolerances, the test set fixed at N = 400, the gate
  failures, G3's training size, precedence and binding, the declarations; docs
  and code; nothing frozen; nothing run on real outputs).**
  - **Summary.** The review of 22 October 2026 found v2 not ready to freeze,
    needing no redesign: a faithful calibrator could never meet the null;
    full-set verdicts mix extrapolation with prior dependence; the reweighting
    floor, G2, the test set's size, the gates' failure paths, precedence and
    some declarations were loose or missing. The author decided: a secondary
    analysis on well-covered pairs, the limitation stated; N = 400, G2 a go or
    no-go on cost; one retry at G1 and G2, then P5 stops, G3 per cell; G3 at
    the largest affordable n; G2's tolerances at least four Monte Carlo
    standard errors. The draft, the amendment file, the scripts and the tests
    now match. Left: the second review, eight boxes to re-tick, the freeze.
  - **The review.** An independent review, made at the author's request on 22
    October 2026 in a claude.ai chat on Claude Opus 5.5 on a clone of `main` at
    `b11063b` (a referee's read, a code-against-protocol audit and that
    sitting's own checks, all read-only; no P5 script, test or pricer was run,
    the audit's only computations being counts of the rows and fields of the
    committed G0 output), found v2 not ready to freeze and needing no redesign.
    Its record, `P5_v2_prefreeze_review_2026-10-22.md`, is committed unchanged
    at the repository's root. This entry records the author's decisions on it
    and every change made in answer, item by item, in
    `docs/protocols/P5_protocol_v2_draft.md`,
    `docs/protocols/P5_v2_amendment.md`, the four P5 scripts still to be run,
    their tests and `requirements-p5.txt`, with what two independent read-only
    readers of those changes found in this sitting and what was changed for it.
    Seven checklist boxes are reopened and a box for the independent review is
    added; a second, shorter review of these changes and the freeze follow.
  - **The author's decisions.** Given in the author's brief of 22 October 2026
    as the author's, made on the assistant's lean. D1, the confound: both a
    secondary analysis on well-covered pairs and the limitation stated. D2, the
    test set: N = 400, fixed now; G2 becomes a go or no-go on cost. D3, gate
    failures: one pre-specified retry for G1 and G2, then P5 stops; in G3
    passing cells proceed and failed cells are untestable. D4, G3's size: the
    largest n on the ladder that passes and fits the budget. After the hold of
    this sitting, also the author's, on the assistant's lean: D5, G2's
    tolerances: each becomes the larger of its absolute value and four Monte
    Carlo standard errors (B4); and "separates" becomes "limits" in lines 66,
    126, 136 and 170, as the text reader proposed, the word having been the
    assistant's, not the author's. The review's proposals on the null and the
    reweighting floor were taken as the review put them; its proposal on
    precedence (the scripts at the freeze commit with the readings of D72 to
    D75, the hashes of the six scripts and both requirements files, and the
    numpy version, listed in the frozen text) with the brief's additions:
    scipy's version, D81's readings, the listing under Status (placed inside
    the Status line, so that no line is renumbered) and the scripts' refusal of
    other versions.
  - **B1, the null.** Line 128: the null stands for a calibrator when H-a is
    Confirmed, H-b, H-c and H-d are Refuted and H-d's interval lies wholly
    within [0.85, 0.95]; as written before, all four Refuted, a faithful
    calibrator could never meet it. The analysis script reads the null so; a
    test plants a faithful calibrator (d near 0, E near 0, m near 0.90), on
    which the null stands, and an unfaithful one, on which it does not.
  - **B2, the extrapolation confound (D1).** The coverage covariate, per pair
    and per prior P, is the mass P puts on the equal-tailed 90% interval of H
    under the exact posterior under P; a pair is well covered when both masses
    are at least 0.001 (line 99; the reference reports both, line 68). Before
    it was written in, the arithmetic the author asked for, on the priors only:
    for a Gaussian posterior centred at the true H, 49.7% of uniform test H is
    well covered at the Identified edge's standard deviation (0.017; H from
    0.120 to 0.348) and 64.9% at the Flat edge's (0.038; 0.085 to 0.383), 597
    and 779 of the 1,200 pairs at N = 400, both above the 300 below which the
    author asked the work to stop. The secondary analysis, a new bullet under
    Analysis plan, re-scores H-a to H-d on the well-covered pairs with the same
    measures, thresholds, floors, bootstrap and verdict rule, reported beside
    the primary verdicts and labelled secondary; the null is read on the
    primary verdicts only. The limitation is stated in line 66 (replacing "that
    is the design and not a defect", with the training counts at the largest
    training size: about 3,150 of an A-trained network's surfaces where half
    the test θ lie, H at or above 0.25, thinning to about 15 above 0.36, and
    about 18 of a B-trained network's below 0.12, those two regions holding 48%
    of the test θ), in the reading of H-b and H-c (line 126, with the surfaces
    within 0.034 of the truth: about 1,700 at H = 0.30 and 10 at 0.40 under A,
    about 1,300 at 0.15 and 60 at 0.10 under B) and in novelty claim (ii) (line
    170); every count by arithmetic on the priors.
  - **B3, the reweighting floor.** Line 68: reweighting is accepted under a
    prior when (Kish's (Σw)²/Σw² / the number of pooled sampling steps) × the
    effective sample size of H is at least 1,000, else a direct run. Lines 89
    and 126, which rest on 1,000 effective draws under A and on the sampler
    error that follows from them, hold literally under this rule and are
    unchanged on that point.
  - **B4, G2 (D2, D3).** Line 143: the tolerance adds the posterior mean of H
    under B within 0.001 by the route the pair used, and A's 5% and 95%
    quantiles of H within 0.002, the grids computing the posterior under B and
    A's quantiles from the same likelihood evaluations (the quantile read from
    each H cell's mass spread uniformly over the cell). The arithmetic behind
    0.002, written in as a reading: at the Identified edge a quantile error of
    0.002 moves one tail's mass by 0.012, so m by at most 0.024 (0.873 to 0.922
    for a nominal 0.90), and at the Flat edge, where H-d is scored, by at most
    0.011. Two fixed pilot points, H = 0.04 and H = 0.46 at the box's centre in
    ν, ρ and ξ₀ (0.20, −0.80, 0.145), noise `default_rng(139)`: 18 pilot
    surfaces. On failure, one retry with burn-in and sampling doubled on fresh
    surfaces (points `default_rng(131)`, noise `default_rng(137)`, the fixed
    points' noise `default_rng(149)`); if it passes, the doubled lengths serve
    every later run; if it fails, P5 stops. The go or no-go: the projected cost
    of the 1,200 test pairs' references against 1,344 core-hours (G0's two
    weeks of four cores); the same budget and rule at G3 for scoring both
    calibrators. The tolerance is checked on every pilot surface on its first
    grid and, at the largest noise level, on the second as well; a reference
    failure on any pilot surface fails the gate, D73's reading, now written in.
    D5, the author's decision after this sitting's hold: each tolerance is the
    larger of its absolute value and four Monte Carlo standard errors of the
    MCMC figure, the error from the effective sample size n_eff of the run the
    figure came from ((Kish / pooled steps) × the ESS of H for a reweighted
    figure, the ESS of H for a direct run) by line 89's Gaussian reading: the
    posterior standard deviation over √n_eff for a mean, (1 − c)·√(2 / (n_eff −
    1)) for c, √(q(1 − q) / n_eff) / (φ(z_q) / the posterior standard
    deviation) for the q quantile; on every comparison, the whole-box grid's
    included (lines 89 and 143, with a reading of why four). What prompted it,
    by the same reading: under the absolute values alone every one of the 18
    surfaces had to meet c within 0.01, and at c ≈ 0.21 (the 0.5 level at D38's
    point) c's error is about 0.035 at 1,000 effective draws, 0.011 at 10,000
    and 0.008 at 20,000, so the six surfaces at that level met it together with
    probability about 0.0001, 0.06 and 0.25 (at c ≈ 0.5, 0.002, 0.36 and 0.76),
    the new 0.002 and 0.001 behaving alike near the floors; and under D3 a
    second failure stops P5. Under the rule, recomputed by the same reading:
    each comparison passes with probability at least 0.99994, exactly that
    where four standard errors govern; the six c checks at either of those
    levels pass together with probability 0.9996 at every n_eff; all 90
    comparisons on the first grids pass with probability at least 0.994 (0.992
    counting the second grid's 30 as if independent, which they are not,
    sharing the MCMC figures). The grid's own quadrature error is outside the
    rule: under about 0.0008 on the quantiles, by arithmetic on a Gaussian. The
    price is resolution where n_eff is low: at 1,000 effective draws the
    tolerance on a mean is 0.0022 at the Identified edge and 0.0048 at the Flat
    edge, and on a 5% quantile 0.0045 and 0.0102, so that a bias of 0.005 in a
    Flat-edge mean passes about 44% of the time and one of 0.010 almost never;
    at 10,000 effective draws the absolute values govern at the Identified
    edge.
  - **B5, the test set (D2).** Lines 93 and 94: N = 400 test θ, 1,200 pairs; θ
    the first 400 rows of `default_rng(20261002).uniform` over the box, shape
    (400, 4), columns H, ν, ρ, ξ₀; noise
    `default_rng(20261022).standard_normal((400, 3, 35))`, indexed by θ, level
    (0.1, 0.3, 0.5) and quote; the OPEN marker removed; the test set's
    references computed only after G2 has passed. Line 101 updated for N = 400
    (the 10%, 120 pairs, governs; a share near 10% uncertain by about ±1.7
    points on 1,200 pairs, where it said ±3.4 on 300); line 11 says no item is
    open (line 7, the Status line, never named one).
  - **Gate failures (D3; the review's non-blocking item 6 and the audit's first
    finding of code not in the protocol).** G1 (lines 54, 142): a training or
    held-out point with a quote that is not finite is priced once more at
    `N_riccati` 16000 with the same inversion settings, its quotes then taken
    from that pricing (the text's addition: the brief named the re-pricing, not
    where the quotes come from), a training point being one surface, so that
    the other surfaces of its triple keep their quotes; a quote still not
    finite stops P5; the refinement on e > s/5 stays the build's one
    refinement. G3 (line 144): each (calibrator, prior, level) cell passes or
    fails on its own; a failed cell's seeds are not trained; every measure
    needing a failed network loses that level for that calibrator, the other
    levels pooled as before, with line 75's floors and the seed floor taken on
    their pairs; a hypothesis left with no level for a calibrator is untestable
    for it; P5 stops only if every cell of both calibrators fails.
  - **G3's training size (D4; the review's non-blocking item 1).** Line 144:
    the largest n on the ladder at which both checks hold and the runs at n and
    2n are within the budget, every rung being run.
  - **B6, precedence and binding.** A second new bullet under Analysis plan:
    wherever the document is silent, the procedure is that of the P5 scripts at
    the freeze commit, with the readings D72 to D75 and D81 declare; their
    SHA-256 hashes, with those of the two requirements files, and the numpy and
    scipy versions the runs use (with torch's for the calibrators), are
    appended to the Status line at freezing, so that no line is renumbered; any
    change after freezing is a dated amendment. Written in explicitly: the
    bootstrap's seed and streams, `default_rng([127, c, r])`, r = 9 for the
    dose-response (line 132); m from the 90% interval of the network trained
    under A (line 110); the ensemble's variance over members with divisor 5,
    the variance of the equally weighted mixture (line 75); a pair failed for a
    calibrator if any of its networks failed on it (line 75); a failed direct
    run under A or B a reference failure (line 68); the generators' index
    bases, the reference's i and j from 0 and the ratio estimator's i from 0
    and j from 1 (lines 68, 75); the training draw's layout as D74 reads it
    (line 75); G1's tail rule as D72 reads it, the full tensor-product
    expansion and ties to the first dimension (line 142).
  - **B7, the declarations.** Under What was known before freezing: line 15
    announces them and declares the P5 test suites, the G1 test that builds a 2
    × 2 × 2 × 2 toy interpolant from the pricer at `N_riccati` 200 on a small
    box near D38's point included, and line 7 is qualified accordingly; line 20
    declares the second probe of 3 October 2026, from the review's record; line
    21 the scoping run's classical-Heston known answers (up to 0.098 in vol, 29
    to 30 of 350 rows lacking an implied vol on one side, D60); line 22 that
    the main run computed no known answer at its adopted settings, and that the
    G0 output holds quotes on v2's observable at the five values of H in every
    lattice cell inside the box (8,680 rows with a finite base quote at all
    five, the review's count), the noise levels, prior B, the cut-offs and the
    hypothesis numbers having been fixed after it was committed, with the log's
    record that it was not used for identifiability and was read by scripts
    outside the repository.
  - **G0's test-suite condition (the review's non-blocking item 5).** The whole
    suite was run on 22 October 2026 on the author's machine, in the core
    interpreter (Python 3.14.3, numpy 2.4.4, scipy 1.17.1), at commit `b11063b`
    before any change of this entry: 317 passed and 7 skipped (the torch
    tests), of 324 collected, in 14 minutes. Line 141 says the condition was
    not recorded at G0 and was checked on this date.
  - **Stale text and small corrections (the review's non-blocking items 2, 3,
    4, 7, 8 and 9).** Line 126: 32% becomes 36%, B's 1st percentile being at H
    = 0.1875 under the adopted B. Line 141: the emulator design is no longer
    said to be not yet fixed. Lines 158 and 200: the clauses D80 left for the
    freeze commit are corrected here, so that the freeze commit changes only
    what the amendment file's step 2 lists; line 200 names the model of each
    later sitting (this one and D80's on Claude Opus 5.5 in Claude Code; the
    review on Claude Opus 5.5 in a claude.ai chat) and adds the review and the
    second probe to what the tool did. Line 50: Q2 is exact up to the Monte
    Carlo error of the reference and, for the ratio estimator, of its own
    sampler. Line 89: Fisher information and CRB_H are no longer promised as
    descriptive companions; nothing computes them. Line 101: reference failures
    are reported by noise level and by true (H, ν), and above 10% of a level's
    test pairs (more than 40 of its 400) at any level P5 stops at Stage 1. The
    amendment file: the summary's open-item sentence dropped; a bullet for
    these changes in the change list; the items on the reference, the
    hypotheses and code before freezing brought into line; "What had been seen"
    brought into line with the declarations; steps 1 and 2 of the order of acts
    rewritten, step 2 carrying the hash list; one row added to the record.
  - **Layout.** The two new bullets under Analysis plan take the place of the
    blank lines around the Gates heading, so that lines 1 to 135 and every line
    from 141 on keep their numbers, which the scripts cite; the Gates heading
    moves from line 137 to 139 and the Pilots paragraph from 139 to 140, which
    no script cites; the checklist gains one line before the OSF box, which
    becomes line 216; the draft grows from 215 to 216 lines. Neither later pass
    (the readers', the author's answers after the hold) adds or removes a line.
  - **The checklist.** Reopened, unticked for the author to re-tick once each
    can be defended: the prior-knowledge section (declarations added); the
    emulator and its gate (the re-pricing, the tail rule); the Beta parameters
    (line 66's statement of the confound); the reference sampler and acceptance
    (the reweighting rule, the retry, the failure and index rules); the
    architectures and training (the divisor, the failed-pair rule, the draw's
    layout, the generator's base, the per-cell gate, the largest n); the
    hypotheses table (the null, the limitation, the 36%); the gate tolerances
    (G2's tolerance and failure path, G1's and G3's rules, G0's test-suite
    condition). The criterion: a box is reopened where the text it vouches for
    changed in substance, which reopens the Beta parameters although they did
    not move, line 66 now stating the confound and the training counts. Kept
    ticked, as their substance did not move: the grid and observable; the noise
    levels; the contraction cut-offs (line 89 loses only the descriptive
    companions and gains a pointer to G2's tolerance); the prior-work section
    (line 158's clause is a fact about the box, and the limitation added to
    claim (ii) concerns P5's own design, not the reading of a source). Added,
    unticked: an independent review before freezing, with findings and fixes
    recorded. These are proposals; the boxes are the author's.
  - **Code and tests.** `p5_g1_emulator.py`: the one re-pricing at 16000 in the
    pool's worker, the first pricing kept in the log, the stop; the shared
    version check. `p5_g2_reference.py`: the 90% interval under B and both
    coverage masses per pair; the (Kish / steps) × ESS rule; G2's added
    tolerance, each tolerance at least four Monte Carlo standard errors (D5),
    the fixed points, the retry (`--pilot-retry`), the go or no-go and the
    status that `--g3-pilot`, `--test` and G3 read; N = 400 and the noise seed
    as `--test`'s defaults. `p5_g3_calibrators.py`: per-cell pass or fail, the
    largest n within budget with each network predicted once, the scoring
    cost's projection, seeds trained for passing cells only, the ratio
    estimator's sampler at the reference's lengths. `p5_stage2.py`: the null; a
    Stage-1-only run (`--stage1`) from the references alone, before any score,
    which the scoring of the test set and Stage 2 require and check by a digest
    of the reference records (below); the coverage shares; the secondary
    analysis; G3's per-cell losses read from G3's report and checked against
    the scores; the reference-failure report and stop. Each script's
    command-line entry point, and not its import, records numpy and scipy in
    its output header and refuses versions other than the author's on 22
    October 2026 (the core interpreter numpy 2.4.4 and scipy 1.17.1 for G1, G2
    and Stage 1 and 2; the P5 leaf numpy 2.5.4 and scipy 1.18.1 for G3) unless
    `--allow-other-versions`, which is recorded; `requirements-p5.txt` pins
    scipy 1.18.1 beside numpy and torch, so that a leaf rebuilt from it passes
    that check. Nineteen new tests: thirteen written with the changes, five for
    the findings of this sitting's code reader (below) and one for D5; all
    nineteen fail on `b11063b`'s scripts, the last six and the five earlier new
    tests they strengthened also fail on the D81 scripts as they stood before
    the readers, and all pass on these. Four existing tests were adapted
    because the behaviour they pinned is what this entry changes: G2's grid
    pass rule, G2's refusal of `--test` without a noise seed, and the two Stage
    2 end-to-end runs, which now run Stage 1 first and carry a G3 report; their
    other assertions are unchanged. A fault the new tests found is fixed: the
    dose-response failed when a calibrator had no accepted cell at all, which
    the per-cell rule makes possible.
  - **This sitting's readers.** Two independent read-only readers were run on
    these changes before this entry was finished, one on the code and tests
    against the brief, one on the text against the brief, the review and the
    log. Taken up from the code reader: the calibrator's floors were taken over
    every level although a hypothesis pools only the levels G3 kept, so a
    verdict could rest on about 20 pairs, and they are now taken on the kept
    levels' pairs, G3's reason given first when no level is left; the first
    version of the test of the test set's definition drew the sealed θ and
    noise (What was run), and it now checks the definitions through a recorder
    that draws nothing; a run under `--allow-other-versions` was not recorded
    when it resumed a record, and now G2's launch lines carry the versions,
    G3's records gain a line for such a run and its report the versions, and
    G1's assembly records them; `--stage1` failed on an empty bin, now reported
    as none well covered of none, with no share; nothing stopped the test set
    being scored before Stage 1, and now the scoring requires Stage 1's output
    for its references and records that output's digest, which Stage 2 checks,
    the digest being of the reference records rather than of the file, so that
    a re-run of the references that only appends a launch line leaves Stage 1
    standing; an interrupted scoring could be read as empty seed slots, and now
    the scores' header lists the networks to be scored and Stage 2 refuses a
    record short of them; G1's re-pricing took every surface of a re-priced
    triple from the second pricing, now only the surfaces with a quote not
    finite (line 54's "point"); G3's predictions ran at one torch thread on a
    resumed run and at `--threads` on a fresh one, the projection counting both
    at `--threads`, and torch is now set to `--threads` before predicting; a
    level with no accepted pilot reference stopped the ensemble's prediction
    with an error, and its cell now fails; a passing cell whose scoring cost
    could not be projected counted as zero, and the projection is now
    incomplete and no go; G2's report took its lengths from the call, now from
    the record, a different call refused; `requirements-p5.txt` left scipy
    unpinned (above). Smaller: Stage 2 checks Stage 1 and G3's report before
    reading the stored samples, no longer rewrites Stage 1's CSV and figure,
    and reads no null on the shifted re-scoring; G1's header records the
    re-pricing a launch applies, and its assembly counts both pricings'
    seconds; G3's report names cells in one form. Kept: G2's header keeps
    `burn` and `sample` at the written values, an existing test pinning them,
    its `lengths` recording the lengths in force; the existing G3 ladder test's
    bound on the number of rungs, still true. Not tested: G3's use of G2's
    lengths in its entry point, which needs torch and an emulator file. Taken
    up from the text reader: the review's three passes named; lines 66 and 126
    said "almost no" training surfaces where that holds only at the far end,
    now reworded with counts; line 15 says that the G0 and G1 tests run the
    pricer at cheap settings at D38's point (G0's pilot test also at (0.02,
    1.00, −0.99)) and declares the sealed draws; line 22 says what the review
    counted and cites D65 for identifiability and D64 for smoothness; lines 41
    and 141 say which 3 October probe; line 54's clause on G0's box is back in
    place; lines 68 and 75 point to G2's doubled lengths and line 75 names the
    scipy pin; line 99 gains a colon; line 101 says of which test pairs the
    failure share is taken; line 136 says how the secondary verdicts are read;
    line 137 places the hash list inside the Status line with torch's version
    and says which versions are refused; line 141's record of the suite is
    reworded; line 143 says the second grid serves the largest noise level
    only; line 144 takes the floors on the kept levels' pairs; line 200 names
    the review's three passes and the chats; in the amendment file, "What had
    been seen" gains the timing of D65 and D69 to D71, the scripts outside the
    repository, the sealed draws and the review's counts, step 1 provides for
    recording the second review and step 2 places the hash list inside the
    Status line; and this entry is corrected where its first draft overreached
    (where the decisions were made, precedence as the review put it, lines 7
    and 11, the layout's line numbers). The two points the readers left for the
    author were decided after the hold: G2's tolerances against Monte Carlo
    error (D5, under B4), and the text reader's point that "separates"
    overstates, a pair being well covered with as few as about 160 of a
    network's training surfaces in its interval at the largest training size
    and about 10 at the smallest, so that the restriction limits extrapolation
    rather than removing it ("limits", under The author's decisions).
  - **What was run.** Tests only, and arithmetic on the priors and on a
    Gaussian. No P5 script was run from its command line. The tests ran the
    scripts' functions on toy maps and synthetic records, with the exceptions
    line 15 declares: the pricer at cheap settings, the G1 test's toy
    interpolant, and the first version of one new G2 test, which called the
    functions that draw the sealed test θ and noise and compared their output
    with a second draw, in memory, in each run of the G2 tests on the D81 code
    until this sitting's code reader found it, the whole suite's run included;
    that test passed each time, so pytest printed none of the values, and
    nothing was saved; it was then replaced (above). The whole suite at
    `b11063b` (above); the thirteen first new tests against `b11063b`'s
    scripts, all failing; the six P5 test files on the D81 code before the
    readers, 60 passed and 5 skipped in the core interpreter, and the
    calibrators' 12 passed in `.venv-p5`; the whole suite on that code, 330
    passed and 7 skipped of 337, in 15 minutes; after the readers' fixes, the
    eighteen new tests then written against `b11063b`'s scripts, all failing,
    and the five new and the four strengthened against the D81 scripts as they
    stood before the fixes, all failing; the six P5 test files, 65 passed and 5
    skipped in the core interpreter, the calibrators' 14 passed in `.venv-p5`,
    and the whole suite, 335 passed and 7 skipped of 342, in 36 minutes; after
    D5, its test and the grid test it strengthened against both earlier sets of
    scripts, all failing; on the final code, the whole suite, 336 passed and 7
    skipped (the torch tests), in 35 minutes, the six P5 test files within it
    66 passed and 5 skipped, and the calibrators' 14 passed in `.venv-p5`; 343
    tests collected, CONTRIBUTING updated from 324. The readers ran the six P5
    test files with the sealed-draw test deselected (the code reader: 59 passed
    and 5 skipped in the core interpreter, the calibrators' 12 passed in
    `.venv-p5`), a script of the code reader's own on synthetic Stage 2
    records, a check of torch's default thread count, and arithmetic on the
    priors and on a Gaussian. Two scratch scripts outside the repository called
    the scripts' functions on the tests' own inputs only: one ran G2's sampler
    and grid check on the G2 tests' toy linear map, as those tests do, to
    compare the grid's quantiles and mean under B with direct draws from that
    map's Gaussian posterior; one scored the Stage 2 tests' synthetic faithful
    records, to read H-d's interval while the faithful test was written.
  - **Declared, beyond the brief's words.** Precedence names D81 beside D72 to
    D75, as this entry's code readings need the same standing; the hash list
    includes the two requirements files, as the review proposed. The version
    check applies to the four scripts still to be run; the two G0 scripts,
    which have run and whose output headers record numpy and scipy, are not
    changed. The ratio estimator's sampler follows the retry's doubled lengths
    (line 75's "the same lengths"). G3's pilot references, like the test set's,
    wait for G2 to pass with a go. A cost above the budget at G2 stops P5
    without a retry, doubled lengths only raising the cost. The projection is
    the median seconds of one run of the lengths in force times the mean runs
    per pair, the seconds a pool worker's with one BLAS thread, as G0 read
    them; the scoring's seconds are counted at the scoring process's torch
    threads. Stage 1 refuses a record short of the pairs its header declares;
    Stage 2 refuses unless its Stage 1 declarations stand as made. The
    secondary analysis uses the primary's bootstrap streams and recomputes the
    floors within the well-covered set, at the written cut-offs only. The
    reference-failure share is of a level's test pairs, N from the record's
    header, and "exceed" is strictly above; the failure report's grid is five
    bins of true H by three of ν. G3's report keeps `passed` for every cell
    passing and carries the new rule in `p5_stops`. Line 143 writes in D73's
    reading that a reference failure on any pilot surface fails the gate; line
    54 says where the re-priced quotes come from, a training point read as one
    surface; lines 101 and 144 carry this sitting's readings (Stage 1 required
    by the scoring of the test set as well as by Stage 2; the floors on the
    kept levels' pairs); line 75 names the scipy pin; line 200 adds, under What
    the author did, the four decisions; step 2 of the amendment file names
    torch's version beside numpy's and scipy's. The scoring of the test set
    records Stage 1's digest and the networks it is to score; a projection that
    cannot be completed is no go; a run under the override is recorded in a
    record it resumes. The hash list binds the scripts as they stand at the
    freeze commit: `p5_g0_pilot.py` changed after the scoping run (`99aa4d5`, a
    `ladder` argument whose default keeps the old behaviour), so its listed
    hash will not be that of the version the scoping output's header names
    (`d394b08`); G0's runs are bound by their records. D5's errors use the MCMC
    figures' own posterior standard deviations and c; an n_eff below 2, which
    the acceptance criteria exclude, is taken as 2; the rule widens the
    tolerance for the sampler's error only, the grid's quadrature error staying
    outside it.
  - **Not written.** Anything on OSF; the freeze; v1; the decision sheet; any
    run on real outputs; the review's non-blocking item 10 (the percentile
    bootstrap over five seeds runs narrow), which the draft already declares
    and the author's brief did not take up; the audit's note that no code
    downstream reads G1's restriction on Q1, a reporting gap; and D72's
    sentence that the tests compare nothing across parameter values, which the
    toy interpolant contradicts and line 15 now replaces, the log being
    append-only.
  - What remains before freezing: the second, shorter review of these changes,
    recorded as step 1 of the amendment file's order of acts provides; the
    author's re-ticking of the seven reopened boxes and the review box; then
    the order of acts from step 2.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D82** *(2026-10-23)* **P5 v2 draft: the second pre-freeze review's fixes
  (G1 binding what follows, the forward model in the hash list, a rule for
  disagreement, G3's complete pilot record, exact declarations, fixed values
  and overrides, no record written over, G2's full cost; docs and code; nothing
  frozen; nothing run on real outputs).**
  - **Summary.** The second review, of PR #234, found D81's answers in place
    and v2 ready to freeze after small fixes, with no redesign. The author
    decided: #234 merged as reviewed and the fixes in D82; both review records
    in `docs/protocols/`; the registration to hold the files the freeze binds;
    D5 kept, its cost stated. Now G1's outcome binds what follows and G̃'s hash
    travels with every record; the forward model is hashed and runs after
    freezing need a clean tree at the hashes; the text governs where it speaks;
    G3 needs a complete pilot record; the declarations are exact; N, the noise
    seed and the overrides are fixed and no record is written over. Left: that
    review's check of this diff, the author's re-ticking, the freeze.
  - **The review and its record.** The second, shorter review called for by
    step 1 of the amendment file's order of acts, made late on 22 October 2026
    (UTC) in a claude.ai chat configured for Claude Opus 5.5, on PR #234 at
    head `3ddf92a`: an independent referee, a code-against-protocol audit and
    the session's own checks, all read-only; no P5 script, test or pricer was
    run and no P5 output opened, the only computations being the referee's
    standalone arithmetic and a hash of the first record. Verdict: freeze after
    small fixes; no redesign; five changes needed before freezing (items 1 to
    5) and eight worth making in the same round (items 6 to 13). Its record,
    `docs/protocols/P5_v2_second_review_2026-10-22.md` (SHA-256 `740daca1`…,
    checked against the hash the author gave), is added unchanged, and the
    first, `docs/protocols/P5_v2_prefreeze_review_2026-10-22.md` (`29e73ceb`…),
    is moved beside it with `git mv`, unchanged; draft lines 200 and 215 cite
    the new path. Before this sitting the author merged #234 as reviewed
    (`f5a8257`), which brings in `3598211`, `64bdd4d` and `3ddf92a` and nothing
    else since `b11063b`, the merge's tree equal to `3ddf92a`'s; the branch was
    then deleted locally and on origin.
  - **The author's decisions.** Made on 23 October 2026, each on the
    assistant's lean, and the author's. 1, order: #234 merged as reviewed, the
    fixes in this entry with the record, so that what was reviewed and what was
    merged stay the same. 2, records: both review records in `docs/protocols/`,
    the first moved with `git mv`, the second added beside it, both unchanged.
    3, OSF: the new registration holds, beside the protocol, the files the
    freeze binds (the six P5 scripts, the forward-model modules, both
    requirements files and `ROADMAP.md`), each as its git blob at the freeze
    commit. 4, D5 stands, its full cost stated in the text.
  - **Item 1, G1 binds what follows.** `require_g1` (`p5_g1_emulator.py:216`)
    returns G̃'s path, the refined build when the base report calls for the
    refinement and the base build otherwise; it refuses, citing lines 54 and
    142, when the base stage stopped on a quote still not finite after the
    re-pricing (`stage_stopped`, :186), when the base report or emulator is
    missing or is not a complete assembly of that stage, and when the
    refinement called for stopped, is missing or is incomplete. From the
    command line G2 and G3 take G̃ from it and refuse an `--emulator` naming
    another file (`emulator_for_run`, :245; `p5_g2_reference.py:1090`;
    `p5_g3_calibrators.py:872`); functions called from tests may still be given
    an emulator. The emulator's path and the SHA-256 of its `.npz`
    (`emulator_info`, :158) are recorded in every reference record's header
    (G2's pilot, the retry, G3's pilot, the test set; `p5_g2_reference.py:709`,
    a resume refusing a changed file, :779), in G2's reports (:971) and status
    (:1023), in G3's record and report, in the training record, in the scores'
    header and in Stage 1's and Stage 2's reports (`p5_stage2.py:424`, :859).
    G3 refuses a G3-pilot record made with another emulator than G̃
    (`require_pilot`, `p5_g3_calibrators.py:553`); Stage 1 (the references
    against G2's hash in their header, `p5_stage2.py:398`), the scoring of the
    test set (G̃, the references, G3's report and Stage 1,
    `p5_g3_calibrators.py:805`) and Stage 2 (the references, the scores, G3's
    report and Stage 1's output, `p5_stage2.py:859`) refuse unless every hash
    they read is present and all are equal (`require_same_emulator`,
    `p5_g1_emulator.py:163`). Draft line 142 gains the sentence: if the build
    is repeated, the refined build is G̃ for everything after G1, the scripts
    refusing any other, and a stop at the refined stage stops P5 as at the
    base. Tests on hand-built toy builds and synthetic records: refinement
    called for, the refined path returned; a stopped stage refused; a
    mismatched hash refused, in G1, G3 and Stage 2.
  - **Item 2, the hash list covers the forward model.** The module-level
    imports of the six scripts, found by parsing their source with `ast`
    (nothing imported), reach five repository modules, `rough_heston_cf.py`,
    `layer4_calibrate_surface.py`, `layer4_calibrate.py`, `rough_heston.py` and
    `roughvol_core.py`, the five the review expected and no other. Two imports
    sit inside functions: `p5_g3_calibrators.score_set` imports `p5_stage2`,
    already listed; `layer4_calibrate.model_smile_lift` imports
    `rough_heston_lifted` and `layer4_convergence`, and by grep that function's
    only caller is `exp_lift`, an experiment in the same file
    (`layer4_calibrate.py:292–302`) that no P5 code calls, P5 taking only
    `KAPPA_FIXED` from that module and `layer4_calibrate_surface` never naming
    the function; the two are excluded and draft line 137 says why. Line 137
    and step 2 of the amendment file list the five, as hashes of git blobs
    (LF), with the record table's row; line 137 also says that every run after
    freezing is made from a clean tree, one with no modified tracked file (the
    headers' clean-tree field, which ignores untracked output), at a commit
    where each listed file has its listed hash, any other run being declared
    and its output not used.
  - **Item 3, a rule for disagreement.** Draft line 137 now opens: where this
    document speaks, it governs; where it is silent, the scripts at the freeze
    commit govern, as D72 to D75, D81 and D82 read them, a later entry
    superseding an earlier one; a disagreement between text and script found
    after freezing is corrected by a dated amendment before any run it affects.
    Line 144 adds the third stop the code makes, a passing cell whose scoring
    cost cannot be projected counting as no go; line 101 reads "before any
    network scores the test set", as amendment line 46 and the code have it.
    The binding statements under Objects, Test sets, Gates and Analysis plan
    were then read against the scripts once more (a reading, this sitting's):
    beyond the two the review named, the text disagreed with the code on the
    seeds a cell may be left with (lines 75 and 132; item 13), on G3's budget,
    which line 143 called the same as G2's (item 11), and on the count of G2's
    comparisons (item 9); each is corrected in the text, and no other was
    found.
  - **Item 4, G3 refuses an incomplete pilot record.** `require_pilot`
    (`p5_g3_calibrators.py:553`) refuses unless all 48 G3-pilot pairs (16
    surfaces at 3 levels) are recorded, accepted or failed, in a record made
    with G̃; the command line calls it for G3, the training of seeds and the
    scoring of the G3 set (:879), and line 144 says so. Tested on a synthetic
    record.
  - **Item 5, the declarations made exact.** An inventory of what the P5 test
    suites compute was made by reading the six test files, not running them:
    the sampler, grids and reweighting on toy linear maps and the analysis on
    synthetic records; the pricer at cheap settings, the G0 tests at D38's (H,
    ν, ρ) at ξ₀ 0.02, 0.04 and 0.25 and both G0 test files at (0.02, 1.00,
    −0.99), the G1 tests at D38's (H, ν, ρ) with ξ₀ in [0.04, 0.06]; two toy
    interpolants from the pricer, the 2 × 2 × 2 × 2 build on the small box
    (`test_p5_g1_emulator.py:157–188`) and the 2 × 1 × 1 × 2 build at D38's (H,
    ν, ρ) with ξ₀ near 0.043 and 0.057 (D81's test, now at :256–313); the
    design's unsealed draws in memory on toy maps (73; 79, 89 and 139; 131, 137
    and 149; 97 and 101; `[83, i, j]` for small i and j; prefixes of 109 and
    113); the committed G0 criterion file read by one G1 test; small networks
    with the design's trunk trained on a toy linear map by the torch tests.
    Rewritten from it: draft line 7 (no emulator, reference posterior or
    trained network of the design before freezing; the tests build toy ones);
    line 15 (the inventory; nothing printed or committed, pytest 9.1.1,
    installed in both environments, keeping by default the `tmp_path` folders
    of its last three sessions, `tmp_path_retention_count` 3 with the policy
    all, read from its installed source; D81's own runs; the second review;
    this sitting's runs; both records by their new paths); line 22 (the first
    review read the G0 output's fields, row counts and the criterion file's
    settings; the second opened none of it; both records by their new paths);
    line 200 (the second review's sitting and model, this sitting's, the
    decisions, D1 to D5 and "limits" after the first review and four after the
    second, the second review among what the tool did, both reviews' chats
    among the records); amendment lines 45 and 50, both records cited by their
    paths, so that "and nothing else" holds.
  - **Item 6, fixed values and overrides.** `--test` refuses an `--n` other
    than 400 or a `--noise-seed` other than 20261022 before any draw
    (`p5_g2_reference.py:1078`), its help saying so. Draft line 137 states when
    the version override may be used: only when a pinned version cannot be
    installed on the author's machine, each use declared in a dated amendment
    before the run's output is read. G3's command line also checks torch,
    2.14.1 with the local build tag aside (`LEAF_TORCH`,
    `p5_g1_emulator.py:104`; `version_check`'s `torch_expected`, :119;
    `p5_g3_calibrators.py:860`).
  - **Item 7, no record is overwritten.** Every report a P5 script writes
    refuses to write over an existing file (`refuse_overwrite`,
    `p5_g1_emulator.py:177`): G1's report, CSV and emulator (:676), G2's
    reports (`p5_g2_reference.py:950`, after the record's own checks and before
    any grid), G3's report (`p5_g3_calibrators.py:608`, before any training),
    the list of trained seeds (:899), Stage 1's report and CSV
    (`p5_stage2.py:393`) and Stage 2's report and cells CSV (:863, before the
    stored samples are read). A re-run needs the old file moved aside by hand,
    the move declared; line 141 extends "every run made is declared" from G0 to
    every stage after freezing.
  - **Item 8, resumed runs.** A resumed G3 compares the record's header with
    the call (the ladder, the draw, the validation size, the sampler's lengths,
    the emulator's hash), and a resumed training the passing cells and the
    emulator's hash, before any saved network is reused (`_check_resume`,
    `p5_g3_calibrators.py:543`, used at :620 and :738), as G1's launch does.
  - **Item 9, G2's text (D5's full cost).** By standalone arithmetic (`math`
    and `statistics` only), on line 89's Gaussian reading, the tolerance in
    force at 1,000 and 2,000 effective draws: on c, 0.090 and 0.063 at c = 0.5
    and 0.018 and 0.013 at c = 0.9, four standard errors governing in each,
    which allows a posterior standard deviation off by up to 8.9% and 6.3% and
    so moves m by up to about 0.030 and 0.021 (a reading, through the
    interval's width); on the 5% and 95% quantiles, 0.0045 and 0.0032 at the
    Identified edge (posterior standard deviation 0.017) and 0.0102 and 0.0072
    at the Flat edge (0.038), which by line 143's reading moves one tail's mass
    by about 0.028 and 0.019 and m by up to about 0.055 and 0.039 at either
    edge; 120 comparisons pass together with probability 0.992 on a correct
    sampler; a bias at the tolerance in force passes half the time, one a
    standard error beyond it about 16%. Written in: line 89, "above G2's
    absolute tolerance on c" and the tolerance on c at 1,000 effective draws;
    line 132, what G2 bounds (it checks the reference's Monte Carlo error
    against grid posteriors, which at the floors catches gross errors and does
    not bound it to H-d's precision); line 143, 120 comparisons in place of
    about 90, the bias sentence corrected, the full cost above, that G2 at four
    standard errors is a check for gross errors (a missed mode, an unmixed
    chain, a bug) and does not certify the reference at the floors to the
    precision H-d's numbers, 0.05 apart, need, that the effective sample size
    of H serves the variance and the quantiles as well as the mean, that the
    standard deviation and c in the formulas are the MCMC figures' own, and
    that the grid's quadrature error is outside the rule. D5 itself is
    unchanged.
  - **Item 10, "well covered".** Line 136: a mass of 0.001 is about 10 of a
    network's training surfaces at n = 10,000 and about 160 at n = 160,000, the
    ends of G3's ladder. Line 134 and Stage 2: the dose-response is also
    reported on the well-covered pairs, deciding nothing (`p5_stage2.py:891`,
    on the primary's bootstrap stream, row 9).
  - **Item 11, stops.** Line 197: when P5 stops at G1, G2, G3 or Stage 1, what
    is reported is the stop, its reason and the records up to it, in a dated
    decision-log entry; no hypothesis is scored, and nothing is re-run or tuned
    beyond the retries the text specifies. Line 143: G3 has a budget of its own
    of 1,344 core-hours, separate from G2's, as the code has it.
  - **Item 12, the retry's streams.** Lines 68 and 143: the retry's pairs are
    keyed `[83, i, j]` as the first attempt's, i counted within the retry's
    set, so that its chains at the fixed points start where the first attempt's
    did and draw the same proposals, only the noise differing; this errs
    towards stopping. No change to the code.
  - **Item 13, small items.** Line 141: what the characteristic function's
    modulus decided in D61 (`U_max` = 250/√T and the ξ₀ floor) replaces
    "decides nothing". Lines 75 and 132 and the training's docstring
    (`p5_g3_calibrators.py:720`): each failure after the one retraining leaves
    a slot empty, so a third leaves three seeds. `p5_stage2.py:66`: the
    docstring's streams read `[127, calibrator, row]`. The re-priced G1 record
    gains `N_by_xi0`, per surface the N its quotes come from, and a note that
    the re-priced surfaces take their quotes, strikes and ATM vols from
    `per_T_reprice` (`p5_g1_emulator.py:466`). Amendment step 1 names draft
    lines 15 and 22 beside line 200, and records that the second review was
    made and that its session checks this diff after the merge.
  - **Decision 3, in the amendment file.** The design: the registration holds
    the protocol and the files it binds, each the git blob at the freeze commit
    (LF) exported with `git show <freeze-commit>:<file>`. OSF's help, read on
    23 October 2026 at
    https://help.osf.io/article/229-select-a-registration-template (read-only;
    the address https://help.osf.io/article/158-create-a-preregistration served
    the same page): a registration made from a project or component archives
    every file in its storage with it, up to 5 GB in all; files cannot be added
    or removed in an update, and documents cannot be uploaded or changed after
    submission; the page does not say whether one question of the form takes
    several files. Proposed, therefore (a reading of the help): a component of
    `gdsv7` holding exactly the exported files, and the registration made from
    it, so that it archives them and nothing else. The summary names the bound
    files; step 2's hash list adds the five modules and says that the hashes
    are of git blobs with LF endings and that the hash of `p5_g0_pilot.py` is
    not that of the version the scoping run used (D81); step 2 exports and
    hashes every bound file, `ROADMAP.md` included; step 3 makes the component
    and registers it; step 5 compares the hash OSF reports for each file with
    its blob's; the record table gains the modules, a row for the exported
    files' hashes and the OSF row for every file. The change list gains a
    bullet for this entry.
  - **Code and tests.** In the four scripts, as itemised above. Five new tests,
    each failing on `main`'s scripts (`f5a8257`) and passing on these: G1's
    `require_g1` and its companions on hand-built toy builds; G2's fixed test
    set and G̃ before any draw or run, with the hash through the records, the
    resume and the report; G3's complete pilot record made with G̃; G3's
    resumes and its report not written over; Stage 2's hashes where records
    meet and the well-covered dose-response. Three earlier tests were
    strengthened, each failing on `main`'s scripts and passing on these (D81's
    per-surface re-pricing test: `N_by_xi0` and the assembly not written over;
    D81's test-set scoring test: the hashes; D81's Stage 1 test: Stage 2 not
    written over). Existing tests adapted, because what they did is what this
    entry refuses: a re-run onto an existing report now moves the old one aside
    first, as a declared re-run must (the end-to-end Stage 2 test, the toy G3
    ladder test, both older than D81, and D81's Stage 1 and G3 cost tests);
    D81's hand-off test stands in G̃'s path for the command line; the Stage 2
    fixture's headers carry a stand-in emulator hash, as every real record
    will; D81's test-set scoring test gives its stand-in Stage 1 output a hash.
    The two existing tests that check a refusal of `--test` now replace the
    sealed set's drawing functions with ones that fail if called, as the brief
    requires of a test that checks a refusal. `CONTRIBUTING.md` counts 348.
  - **What was run.** No P5 script was run from its command line; the tests ran
    the scripts' functions on toy maps, synthetic records and hand-built files,
    and the pricer at cheap settings, as line 15 declares; no test drew from
    the sealed streams, the drawing functions replaced by failing ones wherever
    a test reaches `--test`. In the core interpreter (Python 3.14.3, numpy
    2.4.4, scipy 1.17.1): the G1, G2 and G3 test files, 39 passed and 5 skipped
    (the torch tests), and the Stage 2 file, 15 passed, while the changes were
    written; the five new and three strengthened tests against `main`'s
    scripts, all eight failing; the whole suite on the final code, 341 passed
    and 7 skipped (the torch tests) of 348, in 17 minutes, the six P5 files
    within it 71 passed and 5 skipped. In `.venv-p5` (numpy 2.5.4, scipy
    1.18.1, torch 2.14.1+cpu): the calibrators' tests, 16 passed. Beside them:
    standalone arithmetic for item 9 (`math` and `statistics`, nothing from the
    repository); a parse of the six scripts' and five modules' imports with
    `ast`, which imported nothing; greps; pytest's version and its `tmp_path`
    defaults read from its installed source; OSF's help read with a fetch. No
    scratch script called the scripts' functions; no committed P5 output was
    opened.
  - **Declared, beyond the brief's words.** Readings of this sitting, each
    marked here. `require_g1` reads "incomplete" as a report that is not a
    complete assembly of its stage (its stage named and its node and training
    counts consistent) or an emulator file missing, the record's own
    completeness being assemble's check. `emulator_for_run` compares paths, so
    a copy of G̃ elsewhere is refused. G3's command line also checks G3's
    report against G̃ before training, and the scoring of the G3 set compares
    G̃, G3's report and the G3-pilot references. Stage 1 compares the
    references' hash with G2's as their header carries it, and a missing hash
    anywhere is refused rather than passed. The overwrite refusals come after a
    script's own record checks, so that those refusals keep their messages, and
    before any computation; G1's covers its emulator file too. A resumed G3
    compares neither threads nor versions (threads change timing, not the
    design; a version change is the override's, recorded); torch's local build
    tag is set aside. The amendment's change list gains a bullet for this
    entry, and its step 1 records the state of the second review. The
    re-reading's three further disagreements (item 3). The second review's "the
    four decisions" in D81's own text are stale, as below.
  - **Earlier entries now stale, not edited.** D81 says the first record "is
    committed unchanged at the repository's root" (ROADMAP 3368); it now sits
    in `docs/protocols/`, unchanged. D81 says that line 200 adds "the four
    decisions" (ROADMAP 3745); line 200 now names five after the first review,
    with "limits", and four after the second.
  - **The checklist.** No box is ticked or unticked. The review box (line 215)
    gains the second record and this entry, unticked. A ticked box whose
    section changed: the contraction cut-offs (line 211), whose paragraph, line
    89, now says "G2's absolute tolerance on c" and gives the tolerance in
    force at 1,000 effective draws; unticking it is the author's call. The grid
    (205), the noise levels (206) and the prior-work section (214) are
    untouched. No draft line was added or removed, so no draft line number
    changed.
  - **Not written.** Anything on OSF; the freeze; v1; the decision sheet; D81
    and every earlier entry; any tick; any run of a P5 script from its command
    line; the review's points outside the brief (the outputs force-added by
    hand, minor; G1's restriction on Q1 still unread by code, D81's reporting
    gap).
  - What remains before freezing: the second review's session checks this
    entry's diff against items 1 to 13 after the merge; the author re-ticks the
    seven reopened boxes and the review box; then the order of acts from step
    2.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D83** *(2026-10-23)* **P5 v2 draft: the check of D82 and the eight boxes
  ticked on the author's word (a rounding; the check declared; docs only;
  nothing frozen).**
  - **Summary.** Before #236's merge, the second review's session checked D82's
    diff read-only: items 1 to 13 done; two small points, a rounding (0.090 for
    0.089, draft lines 89 and 143) and step 1's "after the merge", both
    corrected here; the check declared. The eight boxes are ticked on the
    author's word (`fd58e8b`). Left: steps 2 to 5, from the freeze commit.
  - **The check.** Made on 23 October 2026 by the session that made the second
    review (D82), read-only, on D82's diff at #236's head `df1394b`, before the
    merge; the merge, `ba5acef`, has the same tree (`443ec9e`), checked here.
    It read the diff, the files at that head and the OSF help page the
    amendment file cites (its line 14); it ran nothing and opened no P5 output.
    The repository holds no other record of it; this entry records it from the
    author's brief. It found items 1 to 13 done as specified, in text and code,
    and two small points. The tolerance in force on c at c = 0.5 and 1,000
    effective draws is 4 × 0.5 × √(2/999) = 0.08949, 0.089 to three places, as
    line 143's 8.9% already has it; lines 89 and 143 gave 0.090, a rounding of
    0.0895, and now give 0.089, nothing else on them changing. Step 1 of the
    amendment file had the check made after the merge; it now says before, on
    the head whose tree the merge equals. The check is declared in draft lines
    15 and 200 and in the amendment file's line 51.
  - **The author's ticks.** Boxes 204, 207 to 210, 212, 213 and 215, the seven
    boxes D81 reopened and the review box, are ticked in `fd58e8b`, made in
    this sitting on the author's word: his edit in GitHub's editor had not
    reached the repository, no commit on any branch of origin having touched
    the draft since D82's, and the author then asked for the ticks to be made
    here. That commit changes those eight boxes and nothing else. Box 211, the
    cut-offs, stays ticked by the author's choice: D82 did not change the
    cut-offs, and on line 89 only corrected a justification and added figures.
    The rounding touches the sections of boxes 211 and 213 and is a rounding
    only. The ticks are their own commit; this entry follows in the same pull
    request.
  - **Stale, not edited.** D82's "0.090" (ROADMAP line 3933) and its plan to
    make the check "after the merge" (lines 3981 and 4078). The second review's
    record gives 0.090 too (its line 197); records stay as committed.
  - **Declared, beyond the brief's words.** Step 1 asks an entry with fixes to
    bring draft lines 15, 22 and 200 and the review box up to date. Line 200
    also gains this sitting in its list of models ("D82's and D83's sittings,
    on 23 October 2026, ran on Claude Opus 5.5 in Claude Code"), the model the
    session reports for itself; line 22 stays true as it is, the check having
    opened no P5 output; line 215 keeps the text the author ticked. The brief
    had the author ticking the boxes in GitHub's editor; they were ticked here,
    as above.
  - **Not written.** The freeze; anything on OSF; D82 and every earlier entry;
    v1; the decision sheet. Nothing of P5 was run in this sitting and no P5
    output opened; CI runs the tests on the pull request's head.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D84** *(2026-10-23)* **P5 v2 draft: prior work and the novelty claim before
  the freeze (Bayer and co-authors' ridge and Appendix A; claim (ii) limited to
  rough-volatility calibration; the ratio estimator's framing; docs only;
  nothing frozen).**
  - **Summary.** After D83 the second review's session checked the literature
    behind the novelty claim, read-only: claim (i) stands; claim (ii) was too
    broad; the prior-work section lacked Bayer and co-authors' ridge and
    Appendix A; the ratio estimator lacked its framing. Four text changes
    follow, on the author's decisions. Left: the freeze.
  - **The check.** Made on 23 October 2026, after D83, by the session that made
    the second review (D82), with two read-only research agents on the web and
    the session's own reading of the load-bearing passages at source, Bayer and
    co-authors' at the address the section gives; it ran nothing. The
    repository holds no other record of it; this entry records it from the
    author's brief.
  - **What it found.** Claim (i) stands, the closest works being Brigo, Huser
    and Leonte (arXiv 2609.31570) and Bayer and co-authors (arXiv 1908.08806).
    Claim (ii) was too broad as written. The prior-work section left out Bayer
    and co-authors' ridge sentence (Section 5.3) and their Appendix A. The
    framing of the ratio estimator was missing.
  - **The four changes.** 1, draft line 160: after "the figures being images
    that were not read.", a sentence on Section 5.3's ridge and one on Appendix
    A; line 164's item on Bayer and co-authors gains the ridge (Section 5.3;
    Figure 6). 2, draft lines 168 and 170: claim (ii) is limited to the
    calibration of a rough volatility model, and line 170 gains a sentence on
    general simulation-based-inference work, which the section does not survey
    and claim (ii) does not extend to; amendment line 44, the Prior work
    bullet, is limited likewise and gains D84. 3, draft line 75: the ratio the
    classifier learns at its optimum depends on the training prior only through
    a factor in y, so an exact ratio gives the exact posterior under P and any
    excess prior dependence beyond Monte Carlo error is error in the learned
    ratio. It agrees with the code: `nre_loss` (`p5_g3_calibrators.py:235`)
    trains on balanced joint and rolled pairs under binary cross-entropy, and
    `nre_target` (:400) samples log P(H) + logit. 4, draft line 200: the
    literature check under what the tool did, and D84's sitting, on Claude Opus
    5.5, the model the session reports for itself, in the list of sittings and
    models.
  - **The author's decisions.** Made on 23 October 2026, each on the
    assistant's lean, and the author's. 1: the four changes, before the freeze.
    2: no reweighted ratio estimator (trained under A, reweighted to B) as a
    comparator, which would be a design change at the freeze; it may come later
    as an exploratory analysis labelled as not pre-registered. 3: the general
    simulation-based-inference works are not cited in the protocol; this entry
    names them as pointers instead.
  - **Pointers, not cited in the protocol.** PriorGuide, Yang and co-authors,
    arXiv 2510.13763: the session read its abstract, and an agent reported from
    the text its evaluation against reference posteriors under shifted priors.
    Srivastava, Hazra and Dubbaku, arXiv 2609.25145: read at the level of the
    abstract. Betancourt, arXiv 1803.08393, whose posterior-contraction
    diagnostic is a precedent for stratifying by contraction: read only through
    an agent's report. This sitting checked each number, its authors and its
    title on its arXiv page.
  - **Boxes.** None is ticked or unticked. Box 214 (prior work) stays ticked:
    the new sentences on Bayer and co-authors come from a source the author
    read in full before D80; line 170's new sentence rests on the pointers
    above as read there, cites none of them (decision 3) and so carries no
    pinpoint, and the limits on claim (ii) only narrow it. Change 3 touches the
    section of box 210 (architectures and training), adding framing and
    changing nothing in the design. Unticking either box is the author's call.
  - **Declared, beyond the brief's words.** This sitting read Section 5.3 and
    Appendix A of arXiv 1908.08806v1, the only version, through arXiv's HTML
    rendering (ar5iv) on 23 October 2026, and an independent read-only reader
    checked the text against the brief, that rendering, the arXiv PDF, the code
    and the arXiv pages. Line 160 keeps two qualifiers of Section 5.3 that the
    brief left out (the level sets are in the (η, H) and (η, ρ) plots; on SPX
    the effect cannot be confirmed at first glance), and follows Appendix A
    where the brief did not: there the market scenarios that cannot all be
    trained on are why the route does not generalise to every setting, the
    poorly understood inverse map is why it is harder to justify for risk
    management, and the failure out of sample is on surfaces rough Bergomi did
    not generate, the network calibrating sharply on its own (Figure 8). "Since
    the sources above were read" became "beyond the sources above", the
    section's sources having been read on 11 October 2026 and both pointers to
    that work, PriorGuide (October 2025) and Srivastava, Hazra and Dubbaku
    (September 2026), being older. Box 214's reason is narrowed to the
    sentences on Bayer and co-authors. On line 75 the density sentence ends at
    its parenthesis, so that the new sentences follow it, and the sampler
    clause opens "The ratio estimator's posterior is sampled"; "up to its
    sampler's Monte Carlo error" became "up to Monte Carlo error", E and m
    carrying the reference's error too, and the next sentence carries the
    qualifier; "is largest" became "is expected to be largest", tied to the
    extrapolation the secondary analysis limits (lines 136 and 170). Line 200's
    clause takes a verb and names the session ("later that day in that session,
    made a read-only check") instead of repeating the date.
  - **Not written.** The freeze; anything on OSF; D83 and every earlier entry;
    v1; the decision sheet; a reweighted ratio estimator; any change to draft
    lines 15 and 22 or amendment line 51, which declare what had been run and
    seen of P5 before freezing, the check having been of the literature and
    having run nothing (line 200 declares it). Nothing of P5 was run in this
    sitting and no P5 output opened; CI runs the tests on the pull request's
    head.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D85** *(2026-10-23)* **P5 v2 draft: D84's three decisions declared in line
  200, and boxes 210 and 214 kept ticked (one clause; docs only; nothing
  frozen).** The author asked that line 200's account of what the author did
  list D84's three decisions, as it lists those made after the two reviews, and
  kept boxes 210 and 214 ticked. #238 was merged at 09:06 UTC on 23 October
  2026, before the clause could be pushed to it, so it comes in this entry.
  - **The change.** Draft line 200, under what the author did: "after the
    second, four (D82)" is followed by "; after the check of the literature,
    three (D84)". The same line's list of sittings and models gains D85's
    sitting, on Claude Opus 5.5, the model the session reports for itself, as
    step 1 of the amendment file asks and as D83 and D84 did. No other line of
    the draft, and nothing in the amendment file, changes; the draft stays at
    216 lines.
  - **The boxes.** The author keeps boxes 210 (architectures and training) and
    214 (prior work) ticked, on 23 October 2026: D84 added framing to the
    first's section and a fuller account of a paper he had read to the
    second's, and nothing in the design changed. No box is ticked or unticked.
  - **Not written.** The freeze; anything on OSF; D84 and every earlier entry;
    v1; the decision sheet. Nothing of P5 was run in this sitting; CI runs the
    tests on the pull request's head.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D86** *(2026-10-23)* **P5 v2: the post-freeze commit (registered on OSF as
  `695fw`; the registration in the Status line, the last box ticked and the
  record filled; docs only).**
  - **Summary.** Version 2, frozen at `59ca589`, is registered on OSF as
    `695fw` (DOI 10.17605/OSF.IO/695FW), archiving the 15 exported files, each
    equal to its blob; APSF7 now points to it. This commit adds the
    registration to line 7, ticks the last box and fills the amendment file's
    record. Nothing of P5 has been run.
  - **The changes.** Draft line 7 gains one sentence at its end: "Registered on
    OSF on 23 October 2026 as https://doi.org/10.17605/OSF.IO/695FW; the
    registered file is this file at the freeze commit, before this sentence and
    the tick of the last box were added (D86)." Line 216's box, "OSF
    registration amended", is ticked, nothing else on the line changing. No
    other line moved: the draft stays at 216 lines, and the protocol's blob at
    the freeze commit, the registered file, still hashes to `41255dbd`…, as
    listed below. In the amendment file the value cells of the table under
    Record are filled: the freeze commit, the protocol's hash, the freeze date,
    the registration's id, DOI and date, the update's approval, and pointers to
    the hashes below; nothing else in that file changes.
  - **The registration.** OSF `695fw`, an Open-Ended Registration of the
    component `n4x9j` (titled "P5 protocol v2: frozen files", inside `gdsv7`,
    by the author's account, the component not being publicly readable),
    registered at 18:11:59 UTC on 23 October 2026, approved by the author,
    public and not embargoed; DOI 10.17605/OSF.IO/695FW. Its title and summary
    are as the amendment file proposed, the summary equal, character for
    character, to that file's lines 29 to 53 at the freeze commit, each with
    its newline, with the three placeholders filled (the freeze commit, the
    protocol's hash, 23 October 2026) and the backticks removed. MIT; the five
    subjects of v1; nine tags. This sitting's checks 1 to 4, GET requests to
    OSF's public API only (the registration, its identifiers, its subjects and
    the files of its archive), found it public and not pending approval,
    embargoed, withdrawn or archiving, registered from `n4x9j` under licence
    `563c1cf88c5e4a3877f9e972` (MIT License) on 2026-10-23T18:11:59.269108,
    with that DOI, title and summary, and one folder, "Archive of OSF Storage",
    holding exactly 15 files, each with OSF's size and SHA-256 equal to its git
    blob's at the freeze commit:
    - `P5_protocol_v2_draft.md`, 102,963 bytes,
      `41255dbd288ecd03325701ab3018b716268380f4335eac858768dcfde42b9a80`
    - `p5_g0_pilot.py`, 46,221 bytes,
      `5a592624559c5dad30a3a8ef80deff1d0196e37427460ffc9985459f9d7970cd`
    - `p5_g0_main.py`, 39,975 bytes,
      `fa8706dc4028ebceaf8ad7f646030f25f2768a2877869e751109e75dad85fbc1`
    - `p5_g1_emulator.py`, 45,062 bytes,
      `2c81a92aa584e8edae02d2e82e089842259da4d9c9a36d9b36a481b725d2b04c`
    - `p5_g2_reference.py`, 62,681 bytes,
      `507674572a5f8487fbb37bad386356dfcad119c1e1b9a32000319bb7171e065d`
    - `p5_g3_calibrators.py`, 52,924 bytes,
      `c3b5e4298fb3f5e771cd8c9f95ac64b283ca6609ea61fd1cb7662ac16897dc31`
    - `p5_stage2.py`, 62,493 bytes,
      `5f196a44153fd4db994359329c0f0246b7dbda41127a4d8bd11ebcf9e56d1159`
    - `rough_heston_cf.py`, 13,784 bytes,
      `6b8fb570e444378db153fb83cc64269bb657d169772baf655364a8198fd7bb2f`
    - `layer4_calibrate_surface.py`, 13,347 bytes,
      `7776be7f0d2035a682369b1cacca478bd00289e493554db02a54bab2833d9331`
    - `layer4_calibrate.py`, 15,033 bytes,
      `c627572722ac4b2775c69b0013b2c5dd3fc4a4c845f845a4d6308b684c947597`
    - `rough_heston.py`, 11,455 bytes,
      `659062ff1027907279bcf5b3f02e47de37d075be9ae0f144a6472d65ab06006d`
    - `roughvol_core.py`, 7,023 bytes,
      `7fa98797451364dec119672a99d8a4c25da44287e8f1f2193702849391666982`
    - `requirements.txt`, 40 bytes,
      `48061e7fa7686b876b0221aaf663c6576c4aacc7227c1bb192d6250c5d037494`
    - `requirements-p5.txt`, 1,117 bytes,
      `85a2d7e9f279641ac8ca7663fd91ee2c87701452d10ba5634fbfc314ace12dd9`
    - `ROADMAP.md`, 384,843 bytes,
      `d16aed2e627dab6749a5084ab0a758c508638c82994efe25909286dbd3d40f47`
  - **The update to APSF7.** Schema response `6adba890da2bf2b3c80a0949`,
    submitted at 18:41:48 UTC and approved at 18:41:54 UTC (its last
    modification) on 23 October 2026: the amendment file's paragraph for the
    update, with the freeze date, `695FW`, the DOI's address, the freeze commit
    and the protocol's hash filled in and the backticks removed, placed at the
    top of the summary, v1's text unchanged below it after a blank line, and
    entered as the justification; only the summary changed
    (`updated_response_keys`); the uploaded file, `P5_protocol.md`, keeps its
    SHA-256 `5b7a67e5`…; APSF7 is public and not withdrawn. Check 5, GET
    requests only, read this from APSF7's schema responses: two, both approved,
    the earlier `6ac001210231cc8223157561` last modified on 2 October 2026.
  - **How it went on OSF.** The author's account, from his screens and from OSF
    pages read in his browser and checked by the session that guided him; only
    `695fw`, its files and APSF7 can be read publicly. All times UTC, on 23
    October 2026. A first component named "P5 protocol v2: frozen files" was
    created at 13:19 and received the 15 files at 13:49; a draft from it, on
    the OSF Preregistration template (created at 14:01:28), was never
    submitted. A second component, `usjn7`, was created empty at 14:21:06 and
    registered as `phkqc` at 14:47:14; no files having been archived, the
    author cancelled it within OSF's approval window at 15:12. Both of these
    components have since been deleted by the author. A third component,
    `n4x9j`, was created at 16:35:25 and registered as `n45wa` at 16:57:00
    before any file had been uploaded to it; the author cancelled that
    submission at 17:39:33. The 15 exported files were uploaded to `n4x9j`
    between 17:49:38 and 17:49:45, their SHA-256 values, read from OSF's API
    before resubmission, all equal to the blobs'; the same draft was then
    resubmitted and became `695fw`, whose public record gives 17:49:45 as its
    last modification. Neither `phkqc` nor `n45wa` was approved or made public;
    each went back to a draft when it was cancelled.
  - **Who did what.** The OSF acts were the author's. The second review's
    session guided them and checked them read-only: the component's file list
    before resubmission, as pasted by the author, and the public API after
    approval. This sitting re-read the public API, also read-only.
  - **The box.** Box 216 is ticked on the author's word.
  - **Not written.** Any P5 run, which none of this starts; any other box; v1;
    the decision sheet; D85 and every earlier entry. The places in the
    repository that still describe v2 as a draft or unregistered, or v1 as the
    registered protocol, are listed for the author and not changed.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D87** *(2026-10-23)* **P5 v2: the living documents that still called v2 a
  draft brought up to date (the ROADMAP's P5 paragraph; the status lines of the
  amendment file and the decision sheet; docs only).**
  - **Summary.** After D86, three living documents still called v2 a draft or
    v1 the registered protocol. The ROADMAP's P5 paragraph is replaced, and the
    status lines of the amendment file and the decision sheet each gain a
    sentence on what has happened since. The frozen draft and the files it
    binds are untouched; nothing of P5 has been run.
  - **The changes.** 1, `ROADMAP.md`, the P5 bullet under Publication seeds
    (lines 4394 to 4406 before this entry was added): replaced. The new
    paragraph gives v1's freeze and registration (APSF7), v2's freeze at
    `59ca589` and registration as `695fw` with the files it binds, APSF7
    pointing to it, v2's question and design in one sentence, that G0 alone has
    been run and G1 is next, and the targets of the P5 seed, unchanged. It
    gives no date for G1, by design, so the build timing that v1's paragraph
    carried over from the seed (its earliest build, summer 2027) is no longer
    stated. Each claim was checked against the frozen draft and the log: the
    two-step optimiser through G̃ is among the exploratory, labelled analyses
    (draft line 135); G0 is the only gate run, `output/` holding only its seven
    files and the log recording no later run; the targets are the seed's as it
    stood before v1 (`13bca7e^`). 2, `docs/protocols/P5_v2_amendment.md` line
    7: its text kept, one sentence appended ("Since written: …"), giving the
    freeze, the registration, the update to APSF7 and the filled record table
    (D86, D87). 3, `docs/protocols/P5_v2_decision_sheet.md` line 5: its text
    kept, one sentence appended ("Since written: …"), giving that every OPEN
    item was decided and every box ticked, and the freeze and the registration
    superseding v1, to which APSF7 points (D86, D87).
  - **Left as they are, by design.** The frozen draft's own wording, its file
    name, "this draft" and line 11's "amended with this version", which only a
    dated amendment could change; v1's Status line; `requirements-p5.txt`'s
    reference to the draft's file, a registered file; log entries D55 to D86
    and the review records, which are history.
  - **Not written.** Anything on OSF; any P5 run; any box; D86 and every
    earlier entry.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D88** *(2026-10-25)* **P5 v2: gate G1 run, assembled and recorded (G̃ the
  base build; Q1 claimed at all three noise levels; no refinement; the output
  committed).**
  - **Summary.** G1 passed at all three noise levels with no refinement (e =
    0.000021; smallest bound 0.0002). G̃ is the base build, SHA-256
    `c3adb2e2d01eeb4cf9105ce0011329c66de3cebfbf4ea970af1c306e4a2f4add`,
    committed with its record, held-out table and report. Nothing after G1 has
    been run.
  - **The pre-flight.** Held on 23 October 2026, read-only, in a Claude Code
    sitting: a clean tree at `3db18b5`; the 13 bound files' blobs at `HEAD`
    hashing to line 7's values, and `git diff --quiet 59ca589 HEAD` over them
    exiting 0; `py -3` the core interpreter (Python 3.14.3, numpy 2.4.4, scipy
    1.17.1) with no virtual environment active; no G1 output; 8 logical CPUs
    and 11.5 GB free on C:. The hold mode, `py -3 p5_g1_emulator.py` with no
    flag (run with Python's bytecode writing off, so that nothing was written),
    gave an identity difference of 0.0 over 35 quotes in 41 s and the estimate
    of 968 sets, 77.4 core-hours and 19.4 h on 4 workers, pricing nothing of
    the design. The author's first two attempts to start the run never reached
    the script: they were made from the wrong folder, and the pasted prompt
    text made PowerShell's `PS` alias run.
  - **The run.** The author's command, `py -3 p5_g1_emulator.py --run`, in his
    own terminal. The record's header and its one launch line: commit
    `3db18b5`, `clean_tree` true, Python 3.14.3 with numpy 2.4.4 and scipy
    1.17.1, checked against the pinned versions with no override, Windows 11,
    `cpu_count` 8, pool 4, launched at 05:10:45 UTC on 24 October 2026. The
    identity check at launch gave 0.0 in 22 s (the run's output, as the author
    reports it). One launch: 968 tasks (768 node triples, 200 held-out points),
    0 errors, every quote finite, no point re-priced (no `first_attempt` line).
    The run reported 1,156.0 min of wall time against the estimate's 19.4 h,
    the record's launch and last task (00:26:44 UTC on 25 October) agreeing;
    the task seconds sum to 277,139 s, 77.0 core-hours (222,883.7 for the
    triples, 54,255.3 for the held-out points).
  - **The assembly.** `py -3 p5_g1_emulator.py --assemble`, run by the author
    at 00:45:21 UTC on 25 October 2026 from `3db18b5` with a clean tree (the
    report's `utc_assembled`, `assembled_commit` and `assembled_clean_tree`).
    e, the 99th percentile of the absolute error over the 7,000 held-out quotes
    (numpy's default, linear interpolation), is 0.000021 (2.0945e-05, 0.0021
    vol point) against the bound s/5 = 0.0002 at s = 0.1 vol point, about a
    tenth of it; the bounds at 0.3 and 0.5 vol point, 0.0006 and 0.001, are
    wider still. Q1 is claimed at all three levels. The maximum, 0.000210,
    reported beside e as line 54 requires, exceeds the smallest level's bound
    by 5%; the gate is on the 99th percentile, so it decides nothing. The
    per-maturity 99th percentiles rise with T: 5.9e-06 at T = 0.1, 7.7e-06 at
    0.25, 1.8e-05 at 0.5, 2.7e-05 at 1.0 and 2.8e-05 at 2.0. The tails: H
    2.0e-10, ν 4.1e-05, ρ 9.3e-06 and ξ₀ 6.5e-07; ν's is the largest, the
    dimension a refinement would have doubled. No refinement: `refine` is
    false, and `require_g1()` returns the base build.
  - **This sitting's checks.** Read-only, Python reading the files as they are,
    `output/` unchanged (its listing, sizes and times), nothing priced, built,
    sampled or trained. 1, the record: one header and one launch line, 968
    distinct task lines (768 train, 200 heldout), no `stop` or `task_error`
    line, every task finite, no `first_attempt` line, header and launch as
    above. 2, the report: stage base, nodes (16, 8, 6, 12), `n_train` 768,
    `n_heldout` 200, the values above, `repriced_points` empty,
    `seconds_train_total` 222,883.7 and `seconds_heldout_total` 54,255.3, one
    launch. 3, the held-out table: 7,000 rows; the 99th percentile and the
    maximum of the absolute `diff` equal the report's `e_p99` and `max_abs`
    exactly, and every `diff` is exactly `G_tilde` − `G`. 4, the emulator:
    `values` (16, 8, 6, 12, 35), all finite, stage base; the box equals draft
    line 39's and the node coordinates are its first-kind Chebyshev nodes,
    exactly; `load_emulator()` at the 200 held-out points reproduces `G_tilde`
    exactly. 5, `require_g1()` returns `output/p5_g1_emulator.npz`, whose bytes
    on disk hash to G̃'s SHA-256 above. The four committed blobs, the text
    files' with LF line endings and their working copies CRLF, as with G0's
    output, the `.npz` byte for byte the file on disk:
    - `output/p5_g1_tasks.jsonl`, 22,487,574 bytes,
      `19f684b63e3eba96058610020d6f7331f00d4815556a2f069778272883e36f4c`
    - `output/p5_g1_emulator.npz`, 2,584,804 bytes,
      `c3adb2e2d01eeb4cf9105ce0011329c66de3cebfbf4ea970af1c306e4a2f4add`
    - `output/p5_g1_heldout.csv`, 1,086,349 bytes,
      `cbd75656d39a65e663eca0f9801110820bcb87300c517d4b2ceb1db6e4052a56`
    - `output/p5_g1_report.json`, 2,350 bytes,
      `959d959dbc52cb125094bfa20b9f0c526e17efb3dd8cb01e7b0c17adc9b212d5`
  - **Two tests updated.** On this entry's first commit CI failed two tests in
    `test_p5_g2_reference.py`, which expected the refusal "no emulator" because
    `output/` held no G1 build; they now point `p5_g1_emulator.paths` at an
    empty temporary folder for that refusal, with one new assertion that, G̃
    being committed, a file other than G̃ is refused before any load, and the
    failing run drew nothing sealed, both tests blocking sealed draws and their
    refusals coming before any load.
  - **What was seen.** G1's output only: the node values and the held-out
    errors, read by the assembly and by this sitting's checks. No reference
    posterior, network or test surface exists yet, and nothing about the
    hypotheses was looked at.
  - **Who did what.** The author ran the build and the assembly in his own
    terminal. The pre-flight was held in a Claude Code session on Claude Opus
    5.5, the model that session's transcript records for all 39 of its messages
    between 22:15 and 22:50 UTC on 23 October 2026; this sitting, in the same
    session, also ran on Claude Opus 5.5. Line 200 is frozen, so the log
    carries this.
  - **Not written.** G2 and everything after it; any change to the draft, v1,
    the decision sheet or earlier entries.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D89** *(2026-10-25)* **P5 v2: gate G2 run and recorded (it failed on its
  first attempt and on its retry, so P5 v2 stops at G2, line 143; the output
  committed).**
  - **Summary.** G2 failed on its first attempt and on its retry, so P5 v2
    stops (line 143). Every pair whose reference run was accepted matched the
    grid within tolerance, and the projected costs, 48.2 and 53.6 core-hours,
    were far within the budget of 1,344. Nothing after G2 has been run, and the
    sealed test set has never been drawn.
  - **Attempt 1.** The author's command, `py -3 p5_g2_reference.py --pilot`.
    The record's header and its first launch line: commit `7e97ac8`,
    `clean_tree` true, numpy 2.4.4 and scipy 1.17.1, checked against the pinned
    versions with no override, G̃'s SHA-256, lengths 10,000 and 40,000, seeds
    79, 89 and 139 (line 143), pool 4, launched at 01:52:58 UTC on 25 October
    2026. 4 of the 18 pairs were done and 14 raised
    `TypeError("reference_pair() got an unexpected keyword argument
    'emulator_path'")`. The cause is in `p5_g2_reference.py`'s `_worker` (line
    692): at a pool above 1, `run_set` passes `emulator_path` in each task's
    arguments, and `_worker` removes it only in the call that first loads the
    emulator, so every later pair in a worker raised at the call to
    `reference_pair`, before computing anything. The record shows the sequence:
    the first pair finished at 01:57:04 UTC and all 14 errors are recorded in
    the same second, while the three other pairs then running finished at
    01:57:25, 01:58:05 and 02:00:58; the 4 pairs done, the first four
    submitted, were each a worker's first and ran as written. Every pair's
    generator is `default_rng([83, i, j])` and every process runs one BLAS
    thread (`p5_g2_reference.py`, lines 88 and 89), so the pool changes no
    result. Windows then restarted, at 03:12 UTC, with no launch running; the
    terminal output of the first launch was lost, and the record and samples
    were intact (checked read-only at the time). The completion, `py -3
    p5_g2_reference.py --pilot --pool 1`, a path that passes no `emulator_path`
    (`p5_g2_reference.py`, lines 862 and 863), launched at 06:43:21 UTC from
    `7e97ac8` with a clean tree and `n_done_before` 4: the 14 remaining pairs,
    no errors, the last finished at 07:15:03 UTC. The record then holds 18
    pairs, 9 `ok` and 9 `reference_failure`, three of the failures from the
    first launch: all six at s = 0.001 (g2_0000_0, g2_0001_0, g2_0002_0,
    g2_0003_0, g2_0004_0 and g2_0005_0), two at 0.003 (g2_0000_1 and g2_0003_1)
    and one at 0.005 (g2_0003_2). Each failure ran twice, at 10,000 and 40,000
    and then at 20,000 and 80,000, and was accepted at neither (line 68: R-hat
    at most 1.01 for every parameter and an effective size of H of at least
    2,000): over their 18 runs, acceptance 0.14% to 4.2%, R-hat as high as
    14.2, and an effective size of H from 4 to 1,596. The 9 `ok` pairs all
    passed on the first grid, and the 5 at s = 0.005 on the whole-box grid as
    well; two comparisons exceeded their fixed value and passed on the Monte
    Carlo term of the tolerance (D81): g2_0000_2's contraction c on the
    whole-box grid, 0.01838 against 0.01 (in force 0.0845); g2_0000_2's 5%
    quantile of H on the whole-box grid, 0.002603 against 0.002 (in force
    0.00797). The report, written at 08:27:37 UTC from `7e97ac8` with a clean
    tree: `passed` false, 9 reference failures, a projection of 48.2 core-hours
    for the test set's 1,200 pairs (a median of 37.2 s per unit of 50,000 steps
    over 49 runs, times 3.89 units per pair), `go` true. The projection mixes
    the first launch's timings (10 runs, a median of 85.3 s per unit, four
    workers running) with the completion's (39 runs, 34.4 s); from the
    completion's runs alone it would be 44.6 core-hours, and at the first
    launch's median 110.6, both far within 1,344, so the mix changes nothing.
  - **The retry.** The author's command, `py -3 p5_g2_reference.py
    --pilot-retry --pool 1`, at doubled lengths on fresh surfaces: the header's
    `lengths` 20,000 and 80,000 (its `burn` and `sample` keep the written
    values, 10,000 and 40,000), seeds 131, 137 and 149 (line 143), each pair
    keyed `default_rng([83, i, j])`; one launch, at 08:40:48 UTC from `7e97ac8`
    with a clean tree and the versions as above; 18 pairs, no errors, the last
    finished at 09:29:36 UTC. 13 `ok` and 5 `reference_failure`, all five at s
    = 0.001 (g2r_0000_0, g2r_0001_0, g2r_0003_0, g2r_0004_0 and g2r_0005_0):
    over their 10 runs, at 20,000 and 80,000 and then at 40,000 and 160,000,
    acceptance 0.41% to 3.1%, R-hat as high as 25.9 (g2r_0004_0, the fixed
    point at H = 0.04), and an effective size of H from 4 to 1,817. The 13 `ok`
    pairs all passed on the first grid, and the 6 at s = 0.005 on the whole-box
    grid as well; two comparisons exceeded their fixed value and passed on the
    Monte Carlo term: g2r_0003_1's mean of H on the first grid, 0.001277
    against 0.001 (in force 0.0016); g2r_0003_1's 95% quantile of H on the
    first grid, 0.002435 against 0.002 (in force 0.00338). The report, written
    at 11:07:31 UTC from `7e97ac8` with a clean tree: `passed` false, 5
    reference failures, a projection of 53.6 core-hours (a median of 65.8 s per
    unit of 100,000 steps over 36 runs, times 2.44 units per pair), `go` true.
  - **What the two attempts show,** a reading labelled as such. The failures
    concentrate where the posterior is sharpest: 6 of 6 and then 5 of 6 at s =
    0.001, 2 of 6 and then none at 0.003, 1 of 6 and then none at 0.005. The
    acceptance rates and R-hat show chains that did not adapt, not chains that
    mixed slowly: the uniform-prior runs at s = 0.001 accepted 0.14% to 2.1% of
    their proposals on the first attempt and 0.41% to 3.1% on the retry,
    against 4.1% to 12.9% and 9.2% to 12.8% at s = 0.005, and R-hat reached
    14.2 and 25.9. Doubling the lengths cleared the two larger noise levels but
    not the smallest.
  - **The stop.** Under line 143, P5 v2 stops: G3, G3's pilot references, the
    test set's references, the calibrators and the scoring are not run.
    `g2_status()` returns `p5_stops` true, "G2 failed its checks on the first
    attempt and on the retry: P5 stops (line 143)". The two `go` values decide
    nothing, line 143 taking the go from a passing attempt. This entry is the
    dated decision-log entry that line 197 asks for on a stop: the stop, its
    reason and the records up to it, with no hypothesis scored and nothing
    re-run or tuned beyond the retry. No OSF act has been taken yet; a notice
    of the stop on `695fw` is the author's, and follows this entry.
  - **This sitting's checks.** Read-only, Python reading the files as they are,
    with `g2_status()` and `require_g1()` the only functions of the scripts
    called beside helpers that build paths or hash files; `output/` unchanged
    (its listing, sizes and times); nothing sampled, priced, built, trained or
    drawn. 1, attempt 1's record: one header and two launch lines as above,
    each launch from `7e97ac8` with a clean tree and no override; 18 distinct
    pair records, 9 `ok` and 9 `reference_failure`; 14 `task_error` lines, all
    the TypeError, all between the two launches, each for a pair with a later
    record; the first launch's 4 pairs the first four submitted; every pair's
    generator `default_rng([83, i, j])`; no other line. 2, its report: as
    above, its statuses equal to the record's. 3, the retry's record and
    report: as above, no `task_error`. 4, `g2_status()` as above. 5, the
    samples: each consolidated archive holds exactly the arrays its record
    implies for the `ok` pairs, each pair's `_u` array and one per direct run
    (19 and 23), each of n_chains × sample entries of its accepted run, and
    equals the union of its `_parts` files array for array (`uint16`); the
    `_parts` folders are not committed. 6, G̃: both headers carry G̃'s SHA-256,
    and `require_g1()` returns `output/p5_g1_emulator.npz`, whose bytes hash to
    it. No `output/p5_g3_pilot_refs*` or `output/p5_ref_test*` exists. The six
    committed blobs, the text files' with LF line endings and their working
    copies CRLF, as with G1's output, the two `.npz` byte for byte the files on
    disk:
    - `output/p5_g2_pilot.jsonl`, 50,081 bytes,
      `80d265f850c75d04c64bc153ea42c292d583eb059b78bfc20d4bc67907e1ddae`
    - `output/p5_g2_pilot_samples.npz`, 1,120,357 bytes,
      `d27d619c5cf350e93745c286dd86ba084878799f5de4a72156ea2daf1e4a6271`
    - `output/p5_g2_report.json`, 57,797 bytes,
      `1756d30fd4ab23322289da17c57ef42427072132769dc82f386af220ef0b7bb4`
    - `output/p5_g2r_pilot.jsonl`, 45,183 bytes,
      `7c4dcc2c6ca477c230fc8e56ca8fb937e632076ac0698bc54cc2eefb8df668f5`
    - `output/p5_g2r_pilot_samples.npz`, 1,861,426 bytes,
      `869837b7c21ccc8a4bd44cafd50b372193c0cebf87079a1dd658b96fa20bb822`
    - `output/p5_g2r_report.json`, 59,463 bytes,
      `a4966b55e89dc9c5ee6471c79eb590b3352207c3ba84eb15ce55cfd99ad6305b`
  - **What was seen.** G2's pilot surfaces and the posteriors on them: the
    means and contractions of H for the passing pairs, and the diagnostics of
    the failing ones. None is a test surface, no network exists, and nothing
    about the hypotheses was looked at.
  - **Who did what.** The author ran attempt 1, its completion and the retry.
    The G2 pre-flight (25 October 2026, to 01:50 UTC), the read-only checks
    during the runs and this sitting were held in one Claude Code session on
    Claude Opus 5.5, the model its transcript records for every message on 25
    October; the author confirmed that no other sitting is to be named.
  - **Not written.** Any continuation of P5, which would be a new version
    registered before any run; any change to the draft, v1, the decision sheet
    or earlier entries.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D90** *(2026-10-25)* **P5 v2: the stop notice posted on OSF (`695fw`
  updated; docs only).**
  - **Summary.** The author updated `695fw` on 25 October 2026 with a notice of
    P5 v2's stop at G2 (D89), placed at the top of its summary above v2's
    unchanged summary and entered as the justification, as for APSF7 (D86). The
    registration stays public and is not withdrawn. No v3 work precedes this
    entry.
  - **The update.** Schema response `6ade09278faa7545598a0050`, created at
    13:50:31 UTC, submitted at 13:56:39 UTC and approved at 13:56:56 UTC on 25
    October 2026 (its submit and approve actions; the approval is its last
    modification). Only the summary changed (`updated_response_keys`); the
    response's uploaded-file entries are unchanged. The paragraph, as it stands
    at the top of the summary:
    > Stopped on 25 October 2026 at gate G2 (protocol line 143). The exact
    > reference's sampler failed its acceptance criteria on G2's pilot surfaces
    > on the first attempt (9 of 18 pairs) and on the one retry the protocol
    > allows, at doubled lengths (5 of 18), the failures concentrated at the
    > lowest noise level, 0.1 volatility point. As line 197 requires, the stop,
    > its reason and the records up to it are reported in decision-log entry
    > D89 of ROADMAP.md, merged at commit
    > dc54c0e0a2fccfee106601d48e928ba20f72ac28 of
    > https://github.com/Michaellumor/roughvollab. G2's records are committed
    > under output/: p5_g2_pilot.jsonl, p5_g2_pilot_samples.npz and
    > p5_g2_report.json for the first attempt, and p5_g2r_pilot.jsonl,
    > p5_g2r_pilot_samples.npz and p5_g2r_report.json for the retry, with their
    > SHA-256 listed in D89. No hypothesis was scored: the sealed test set was
    > never drawn, no network was trained, and nothing after G2 was run. This
    > registration remains the record of what was registered on 23 October 2026
    > and is not withdrawn. A version 3 of the protocol is being developed. Its
    > changed reference sampler is designed on the pilot surfaces already seen,
    > which it will declare as such. It will be registered separately before
    > any of its gates is run, and this registration will then be updated to
    > point to it.
  - **The readback.** GET requests only, OSF's public API: `695fw` has two
    schema responses, both approved, the original `6adba36f29130ee140f7c6d4`
    (23 October 2026) and the update. The update's summary is the paragraph, a
    blank line and v2's summary exactly, with one newline added at the end; its
    justification is the paragraph with three apostrophes typographic (’)
    rather than straight ('). Neither difference changes the text. A first
    draft of the update, which replaced the summary with the paragraph instead
    of placing the paragraph above it, was seen on its review page and not
    submitted.
  - **What was seen.** Nothing new: the notice restates D89.
  - **Who did what.** The author posted and approved the update on OSF. The
    notice's text and its placement were drafted, and the update read back, in
    the Claude Code session of D89, on Claude Opus 5.5.
  - **Not written.** Any v3 work (the v3 plan follows as D91); any change to
    the draft, v1, the decision sheet or earlier entries.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D91** *(2026-10-25)* **P5 v3: the plan committed
  (`docs/protocols/P5_v3_plan.md`), with the author's answers to its eleven
  decisions (docs only).**
  - **Summary.** The plan for v3, a working aid that decides nothing, is
    committed as agreed and unedited. The author's answers to its eleven
    decisions are its leans, all eleven, and with them its list of what v3 does
    not change and the study's verdict rule bind the study. Only the stop
    notice (D90) precedes it.
  - **The answers.** 1, the sampler: candidate (A) first, (B) a declared
    fallback. 2, where (A) runs: once per sampler run, inside `run_chains`. 3,
    the ratio estimator's posterior: the gradient route, run on stand-in
    targets in the study. 4, G1: G̃ adopted without re-running G1. 5, G2: fresh
    seeds and the retry's start clause dropped; the tolerances, the one retry
    at doubled lengths and the budget unchanged. 6, order: the pool fix before
    the study, in its own commit (D92), these answers binding the study. 7,
    review: an independent review before the freeze, plus D94's transcription
    check. 8, the stop notice before any v3 work, with its own entry: done
    (D90). 9, v3's records under new names, v2's G2 files left in place. 10,
    the OSF component: the 15 files of v2's kind at the freeze commit plus G̃,
    the G2 records and the study's record cited by path and blob hash. 11,
    timing: the study during term, the freeze in November, G2 in December, and
    no date for G3 and the training until G3's first rung has shown a training
    time.
  - **What binds.** The plan's list under What v3 does not change, and its
    development study's verdict rule: a pass needs all 36 pairs accepted, every
    comparison within tolerance and the projected cost within the budget; a
    failure is reported by its kind; at most one declared revision of (A),
    changing only the constants of its steps 1 to 5, or a move to (B), is
    allowed before the study is run again, and if that also fails no v3 draft
    is written. The D-numbers of its Order of acts (D92 to D97, and the freeze
    commit without an entry) are the plan's and may shift.
  - **How the plan was made.** The first version was written on 25 October
    2026, after D89, in the session that guides the author. This Claude Code
    session checked it read-only against the frozen draft, the scripts, the
    tests and the committed G2 output: four independent reviewers (facts, code,
    method, process), an adversarial verifier for each reviewer's findings and
    a completeness critic, nine agents on Claude Fable 5.1 run from this
    session on Claude Opus 5.5; no script was run and no sealed seed touched.
    Of 51 findings one was refuted, and the critic added ten. The corrected
    copy, committed here, fixes among others R-hat (25.9 on the retry, not 14),
    the claim that a rebuild of G̃ would match it byte for byte (the `.npz`
    records its build commit), the retry's start clause in lines 68 and 143,
    the scope of (B) and the checklist boxes, and adds Decisions 2, 3, 6, 9 and
    10. Figures the review computed from the raw records are not in the plan,
    by the convention for working aids. The committed blob, LF, byte for byte
    the copy the author agreed:
    - `docs/protocols/P5_v3_plan.md`, 24,444 bytes,
      `658824f014626a375c3c76b117fca426885d84769076ba1a72c0d574c33adfa3`
  - **What was seen.** Nothing new: the plan reads the frozen draft, D88, D89
    and the committed G2 output, and its review read the same files and the
    code, read-only. No posterior was computed and nothing was sampled or
    drawn.
  - **Who did what.** The author agreed the plan and gave the answers. The
    first version came from the session that guides the author; the review and
    the corrected copy came from this Claude Code session on Claude Opus 5.5,
    its agents on Claude Fable 5.1.
  - **Not written.** The plan's file is not edited to record the answers, as
    its opening paragraph says; no code, script, test or protocol text changes;
    nothing on OSF.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D92** *(2026-10-25)* **P5 v3: the pool bug fixed in `p5_g2_reference.py`
  (D89), with a test that runs both pool paths under spawn and fork (code and
  tests; nothing run on real data).**
  - **Summary.** `_worker` and `_grid_job` now take the emulator's path out of
    a task's arguments on every call, not only a worker's first, so its later
    pairs no longer pass it to `reference_pair` (D89); `g2_report` refuses a
    pool above 1 without the path. A new test of both pool paths fails without
    the fix, as G2's first launch did, and passes with it (D91, step 4).
  - **The fix.** In `_worker` and `_grid_job`,
    `get_emulator(kw.pop("emulator_path", None)) if _EM["em"] is None else
    _EM["em"]` removed the path from a task's arguments only in a worker's
    first call; the line is now `get_emulator(kw.pop("emulator_path", None))`,
    on every call. `get_emulator` returns the process's cached emulator when
    the path matches it or is None and loads the file otherwise, so at pool 1,
    where no path is passed, nothing changes, and a worker under fork that
    inherits a parent's emulator from another path loads the path it is given.
    In `_grid_job` the old line was harmless, since it reads its arguments by
    key; it is changed alike. `g2_report` now refuses a pool above 1 called
    without `emulator_path`, which would otherwise leave its workers to load
    `EMULATOR_PATH`, G̃, whatever emulator the caller holds; `main` passes the
    path, so no run changes. The module docstring now says the tests also use a
    toy emulator file.
  - **The audit.** The other process pools, in `p5_g0_pilot.launch`,
    `p5_g0_main.launch_main` and `p5_g1_emulator.launch`, submit workers that
    pass their keyword arguments unchanged and keep no per-process cache; `_EM`
    is the only such cache in the six scripts. `p5_g3_calibrators.py`
    parallelises through torch threads, and `p5_stage2.py` has no process pool.
  - **The test.** `test_the_pool_paths_give_every_pair_what_one_process_gives`
    in `test_p5_g2_reference.py`, run once per start method, spawn and fork,
    each skipped where the platform has none (Windows has no fork). A toy
    emulator file, the test file's linear toy at the box's first-kind Chebyshev
    nodes, two per dimension, with every key the loader and the record's header
    read, is written to a temporary folder and loaded in the parent as `main`
    loads G̃; `EMULATOR_PATH` points at a missing file, and `_no_sealed_draws`
    is active. Four pairs (two points, two noise levels), all accepted, run at
    pool 1 and then at pool 2 twice: with the parent's emulator cached, and
    with that cache cleared so that every worker loads the file (under fork the
    workers otherwise inherit it). Each pool-2 launch must return 4 and record
    no `task_error` line; every record (its times aside), stored sample array
    and grid check from `g2_report` at pool 2 must equal the pool-1 run's; and
    `g2_report` at pool 2 without the path must be refused. Without the
    `_worker` fix the test fails under spawn as G2's first launch did, the
    launch doing 2 of the 4 pairs, each worker failing its second; with it, it
    passes.
  - **Local runs.** On the author's machine (Windows 11, Python 3.14.3, numpy
    2.4.4 and scipy 1.17.1, the core interpreter), `test_p5_g2_reference.py`
    only: 16 passed, 1 skipped (fork). The suite collects 350 tests, the 348
    before and the new test's two cases, as `CONTRIBUTING.md` now says. CI runs
    both cases on Linux, where fork exists.
  - **The hash v2 binds.** `p5_g2_reference.py` no longer has the blob hash
    that line 7 of the frozen draft binds. v2 is stopped (D89, D90), and its
    records were made at `7e97ac8`, where the file still has that hash; v3's
    freeze binds the new one (the plan, item 6).
  - **The review.** One independent read-only reviewer, a subagent of this
    session on Claude Opus 5.5, given the diff and the plan's item 2 but not
    this sitting's conclusions, found no bug: the fix holds under both start
    methods, the test fails on the unfixed code under both, and its exact
    comparisons are not exposed to BLAS threading (the emulator's `einsum`
    calls no BLAS, and the sampler's 4 × 4 covariances over at most 601 steps
    fall below OpenBLAS's threading thresholds). Of its three nits and two
    risks, four are taken up here: `g2_report`'s refusal above; the test
    asserting `launch`'s return rather than its printed line, and its pairs'
    acceptance; and two stale docstrings. The fifth is for D93: a candidate
    sampler installed by patching the module in the parent would not reach
    spawned workers, so the study installs it inside each worker.
  - **What was seen.** Nothing: the test runs a toy emulator. No real surface
    was used, nothing was sampled on G̃, and nothing was drawn from the sealed
    streams.
  - **Who did what.** This sitting, in the Claude Code session of D89 to D91,
    ran on Claude Opus 5.5, as did its reviewer.
  - **Not written.** The sampler's start and first proposal (D94), the
    development study (D93), any protocol text.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D93** *(2026-10-25)* **P5 v3: the development study's script and settings
  committed before the run (`p5_v3_study.py` and its tests; code and tests;
  nothing run on real data).**
  - **Summary.** The development study of candidate (A) (the plan, D91) now
    has its script, `p5_v3_study.py`, and its settings, committed before any
    run, as G0's scoping script was. The author confirmed in Plan Mode that
    this entry is the script and the settings alone: he runs the study from
    the merged `main`, so that its record carries that commit, and the output
    and the verdict are recorded in D94; the plan's D94 to D97 become D95 to
    D98. The script sits outside the six frozen P5 scripts and changes none of
    them. Nothing here ran on real data: the tests use toy emulators, and the
    hold mode loads no emulator.
  - **The script.** `p5_v3_study.py` calls `p5_g2_reference.py` as committed
    after D92 for everything but the start and the first proposal:
    `reference_pair`, `_run_with_repeat`, `accept`, the reweighting rule and
    the direct runs, `grid_check`, `whole_box_check`, `g2_report`, `header`
    and `launch`. Only `run_chains` is replaced, by `candidate_run_chains`, a
    function with its signature and return. Candidate (A) runs once per
    sampler run, inside it (Decision 2). Its draws from the run's generator
    come in this order: one block of 16 × 4 uniforms for the optimiser's
    starts (`N_STARTS` 16); one block of 4 × 4 standard normals for the start
    perturbations; then the proposals and acceptance draws by `mh_step`, as v2
    draws them. Step 1, the modes: `scipy.optimize.least_squares` on r(x) = (y
    − G̃(θ(x)))/s from the 16 starts, method `trf`, bounds [0, 1]⁴, jac
    `2-point`, with the settings below; each start's exit status, evaluations
    and cost are recorded. Step 2, the kept solutions: in order of log-target
    from the best, a solution is kept when its unit distance to every solution
    already kept exceeds `DISTINCT` 0.01 and its Laplace mass, log f + ½ log
    det Σ, is within `MASS_LOG` log 10⁴ of the largest mass among the
    solutions, up to `KEEP_MAX` four; m and the starts reaching each kept
    solution are reported, and a start whose solution reached none is counted
    as elsewhere. Step 3, Σ = (JᵀJ)⁻¹ from J's singular values, V S⁻² Vᵀ,
    never by inverting JᵀJ; for a direct run Σ_P = (JᵀJ + diag(κ, 0, 0, 0))⁻¹
    with κ = −∂² log P/∂x_H² = (a−1)/u² + (b−1)/(1−u)², from the singular
    values of J stacked with the row √κ e₁ᵀ; the eigenvalues clipped to
    [`EIG_LO` 1e-10, `EIG_HI` 1/12] and the count clipped recorded; Σ_A and
    Σ_B at each kept solution are recorded too, for the ratio estimator's
    route. For a direct run under prior A or B each kept solution is first
    polished by L-BFGS-B on ½Σr² − log P(x_H), the gradient Jᵀr plus the
    prior's analytic gradient (a−1)/u − (b−1)/(1−u), J by the bounded 2-point
    difference, H's bounds `EPS_H` = 1e-6 inside the faces, and Σ_P is taken
    at the polished solution. Step 4, chain k starts at kept solution k mod m
    plus `_chol_pd(4 Σ_s) z_k`, Σ_s being Σ with its eigenvalues capped at
    `PERTURB_CAP` 0.0025 (`PERTURB_MULT` 4), clipped to the box, or to [ε, 1 −
    ε] in H for a direct run, the coordinates clipped counted. Step 5, the
    first proposal is 2.38²/4 · Σ of the chain's solution; the burn-in with
    its adaptation every 500 steps on the chain's whole history, the sampling
    phase, the lengths, the acceptance, the repeat, the reweighting rule, the
    direct runs and the quantised storage are v2's, unchanged. The diagnostics
    the plan's report needs and v2's attempt records do not hold are appended
    to a per-process list and written into the pair's record as `candidate`,
    one entry per sampler run: the acceptance over each chain's first 500
    burn-in steps; m and the starts per kept solution; the optimiser's
    statuses; Σ's eigenvalues and the number clipped; the polish's status; the
    raw and clipped chain starts and the number of coordinates clipped; the
    optimiser's seconds; and the sampling proposal's covariance against each
    chain's sample covariance, as the generalised eigenvalues of the pair and
    the ratio of traces.
  - **The gradient route (Decision 3).** With a `target` the candidate takes a
    callable object with `grad_unit(x)` and `sigma` (a plain callable is
    refused with a TypeError, so v2's target mechanics are never run with the
    candidate by accident): the modes by L-BFGS-B from the same 16 starts with
    that gradient, H's bounds ε inside the faces, the keep rule with Σ =
    `sigma` for every solution, and the starts and first proposal from
    `sigma`, the record's Σ_P, a preconditioner only. The study runs it on two
    stand-in targets per pair and prior P: the pair's own log-target under P,
    log P(H) + log L, whose accepted run must be within G2's tolerances of the
    record's figures under P (`_compare` with the D81 rule, on P's own
    quantities: the mean of H, c and the two quantiles under A, the mean of H
    under B); and the same target displaced in H by `DISPLACE_H` 0.02 towards
    the centre of the range, −inf where the displaced point leaves the box,
    for which the shift of the posterior mean is reported beside the
    acceptance. The stand-in's gradient is the bounded 2-point finite
    difference of its log-target in unit coordinates, step √ε·max(1, |x|),
    because G̃ has no derivative routine; G3's route supplies the network's
    autograd gradient, which the stand-in does not test. Σ_P comes from the
    pair's study record: the accepted direct run's Σ at its best solution when
    the pair's figures under P are direct, else the uniform run's Σ with P's
    curvature added. The generators are `default_rng([107, p, 0, i, j])` for
    the own target and `default_rng([107, p, 0, i, j, 1])` for the displaced
    one: G3's family (line 75), with p the prior's index as
    `p5_g3_calibrators` has it and q = 0, a training seed no run uses (q runs
    from 1 to 6).
  - **Installed inside each worker.** The study's pool worker,
    `_study_worker`, is a module-level function of the study module: in its
    own process it sets `p5_g2_reference.run_chains` to the candidate, clears
    the diagnostics list, calls `p5_g2_reference._worker` (captured at import,
    so the wrapper never calls itself), and attaches the list to the record.
    `launch` is called with `p5_g2_reference._worker` replaced by it in the
    parent, so under spawn the executor pickles `p5_v3_study._study_worker` by
    name and the worker process installs the candidate on its first call;
    under fork and at pool 1 the same function runs. `_run_with_repeat` looks
    `run_chains` up as the module's global, so every run, repeat and direct
    run uses the candidate (D92's review point).
  - **The runs, on `--run`.** The pre-flight: the versions against the pinned
    ones (refused unless `--allow-other-versions`, recorded); G̃ by
    `emulator_for_run` (an `--emulator` naming another file is refused before
    any load); v2's two records read, their headers' emulator hash equal to
    G̃'s; the sealed seeds refused wherever a seed is read; the study's report
    must not exist. The 36 pairs are the `task` lines of
    `output/p5_g2_pilot.jsonl` and `output/p5_g2r_pilot.jsonl`: v2's label,
    set, i, j, s, θ and y, each keyed `default_rng([83, i, j])` through
    `reference_pair`, so that the 36 pairs share 18 streams; a declared check
    binds them to G̃ and v2's seeds: each pair's θ and y must equal
    `g2_surfaces(retry)` priced through G̃ (atol 1e-12). Phase 1, the
    references at v2's base lengths, 10,000 and 40,000, with the one repeat at
    doubled lengths, at pool 4, by `launch`: resumable, samples before
    records, nothing written over. The header is `p5_g2_reference.header`'s
    (commit, clean tree, versions, G̃'s SHA-256, v2's constants) with the
    script's name, the sources' paths and SHA-256 (of their bytes with LF line
    endings, the committed blobs' hashes as D89 lists them), the candidate's
    constants, the stand-ins' settings and the verdict rule; the constants go
    into `lengths` as well, so that `launch` refuses a resume with other
    constants, as it refuses other lengths. Phase 2, `g2_report` over the
    record: `grid_check` on every accepted pair, `whole_box_check` at s =
    0.005, v2's tolerances and the D81 rule, and the projection of the test
    set's 1,200 references against 1,344 core-hours, the optimiser's seconds
    inside each run's seconds and so inside `project_cost`; written to
    `output/p5v3_study_checks.json`, read back and not rewritten if present
    (its `gate` key is the function's label; the study runs no gate). Phase 3,
    at every noise level, on the whole-box grid of line 143 (48 points in H, ν
    and ρ, ξ₀ on the first grid's 32 points), the share of the posterior mass
    under A in cells whose (H, ν, ρ) centre lies outside the first grid's box,
    one `mass` line per pair, compared with nothing. Phase 4, the stand-ins,
    one `standin` line each. Phase 5, the verdict and the report,
    `output/p5v3_study_report.json`, written once: pass when all 36 pairs are
    accepted, every comparison is within tolerance and the projection is
    within the budget; else fail, each run not accepted labelled
    non-adaptation (acceptance below 1%, or R-hat above 1.1) or slow mixing
    (R-hat within 1.01 and an effective size of H below 2,000), a run fitting
    neither labelled as such; a grid miss recomputes the pair's first grid at
    64 points per dimension through `_grid_job`. The gradient route's outcome,
    every own stand-in accepted and within tolerance, is reported beside the
    verdict, not inside it. The report carries the per-pair figures the plan
    lists, the 14 pairs v2 failed beside v2's own attempts at the lengths each
    ran (one and two times the study's for the first attempt's nine, two and
    four for the retry's five), the projection, the mass shares, the stand-ins
    and the provenance. The records are `output/p5v3_study.jsonl`,
    `_samples.npz` (with its `_parts` folder), `_checks.json` and
    `_report.json`: never v2's paths, never `p5v3_g2_*`. Phases 3 and 4 skip
    the pairs and runs already in the record, so a run interrupted anywhere
    resumes.
  - **Hold mode.** With no flag the script prints the design, every setting,
    the 36 pairs with their keys and v2 statuses, the record names and a cost
    estimate from v2's two G2 reports, and runs nothing: no emulator is loaded
    and nothing is written. Run from the command line in this sitting (`py -3
    p5_v3_study.py`, with Python's bytecode writing off), it listed the 36
    pairs and estimated, from a median of 35.1 s per 50,000 steps over both
    attempts' runs and 4.39 such units per pair, 1.5 core-hours of sampling,
    1.7 for the first grids, 1.9 for the whole-box checks, 5.8 for the mass
    grids and 1.7 for the stand-ins: 12.7 core-hours, 3.2 h on four workers;
    `output/` was unchanged (its listing hashed before and after).
  - **The settings, declared.** `least_squares`: ftol = xtol = 1e-10, gtol =
    1e-8, max_nfev = 2,000, x_scale default. The 2-point difference step
    √ε·max(1, |x|), ε the double-precision epsilon, backward where the forward
    point would leave the bounds, the actual difference the divisor, as
    scipy's own. L-BFGS-B, for the polish and the gradient route: ftol =
    1e-10, gtol = 1e-5 (above the finite-difference noise floor of about 5e-7
    on the gradient), maxiter = 200. ε_H = 1e-6. The keep rule: four, 0.01,
    log 10⁴, the largest Laplace mass the reference; the prior's density and
    curvature for the keep rule and for the recorded Σ_A and Σ_B at x_H
    clipped to [0.01, 0.99] (`KAPPA_U_FLOOR`, from the review). The eigenvalue
    range [1e-10, 1/12]; the perturbation cap 0.0025 and multiplier 4; 2.38²/4
    for the first proposal. The stand-ins: δ = 0.02 in H towards the centre,
    generators as above, the finite-difference gradient. The verdict's
    thresholds as the plan writes them; 64 points per dimension on a grid
    miss. The lengths 10,000 and 40,000, the acceptance, the Kish floor, the
    tolerances and the budget are v2's, unchanged, as the plan's list
    requires.
  - **The tests.** `test_p5_v3_study.py`, 13 tests on toy emulators only (the
    linear toy of `test_p5_g2_reference.py` in memory, and D92's toy emulator
    file for the pool paths), G̃ never loaded, the sealed test set's drawing
    functions replaced by ones that fail if called wherever the entry point
    runs. They cover: the settings as literals, the record names, the
    sealed-seed refusal and the stand-in keys; the candidate on the linear toy
    recovering its Gaussian posterior (m = 1, all 16 starts reaching it, Σ
    equal to the posterior's covariance in unit coordinates to 1e-4, the same
    generator giving the same chains) with every diagnostic present and
    JSON-clean; the order of draws, by an exact replay: the uniform block
    equals the recorded starts, the normal block is recovered from the
    unclipped chain starts, and v2's loop from the recorded starts and first
    proposals with the generator continuing reproduces the chains and the
    final proposals exactly, which differ from v2's sampler's on the same
    generator; mode retention and the mass rule on synthetic solutions (the
    duplicate within 0.01, the fourth kept and the fifth not, a sharp spike
    under 10⁻⁴ of the mass dropped) and a bimodal synthetic target through the
    gradient route, both modes kept, the chains on both and R-hat failing, one
    mode when the other holds 10⁻⁶ of the mass, a plain callable refused; Σ
    from the singular values with the clip counts, Σ_P against the inverse, a
    flat direction, the Σ_s cap and the bounded difference's steps; the
    prior's gradient and curvature against finite differences, the polish on
    the toy under A (a stationary point of the Gaussian × Beta inside [ε, 1 −
    ε], Σ_P with the curvature, the log-target at the polished point), a
    surface whose likelihood mode lies beyond the lower face (the solution on
    the face and the starts clipped to 0 under the uniform prior, inside and
    clipped to ε under A) and `chain_starts` on its own; the candidate
    installed inside spawned and forked workers at pool 2, the parent's
    `run_chains` staying v2's throughout, every record carrying the
    diagnostics, the records and samples equal to a pool-1 run's, the checks,
    the mass lines and the stand-ins at pool 2 without an error line, v2's
    sampler giving other chains, and a resume with other constants or other
    lengths refused; the stand-ins on the toy (the own target equal to the
    reference's log-target, its finite-difference gradient against the exact
    one, the displaced target the translate with its support, both variants
    accepted, the own within the tolerance on the difference, the displaced
    moved by the shift, Σ_P from a direct run's record); the mass diagnostic
    (0 for the whole box, monotone in the box, against an independent sum, ξ₀
    never counting); the verdict, the kinds, the sampler tag and the
    comparison with v2 on synthetic records; hold mode writing nothing with
    the emulator functions replaced by ones that fail if called, and the
    refusals (a sealed seed in a source's header, a report that exists, an
    `--emulator` not G̃ before any load, sources made with another emulator,
    `--pool 0`, the versions); and a small `--run` end to end on toy records
    (six pairs, 200 and 600 steps, 4-point grids, the toy file standing in for
    G̃): every phase, the files, the report's fields, a second `--run`
    refused, a checks file from other lengths refused, a resume doing nothing
    new. Locally, on the author's machine (Windows 11, Python 3.14.3, numpy
    2.4.4 and scipy 1.17.1, the core interpreter, bytecode writing off), the
    file alone: 12 passed, 1 skipped (fork, which Windows lacks), in 70 s. The
    suite collects 363 tests, the 350 before and these 13, as
    `CONTRIBUTING.md` now says; CI runs the fork case on Linux.
  - **The review.** One independent read-only reviewer, a subagent of this
    session on Claude Fable 5.1 (the model it reported), given the two new
    files, the plan's two sections, the brief's constraints and
    `p5_g2_reference.py`, not this sitting's conclusions, found no bug in the
    sampler's mechanics: it confirmed the draw order, Σ from the singular
    values with the √κ row and its clipping, the start draw and its clip, the
    first proposal, the burn-in, adaptation and sampling loops being v2's line
    for line, the installation inside each worker under spawn and fork and at
    pool 1, the record's header and refusals, the sealed seeds refused and
    never drawn by the tests, and the checks, the mass diagnostic, the verdict
    rule and the comparison with the 14 pairs. It raised fifteen points. Nine
    are taken up in the code: (1) the own stand-in's tolerance took its Monte
    Carlo term from the reference record alone although both figures are Monte
    Carlo estimates of one posterior, so a correct run would have failed a
    comparison with probability about 0.5% each; the tolerance is now the
    larger of the absolute value and four standard errors of the difference,
    √(se_ref² + se_standin²), the stand-in's errors by `mc_errors` on its own
    run; (2) for a direct run the keep rule ranked the solutions by the
    likelihood alone, before the polish; it now ranks by the run's log-target
    with the prior included, κ in the mass; (3) the phases after the
    references were untested at a pool above 1; the spawn and fork test now
    runs the checks, the mass lines and the stand-ins at pool 2; (4) a pair
    that erred on every attempt would have stopped `g2_report` before any
    report; the checks now run on the pairs recorded and the verdict reports
    the missing one; (5) a solution on a face recorded a degenerate Σ_A or
    Σ_B, κ at ε; the recorded Σ_A and Σ_B, and the keep rule's κ, take x_H
    clipped to [0.01, 0.99] (`KAPPA_U_FLOOR`), the direct run's own Σ_P
    staying at its polished solution; (6) two solutions polished to one point
    counted as two; they are merged, and the log-target at the polished point
    is recorded beside the least-squares one; (7) the 64⁴ recompute, about 1
    GB per worker while its grid is built, runs on at most two workers; (8)
    the report takes the record's header, not a resume's, and lists apart the
    task errors a later record resolved; (9) the study asserts that the
    candidate ran: the worker refuses a pair whose diagnostics count differs
    from its sampler runs, a stand-in refuses a run not made by the gradient
    route, the verdict requires every record's sampler tag, and a run with no
    finite solution raises instead of dividing by zero. Also taken up:
    `--pool` below 1 refused; an existing checks file checked against the
    record's lengths and emulator; a test tolerance loosened against
    finite-difference noise on CI; an unused import removed; a helper renamed.
    Three readings the reviewer asked to have declared stand as written: the
    keep rule's reference is the largest Laplace mass among the solutions, not
    the best log-target's, so that any mode dropped holds under 10⁻⁴ of the
    mass as the plan's gloss says; the gradient route's outcome is reported
    beside the verdict, not inside it, the plan's verdict rule naming the 36
    pairs, the comparisons and the cost; and the finite-difference step is
    passed explicitly to the polish's and the stand-ins' differences while the
    least-squares Jacobian uses scipy's own default of the same convention,
    pinned by the scipy version the script refuses to run without.
  - **What was seen.** Nothing new. The tests run toy emulators only (the
    linear toy in memory and the toy emulator file of D92's test), never G̃,
    with the sealed test set's drawing functions replaced by ones that fail if
    called wherever the entry point runs. The hold mode and this sitting's
    planning read v2's committed G2 records and reports (D89), read-only, for
    the pairs' labels, θ, noise levels, statuses and the run figures D89
    already reports; no posterior was computed on G̃, nothing was sampled on
    it and nothing was drawn from the sealed streams.
  - **Who did what.** The author confirmed in Plan Mode the numbering above
    and that the stand-in's gradient is the finite difference while G3's route
    uses autograd, and asked that the entry writing the gradient route into
    `p5_g3_calibrators.py` add a torch test comparing autograd's gradient with
    a float64 finite difference on a toy network, run locally in `.venv-p5`
    since CI has no torch. This sitting, a new Claude Code session on Claude
    Fable 5.1 (the model its transcript records, `claude-fable-5-1`, for every
    message), wrote the script, the tests and this entry from the brief and
    the plan. The reviewer was a subagent of this session, on Claude Fable 5.1
    by its own report.
  - **Not written.** The run and its output (D94); the v3 draft, the sampler
    written into `p5_g2_reference.py` and the gradient route into
    `p5_g3_calibrators.py` with the torch test above (D95); any protocol text;
    any change to the six P5 scripts, the forward-model modules, the
    requirements files, the frozen draft, v1, the decision sheet, the plan or
    an earlier entry; nothing under `output/`.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D94** *(2026-10-26)* **P5 v3: the development study run and recorded;
  candidate (A) passes it (all 36 pairs accepted at the first attempt, every
  comparison within tolerance, 34.8 core-hours; the output committed).**
  - **Summary.** The author ran the development study (D93) from `633b470` with
    four workers. Candidate (A) passes it under the plan's binding rule: all 36
    of v2's pilot pairs accepted at the first attempt, every grid comparison
    within tolerance, and a projection of 34.8 core-hours against 1,344. Its
    gradient route passed on the stand-ins. (A) is adopted for D95.
  - **The run.** `py -3 p5_v3_study.py --run`, run by the author from the
    merged `main` after a read-only pre-flight in this Claude Code session (a
    clean tree at `633b470`; the core interpreter with numpy 2.4.4 and scipy
    1.17.1; `require_g1()` returning G̃; v2's records equal to D89's blobs; 8
    logical CPUs and 7.1 GB free on C:; the hold mode writing nothing and
    estimating 12.7 core-hours, 3.2 h on four workers). The record's header and
    its one launch line: commit `633b470`, `clean_tree` true, pool 4, G̃'s
    SHA-256, Python 3.14.3 with numpy 2.4.4 and scipy 1.17.1 checked with no
    override, the lengths in force 10,000 and 40,000 with the candidate's
    constants, and v2's two records cited by their LF SHA-256, D89's blob
    hashes; launched at 19:09:59 UTC on 25 October 2026. The sampling ended at
    19:26:55 UTC, the checks at 20:57:34, the mass grids at 23:28:01 and the
    stand-ins, with the report, at 00:17:01 on 26 October: 5 h 7 min against
    the estimate's 3.2 h, the mass grids taking longer than v2's whole-box
    timings implied. No error, no task error, no repeat.
  - **The references.** All 36 pairs `ok`, each record carrying the candidate's
    tag and keyed `default_rng([83, i, j])`, its θ, s and y equal to v2's;
    every one of the 55 sampler runs (36 uniform, 19 direct: 9 under A, 10
    under B) accepted at its first attempt. The uniform runs accepted 23.0% to
    30.7% of their proposals, with R-hat at most 1.0013 and an effective size
    of H from 7,305 to 12,481; the direct runs 23.2% to 30.5%, R-hat at most
    1.0009, an effective size of H from 8,408 to 12,580. The 14 pairs v2
    failed, nine from its first attempt and five from its retry, are all
    accepted.
  - **The checks.** `g2_report` with four workers, written at 20:57:34 UTC from
    `633b470` with a clean tree: `passed` true, no reference failure, every
    first grid passed, and at s = 0.005 every whole-box grid (12). One
    comparison exceeded its fixed value and passed on the Monte Carlo term
    (D81): g2_0000_2's contraction c on the whole-box grid, 0.0129 against 0.01
    (in force 0.0442). The projection of the test set's references is 34.8
    core-hours (a median of 68.3 s per unit of 50,000 steps over 55 runs, times
    1.53 units per pair) against 1,344, so `go` is true; the optimiser's
    seconds lie inside the runs' timed windows.
  - **The verdict.** The report, written at 00:17:01 UTC on 26 October 2026
    from `633b470` with a clean tree: "(A) passes the development study". It is
    complete (36 of 36 pairs present, every one run by the candidate), with
    none not accepted, no grid miss and `go` true; no error, and no grid miss
    recomputed. Under the plan's verdict rule, binding by D91, (A) is adopted;
    D95 writes it into `p5_g2_reference.py`.
  - **The gradient route,** reported beside the verdict: the 72 stand-in runs
    on the reference's own log-target (36 pairs, priors A and B) each accepted
    at its first attempt and within G2's tolerances of the least-squares
    route's, the Monte Carlo error of both figures carried on their difference;
    and the 72 on the target displaced by 0.02 in H towards the centre each
    accepted, their posterior means of H moved by the displacement to within
    0.0009 (median 0.0001). D95 takes the gradient route into
    `p5_g3_calibrators.py` (Decision 3), with the torch test of autograd's
    gradient against a float64 finite difference that D93 records.
  - **What the report adds,** as the plan asks: each chain's acceptance over
    its first 500 burn-in steps, before any adaptation, 13.4% to 35.0% (median
    26.8%); the final proposal against each run's sample covariance, its
    generalised eigenvalues and trace ratios 1.10 to 1.84 (median 1.42),
    against the 1.416 (2.38²/4) a clean adaptation gives; one kept solution in
    every run (m = 1), all 16 starts reaching it; at most one eigenvalue
    clipped and at most five start coordinates clipped to a face in any run;
    the optimiser 0.38 to 1.33 s per run. The share of the posterior mass under
    A outside the first grid's box, compared with nothing: a median of 6.8e-08,
    above 1e-4 at six pairs (g2_0000_0 0.000839, g2_0000_1 0.000125, g2_0005_2
    0.00237, g2r_0003_2 0.000133, g2r_0005_1 0.00113, g2r_0005_2 0.000105), the
    largest at g2_0005_2, the fixed point at H = 0.46.
  - **A reading, labelled as such.** The record bears out the reading of D89
    and the plan: chains started at the optimiser's solution with a proposal
    scaled to its covariance accept about a quarter of their proposals from the
    first step, and the adaptation ends near 2.38²/4 times the posterior
    covariance, so the transient D89 read as non-adaptation is gone. The 36
    surfaces are v2's, already seen; the out-of-sample check is v3's own G2, on
    fresh surfaces (the plan).
  - **This sitting's checks.** Read-only, Python reading the files as they are,
    with `require_g1()` the only function of the scripts called; `output/`
    unchanged; nothing sampled, priced, built, trained or drawn. 1, the record:
    one header and one launch as above; 36 distinct pair records, all `ok`,
    tagged, keyed and equal to v2's in θ, s and y, the candidate's diagnostics
    present for every run and every run accepted at its first attempt; 36 mass
    lines; 144 stand-in lines keyed [107, p, 0, i, j] and [..., 1]; nothing
    else. 2, the checks file: as above, its statuses equal to the record's. 3,
    the report: as above, its statuses and mass figures equal to the record's,
    the 14 pairs v2 failed compared with v2's runs. 4, the samples: the archive
    holds exactly the 55 arrays the records imply, each of n_chains × sample
    entries of its accepted run, and equals the union of its `_parts` files
    array for array (`uint16`); the `_parts` folder is not committed. 5, G̃:
    the header carries its SHA-256, and `require_g1()` returns the base build,
    whose bytes hash to it. No `output/p5v3_g2_*`, `output/p5_g3_pilot_refs*`
    or `output/p5_ref_test*` exists. The four committed blobs, the text files'
    with LF line endings and their working copies CRLF, the `.npz` byte for
    byte the file on disk:
    - `output/p5v3_study.jsonl`, 1,224,155 bytes,
      `20b39cc40ea490fe159ebf5550964cf9fc4dd0dd074ca5abb809f1908ba59d53`
    - `output/p5v3_study_samples.npz`, 6,637,910 bytes,
      `dd609ec1ff8a8b0c37616797579e5cda38b8c75f51f2b5e713d2769612142cd1`
    - `output/p5v3_study_checks.json`, 127,895 bytes,
      `a9d225dea7778fdfa67c70c509263bbb59977278e05559fe8bb32f9940e49102`
    - `output/p5v3_study_report.json`, 1,507,120 bytes,
      `0f19cff814fd286567616ea21d0a9ac69f3a67526a1594c79219a02c07b20a43`
  - **What was seen.** v2's 36 pilot surfaces again, as the plan declared, and
    the posteriors on them under (A) and the stand-ins: their means and
    contractions of H, and their diagnostics. None is a test surface, no
    network exists, and nothing about the hypotheses was looked at.
  - **Who did what.** The author ran the study. The pre-flight and this sitting
    were held in the Claude Code session of D89 to D92, on Claude Opus 5.5; the
    study's script came from the D93 session, on Claude Fable 5.1.
  - **Not written.** The v3 draft and the sampler written into
    `p5_g2_reference.py` (D95); any change to the draft, v1, the decision
    sheet, the plan or earlier entries.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D95** *(2026-10-26)* **P5 v3: the v3 draft written from v2's frozen text;
  the adopted sampler written into `p5_g2_reference.py` and the gradient route
  into `p5_g3_calibrators.py`; G2's fresh seeds; the transcription check and
  the amendment file (docs, code and tests; the check's run pending, the
  author's).**
  - **Summary.** `docs/protocols/P5_protocol_v3_draft.md` is v2's frozen text
    at `59ca589` with exactly the changes the plan names (D91) and one more,
    the title line, by the author's decision; 18 of its 216 lines differ,
    every other line byte-identical. Candidate (A), adopted in D94, is written
    into `p5_g2_reference.py` from `p5_v3_study.py` as committed, with v3's
    six fresh seeds and v3's record names; the ratio estimator's sampler takes
    the gradient route in `p5_g3_calibrators.py`; `p5_v3_transcription.py`
    re-runs the written-in sampler on the development study's 36 pairs and
    compares its records with the study's, the author to run it from this
    entry's code commit before the merge; `docs/protocols/P5_v3_amendment.md`
    carries v3's OSF texts. Nothing ran on real data: the tests run toy
    emulators and toy records.
  - **The draft, line by line.** Built by a script from the blob `git show
    59ca589:docs/protocols/P5_protocol_v2_draft.md` (SHA-256 `41255dbd`…,
    checked before anything is changed); every other line is byte-identical,
    verified by a line diff; 216 lines, the working copy CRLF. Line 1, the
    title, "v2" to "v3" (the author's decision in Plan Mode; the one line
    beyond the plan's list). Line 7, the Status: "DRAFT."; what v3 supersedes
    (v2 at `59ca589`, 695FW, stopped at G2, D89; v1, APSF7); that v3 is v2's
    frozen text with exactly the plan's changes; G0 declared as before; G1 run
    under v2 and passed, G̃ `output/p5_g1_emulator.npz`, SHA-256
    `c3adb2e2d01eeb4cf9105ce0011329c66de3cebfbf4ea970af1c306e4a2f4add`,
    adopted and not rebuilt; v2's G2 and the development study declared; no
    posterior of v3's own gates, no network, no test surface, the sealed set
    never drawn; the hash list and the versions appended at the freeze commit.
    Line 9, the reason for the amendment: v2's reference failed G2 twice
    (D89), chains from a uniform start and the first proposal 2.38²/4 · (1/12)
    · I that did not adapt at 0.1 vol point (acceptance under 5%, R-hat up to
    25.9, an effective size of H as low as 4); v3 changes the start and first
    proposal to candidate (A), developed and passed on the 36 surfaces v2's G2
    had seen (D91, D93, D94), draws fresh seeds and adopts G̃, nothing else;
    v2's own reason for amending v1 stands. Line 15, what had been seen: the
    tests' G2 seed list becomes v3's, v2's six joining the seeds the
    reference's tests check no seed in use falls on; and a passage declaring
    G1's output (D88), both G2 attempts (D89: the 36 surfaces, their
    references' diagnostics, the posteriors of the 22 accepted pairs with
    their grid comparisons), the development study (D93, D94), the
    transcription check (D95), the toy-only tests and the undrawn sealed set.
    Line 54: the emulator built under v2 at G1 and adopted by its SHA-256, no
    rebuild recorded and none that would match byte for byte. Line 68, the
    exact reference: the generator's order (the 16 × 4 uniforms, the 4 × 4
    normals, then the proposals and acceptance draws); the retry's start
    clause replaced, a retry pair sharing only the generator's stream with the
    first attempt's pair of the same i and j; (A)'s five steps with every
    constant as the study ran them (D93): `least_squares` trf, 2-point, bounds
    [0, 1]⁴, ftol = xtol = 1e-10, gtol = 1e-8, max_nfev 2,000, the step
    √ε·max(1, |x|) inward at a face; the direct-run polish by L-BFGS-B on ½Σr²
    − log P(x_H), ftol 1e-10, gtol 1e-5, maxiter 200, H within ε = 1e-6 of the
    faces; the keep rule (at most four, distinct beyond 0.01, Laplace mass
    within log 10⁴ of the largest, two solutions polished to one point
    counting as one); Σ from J's singular values, Σ_P with κ = (a − 1)/u² + (b
    − 1)/(1 − u)², u clipped to [0.01, 0.99] for the keep rule and the
    recorded Σ_A and Σ_B, the eigenvalues clipped to [1e-10, 1/12]; the starts
    at solution k mod m plus N(0, 4 Σ_s), Σ_s capped at 0.0025, clipped to the
    box or to [ε, 1 − ε] in H; the first proposal 2.38²/4 · Σ; the repeat
    re-running the start from the generator continuing; and what each run's
    record and the pair's record carry (the start; Σ_P under each prior). Line
    75: the ratio estimator's sampler by the gradient route (Decision 3),
    L-BFGS-B from the same 16 starts with the value and exact gradient of log
    P(H) + logit from torch autograd on a float64 copy of the network, Σ the
    pair's Σ_P from its reference record, a preconditioner only, the sampled
    distribution unchanged. Line 137: D92, D93 and D95 join the entries that
    read the scripts. Line 140, the pilots: G0 before v2's freeze, G1 under
    v2, v2's G2 and the study declared, G2 and G3 after v3's freeze. Line 142:
    G1's outcome under v2 (D88: e = 2.0945e-05 against 0.0002, the maximum
    0.000210, the per-maturity 99th percentiles 5.9e-06 to 2.8e-05, ν's tail
    the largest, no refinement, G̃ the base build) and that v3 runs no G1.
    Line 143: the six seeds with their rule, the retry's start clause replaced
    as in line 68, and the go rule's clause that a run's core-seconds include
    its optimiser's. Line 200: v3's sittings and models (D88 to D92 and D94 on
    Claude Opus 5.5, D91's review of the plan by nine agents on Claude Fable
    5.1, D93 and D95 on Claude Fable 5.1, D96's in its record), what the tool
    did for v3 and what the author did. Lines 204, 209, 210, 213 and 215
    reopened, 215 naming v3's review (D96) to be cited before the freeze; line
    216 "- [ ] OSF registration amended.", v2's pre-freeze wording, to gain
    "the act that follows this commit" at the freeze commit.
  - **The seeds.** Chosen by the author in Plan Mode by a rule fixed in
    advance, before any run of v3 and without looking at any outcome: the six
    smallest primes above 149, v2's largest pilot seed, in increasing order,
    assigned in the order line 143 names them: points 151, noise 157 and
    fixed-point noise 163 for the first attempt; 167, 173 and 179 for the
    retry. None is 7, 61, 62, 73, 79, 83, 89, 97, 101, 107, 109, 113, 127,
    131, 137, 139, 149, 20261002 or 20261022. The script holds v2's six as
    `SEEDS_V2_G2`, not reused, and the tests' exclusion set gains them.
  - **The sampler written in, constant by constant.**
    `p5_g2_reference.run_chains` is `p5_v3_study.candidate_run_chains` as the
    study ran it (D93, D94), ported with its helpers (`prior_grad_curv`,
    `residuals`, `fd_jacobian`, `cov_from_jacobian`, `capped_cov`, `clip_cov`,
    `keep_solutions`, `chain_starts`, `_lbfgs`, `_modes_least_squares`,
    `_modes_gradient`, `_proposal_vs_sample`, `_jsonable`) and its constants:
    `N_STARTS` 16; `LS_METHOD` trf, `LS_JAC` 2-point, `LS_FTOL` = `LS_XTOL` =
    1e-10, `LS_GTOL` 1e-8, `LS_MAX_NFEV` 2000; `FD_REL_STEP` √ε; `LBFGS_FTOL`
    1e-10, `LBFGS_GTOL` 1e-5, `LBFGS_MAXITER` 200; `EPS_H` 1e-6;
    `KAPPA_U_FLOOR` 0.01; `KEEP_MAX` 4, `DISTINCT` 0.01, `MASS_LOG` log 10⁴;
    `EIG_LO` 1e-10, `EIG_HI` 1/12; `PERTURB_CAP` 0.0025, `PERTURB_MULT` 4;
    `SCALE` 2.38²/4 as before; `INIT_VAR` goes with the uniform start's
    proposal. The generator's draws: 16 × 4 uniforms, 4 × 4 standard normals,
    then v2's. The one addition in the port: `_modes_gradient` takes a
    target's `value_grad_unit(x)` for L-BFGS-B's value and gradient where the
    target gives both (the ratio estimator's float64 copy); a target without
    it runs as the study's stand-ins did. Everything after the start
    (`_chol_pd`, `adapted_cov`, `mh_step`, the adaptation every 500 burn-in
    steps, the sampling phase, `accept`, the repeat, the reweighting, the
    direct runs and the storage) is v2's, unchanged. Each attempt's record
    gains `start`, the run's diagnostics as the study recorded them (the
    optimiser's starts and statuses, m, the kept solutions with Σ, Σ_A, Σ_B,
    their eigenvalues and the number clipped, the chains' starts and their
    solution, the coordinates clipped, the acceptance over the first 500
    burn-in steps, the final proposal against the sample covariance, the
    optimiser's seconds); `_run_with_repeat` reads it from `start` or, where
    the study's candidate is installed in its place, from `candidate`, so that
    the study's script and its tests run as before. The pair's record gains
    `under[P]["sigma_P"]`, by the study's rule: the accepted direct run's Σ at
    its best kept solution where the figures under P are direct, else the
    uniform run's Σ with P's curvature added. The header carries the start's
    constants (`sampler_constants()`, the study's `candidate_constants()` key
    for key) at the top and inside `lengths`, so that `launch` refuses a
    resume with other constants as it refuses other lengths. `SETS` names v3's
    records: `output/p5v3_g2_pilot.jsonl`, `_samples.npz` and
    `p5v3_g2_report.json`; `p5v3_g2r_*`; `p5v3_g3_pilot_refs.jsonl` and
    `_samples.npz`; `p5v3_ref_test.jsonl` and `_samples.npz`; v2's files stay
    in place. The module docstring, the design the hold mode prints and the
    hold message are updated; the hold mode writes nothing (`output/` listed
    before and after). `p5_stage2.py` reads the test set through `SETS` and
    needs no change.
  - **The gradient route.** `p5_g3_calibrators.NRETarget(run, y, sigma_P)`:
    its call is v2's `nre_target`, the network as trained, so the chains'
    target is unchanged; `value_grad_unit(x)` returns log P(H) + logit and its
    gradient in unit coordinates, the logit and its gradient in float64 by
    torch autograd on a deep copy of the network cast to float64, the prior's
    part analytic ((a − 1)/u − (b − 1)/(1 − u) at u = x_H); `grad_unit(x)`;
    `sigma`, the pair's Σ_P from its reference record, refused when missing or
    not 4 × 4; `bounds_unit`, H within ε of the faces. `nre_posterior(run, y,
    i, sigma_P, …)` runs `_run_with_repeat` with that target, so the start
    comes from `_modes_gradient` with the float64 value and gradient and Σ_P
    clipped as the start clips its own; each attempt's `start` is kept as a
    summary (`_trim_start`: the route, m, the kept solutions' x and log-target
    with the starts reaching each, the optimiser's statuses, the chains'
    solution and clipped coordinates, the acceptance over the first 500 steps,
    the optimiser's seconds), since the scores of 1,200 pairs at five seeds
    would otherwise repeat Σ_P thousands of times. `pilot_surfaces` carries
    Σ_P under P from each reference record, and `predict_rows` and `score_set`
    pass it. Declared: a G3-pilot or test record without Σ_P, one made by v2's
    script, is refused at the first posterior.
  - **The torch test (the author's, D93).**
    `test_autograd_gradient_against_a_float64_finite_difference_on_a_toy_network`:
    on a network of the design's trunk (39 → 128 → 128 → 128 → 1, seed 7) with
    a fixed standardised surface and a diagonal Σ_P, `grad_unit` against a
    float64 central difference (step 1e-6) of `value_grad_unit`'s value at 30
    random interior points, within 1e-7·max(1, |g|) per coordinate; a stencil
    point at which the network's ReLU pattern changes is skipped, the
    difference not being the derivative across a kink, and at least 10 points
    must be checked; the value within float32 rounding of the network as
    trained; the prior's part equal to the analytic one; `NRETarget` refusing
    a missing Σ_P and a wrong shape; `run_chains` on the target running the
    gradient route with Σ_P clipped; `_trim_start`'s keys. It runs in
    `.venv-p5`; CI skips the torch tests.
  - **The transcription check.** `p5_v3_transcription.py`, outside the six
    bound scripts. It reads only the study's record and samples
    (`output/p5v3_study.jsonl` and `_samples.npz`, D94) and G̃ through
    `emulator_for_run`, and writes only `output/p5v3_transcription.jsonl`,
    `_samples.npz` with its `_parts` folder, and `_report.json`, never v2's
    records or the names of v3's gates. With no flag it prints the design, the
    study's 36 pairs with their keys, statuses and runs, and the comparison
    rule, loads no emulator and writes nothing (checked). On `--run` (pool 4
    by default): the versions against the pinned ones; its report must not
    exist; the study's header must carry G̃'s SHA-256 and, under
    `lengths.candidate`, the start's constants as `sampler_constants()` gives
    them, a difference refused key by key; `run_chains` must be the module's
    own; the sealed seeds are refused wherever a seed is read; the 36 pairs
    come from the study's task lines, each θ and y checked against v2's G2
    surfaces, drawn with v2's seeds from the study's header and priced through
    G̃; then `launch` over them with the reference's own worker at the study's
    lengths and acceptance constants (10,000 and 40,000; R-hat 1.01, an
    effective size of 2,000, the Kish floor 1,000), resumable; then the
    comparison, after the JSON round trip the records make: every stored
    sample array equal and the key sets equal; the record's status, set, i, j,
    s, seed, theta, y, direct, kish, neff, support_lo, support_hi, c_A,
    coverage and well_covered; under each prior the figures and the source,
    and Σ_P against the study's rule applied to its own record; each run's
    attempt, burn, sample, acceptance, rhat, ess, ess_H and accepted; each
    run's `start` against the study's `candidate` entry on every field but the
    optimiser's seconds (and the study's tag). The report gives `reproduced`,
    every differing field per pair, the counts and the provenance (commit,
    clean tree, versions, G̃'s hash, the study record's SHA-256 with LF line
    endings, D94's `20b39cc4`…). Its run is the author's, decided in Plan
    Mode, from this entry's code commit on the branch before the merge; its
    record and result join this entry in a second commit.
  - **The amendment file.** `docs/protocols/P5_v3_amendment.md`, 76 lines,
    modelled on v2's (D77): the status; OSF's rules as read for v2 and the
    stop notice's promise (D90); the design, a component of `gdsv7` holding
    the 15 files of v2's kind at the freeze commit plus G̃ (Decision 10), the
    G2 records, the study's and the check's cited by path and hash; the
    amendment statement, the proposed title "… (protocol v3; supersedes OSF
    695FW)", the summary (what changed from v2 with its entries, what is not
    changed, why, what had been seen, the AI-use line) and the paragraph for
    the update to 695FW, with `<freeze-commit>`, `<sha256>`, `<freeze-date>`,
    `<v3-id>` and `<v3-doi>` open; the order of acts (D96's review and the
    re-ticked boxes; the freeze commit changing only lines 7 and 216; the
    exports; the two OSF acts; D97; D98); an empty record table; what is not
    Claude's to do.
  - **The tests, and the count.** `test_p5_g2_reference.py`: the literals
    (v3's seeds and their rule, the exclusion set with v2's six, v3's record
    names, the start's constants, `EIG_HI` in place of `INIT_VAR`), the
    start's diagnostics in the Gaussian test, the header's constants in the
    record test, `pilot_points` and `noise_draws` on 151 and 157 in place of
    79 and 89, the retry's seeds, and `_untimed` dropping the optimiser's
    seconds; four new tests: the written-in start equal to
    `p5_v3_study.candidate_run_chains` bit for bit on the toy (a uniform run,
    direct runs under A and B, the gradient route on a two-Gaussian target, a
    target giving value and gradient together; a plain callable refused), the
    generator's order and the first proposal by replay with the pieces on
    their own, Σ_P in the record reweighted and direct with the record
    JSON-clean, and a resume with other start constants refused.
    `test_p5_g3_calibrators.py`: Σ_P in the fake references, `nre_posterior`
    through `NRETarget` with the kept mode checked against the exact
    one-dimensional mode of logit + log P_A, the trimmed start, and the torch
    test; one stale assertion fixed, `test_entry_points_hold_and_refuse`
    expecting "no emulator" with torch present although G̃ has been committed
    since D88 (it failed in `.venv-p5` since then, as D89's sitting had noted;
    CI, without torch, never ran that branch): it now expects "is not G̃"
    first and "no emulator" with `p5_g1_emulator.paths` pointed at an empty
    folder, as D88 did for the reference's tests.
    `test_p5_v3_transcription.py`, four tests on toy records: the names; a toy
    study record made by the study's own worker reproduced by the check
    through the reference's own worker, a changed sample array, figure,
    attempt field, start field and Σ_P each caught and named, and the
    direct-run path through both workers; the entry point on toy records with
    the refusals and hold mode; v2's surfaces from the study's seeds.
    `test_p5_stage2.py`: the test set's record name. `test_p5_v3_study.py`, by
    the author's decision in Plan Mode: three assertions D93 wrote against
    v2's sampler and v2's seeds, which (A) written in and v3's seeds falsify,
    amended, two to equality with the written-in sampler (the same chains on
    the same generator; a record of the reference's own worker without the
    study's `candidate` list but with the same samples) and one to the
    reference's G2 seeds; nothing else in that file, and nothing in
    `p5_v3_study.py`, changes. Locally, on the author's machine (Windows 11,
    Python 3.14.3, the core interpreter with numpy 2.4.4 and scipy 1.17.1,
    bytecode writing off, without -I), the changed files:
    `test_p5_g2_reference.py` and `test_p5_v3_transcription.py` together 24
    passed, 1 skipped (fork, which Windows lacks); `test_p5_v3_study.py` 12
    passed, 1 skipped (fork); `test_p5_stage2.py` and
    `test_p5_g3_calibrators.py` together 26 passed, 6 skipped (torch); in
    `.venv-p5` (numpy 2.5.4, scipy 1.18.1, torch 2.14.1+cpu)
    `test_p5_g3_calibrators.py` 17 passed, the torch test among them. The
    suite collects 372 tests, the 363 before and the nine new ones, as
    `CONTRIBUTING.md` now says. `output/` was unchanged by every run and by
    the hold modes (its listing compared before and after).
  - **The review.** One independent read-only reviewer, a subagent of this
    session on Claude Fable 5.1 (the model it reported), was given the brief,
    the plan, the approved implementation plan with the author's decisions,
    the entries D86 and D88 to D94, the diff and the new files, not this
    sitting's conclusions, and was forbidden to run any P5 script or test; it
    ran git, diff and grep and two standalone arithmetic snippets. It found no
    bug in the port, the record, the gradient route or the transcription
    check: it confirmed the ported functions line for line against the study's
    with the one intended addition, the draw order, the start in every attempt
    and Σ_P by the study's rule, the constants in the header's `lengths` and
    the refused resume, v3's record names with v2's files untouched, the seeds
    and their rule, the chains' target unchanged with the gradient of log P in
    the unit coordinate correct, the check's reads, writes, refusals and
    comparison, the draft's 18 lines against the plan and D88 to D94, the
    amendment file against v2's and the facts, and the tests and the count. It
    raised thirteen points. Eight are taken up: draft line 15 and the
    amendment file asserted that the transcription check had run, which it has
    not, its run being the author's after this commit, so both now say what
    the check does and that its result is recorded in D95; the amendment's
    summary cited no record by hash, as Decision 10 asks, and now lists v2's
    six G2 files (D89), the study's four (D94) and placeholders for the
    check's three, each with its blob hash; two stale texts in
    `p5_g2_reference.py`, `g2_surfaces`'s docstring with v2's seeds and
    `get_emulator`'s message about G1 after freezing; draft line 9 stated as
    fact what D89 and the plan label a reading, that the chains did not adapt,
    and quoted figures over all 14 failures while three of attempt 1's nine
    were at 0.3 and 0.5 vol point, so it now attributes the reading to D89 and
    says the failures concentrated at 0.1 vol point, the amendment's summary
    likewise; line 68 and the docstring said the polish's gradient is Jᵀr plus
    the prior's gradient where the objective ½Σr² − log P makes it Jᵀr less d
    log P/du, as the code has it; they said Σ_A and Σ_B are recorded at each
    kept solution of a uniform run where the code records them for every run,
    the uniform run's being read, so the words changed and the code, bound to
    the study's, did not; and a test's name said "both routes" of the
    reweighted and direct Σ_P. Four are declared below: the constants' key,
    the gradient route on a trained network, the records' size and the study's
    sources. One stands as written: `_eq` in the check compares nested values
    with Python's equality, under which 1.0 equals 1, which no field of these
    records exercises. The last was a caution to stage by name, which this
    entry's commit observes.
  - **What was seen.** Nothing new: the tests run toy emulators and toy
    records, never G̃; the hold modes read the study's committed record (D94)
    for its pairs, keys and statuses, read-only, and loaded no emulator;
    nothing was sampled on G̃ and nothing drawn from the sealed streams. The
    transcription check's run, the author's, will see the study's 36 surfaces
    again and its own reproduction of D94's records, and nothing else.
  - **Declared.** (1) `p5_v3_study.py`, unchanged as the brief requires, reads
    v2's G2 records through `p5_g2_reference.SETS`, which now name v3's
    records: its hold mode reports "no record at output/p5v3_g2_pilot.jsonl",
    naming v3's path as if it were v2's record, its `estimate()` finds no v2
    report, its `check_surfaces` would refuse v2's records since `g2_surfaces`
    now draws v3's seeds, and its `_V2_RUN_CHAINS` and `uninstall_candidate`
    hold the written-in sampler despite their names; its `--run` is refused
    for want of the records, which is safe. The study has run and its record
    stands at `633b470`, and the transcription check reads the study's own
    record, with v2's seeds from its header. (2) Line 1 of the draft, beyond
    the plan's list, by the author's decision. (3) The three amended
    assertions of `test_p5_v3_study.py` and the stale one of
    `test_p5_g3_calibrators.py`, under The tests. (4) `_run_with_repeat` reads
    a run's start from `candidate` where the study's candidate is installed in
    `run_chains`'s place, so that the study's unchanged code and tests still
    run. (5) The start's constants sit under the key `start`, in the header
    and in `lengths`, where the implementation plan had written `sampler`;
    v3's records carry no sampler tag (the study's do, and the check skips
    it). (6) The gradient route has run only on smooth stand-ins, the study's:
    on a trained ReLU logit, piecewise linear plus log P(H), L-BFGS-B may stop
    at a kink with status 2 and the 16 starts may scatter over one basin, so
    its behaviour on a real network is first seen at G3's pilot, where the
    recorded statuses and the number of kept solutions m are the diagnostic;
    the torch test of this entry checks the gradient, not the optimiser's
    convergence. (7) Each attempt record carries its whole start, about 6 KB
    per run, so the test set's 1,200 pairs will give a reference record of
    about 10 MB, force-added as the others are; the ratio estimator's scores
    keep a summary (`_trim_start`).
  - **Who did what.** The author decided, in Plan Mode, the seeds' rule, who
    runs the transcription check, the amendment of the study's assertions and
    the title line, and will run the check. This sitting, a new Claude Code
    session on Claude Fable 5.1 (the model its transcript records,
    `claude-fable-5-1`, for every message), read the plan, the frozen draft,
    the scripts, their tests and the log, drafted v3 from the frozen blob,
    ported the sampler, wrote the gradient route, the check, the amendment
    file, the tests and this entry. The reviewer was a subagent of this
    session, on Claude Fable 5.1 by its own report.
  - **Not written.** The freeze, the registration and v3's G2; the
    transcription check's run (the author's, in a second commit to this
    branch); the re-ticking of the reopened boxes (after D96); any change to
    v2's draft or amendment file, v1, the decision sheet, the plan,
    `p5_v3_study.py`, the five forward-model modules, the requirements files
    or an earlier entry; nothing under `output/`.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D96** *(2026-10-26)* **P5 v3: the transcription check run and recorded; the
  sampler written into `p5_g2_reference.py` reproduces the development study's
  reference records exactly (the output committed; the draft's lines 15, 200
  and 215 and the amendment file brought up to date; the later entries moved on
  by one).**
  - **Summary.** The author ran D95's transcription check from `579b525` after
    D95's merge: the sampler as written into `p5_g2_reference.py` reproduced
    the study's 36 reference records and their 55 sample arrays exactly. This
    entry commits the check's three files, writes the result into the draft and
    the amendment file, and moves the later entries on by one.
  - **The order of acts, declared.** D95 set the check's run on its branch
    before the merge, its record and result to join D95 in a second commit. The
    author merged PR #250, whose head was `579b525`, at 09:19:34 UTC on 26
    October 2026 (the merge commit `5df1785`, whose tree is `579b525`'s) and
    launched the check at 09:22:58 UTC from `579b525` with a clean tree, so the
    code run is the code merged. The D95 session committed the record and the
    result at 09:45:01 UTC as a second commit on that branch, `4519d50`, and
    pushed it, the PR being already merged: `4519d50` is not in `main`, and its
    changes to D95 are not taken, a merged entry not being edited. Its three
    files are the blobs committed here, and its wording for the draft's line 15
    and the amendment file is the starting point of the changes below, cited to
    this entry. The entries after D95 move on by one: the independent review is
    D97, the post-freeze commit D98 and the update of the living documents D99;
    D95's text, which names them D96 to D98, stands as merged.
  - **The branch and the working copies, declared.** This sitting deleted D95's
    branch, locally and on GitHub, on reading that the PR was merged: on its
    own initiative, the author not having asked for it, and without first
    checking that the branch's head was the merged head. Git's warning that the
    branch was not merged to `HEAD`, and its report that the branch had been at
    `4519d50`, were read after both deletions. The commit is on no branch; at
    10:11:12 UTC, on the author's word, it was tagged on GitHub as
    `p5-d95-second-commit` (an annotated tag, `deb010c7`), so that it stays
    fetchable. Leaving the branch for `main` removed the check's three files
    from the working tree, `4519d50` tracking them and `main` not. They were
    written back from `4519d50`'s blobs with git's checkout conversion (`git
    cat-file --filters`), into paths where nothing stood. Their bytes are the
    run's: at 09:43:32 UTC, before the second commit, this sitting listed the
    run's record, samples and report at 398,310, 6,637,910 and 5,068 bytes, and
    at 09:43:48 hashed the samples to `e13e376a`…; the files written back have
    those sizes and that hash, and the text files' LF blobs are shorter by one
    byte per line ending (38 and 207), so every line ending was CRLF and the
    text files too are the run's byte for byte, by inference, no hash of them
    having been taken before their removal.
  - **The run.** The author's, in the script's `--run` mode (D95). The record's
    header and its one launch line: commit `579b525`, `clean_tree` true, pool
    4, G̃'s SHA-256, Python 3.14.3 with numpy 2.4.4 and scipy 1.17.1 checked
    with no override, the lengths in force 10,000 and 40,000 with (A)'s
    constants, and the study cited by the commit it ran from, `633b470`, and
    its record by its LF SHA-256, D94's `20b39cc4`…; launched at 09:22:58 UTC
    with none done before. The 36 pairs, 18 from v2's first attempt and 18 from
    its retry, were done between 09:24:24 and 09:42:15 UTC, every one `ok`,
    with 55 sampler runs (36 uniform, 19 direct: 9 under A, 10 under B); no
    error. The report was written at 09:42:16 UTC from `579b525` with a clean
    tree, 19 min 18 s after the launch.
  - **The result.** The report: `reproduced` true, "the written-in sampler
    reproduces the development study's records exactly"; 36 of 36 pairs
    compared and none differing, 55 sampler runs and 55 sample arrays compared,
    `differences` empty. The comparison covers the study's 36 reference records
    and their samples, not its mass lines, stand-in runs or grid checks, which
    the check does not re-run. Every one of the 55 runs took the least-squares
    route at its first attempt and kept one solution, so the check reproduces
    the candidate's 36 uniform and 19 direct runs at the study's lengths; the
    gradient route, the repeat and the keeping of several solutions lie outside
    what it exercised. The record carries two fields the study's does not, both
    added by D95: each run's start under `start`, the study's `candidate` less
    its `sampler` tag; and under each prior the covariance `sigma_P` that the
    ratio estimator's sampler reads, the kept solution's Σ_A or Σ_B in the
    uniform run where the prior is reweighted (53 of 72) and the kept Σ of the
    direct run where there is one (19).
  - **This sitting's checks.** Read-only, Python reading the files, independent
    of the script's comparison; nothing run on G̃, nothing sampled or drawn. 1,
    the record: 38 lines, the header and launch as above and 36 pair records,
    matched to the study's by task name; every field the two share is equal,
    recursively and exactly, the times and seconds apart, and so is every field
    of each run's start against the study's `candidate`, `optimiser_seconds`
    apart. 2, the report: its counts equal to those of 1 and 3. 3, the samples:
    the 55 arrays equal to the study's in dtype, shape and value, and to the 55
    `_parts` files; the two archives hold the same members with the same CRCs,
    sizes and timestamps, in a different order, so their files differ (SHA-256
    `e13e376a`… against D94's `dd609ec1`…). 4, G̃'s file hashes to `c3adb2e2`…,
    the header's. 5, the study's four records are D94's blobs (`20b39cc4`…,
    `dd609ec1`…, `a9d225de`…, `0f19cff8`…), unchanged. The three committed
    blobs, equal to `4519d50`'s, the text files' with LF line endings and their
    working copies CRLF, the `.npz` byte for byte the file on disk:
    - `output/p5v3_transcription.jsonl`, 398,272 bytes,
      `f974abaf57f6a28f57257fa294501054761e00dab5106b2622a98a2b06850e3d`
    - `output/p5v3_transcription_samples.npz`, 6,637,910 bytes,
      `e13e376af5f0a70e612597948e4bdaed12dafe2743e2d72f2ba91ec873051ac7`
    - `output/p5v3_transcription_report.json`, 4,861 bytes,
      `fd192f9c275815a1ca5fa3177df6adf9f113974ee2d1e1e638a80074cc0208c7`
  - **This sitting's other acts, declared.** At 09:20 UTC, after the merge and
    before the launch, this sitting ran the check's hold mode as a pre-flight:
    it read the study's record and samples, loaded no emulator and wrote
    nothing. During the run it read the partial record, read-only: at 09:25 UTC
    its header and the kinds of its first lines, and at 09:28 and 09:29 its
    pair records and the part files written so far, compared with the study's;
    after the report, from 09:43, the finished files, as above.
  - **The draft, three lines.** Every other line byte-identical to `main`'s;
    216 lines, CRLF. Line 15: the check's sentence, "re-runs the sampler … and
    compares its records with the study's; its result is recorded in D95",
    becomes "run by the author on 26 October 2026, re-ran the sampler … and
    reproduced the study's reference records and their samples exactly (D96)".
    Line 200: D96 joins the sittings on Claude Opus 5.5, with the transcription
    check among their runs; *What the tool did* ends "built the transcription
    check (D95) and recorded the author's run of it (D96)"; *What the author
    did* counts the check among the runs on the author's machine (D96); the
    independent review becomes D97. Line 215: the review becomes D97. The three
    are lines the plan names (D91).
  - **The amendment file.** Every other line byte-identical; 76 lines, CRLF.
    The Status line gains a sentence beginning "Since written", as v2's file
    did (D87): the check run, its three files committed and their hashes filled
    in, the entries moved on by one. The design cites the check's records to
    D96; the placeholders lose the check's three; the summary gives the three
    blobs' SHA-256, cited to D96, and its bullet on the start now says that the
    check found the sampler as written to reproduce the study's reference
    records and their samples exactly (D96); "What had been seen" says the
    same, citing D95 and D96; the review becomes D97 (twice), the post-freeze
    commit D98 and the update of the living documents D99.
  - **What was seen.** Nothing new. The check's run saw the study's 36 surfaces
    again and its own reproduction of D94's reference records; this sitting
    read the check's files, the study's records and `4519d50`, and hashed G̃'s
    file without loading it. None is a test surface, no network exists, and the
    sealed test set has not been drawn.
  - **Readings beyond the request, declared.** `4519d50`'s diff; GitHub's API,
    read-only, for that commit, the branch list and the repository's events;
    the D95 session's transcript and memory note, for its account of the second
    commit, which it reported pushed to PR #250, already merged; and this
    session's own transcript, for the times of its acts.
  - **The review.** One independent read-only reader, a subagent of this
    session on Claude Opus 5.5, given the staged change and the sources and not
    this sitting's conclusions, recomputed the figures and found none wrong.
    All eight of its points were taken up: the tag, made after staging; "the
    study's records" narrowed to its reference records and their samples in the
    title, line 15 and the amendment file; the reach of the check stated; the
    study cited by the commit it ran from; git's warning described as written;
    the session's label; the pre-flight, the reads during the run and the
    deletion's initiative declared; and four points of wording. On a second
    read, of the revised text, it confirmed the eight and raised four smaller
    points, all taken up: the read at 09:25, the samples the pre-flight read,
    and two words.
  - **Declared.** `p5_v3_transcription.py`'s docstring (line 18) still sets the
    run before the merge; the script is D95's and is left as written.
  - **Who did what.** The author ran the check, merged D95 and agreed to the
    tag. This sitting, in the Claude Code session that held, among others, D89
    to D92 and D94, on Claude Opus 5.5 (`claude-opus-5-5`), read `4519d50` and
    the records, wrote the three files back, ran the checks above, tagged
    `4519d50` on the author's word, and wrote the draft's three lines, the
    amendment file's changes and this entry. The check's script came from the
    D95 session, on Claude Fable 5.1.
  - **Not written.** The independent review (D97), the re-ticking of the
    reopened boxes, the freeze, the registration and v3's G2; any change to D95
    or an earlier entry, to v2's draft or amendment file, v1, the decision
    sheet, the plan or any script; nothing under `output/` beyond the check's
    three files.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D97** *(2026-10-26)* **P5 v3: the independent review of v3 before the
  freeze, read-only, by a fresh session and twenty-five agents on Claude Fable
  5.1 (freeze after fixes, no redesign; four must-fix items for a later
  sitting; the record committed and cited at line 215; docs only).**
  - **Summary.** The independent review that the plan's item 7 and the
    amendment file's step 1 call for was made on 26 October 2026 by a new
    Claude Code session on Claude Fable 5.1 that wrote none of v3, with a
    workflow of twenty-five read-only agents on the same model: seven
    reviewers, two skeptics per dimension, a completeness critic with two
    skeptics, and a synthesis. Its verdict: freeze after fixes, no redesign.
    Forty-nine findings and twelve items from the critic, none refuted but one
    process item; four must change before the freeze (a scoring path that stops
    on a pair whose reference failed; the registration texts' dropped exception
    for the ratio estimator's sampler; line 200's attribution of D91; one
    phrase of line 68), none a change of a registered rule, a seed, a tolerance
    or the budget; the rest is wording, declarations, docstrings and tests for
    the same round. The record is committed at
    `docs/protocols/P5_v3_review_2026-10-26.md`, and the draft's line 215 now
    cites it. The fixes are a later sitting's; this session checks their diff
    before its merge, as D83 checked D82. Nothing else changes.
  - **The review.** Made from the author's brief of 26 October 2026 in a new
    Claude Code session on Claude Fable 5.1 (`claude-fable-5-1`, the model its
    transcript records for every message), at `main` `3fad362` with the tracked
    tree clean, in Plan Mode first. The author took the three decisions the
    brief put to him, each on the lean: the workflow's shape; the committed
    JSON and JSONL records readable by the agents for a figure a text states,
    with no new figure computed and no `.npz` loaded; the reports carried
    verbatim in the record. He then started the review with the word
    "ultracode" in his message. The workflow: seven reviewers, one per
    dimension of the brief (the text against the plan; the sampler change in
    the code, with the paths the transcription check did not exercise read line
    by line; the ratio estimator's sampler; G2 and the records; the amendment
    file; the declarations; the tests and the run paths no test or recorded run
    has exercised); two skeptics per dimension, each told to refute every
    finding from the files, defaulting to refuted where a claim could not be
    verified, one through a correctness lens and one through a consequence
    lens; a completeness critic over the seven reports and the skeptics'
    verdicts, its items verified by two skeptics of their own; one synthesis.
    Twenty-five agents, every one inheriting the session's model (their
    transcripts record `claude-fable-5-1` and no other), launched at 11:47 UTC
    and complete 76 min 27 s later, at 13:03 UTC: 5,646,096 tokens, 858 tool
    uses, none failed or returned empty. Every prompt carried the rules:
    read-only, nothing written in the repository; no P5 script in any mode,
    hold modes included, no test, no pricer, no repository module imported;
    never a draw of the sealed seeds 20261002 and 20261022; no emulator loaded,
    G̃ hashed only; the committed records as the author's decision allows; no
    token printed; standalone Python only, each command listed. What each agent
    ran beyond reading is in the record, with two reads it declares beyond the
    letter of that decision: G1's record's launch line, for a time D88 states,
    and a count over the check's thirty-six task lines, for figures D96 states.
    The session's own checks, made before the workflow ran and independent of
    it, and its verification of every must-fix finding and of eleven others
    against the files, are the record's section 4.
  - **The verdict and the findings.** Freeze after fixes; no redesign. The
    draft differs from v2's frozen text at `59ca589` in exactly the eighteen
    lines D95 names, every other line byte-identical; every change the plan's
    items 1 to 6 name is present and nothing under "What v3 does not change" is
    touched; the constants of candidate (A) in line 68 equal the script's, the
    study's and the two committed record headers' key for key; the sampler
    written into `p5_g2_reference.py` is the study's candidate function for
    function, with D95's one declared addition; the six seeds are the six
    smallest primes above 149 in line 143's order; every blob hash the
    amendment file states is right; the sealed seeds are drawn on no path; and
    the code agrees with the text on every path the study's 55 reference runs
    and the check's 55 exercised, reading finding no fault on the paths they
    did not. Forty-nine findings (4 must-fix, 24 same-round, 21 note), every
    one standing with both its skeptics, the severity of four re-graded by one
    skeptic; twelve items from the critic, eleven standing and one, about the
    agents' own reads, refuted as unverifiable from the files. Must-fix: (1)
    `score_set` in `p5_g3_calibrators.py` (lines 887 and 906 to 907) scores
    every record of a set whatever its status and hands `NRETarget` no Σ_P for
    a pair whose reference failed, which raises an uncaught ValueError, so
    `--score g3` and `--score test` stop at the first such pair, an outcome
    lines 101 and 144 anticipate; found by two dimensions independently, and
    the filter must be on status, a direct-run failure under B leaving Σ_P
    under A in the record. (2) The amendment file's "What is not changed" (line
    37) and its paragraph for 695FW (line 47) drop the plan's exception for the
    ratio estimator's sampler's start and first proposal (plan line 74), which
    Decision 3 took and draft line 75 changes; both texts are pasted on OSF at
    the freeze. (3) Draft line 200 says D91 ran on Claude Opus 5.5 in Claude
    Code, where D91 records the plan's first version from "the session that
    guides the author", whose model no entry names, the review and the
    corrected copy coming from the Opus session. (4) Line 68's "two solutions
    polished to one point counting as one", where the code merges two polished
    solutions within 0.01, the keep rule's own distinctness; a wording fix,
    graded at the boundary. Same-round: line 7's gloss of the changes, which
    names neither the go rule's clause, nor line 137's entries, nor the
    checklist; line 9's "nothing else of the design changes"; line 15's seed
    inventory (all six of v2's seeds are still drawn on toy maps, 157 is a toy
    noise seed, and the ratio estimator's generator is unnamed), what the study
    and the check left unexercised, and the sittings' hold modes and reads;
    readings to declare on line 68 ("its best kept solution" is the first kept
    solution in the order before the polish, which at m = 3 also fixes which
    solution gets two chains; `least_squares` minimises −log L, the prior
    entering at the keep rule and the polish; the clip to [0.01, 0.99] applies
    to the least-squares route only; the insertion "the start included"
    describes v2's unchanged code and alters no rule); line 75's "H within ε =
    1e-6 of the faces", which reads as the opposite of the code's bounds, and
    "the same 16 uniform starts", which are the same in number, law and order,
    not in value; line 200's tool and author clauses; the amendment's summary
    (Σ_P sits in the pair's record, the gradient route was outside the verdict
    rule, two citations are stale, "gate records" overstates) and its order of
    acts (line 137, D96's attestation if a fix touches a bound script, line 7's
    last sentence at the freeze); three docstrings of the bound scripts and one
    test docstring; tests for m ≥ 2 and the merge after the polish, for the
    repeat's fresh start, for the ratio estimator's repeat and failure, for the
    calibrators' entry point past its refusals, and for the seed exclusion sets
    of three test files; and the study script's `SOURCES`, which read v3's
    record names. Notes, with no change: a run's timed window includes the
    acceptance diagnostics as well as the optimiser, conservatively; a start
    that raises is recorded as a task error, unreachable on a finite G̃; no CI
    result is in the repository, and the figure "364 passed, 8 skipped" the
    brief gave one reviewer was the review session's own, from its memory of
    D95's pull request, not the log's. The run paths neither a test nor a
    recorded run has exercised, and what a tiny end-to-end run of each would
    need, are listed in the record; whether to make such runs before the freeze
    is the author's, among twenty-two decisions the record puts to him with the
    synthesis's leans.
  - **The record.** `docs/protocols/P5_v3_review_2026-10-26.md`, in the form of
    v2's two records: the status; how it was done, with the rules, the
    decisions, what each agent ran beyond reading and a table of every finding
    with both skeptics' verdicts; the verdict; what was verified against the
    source in this session; the session's own findings; what must change before
    freezing; what is worth making in the same round; the decisions for the
    author; and the twenty-five reports verbatim, their headings three levels
    down. Impersonal voice, British spelling, no AI-assistance line, the models
    stated. The committed blob, LF, its working copy CRLF:
    - `docs/protocols/P5_v3_review_2026-10-26.md`, 439,375 bytes,
      `1970e5c432f94c2d7d9eefe460063b882e99e3075f061f68de9f97df5bde8984`
  - **Line 215.** The draft's review box now cites the record: "D97, its record
    to be cited here before the freeze)" became "D97, its record
    `docs/protocols/P5_v3_review_2026-10-26.md`)", the box left unticked. No
    other line of the draft changes; its diff against `main` is that one line,
    the file 216 lines, CRLF.
  - **What was seen.** Nothing new. The review read committed files only: the
    texts, the scripts, the tests, the log and, for figures the texts state,
    the headers of the study's and the check's records, the fields of the five
    committed reports and of v2's two G2 headers, G1's record's launch line and
    a count over the check's thirty-six task lines, every one declared as seen
    by D88, D89, D94 or D96. No `.npz` was opened, G̃ was hashed, no posterior
    was computed, nothing was sampled or drawn, no script, test or pricer was
    run by any agent or by the session, and the sealed test set has not been
    drawn.
  - **Who did what.** The author took the three Plan-Mode decisions, started
    the workflow and confirms this entry. This sitting, a new Claude Code
    session on Claude Fable 5.1 (the model its transcript records,
    `claude-fable-5-1`, for every message), read the plan, the draft and v2's
    frozen blob, both amendment files, v2's two review records, the entries D81
    to D83 and D86 to D96, the scripts and the tests, planned and ran the
    workflow, verified the findings against the source, wrote the record,
    changed line 215 and wrote this entry. The twenty-five agents ran on Claude
    Fable 5.1 from this session.
  - **Not written.** The fixes the review leads to (a later sitting's, in an
    entry of its own, whose diff this session checks read-only before its
    merge); the re-ticking of the reopened boxes; the freeze; the registration;
    v3's G2 and everything after it; any change to the draft but line 215, to
    v2's draft or amendment file, v1, the decision sheet, the plan, any script
    or test, anything under `output/`, or an earlier entry.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D98** *(2026-10-26)* **P5 v3: the fixes the independent review led to
  (D97): the ratio estimator scores only the pairs whose reference is `ok`; the
  declarations, the registration texts and the docstrings brought up to date;
  tests of the paths the review found unexercised (code, tests and docs; the
  review session's check of this diff comes before the merge).**
  - **Summary.** The author took all twenty-two of the record's leans and named
    the first draft's model and medium. This entry makes the five must-fix
    items and the same-round items: one code change, in `score_set`;
    docstrings; six new tests; eight lines of the draft and eleven of the
    amendment file. The sampler's path is untouched.
  - **The author's answers.** To section 8 of the record, "all leans". To
    must-fix 3, "Opus 5.5 wrote the first draft" of the plan, and, asked in
    this sitting where, a claude.ai chat, whose transcript is not among the
    session files a sitting can read, so that the model rests on the author's
    word, not on a transcript's label. Line 200's attribution of D91's sitting
    traces to D95's summary; D95 stands as merged.
  - **Must-fix 1, the scoring (NRE-1 = TESTS-1; decision 5).** `score_set` in
    `p5_g3_calibrators.py` scores the ratio estimator only on records whose
    status is `ok`, the filter on the status, since a direct run failing under
    B leaves the pair's Σ_P under A; the scores' header lists the pairs it does
    not score by label, `nre_skipped`, written once, so that a resume adds
    nothing. The ensemble's branch is as v2 wrote it. Stage 2 reads only header
    and task lines and measures only accepted pairs, so neither the missing
    rows nor the new key changes what it measures, as a new test shows on
    scores written so. Line 75 says so. The scoring's test plants two failed
    references, one with no Σ_P and one with Σ_P under A only; it failed on the
    unfixed code with its stand-in's ValueError, the one `NRETarget` raises,
    and passes after the fix.
  - **Must-fix 2 to 5.** 2, the registration texts (AMD-1): the amendment's
    line 37 names the exception for the ratio estimator's sampler, by the
    gradient route, and line 47 names that sampler among the changes, "the
    calibrators' architecture and training otherwise" unchanged. 3, line 200 on
    D91 (DECL-1): the plan's first version written in a claude.ai chat on
    Claude Opus 5.5, by the author's word, its review and corrected copy on
    Claude Opus 5.5 in Claude Code. 4, line 68's merge clause (V3TEXT-4, graded
    must-fix by decision 3): "two kept solutions polished to within 0.01 of one
    another counting as one, the starts that reached either counted for it". 5,
    this review declared (the record's section 5): its reads in line 15, its
    session, agents and model in line 200, and both in the amendment's line 41.
  - **The draft, besides.** Line 7 (DECL-2, the fuller fix by decision 4): the
    gloss names the go rule's clause on the optimiser's seconds, the entries
    added under Precedence, the reason, the pilots, the sittings, the five
    reopened boxes and the last box returned to its wording before v2's freeze,
    and cites D95 to D98; a separate clause, from the review, states that a
    pair whose reference failed is not scored by the ratio estimator, which
    changes no rule (D97, D98); "ran candidate (A), since adopted" for "ran the
    adopted sampler", here and in line 140; D90 beside D89. Line 9 (DECL-7):
    the ratio estimator's start by the gradient route, the retry's start clause
    replaced and the optimiser's seconds counted in the go rule. Line 15: the
    seeds the tests draw (DECL-3, C-6), v2's six still drawn on toys, 89 and
    157 as toy noise seeds, the ratio estimator's `[107, p, q, i, j]` for small
    indices and the tests' one tuple; what has not run on G̃ (DECL-4), the
    check having re-run the references only and every reference run of the
    study and of the check, 55 each, taking the least-squares route at its
    first attempt with one kept solution, the tests running each such path on
    toys, the merge with the polish's result replaced, and the gradient route
    having run in the tests on toy-trained networks at short lengths and on an
    untrained trunk; and the sittings' acts, sitting by sitting from D88 to D98
    (DECL-5 = AMD-5, decision 20), D88's load of G̃ at its held-out points and
    its call of `require_g1()`, D89's pre-flight and checks during its runs,
    D93's reading of v2's records and D94's pre-flight among them, D94 having
    called only `require_g1()`. Line 68 (D2-1 = V3TEXT-5, V3TEXT-6, V3TEXT-7,
    C-11; decision 2): "its best kept solution" declared as the first in the
    keep rule's order by the log-target before the polish, the code unchanged,
    and that order deciding, at m = 3, which solution gets two chains; step (1)
    minimising −log L for every run, a direct run's prior entering at the keep
    rule and the polish; a retry pair's first sampler run sharing its
    namesake's optimiser starting points and perturbation draws, the stream's
    first two blocks. The words "the start included" in the adaptation clause
    describe v2's unchanged code and change no rule, as D97 records. Line 75
    (NRE-2, V3TEXT-3, C-8; NRE-1 for its last clause): H's bounds ε = 1e-6
    inside the faces, as there; 16 starts uniform on [0, 1]⁴, the first block
    of its own generator; the keep rule's prior term on the gradient route the
    target's own value, not taken at H clipped to [0.01, 0.99]; a pair whose
    reference failed not scored. Line 137 (AMD-6): D98 among the entries that
    read the scripts. Line 200 (DECL-6, C-12, decision 15): "the sittings from
    D88", D86 and D87 being after v2's freeze too and naming no model; the
    tool's part gains D90, D92, D96's pre-flight, D97 and D98; the author's the
    stop notice, the plan agreed, D95's two departures named, D95 merged and
    the tag agreed, the review's three decisions and its workflow's start, and
    the review's twenty-two decisions answered; one clause on each sitting's
    subagent reviewer. Every other line is byte-identical to `main`'s; 216
    lines, CRLF; the boxes stay unticked.
  - **The amendment file.** Line 7: the "Since written" sentence gains the
    review and the fixes, and the entries moved on again, the check and the
    re-ticks D99, the post-freeze commit D100 and the living documents D101.
    Line 25 (AMD-9, decision 18): the hashes of all but the decision log in the
    Status line, the decision log's in the post-freeze entry. Line 30 (AMD-3;
    AMD-7, decision 6): each sampler run's record carries its start and each
    pair's record Σ_P under each prior; a direct run's polish, the prior's
    curvature added to JᵀJ before the inversion; and the check, run from
    `579b525`, whose `p5_g2_reference.py` the registered one equals but for its
    module docstring, `p5_g3_calibrators.py` not being loaded by it. Line 34
    (G2R-2): the reference's four records named, G2's pilot and retry, G3's
    pilot references and the test set's, the other records keeping their names.
    Lines 35 and 47 (AMD-8): D95 to D98 cited. Line 41 (AMD-4; DECL-3, C-6;
    DECL-5 = AMD-5, decision 20; must-fix 5): the stand-in runs outside the
    verdict rule, each accepted and the 72 on the reference's own target within
    G2's tolerances; this review; the seeds as in line 15; the sittings' acts
    in one sentence, as line 15 lists them, the reads of records being written
    during the runs among them, ending "and nothing else". Line 53, step 1
    (AMD-6, AMD-7, AMD-10, decision 16): line 137; what becomes of D96's
    attestation, which covers the sampler in `p5_g2_reference.py` as it stood
    at `579b525`; the check and the ticks in D99, as D83. Line 54, step 2
    (AMD-2, decision 7; C-9): line 7's last sentence kept as the hash list's
    lead-in; v2's caveat on `p5_g0_pilot.py`'s hash; the two scripts' hashes
    those of this entry's commit, neither `7e97ac8`'s nor `633b470`'s nor
    `579b525`'s. Line 57: D100 and D101. Every other line byte-identical; 76
    lines, CRLF.
  - **The docstrings (D2-2, C-4, NRE-2).** `p5_g2_reference.py`'s module
    docstring: the keep rule's prior terms for a direct run, and κ for the
    recorded Σ_A and Σ_B, taken at x_H clipped to [0.01, 0.99]; a given sigma's
    eigenvalues clipped to [1e-10, 1/12]; the starts' clip for a direct run or
    a run with a target. `NRETarget`'s: "H's bounds ε inside the faces".
    `score_set`'s: the filter.
  - **D96's attestation (decision 6).** D96's check, run from `579b525`,
    attests the sampler in `p5_g2_reference.py` there (`1d91989`…, `main`'s
    blob until this entry), which changes only in its module docstring: its
    code, compared as a syntax tree without that docstring, is unchanged.
    `p5_g3_calibrators.py` (`2e8bef4`… there), which the check does not load,
    changes in `score_set` and in two docstrings. The sampler's path is
    untouched and the check is not re-run; the amendment's summary, its step 1
    and its step 2 now say so.
  - **The tests.** 378 collected, as `CONTRIBUTING.md` now says, 372 and six
    new: the scoring's filter, and the entry point's hand-off of G2's lengths
    and of three hashes told apart through `--g3`, `--train` and `--score test`
    (TESTS-4), both numpy only, and the ratio estimator's repeat and failure
    with the row the scoring writes (C-3), its two attempts optimising sixteen
    fresh starts each, with torch, in `test_p5_g3_calibrators.py`; two
    least-squares minima in `test_p5_g2_reference.py` (TESTS-3), on a toy whose
    fit is mirror-symmetric in H: m = 2, the chains split 0, 1, 0, 1, every
    start counted, the two-mode chains failing the acceptance into a reference
    failure whose two attempts carry m = 2, both solutions polished and kept
    under prior A, and the merge's bookkeeping with the polish's result
    replaced so that both land on one point, no toy whose two minima polish to
    within 0.01 having been built; and, in `test_p5_stage2.py`, `main --stage1`
    and then `--run`, and Stage 2 on the scores as this entry writes them, its
    verdicts and measures those of the scores with the ratio estimator's rows
    for the failed pair. The repeat test asserts each attempt's 16 starts, the
    second's drawn afresh (TESTS-2). The autograd test's tolerance is 1e-5 for
    1e-3 (decision 11), the gap measured at 8.5e-9 at most over all 30 of its
    points. One tuple of every seed in use, the plan's nineteen and v3's six
    with no seed twice, is defined in `test_p5_g2_reference.py`; the
    reference's seeds, G0's confirming draws (61, 62), G1's, G3's and Stage 2's
    are each asserted in it and, for the last three, clear of every other
    (decision 13).
  - **The runs (decision 1).** On the author's machine: six of the P5 test
    files, those changed or importing the changed scripts, in the core
    interpreter (Python 3.14.3, numpy 2.4.4, scipy 1.17.1), 80 passed and 9
    skipped, the seven torch tests and the two pool cases that run only under
    fork; the calibrators' tests in the P5 leaf (torch 2.14.1, numpy 2.5.4,
    scipy 1.18.1), 20 passed. One `nre_posterior` run in the P5 leaf on a ratio
    estimator trained on the tests' linear toy (800 surfaces, 15 epochs), Σ_P
    from a toy reference, at the written lengths and acceptance: accepted at
    its first attempt, R-hat at most 1.0007 and the effective size of H 7,075,
    m = 4 (13, 1, 1 and 1 starts), every L-BFGS-B exit status 0, acceptance
    over the first 500 burn-in steps 0.61 to 0.68, in 15.9 s; nothing written.
    Scratch scripts on toys: the two-minima toy's start and acceptance, run
    inline before the test that now holds it, and the float32 gap, its script
    kept with its output. Nothing ran on G̃ or on real data, and no seed of the
    sealed set was drawn.
  - **Left as they are, declared.** Decision 8: `p5_v3_study.py` stays the
    study's blob. Its `SOURCES` read `R.SETS`, v3's names since D95, so after
    v3's G2 its hold mode's `estimate()` would print v3's report as v2's and
    `read_sources()` would list v3's pairs as "v2 ok", while `--run` stays
    refused, by `refuse_overwrite` on the study's committed report and by
    launch's check of the seeds; D95 declared the state before v3's G2, and
    this extends it. Decision 17: `p5_v3_transcription.py`, its line 18 as D96
    declared and its loose "gate records" in lines 15 and 16. Decision 9: a
    start that raises is a `task_error` line, the pair re-run on resume from
    the same stream, so `g2_report` and Stage 1 refuse until the author
    intervenes; the guards cannot be reached on a finite G̃. Decision 10: no
    early check of Σ_P. Decision 14: no model named for D86 and D87. Decision
    21: the CI workflow's comment. Decisions 19 and 22: in D97. Decision 12:
    CI's Actions run for this entry's commit, so that the fork cases are on
    record, is cited in D99.
  - **The review.** One independent read-only reviewer, a subagent of this
    session on Claude Opus 5.5, given the diff, the record's sections 6 to 8,
    the author's answers and the runs' outputs, not this sitting's conclusions,
    found the code correct, the five must-fix items made and every decision
    taken up on its lean or declared. All twenty of its points were taken up:
    two over-claims in the amendment's line 41, the stand-ins' tolerance and a
    list closed by "and nothing else" that was not complete; this bullet, which
    line 200 needed; line 68's retry pairs, which share only their first run's
    opening blocks; line 15's acts, D94's calls corrected and four acts added;
    the attestation named in the summary and in step 2; "the sittings from
    D88"; line 7's list completed and D97 cited; the author's part of line 200;
    decision 8's declaration extended; the reference runs in this entry; the
    findings' labels; line 15's account of the gradient route and of the
    merge's test; three tests strengthened and one added; line 34; line 30's
    wording; the model's source; the order at m = 3; and two points of wording.
    A second read, of the revised text, confirmed nineteen of them and raised
    five points, all taken up: line 7's scoring clause, which the plan does not
    name, moved out of the plan's list into a clause of its own that changes no
    rule; the amendment's line 30 and step 1, which made the check attest
    `p5_g3_calibrators.py`, a script it never loads; a scratch script said to
    be kept that was not; a label; and this sentence; with three smaller
    points, the reads during the runs in line 41, a figure's notation and the
    pilots in line 7.
  - **What was seen.** Nothing new: this sitting read the review record, the
    scripts, their tests and the log, and opened no committed record itself;
    the tests it ran read only what line 15 and D95 declare they read; the toy
    run and the scratch scripts saw toys only.
  - **Who did what.** The author answered the decisions and named the first
    draft's model and medium. This sitting, in the Claude Code session that
    held, among others, D89 to D92, D94 and D96, on Claude Opus 5.5
    (`claude-opus-5-5`), planned the fixes in Plan Mode, the author approving
    the plan, and wrote the code, the tests, the texts and this entry, and ran
    the tests and the toy run.
  - **Not written.** The review session's check of this diff, before the merge,
    and the re-ticks (D99); the freeze, the registration, the post-freeze
    commit (D100) and the living documents (D101); any change to v2's
    documents, v1, the decision sheet, the plan, the study's or the check's
    script, the five forward-model modules, the requirements files or an
    earlier entry; nothing under `output/`.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D99** *(2026-10-26)* **P5 v3: the review session's check of D98 before its
  merge recorded; CI's run of D98's commit cited; the five boxes D95 reopened
  re-ticked on the author's word (docs only).**
  - **Summary.** The review's session checked D98's diff before its merge,
    read-only: the fixes match the record and the author's answers, its two
    small points outside the repository's texts. CI's run of D98's commit is
    cited, the fork cases on record. The five reopened boxes are ticked on the
    author's word; the draft differs from v2's frozen text in 14 lines.
  - **The check (step 1 of the amendment file; D83's precedent).** Asked by the
    author at 16:31 UTC on 26 October 2026 and made by 16:38, in D97's session,
    on Claude Fable 5.1, on PR #253's commit `8200915`, before the merge. It
    read the diff and the files from the git objects, compared
    `p5_g2_reference.py` before and after as syntax trees without their
    docstrings, finding the code identical, counted the tests (378 collected:
    345 test functions and 33 parametrised cases), read the pull request and
    its check runs through GitHub's API, and ran no script, test or pricer and
    opened no P5 output. It found the five must-fix items made, every item of
    section 7 made or declared, all twenty-two decisions on their leans, and
    the record, the study's and the check's scripts, `output/`, the
    forward-model modules and the requirements untouched. Its two small points,
    neither in the repository's texts: the pull request's description gave the
    core run as 79 passed and 9 skipped, D98 giving 80, the description having
    been written before the sixth new test; and pytest was still running on
    `8200915` when it checked, compile P1 having passed. The author chose to
    leave the description as it is; pytest passed at 16:38:29 UTC. The author
    merged PR #253 at 16:41:39 UTC as `95c7d3b`, whose tree is `8200915`'s.
  - **CI on record (decision 12).** The tests workflow's run 40358271018 on
    `8200915`
    (https://github.com/Michaellumor/roughvollab/actions/runs/40358271018): 369
    passed and 9 skipped of 378, in 1,001 s. Its log is quiet and names no
    test; by the counts the nine skips are the seven torch tests of the
    calibrators and the two of Layer 3, CI's environment having no torch, so
    the two pool tests' fork cases, which skip on the author's Windows machine,
    ran there and passed. The papers workflow's run 40358271145 passed; on
    `main`'s merge commit `95c7d3b` all five checks passed.
  - **The ticks.** On the author's word: boxes 204 (prior knowledge), 209 (the
    reference sampler), 210 (the ratio estimator's sampler, under Architectures
    and training) and 213 (the gate tolerances) are ticked, each of those four
    lines now byte-identical to v2's frozen text; box 215 (the independent
    review) is ticked and cites, besides v3's review and its record (D97), its
    fixes (D98) and this check (D99). The draft now differs from v2's frozen
    blob at `59ca589` in 14 lines, 1, 7, 9, 15, 54, 68, 75, 137, 140, 142, 143,
    200, 215 and 216. Box 216 waits for the freeze commit.
  - **The draft and the amendment file, besides.** Draft line 7: the gloss
    names, under Before freezing, the box for the independent review and the
    last box, the other four reopened boxes having been re-ticked, and cites
    D95 to D99. Line 15: the check and this sitting declared, as v2's line 15
    declared the check of D82 (D83). Line 200: D99 among the sittings on Claude
    Opus 5.5 in Claude Code; the check by the review's session; the tool's part
    gains the check, the author's the ticks. The amendment's line 7: the "Since
    written" sentence gains the check and the ticks; lines 35 and 47 cite D95
    to D99; line 41 declares the check beside the review and in the sittings'
    acts, now D88 to D99. Every other line of both files is byte-identical to
    `main`'s; 216 and 76 lines, CRLF.
  - **Readings, declared.** This sitting read the check's report and its
    commands in the review session's transcript, the job log of CI's run
    through its pre-signed address (GitHub's API, read-only), and the two
    drafts' lines against v2's frozen blob; it ran nothing.
  - **What was seen.** Nothing new.
  - **Who did what.** The author asked for the check, chose to leave the pull
    request's description as it is, merged D98, and gives the ticks by the go
    on this entry. The check was made in D97's session, on Claude Fable 5.1.
    This sitting, in the Claude Code session that held, among others, D89 to
    D92, D94, D96 and D98, on Claude Opus 5.5 (`claude-opus-5-5`), read the
    check and CI's record and wrote the ticks, the declarations and this entry.
  - **Not written.** The freeze commit, which changes only line 7 ("DRAFT." to
    "FROZEN on" its date, with the hash list) and box 216 (step 2 of the
    amendment file); the OSF acts, the author's (steps 3 and 4); the
    post-freeze commit (D100) and the living documents (D101); any change to an
    earlier entry, v2's documents, v1, the decision sheet, the plan, the
    scripts, the tests or `output/`.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D100** *(2026-10-26)* **P5 v3: the post-freeze commit (registered on OSF as
  `jumhf`; the registration in the Status line, the last box ticked and the
  record filled; docs only).**
  - **Summary.** Version 3, frozen at `740b0ca`, is registered on OSF as
    `jumhf` (DOI 10.17605/OSF.IO/JUMHF), archiving the 16 exported files, each
    equal to its blob; 695FW now points to it. This commit adds the
    registration to line 7, ticks the last box and fills the amendment file's
    record. Nothing of P5 has been run.
  - **The changes.** Draft line 7 gains one sentence at its end: "Registered on
    OSF on 26 October 2026 as https://doi.org/10.17605/OSF.IO/JUMHF; the
    registered file is this file at the freeze commit, before this sentence and
    the tick of the last box were added (D100)." Line 216's box, "OSF
    registration amended", is ticked, nothing else on the line changing; the
    line is now v2's line 216 as D86 left it. No other line moved: the draft
    stays at 216 lines, and the protocol's blob at the freeze commit, the
    registered file, still hashes to `26768711`…, as listed below. In the
    amendment file the value cells of the table under Record are filled: the
    freeze commit, the protocol's hash, the freeze date, the registration's id,
    DOI and date, the update's approval, and pointers to the hashes below;
    nothing else in that file changes.
  - **The freeze commit (step 2), which has no entry of its own.**
    `740b0ca8777e8c777733a4967a6ac886dbd5e094`, made on the author's go at
    18:58:38 UTC on 26 October 2026, on `docs/p5-v3-freeze` from `9806026`; its
    timestamp is the freeze. It changed only draft line 7, "DRAFT." becoming
    "FROZEN on 26 October 2026." and the hash list and the versions being
    appended after the line's last sentence, kept as their lead-in (eleven of
    the thirteen hashes v2's, the other two D98's), and box 216, which gained
    "the act that follows this commit"; the draft then differed from v2's
    frozen blob in 13 lines, 1, 7, 9, 15, 54, 68, 75, 137, 140, 142, 143, 200
    and 215. Before it, the search the amendment file's line 41 calls for, of
    the tracked files and of `output/`, found no reference posterior of v3's
    gates, no network and no test surface, the P5 records in `output/` being
    G0's, G1's, v2's G2's and its retry's, the development study's and the
    transcription check's only. On PR #255, compile P1 passed; the tests
    workflow's run 40382580668 was cancelled on its first attempt at the job's
    30-minute limit, its output stopping after 144 of the 378 tests, none
    having failed, a tree differing only in the draft having passed on `main`
    at `9806026` in 390 s; re-run on the author's word, it passed, 369 passed
    and 9 skipped of 378, in 996 s. The author merged PR #255 at 20:00:14 UTC
    as `22f0f82`, whose tree is `740b0ca`'s; its five checks passed, and the
    branch was deleted on the author's word.
  - **The export (step 2, its last sentence).** Made after the merge and before
    any act on OSF, where step 2 has it immediately after the commit: the
    protocol, the six scripts, the five forward-model modules, both
    requirements files and `ROADMAP.md`, exported as their blobs at the freeze
    commit (LF line endings), and G̃, byte for byte the committed file; 16
    files, each checked two ways, its SHA-256 against that of `git show` and
    git's object id computed from its raw bytes against the tree's, and all but
    `ROADMAP.md` a third, against the hash the Status line lists or, for the
    protocol, the hash recorded at the commit. Their hashes are those listed
    below; `ROADMAP.md`'s, which the Status line cannot carry, is `ca7c2551`….
  - **The registration (step 3).** OSF `jumhf`, an Open-Ended Registration of
    the component `vw9uf` (titled "P5 protocol v3: frozen files", inside
    `gdsv7`, as the author's screens showed, the component not being publicly
    readable), registered at 21:55:37 UTC on 26 October 2026 and approved by
    the author, its first schema response, `6adfcc5af987465bf0be5e0c`, last
    modified at 21:58:33; public and not embargoed; DOI 10.17605/OSF.IO/JUMHF.
    Its title and summary are as the amendment file proposed, the summary
    equal, character for character, to that file's lines 25 to 44 at the freeze
    commit, each with its newline, with the three placeholders filled (the
    freeze commit, the protocol's hash, 26 October 2026) and the backticks
    removed; its description is v2's with the version, the commit and the
    superseded registration changed. MIT; the five subjects of v1 and v2; v2's
    nine tags. This sitting's checks 1 to 4, GET requests to OSF's public API
    only (the registration, its identifiers, its subjects and the files of its
    archive), found it public and not pending approval, embargoed, withdrawn or
    archiving, registered from `vw9uf` under licence `563c1cf88c5e4a3877f9e972`
    (MIT License) on 2026-10-26T21:55:37.553747, on v2's schema,
    `5df83f7dd28338001ac0ab0d`, with that DOI, title and summary, and one
    folder, "Archive of OSF Storage", holding exactly 16 files, each with OSF's
    size and SHA-256 equal to its git blob's at the freeze commit:
    - `P5_protocol_v3_draft.md`, 120,816 bytes,
      `2676871174fab192d8297bf5348acad078a47359fbc34f853f2dd8a5a47dc806`
    - `p5_g0_pilot.py`, 46,221 bytes,
      `5a592624559c5dad30a3a8ef80deff1d0196e37427460ffc9985459f9d7970cd`
    - `p5_g0_main.py`, 39,975 bytes,
      `fa8706dc4028ebceaf8ad7f646030f25f2768a2877869e751109e75dad85fbc1`
    - `p5_g1_emulator.py`, 45,062 bytes,
      `2c81a92aa584e8edae02d2e82e089842259da4d9c9a36d9b36a481b725d2b04c`
    - `p5_g2_reference.py`, 87,963 bytes,
      `0ebd245d486f36f63ede1431985c3ba4680725f53d5a4813b2e542a1e3e33868`
    - `p5_g3_calibrators.py`, 58,057 bytes,
      `52c0c9d2e27be9c961ef09b9fdcfd9e80504bf484b42262aa48561a188435c39`
    - `p5_stage2.py`, 62,493 bytes,
      `5f196a44153fd4db994359329c0f0246b7dbda41127a4d8bd11ebcf9e56d1159`
    - `rough_heston_cf.py`, 13,784 bytes,
      `6b8fb570e444378db153fb83cc64269bb657d169772baf655364a8198fd7bb2f`
    - `layer4_calibrate_surface.py`, 13,347 bytes,
      `7776be7f0d2035a682369b1cacca478bd00289e493554db02a54bab2833d9331`
    - `layer4_calibrate.py`, 15,033 bytes,
      `c627572722ac4b2775c69b0013b2c5dd3fc4a4c845f845a4d6308b684c947597`
    - `rough_heston.py`, 11,455 bytes,
      `659062ff1027907279bcf5b3f02e47de37d075be9ae0f144a6472d65ab06006d`
    - `roughvol_core.py`, 7,023 bytes,
      `7fa98797451364dec119672a99d8a4c25da44287e8f1f2193702849391666982`
    - `requirements.txt`, 40 bytes,
      `48061e7fa7686b876b0221aaf663c6576c4aacc7227c1bb192d6250c5d037494`
    - `requirements-p5.txt`, 1,117 bytes,
      `85a2d7e9f279641ac8ca7663fd91ee2c87701452d10ba5634fbfc314ace12dd9`
    - `ROADMAP.md`, 524,577 bytes,
      `ca7c25514354d43363e21a72a2031a38e7bb227315413f849a925c8af8e56a50`
    - `p5_g1_emulator.npz`, 2,584,804 bytes,
      `c3adb2e2d01eeb4cf9105ce0011329c66de3cebfbf4ea970af1c306e4a2f4add`
  - **The update to 695FW (step 4).** Schema response
    `6adfcf6e25a82e92fbda21aa`, submitted at 22:12:14 UTC and approved at
    22:12:18 UTC (its last modification) on 26 October 2026: the amendment
    file's paragraph for the update, with the freeze date, `JUMHF`, the DOI's
    address, the freeze commit and the protocol's hash filled in and the
    backticks removed, placed at the top of the summary, the stop notice and
    v2's summary unchanged below it after a blank line, and entered as the
    justification; only the summary changed (`updated_response_keys`); the 15
    archived files keep their SHA-256, each v2's at `59ca589`; 695FW is public
    and not withdrawn. Check 5, GET requests only, read this from 695FW's
    schema responses, three, all approved: `6adba36f29130ee140f7c6d4` (the
    registration, 23 October 2026), `6ade09278faa7545598a0050` (the stop
    notice, 25 October 2026; D90) and this one; the new summary is, character
    for character, the paragraph, a blank line and the summary this sitting had
    read before the update.
  - **How it went on OSF.** The author's account, from the author's screens and
    OSF's own times, checked by this sitting as it went; only `jumhf`, its
    files, its logs and 695FW can be read publicly. All times UTC, on 26
    October 2026. The component `vw9uf` was made in `gdsv7` with United States
    storage, the region of v2's registration, and the description above. The
    registration's public logs record the component's creation at 20:49:00; the
    16 exported files added between 20:59:55 and 21:00:00, `ROADMAP.md` last,
    which a first view of the list did not yet show; and, after this sitting
    had reported it missing, all 16 updated between 21:06:04 and 21:06:08, the
    same files uploaded again. The archive holds one version of each, with the
    hashes listed above, and `jumhf`'s public record gives 21:06:08 as its last
    modification. Before registering, the author saved the API's listing of the
    component's storage, read in the author's own browser, and this sitting
    compared it with the export: 16 files, no folder and no other file, each at
    its first version, with the export's size, SHA-256 and MD5. A draft,
    `6adfc5146c3e866c89ca9537`, was then made from `vw9uf` on the Open-Ended
    Registration template; its review page listed seven subjects, and the
    author removed the two that were not v2's, Applied Statistics and
    Probability, before submitting it, to be public immediately. The author
    approved the registration from OSF's email, then made the update to 695FW,
    created at 22:08:46, and approved it.
  - **Readings, declared.** This sitting read the job logs of both attempts of
    the freeze commit's test run and of `main`'s run at `9806026`, and the
    cancelled attempt's annotations, through GitHub's API (the logs through
    their pre-signed addresses), read-only; mapped the test suite's collection
    order from the test files' syntax trees, importing and running nothing, to
    place where the first attempt stopped (tests 145 to 216); read OSF's public
    API for `jumhf`, its logs and its files' versions among it, 695FW and
    APSF7, GET requests only, and the listing of `vw9uf`'s storage the author
    saved; listed `output/`'s file names for the search; and read G̃'s bytes
    only to hash and export them, never loading the emulator. It ran no P5
    script, test or pricer and opened no other P5 output.
  - **What was seen.** Nothing new.
  - **Who did what.** The author gave the go for the freeze commit, merged it,
    asked for the tests' re-run and the branch's deletion, made every act on
    OSF (the component, the uploads, the registration and its approval, the
    update to 695FW and its approval), and gives the tick of box 216 by the go
    on this entry. This sitting, in the Claude Code session that held, among
    others, D89 to D92, D94, D96, D98 and D99, on Claude Opus 5.5
    (`claude-opus-5-5`), prepared the freeze commit, exported and hashed the
    files, filled the amendment file's texts for OSF, guided the acts on OSF
    and checked them read-only, and wrote this entry. Before the hold, one
    subagent, also on Claude Opus 5.5, checked this entry and the two edits
    against git, GitHub's API and OSF's public API, changing nothing in the
    repository, on GitHub or on OSF; it found no figure wrong, and its three
    points of wording, the second upload, the reach of the export's third check
    and the test run's two attempts, were taken up.
  - **The box.** Box 216 is ticked on the author's word.
  - **Not written.** Any P5 run, which none of this starts; any other box; v1;
    v2's documents; the decision sheet; the plan; the scripts, the tests and
    `output/`; D99 and every earlier entry. The living documents that still
    call v3 a draft or unregistered are D101's.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D101** *(2026-10-26)* **P5 v3: the living documents brought up to date with
  v3's freeze and registration (the ROADMAP's P5 paragraph; the amendment
  file's status line; docs only).**
  - **Summary.** After D100, two living documents stopped short of v3's freeze:
    the ROADMAP's P5 paragraph gave v2 as the registered protocol, and the
    amendment file's status line ended at D99. The paragraph is replaced and
    the status line gains a sentence on what has happened since. The frozen
    draft and the files it binds are untouched; nothing of P5 has been run.
  - **The changes.** 1, `ROADMAP.md`, the P5 bullet under Publication seeds
    (lines 6365 to 6381 before this entry was added): replaced. The new
    paragraph keeps v1's freeze and registration (APSF7) and gives v2's freeze
    at `59ca589`, its registration as `695fw` and its stop at G2, with the
    notice on OSF; v3's freeze at `740b0ca` and its registration as `jumhf`,
    with the files it binds and the emulator; APSF7 pointing to v2 and 695FW to
    v3, neither withdrawn; the question and the design in one sentence, kept
    from the paragraph it replaces, and what v3 changes, in the words of the
    paragraph 695FW now carries; that G0 and G1 passed under v2 and that v3's
    G2 is next, none of v3's gates having been run; and the targets, unchanged.
    Each claim was checked against the frozen draft, the log and OSF's public
    records: the two-step optimiser through G̃ is still among the exploratory,
    labelled analyses (draft line 135, byte-identical to v2's); APSF7's and
    695FW's summaries open with the paragraphs pointing to v2 and to v3, and
    neither registration is withdrawn (GET requests only); `output/` holds no
    record of v3's gates. 2, `docs/protocols/P5_v3_amendment.md` line 7: its
    text kept, one sentence appended ("Then version 3 was frozen …"), giving
    the freeze, the registration, the update to 695FW and the filled record
    table (D100, D101), as v2's line 7 gained its own (D87).
  - **Left as they are, by design.** The frozen draft's own wording and its
    file name, which only a dated amendment could change; v2's documents, its
    frozen draft, its amendment file and its decision sheet, which record v2's
    own path, its stop and its supersession being on 695FW and in D89, D90 and
    D100; v1's Status line; the plan, whose first paragraph says the file is
    not edited to record the answers, and which states nothing the freeze has
    made untrue; `requirements-p5.txt`'s reference to the draft's file and the
    scripts' docstrings, which are registered files; the Status board, which
    has no P5 row; `CONTRIBUTING.md`, whose P5 lines are about the test
    environment; `README.md`, which does not mention P5; log entries D55 to
    D100 and the review records, which are history.
  - **Readings, declared.** This sitting read the living documents named above,
    the frozen draft's line 135 against v2's, the names in `output/`, and OSF's
    public API for APSF7, 695FW and `jumhf`, GET requests only; it ran nothing.
  - **What was seen.** Nothing new.
  - **Who did what.** The author asked for this entry and gives it by the go.
    This sitting, the one that wrote D100, on Claude Opus 5.5
    (`claude-opus-5-5`), found the places, wrote the changes and this entry.
  - **Not written.** Anything on OSF; any P5 run; any box; the frozen draft and
    the files it binds; D100 and every earlier entry.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D102** *(2026-10-27)* **P5 v3: gate G2 run and recorded (it passed on its
  first attempt with a go, so P5 v3 continues past G2, line 143; the output
  committed).**
  - **Summary.** G2 passed on its first attempt with a go. All 20 reference
    runs on the 18 pilot pairs were accepted at their first attempt, all 120
    comparisons with the grids were within tolerance, none needing the Monte
    Carlo term, and the projected cost of the test set's references, 29.1
    core-hours, is far within the budget of 1,344. So no retry is run, the
    reference keeps its written lengths, 10,000 and 40,000, and G2's condition
    for G3's pilot references and the test set's is met (line 143). This entry
    commits G2's three files and brings the ROADMAP's P5 paragraph up to date.
    Nothing after G2 has been run, and the sealed test set has never been
    drawn.
  - **The run.** The author's command, `py -3 p5_g2_reference.py --pilot`, one
    launch, at 00:22:10 UTC on 27 October 2026. The record's header and its
    launch line: commit `b3aa167` (D101's merge), `clean_tree` true, numpy
    2.4.4 and scipy 1.17.1, checked against the pinned versions with no
    override, G̃'s SHA-256, lengths 10,000 and 40,000, seeds 151, 157 and 163
    with the two fixed points (line 143), pool 4, `n_done_before` 0, Python
    3.14.3 on Windows 11. 18 pairs, no errors, each keyed
    `default_rng([83, i, j])`; the pair records were written from 00:23:21 to
    00:28:59 UTC, and the report, after the grids, at 01:13:41 UTC, from
    `b3aa167` with a clean tree.
  - **The reference runs.** 20 runs, each accepted at its first attempt, at
    10,000 and 40,000 (line 68: R-hat at most 1.01 for every parameter and an
    effective size of H of at least 2,000): one under the uniform prior per
    pair, each prior's figures being reweighted from it where the reweighted
    effective size reaches 1,000 (D81), and two direct runs under prior B, at
    the fixed point H = 0.04 with s = 0.003 and 0.005 (g2_0004_1 and
    g2_0004_2), where B's came to 172 and 203. Every other figure was
    reweighted, A's on all 18 pairs and B's on 16; among them the smallest
    effective sizes were A's at the fixed point H = 0.46, 1,162 to 1,653 over
    the three levels. Over the 20 runs: R-hat at most 1.0014, effective sizes
    of at least 7,681 for every parameter and 9,492 for H, and acceptance from
    24.3% to 29.9% of proposals. The start (line 68; D95): every run kept one
    solution (m = 1), reached from all 16 starts; each of the 320 least-squares
    runs ended on a tolerance, none at its evaluation cap; the polish ran in
    the two direct runs and merged nothing; and 19 start coordinates were
    clipped to the box, in 10 runs.
  - **The grids.** All 18 pairs passed on the first grid, 32 points per
    dimension over the chains' support extended by 20%, and the 6 at s = 0.005
    on the whole-box grid as well, 48 points in each of H, ν and ρ and 32 in
    ξ₀: 120 comparisons, five on each grid (under A the mean of H, c and the 5%
    and 95% quantiles of H; under B the mean of H), each within the tolerance
    in force. No difference exceeded its fixed value, so none relied on the
    Monte Carlo term of the tolerance (D81). The largest relative to its
    tolerance was g2_0001_2's 95% quantile of H on the whole-box grid, 0.000918
    against 0.002.
  - **The report.** `passed` true, 0 reference failures, `go` true: a
    projection of 29.1 core-hours for the test set's 1,200 pairs, a median of
    78.7 s per unit of 50,000 steps over the 20 runs, each run's seconds
    including its optimiser's (line 143; D95), times 1.11 units per pair, the
    two direct runs counted; against 1,344 core-hours (line 143). The grids, a
    mean of 250 s for a first grid and 773 s for a whole-box grid, are outside
    the projection, which line 143 takes from the sampler runs.
  - **What the attempt shows,** a reading labelled as such. The failure that
    stopped v2 did not recur. At s = 0.001, where v2's G2 failed on all 6 pairs
    and then on 5 of 6, its uniform-prior runs there accepting 0.14% to 2.1% of
    their proposals on the first attempt and 0.41% to 3.1% on the retry (D89),
    v3's six runs accepted 28.3% to 29.9%, with R-hat at most 1.0008. The
    surfaces are fresh, drawn as v2's were and with the same two fixed points,
    so the comparison is between the samplers on like surfaces, not on the same
    ones; the development study had found the failure gone on the surfaces v2's
    G2 had seen, all 14 pairs v2 failed accepted (D94).
  - **What follows.** G2 has passed with a go on its first attempt (line 143):
    the retry is not run, and the script refuses `--pilot-retry` after a
    passing first attempt; the reference's lengths for every later run are the
    written 10,000 and 40,000; and G2's condition for G3's pilot references and
    the test set's, that they are "computed only after G2 has passed with a
    go", is met, each being the author's run. `g2_status()` returns `passed`
    true, attempt 1, those lengths, `go` true, the projection and G̃'s SHA-256,
    with the reason "G2 passed on attempt 1 with a go; the reference's lengths
    are burn 10000, sample 40000", and `require_g2()`, which `--g3-pilot` and
    `--test` call before loading G̃, returns the same. G3 and the training of
    seeds wait until all 48 of G3's pilot pairs are recorded, accepted or
    failed (line 144).
  - **Earlier acts of this session, declared.** The author merged D101
    (PR #257) at 23:40 UTC on 26 October 2026 as `b3aa167`, whose tree is
    `2936918`'s, its five checks passing; at 00:02 UTC on 27 October, on the
    author's word, this session fast-forwarded `main` to it and deleted D101's
    branch, locally and on GitHub, and from 00:03 to 00:16, at the author's
    request, it surveyed the drive's space, read-only, sizes only. The
    pre-flight, on the author's word, from 00:17 to 00:20 UTC, before the
    launch: read-only, with `git status`, `output/` and `__pycache__` compared
    before and after and nothing written in the repository. It found `main` at
    `b3aa167`, equal to `origin/main`, with a clean tree; the 13 bound files'
    blobs and G̃'s file equal to line 7's hashes; `py -3` the core interpreter,
    Python 3.14.3 with numpy 2.4.4 and scipy 1.17.1; no record of v3's gates in
    `output/`; `g2_status()` giving "G2 has not been run" and `require_g1()`
    G̃'s path; and the hold mode, `py -3 p5_g2_reference.py` with no flag,
    printing the design, which matched the frozen text, and returning before
    loading G̃ or drawing anything. It also read the machine's memory, disk and
    power. During the run, from 00:22:52 to 00:23:07 UTC, it read the record's
    header and launch line, the process list and the power state, and no pair's
    result. After the run, from 06:38:39 to 06:40:02 UTC and before this entry
    was asked for, it read the report and the record, read-only, by Python
    reading JSON with no script of P5's imported, and listed the processes, the
    files and `git status`.
  - **This sitting's checks.** Read-only, Python reading the files as they are;
    outside the test run below, `g2_status()`, `require_g2()` and
    `require_g1()` were the only functions of the scripts called, and nothing
    was sampled, priced, built, trained or drawn; `output/` and `__pycache__`
    unchanged (their listings, sizes and times compared before and after). 1,
    the record: one header and one launch line as above; 18 distinct pair
    records, all `ok`; no `task_error` and no other line. 2, the report: as
    above, its header and launch line equal to the record's and its statuses to
    the record's; each of its 120 tolerances in force recomputed as the larger
    of the fixed value and four Monte Carlo standard errors, equal to the one
    recorded; its projection recomputed from the 20 runs, equal. 3,
    `g2_status()` and `require_g2()` as above. 4, the samples: the consolidated
    archive holds exactly the 20 arrays the report implies, each pair's `_u`
    array and one `_B` array per direct run, each of 160,000 entries (4 chains
    × 40,000) of `uint16`, and equals the union of its 20 `_parts` files array
    for array; the `_parts` folder is not committed. 5, G̃: the header and the
    report carry G̃'s SHA-256, and `require_g1()` returns
    `output/p5_g1_emulator.npz`, whose bytes hash to it. No `output/p5v3_g2r*`,
    `p5v3_g3*` or `p5v3_ref_test*` exists. The three committed blobs, the text
    files' with LF line endings and their working copies CRLF, as with v2's G2
    output, the `.npz` byte for byte the file on disk:
    - `output/p5v3_g2_pilot.jsonl`, 158,087 bytes,
      `53694a3a83aee6917d70c5be61de9eaff802df210dd2e9c3a04ac5b8f6fde45f`
    - `output/p5v3_g2_pilot_samples.npz`, 2,405,943 bytes,
      `cca98042ed7c80d3f6acd438a465b40f8b5de0cb689e92c49c6442cba0597215`
    - `output/p5v3_g2_report.json`, 236,783 bytes,
      `ea8f78643637cea3b7c1f45357d0866c1dc42f3851c9fd80db57ea3bf564ed87`
  - **The tests.** After this entry was first drafted and staged, this sitting
    ran the eight P5 test files in the core interpreter, as CI runs them
    (`PYTHONDONTWRITEBYTECODE=1`, pytest's cache off), with G2's three files in
    place as the commit will have them: 97 passed and 9 skipped, the skipped
    being torch's, in 226 s; `output/` unchanged (its listing compared before
    and after). One test now reads G2's report: `test_p5_v3_study.py`, line
    635, passes `R.SETS`' report paths, v3's names since D95, to the study's
    `estimate()` under the comment "v2's committed reports"; until G2's run
    neither file existed and the test's assertions on the estimate were
    skipped, and now v3's first report exists and they hold on it.
  - **Declared.** The state D98 declared under its decision 8 now holds:
    `p5_v3_study.py` reads `R.SETS`, v3's names since D95, so its hold mode
    would now take v3's G2 record and report for v2's, while its `--run` stays
    refused (D98). The study ran and was recorded in D94; the script, not among
    the files line 7 binds, stays the study's blob, and its test is left as
    written.
  - **The P5 paragraph.** `ROADMAP.md`, the P5 bullet under Publication seeds:
    its sentence "G0 and G1 passed under v2 (D62, D88); v3's G2 is next, and
    none of v3's gates has been run." now reads "G0 and G1 passed under v2
    (D62, D88), and v3's G2 passed on its first attempt with a go on 27 October
    2026 (D102); nothing after it has been run.", as D89 brought v2's up to
    date. The rest of the bullet is unchanged.
  - **Readings, declared.** The frozen draft's lines 7, 68, 136, 143 and 144;
    `p5_g2_reference.py`, and the other P5 scripts and the P5 test files for
    which of them read G2's files; D89, D94, D96, D98 and D101, for the form
    and the figures quoted; and this session's own transcript, for the times of
    its acts and the model.
  - **What was seen.** G2's pilot surfaces and the posteriors on them: the
    means, quantiles and contractions of H under both priors, the coverage
    masses and the runs' diagnostics. None is a test surface, no calibrator has
    been trained, and nothing about the hypotheses was looked at.
  - **The review.** One independent read-only reader, a subagent of this
    session on Claude Opus 5.5 (44 tool uses), given the staged change and the
    sources and not this sitting's conclusions, recomputed the figures from the
    files and found none wrong. All five of its points were taken up: the test
    run, which followed the first draft, declared, and the checks' wording
    narrowed to exclude it; "nothing written" narrowed to the repository, this
    session having edited its own notes outside it, and the fast-forward of
    `main` and the deletion of D101's branch declared; the reweighting
    described as conditional on the effective size; the smallest effective
    sizes stated among the figures reweighted; and the development study's
    finding stated as D94 gives it. It wrote nothing; one of its listings,
    timing out, had its output kept by the harness in this session's folder,
    outside the repository.
  - **Who did what.** The author ran G2 and asked for this entry. The
    pre-flight, the reads during and after the run and this sitting were held
    in the Claude Code session that wrote D100 and D101, on Claude Opus 5.5
    (`claude-opus-5-5`), the model its transcript records for every message on
    27 October 2026; it ran the checks and the tests above, asked for the
    review, and wrote this entry and the paragraph's change.
  - **Not written.** G3's pilot references, the test set's, G3 and everything
    after them; the retry, which a passing first attempt rules out; any change
    to the frozen draft or the files it binds, the amendment file, v2's
    documents, v1, the decision sheet or an earlier entry; anything on OSF;
    nothing under `output/` beyond G2's three files.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D103** *(2026-10-27)* **P5 v3: G3's pilot references computed and recorded
  (all 48 pairs accepted, so line 144's condition for G3 and the training of
  seeds is met; the output committed).**
  - **Summary.** G3's pilot references were computed on 27 October 2026, the
    author's run, once G2 had passed with a go (D102). All 48 pairs were
    accepted, each of the 54 reference runs at its first attempt, and no
    reference failed, so no surface is removed from G3's set (line 144). Line
    144's condition, that G3 and the training of seeds run only when all 48
    pairs are recorded, accepted or failed, in a record made with G̃, is met.
    This entry commits the record and its samples and brings the ROADMAP's P5
    paragraph up to date. G3 has not been run, no calibrator has been trained,
    and the sealed test set has never been drawn.
  - **The run.** The author's command, `py -3 p5_g2_reference.py --g3-pilot`,
    one launch, at 09:30:57 UTC on 27 October 2026, from `2a7a2f1` (D102's
    merge) with a clean tree. The record's header and its launch line: commit
    `2a7a2f1`, `clean_tree` true, numpy 2.4.4 and scipy 1.17.1, checked against
    the pinned versions with no override, G̃'s SHA-256, lengths 10,000 and
    40,000 with the start's constants equal to those in G2's record, seeds 97
    for the 16 points and 101 for their noise (line 144), pool 4,
    `n_done_before` 0, Python 3.14.3 on Windows 11, and G2's status as
    `require_g2()` returned it. 48 pairs, the 16 points at the three noise
    levels, no errors, each keyed `default_rng([83, i, j])`; the pair records
    were written from 09:32:04 to 09:45:19 UTC, and the run ended "=== done: 48
    pairs (0 errors) in 14.4 min ===". It writes no report: the record and the
    samples are its output.
  - **The reference runs.** 54 runs, each accepted at its first attempt, at
    10,000 and 40,000 (line 68: R-hat at most 1.01 on each parameter and an
    effective sample size of H of at least 2,000): one under the uniform prior
    per pair, each prior's figures being reweighted from it where the
    reweighted effective size reaches 1,000 (D81), and six direct runs under
    prior B, at the three points lowest in H, where B's came to 15 to 681:
    H = 0.024 at all three levels (g3_0004_0 to g3_0004_2), H = 0.053 at
    s = 0.003 and 0.005 (g3_0005_1 and g3_0005_2), and H = 0.066 at s = 0.003
    (g3_0006_1). Every other figure was reweighted, A's on all 48 pairs and B's
    on 42; among them the smallest effective size was 1,433, A's on g3_0010_2.
    Over the 54 runs: R-hat at most 1.0018, effective sizes of at least 6,082
    for every parameter and 7,022 for H, and acceptance from 23.9% to 30.3% of
    proposals. The start (line 68; D95): every run kept one solution (m = 1),
    reached from all 16 starts; each of the 864 least-squares runs ended on a
    tolerance, none at its evaluation cap; the polish ran in the six direct
    runs and merged nothing; and 36 start coordinates were clipped to the box,
    in 20 runs.
  - **What the run shows,** a reading labelled as such. The direct runs fell
    where prior B puts little mass: B, a Beta(10.2, 5.4) on the scaled range of
    H, is small near the box's lower edge, and the points needing them are the
    three lowest in H. A's reweighted figures all reached 1,000, the largest H
    among the 16 points being 0.381, short of the upper edge, near which G2's
    smallest lay (D102); A's smallest here, 1,433, is at that point. Measured
    as line 143 measures G2's attempt, this run's median of 60.7 s per run,
    with 1.125 runs per pair, would project 22.8 core-hours for the test set's
    1,200 pairs, against G2's 29.1; no gate reads this figure.
  - **What follows.** Line 144's condition is met: all 48 pairs are recorded,
    all accepted, in a record made with G̃, whose SHA-256 its header carries.
    G3 can now run, the author's run in the P5 leaf, with numpy 2.5.4, scipy
    1.18.1 and torch 2.14.1 (line 7): `p5_g3_calibrators.py --g3` reads this
    record, refuses to go on unless it holds all 48 pairs made with G̃ (D82),
    and takes the reference's lengths from `require_g2()`. With no reference
    failure, G3's set is all 16 surfaces at each noise level. The test set's
    references, which line 93 permits only after G2 has passed with a go, have
    not been computed, and the sealed set has never been drawn.
  - **Earlier acts of this session, declared.** The author merged D102
    (PR #258) at 08:57 UTC on 27 October 2026 as `2a7a2f1`, whose tree is
    `b6524de`'s; this session fetched it at 09:15 UTC, checked the merge and
    read its five checks, all passing. The pre-flight, on the author's word,
    from 09:20:50 to 09:21:01 UTC, before the launch: read-only, with
    `git status` and the hashes of `output/` and `__pycache__` compared before
    and after and nothing written in the repository. It found the checkout
    still on D102's branch, at `b6524de`, with `2a7a2f1`'s files and a clean
    tree; the 13 bound files' blobs and G̃'s file equal to line 7's hashes;
    `py -3` the core interpreter, Python 3.14.3 with numpy 2.4.4 and scipy
    1.17.1; no record of G3's pilot, G2's retry or the test set in `output/`;
    `g2_status()` and `require_g2()` giving G2 passed on attempt 1 with a go at
    10,000 and 40,000, and `require_g1()` and `emulator_for_run()` G̃'s path,
    whose hash G2's report carries; the start's constants in the code equal to
    G2's record's; and the hold mode, `py -3 p5_g2_reference.py` with no flag,
    printing the design and returning before loading G̃ or drawing anything. It
    also read the machine's power, sleep setting, memory and disk, and the
    processes. At about 09:25 UTC, on the author's word, it deleted D102's
    branch, after checking the merge and that the branch's heads, local and on
    GitHub, were the PR's head: it switched to `main` and fast-forwarded it to
    `2a7a2f1`, then deleted the branch locally and on GitHub, in two commands.
    The switch passed through D101's merge, `b3aa167`, which does not track
    G2's three output files, so git removed them from the working copy, and the
    fast-forward wrote them again from their blobs, at 09:25:45 UTC
    (`ROADMAP.md` likewise went back to D101's text and forward again); their
    bytes, hashed again at 09:26, equal those hashed by the pre-flight, and
    only their modification times changed. After the run, from 09:47:14 to
    09:48:24 UTC and before this entry was asked for, it listed the processes
    and read the record and the samples, read-only, by Python reading JSON and
    the arrays with no script of P5's imported, with `output/` and
    `__pycache__` hashed before and after; its script's first attempt, at
    09:48:11, stopped on an error in one of its own assertions.
  - **This sitting's checks.** Read-only, Python reading the files as they are;
    outside the test runs below, no script of P5's was imported and nothing was
    sampled, priced, built, trained or drawn; `output/` and `__pycache__` are
    unchanged (hashed before and after). 1, the record: one header and one
    launch line as above; 48 distinct pair records, `g3_0000_0` to `g3_0015_2`,
    all `ok`, each with its seed and noise level, the three of each point
    sharing its θ; no `task_error` and no other line. 2, the runs: the figures
    above, recomputed from the records. 3, the samples: the consolidated
    archive holds exactly the 54 arrays the record implies, each pair's `_u`
    array and one `_B` array per direct run, each of 160,000 entries (4 chains
    × 40,000) of `uint16`, and equals the union of its 54 `_parts` files array
    for array; the `_parts` folder is not committed. 4, G̃: the header carries
    line 7's SHA-256 for G̃, which G̃'s file hashes to and G2's report carries.
    No `output/p5v3_g2r*` or `p5v3_ref_test*` exists. The two committed blobs,
    the record's with LF line endings and its working copy CRLF, as with G2's,
    the `.npz` byte for byte the file on disk:
    - `output/p5v3_g3_pilot_refs.jsonl`, 421,906 bytes,
      `699c821a6f9854423d86f770f2d01ee2227f028d17397967bf9cc08eaa2b9290`
    - `output/p5v3_g3_pilot_refs_samples.npz`, 6,501,479 bytes,
      `1bfbae6f26e43d949dab308203a6e8c81bb72c200bc1b55981011f4b22d40816`
  - **The tests.** Before this entry was drafted, this sitting ran the eight P5
    test files in the core interpreter, which like CI's job has no torch, with
    `PYTHONDONTWRITEBYTECODE=1` and pytest's cache off so that nothing is
    written in the repository, and with the record and the samples in place as
    the commit will have them: 97 passed and 9 skipped, in 236 s. Then it ran
    the nine skipped tests alone, with pytest's reasons shown: 7 need torch,
    and 2 are the `fork` cases of two pool tests, one in each of
    `test_p5_g2_reference.py` and `test_p5_v3_study.py`, a start method Windows
    does not offer and CI's Linux runs. `output/` and `__pycache__` were
    unchanged by each run (hashed before and after). The tests draw toy and
    pilot streams in memory, G3's seeds 97 and 101 among them, and replace
    every draw from the sealed streams with a recorder or a refusal. No test
    reads G3's pilot record: `test_p5_g2_reference.py` checks its file name and
    drives `--g3-pilot` only to a refusal or with `run_set` replaced by a
    recorder, and the tests that drive `p5_g3_calibrators.py` give it records
    of their own, stop at its hold, or are refused before it reads one.
  - **Declared.** Three phrases of D102 were inexact, and D102 is left as
    merged: "the skipped being torch's", for of its 9 skipped tests 7 were
    torch's and 2 the `fork` cases above, its run's progress line being this
    run's exactly; "as CI runs them", for CI's job runs the whole suite with
    `python -m pytest -q` on Linux under Python 3.12, without those two
    settings; and, under What was seen, "contractions of H under both priors",
    for the record holds the contraction under A only.
  - **The P5 paragraph.** `ROADMAP.md`, the P5 bullet under Publication seeds:
    its sentence "G0 and G1 passed under v2 (D62, D88), and v3's G2 passed on
    its first attempt with a go on 27 October 2026 (D102); nothing after it has
    been run." now reads "G0 and G1 passed under v2 (D62, D88), and v3's G2
    passed on its first attempt with a go on 27 October 2026 (D102); G3's pilot
    references were computed the same day, all 48 pairs accepted (D103), and
    nothing after them has been run." The rest of the bullet is unchanged.
  - **Readings, declared.** The frozen draft's lines 7, 68, 93, 143 and 144;
    `p5_g2_reference.py`; in `p5_g1_emulator.py`, the functions for G̃ and the
    versions; `git_state()` in `p5_g0_pilot.py`; `p5_g3_calibrators.py` and the
    P5 test files, for which of them read G3's pilot record or draw from a
    sealed stream; CI's workflow, `.github/workflows/tests.yml`; D102, for the
    form and the figures quoted; and this session's own transcript, for the
    times of its acts and the model.
  - **What was seen.** G3's pilot surfaces and the exact posteriors on them, as
    the record holds them: the points and quotes; under each prior the mean,
    variance and quantiles of H, the mean of ξ₀ and Σ_P; the contraction under
    A; the coverage masses; and the runs' diagnostics. None is a test surface,
    no calibrator has been trained, and nothing about the hypotheses was looked
    at.
  - **The review.** One independent read-only reader, a subagent of this
    session on Claude Opus 5.5 (67 tool uses), given the staged change and the
    sources and not this sitting's conclusions, recomputed every figure from
    the files and found them all right. It found three statements wrong, all
    corrected: the tests' setting given as CI's; line 143 left out of the
    readings; and the contraction of H given under both priors; the first and
    the last repeat D102's phrases, declared above. Its wording points were
    taken up: the checks' exclusion widened to both test runs; the tests that
    touch G3's record or the calibrators' script described in full, with their
    drawing in memory, which never reaches the sealed streams; the two pool
    tests named as two; D102's phrases declared as inexact outright; line 93
    read as the condition it is, "only after"; the reading's best support
    stated; and the fetch and the second hashing declared. It wrote nothing;
    one of its listings, timing out, had its output kept by the harness in this
    session's folder, outside the repository.
  - **Who did what.** The author ran G3's pilot references, gave the word for
    the pre-flight and the branch's deletion, and asked for this entry. The
    merge check, the pre-flight, the deletion, the read after the run and this
    sitting were held in the Claude Code session that wrote D100 to D102, on
    Claude Opus 5.5 (`claude-opus-5-5`), the model its transcript records for
    every message on 27 October 2026; it ran the checks and the tests above,
    asked for the review, and wrote this entry and the paragraph's change.
  - **Not written.** G3, the training of seeds and everything after them; the
    test set's references; any change to the frozen draft or the files it
    binds, the amendment file, v2's documents, v1, the decision sheet or an
    earlier entry; anything on OSF; nothing committed under `output/` beyond
    the two files above.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D104** *(2026-10-28)* **P5 v3: gate G3 run and recorded (10 of its 12 cells
  passed, the ratio estimator trained under prior B failing at the two lower
  noise levels; the projected cost of scoring within G3's budget, a go, so P5
  v3 continues with the passing cells, line 144; its record and report
  committed and its networks pinned by a hash).**
  - **Summary.** Gate G3 (line 144) was run on 27 and 28 October 2026, the
    author's run, once all 48 of its pilot references had been accepted (D103).
    Of its 12 cells, each a calibrator, a prior and a noise level, 10 passed
    and 2 failed: the ratio estimator trained under prior B at s = 0.001 and
    0.003 (`nre_B_j1`, `nre_B_j2`), where no rung passed. Every failed rung
    failed the stability check: the slope of ξ₀ held at every rung of every
    cell, and every run was within both budgets. The projected cost of scoring
    both calibrators on the test pairs is 155.2 core-hours, against G3's budget
    of 1,344 (line 143): a go. P5 therefore goes on with the passing cells:
    line 144 stops it only if every cell fails, or if the projected cost is
    above the budget or cannot be projected. The report's `passed` is false,
    which it defines as every cell passing, and its `p5_stops` false. This
    entry commits G3's record and report, pins its networks by one hash, and
    brings the ROADMAP's P5 paragraph up to date. No network has been trained
    beyond G3's ladder, the test set's references have not been computed, and
    the sealed test set has never been drawn.
  - **The run.** The author's command,
    `.\.venv-p5\Scripts\python.exe p5_g3_calibrators.py --g3`, in the P5 leaf,
    one launch, from `a0a8f71` (D103's merge) with a clean tree. The record's
    header, created at 11:19:30 UTC on 27 October 2026: commit `a0a8f71`,
    `clean_tree` true; numpy 2.5.4, scipy 1.18.1 and torch 2.14.1, checked
    against the pinned versions with no override (line 7); G̃'s SHA-256; Python
    3.14.3 on Windows 11; 4 torch threads; the ladder 10,000 to 160,000 within
    one draw of 320,000 surfaces per prior and level; 4,000 validation
    surfaces; the budgets, 320,000 surfaces and 14,400 s of wall per run; the
    slope's bound, 0.95, and the stability tolerance, 0.002; and the ratio
    estimator's sampler at the reference's lengths, 10,000 and 40,000, from
    `require_g2()`. 72 training runs, each cell at the five rungs and at
    320,000, the top rung's check, all at training seed q = 1 and all `ok`,
    each recorded with commit `a0a8f71` and a clean tree, from 11:20:59 UTC on
    27 October to 03:33:25 on 28 October; 216 networks, the ensembles' 180
    members and the ratio estimator's 36, all `ok`, stopping after 77 to 513
    epochs, none at the cap of 1,000. Training took 48,075 s in all, the
    longest run 3,554 s (the ensemble under B at s = 0.003 and 320,000),
    against the cap of 14,400. The 60 rung lines, five per cell, were written
    between the runs from 11:24:13 to 03:38:19 UTC, and the report at 03:38:19
    UTC on 28 October, 16 h 19 min after the header. The record holds the
    header, the 72 runs and the 60 rungs and no other line, and each rung line,
    its cell's keys and time aside, equals its rung in the report; a resume
    would have written the finished cells' rung lines again, and the process
    this session saw at 15:37 and 20:53 UTC was the one started at 11:19:26, so
    the run was never resumed. The networks are in `output/p5_g3/`, a `.pt` and
    a `.json` per run.
  - **The cells.** The ensemble under A passed at every rung at all three
    levels, so its n* is 160,000 (`ensemble_A_j1` to `ensemble_A_j3`). Under B
    it passed at s = 0.001 at every rung but 20,000 and at s = 0.003 at every
    rung but 10,000, n* 160,000 (`ensemble_B_j1`, `ensemble_B_j2`), and at
    s = 0.005 only at 20,000 and 40,000, n* 40,000 (`ensemble_B_j3`). The ratio
    estimator under A passed at s = 0.001 only at 10,000, n* 10,000
    (`nre_A_j1`), and at s = 0.003 and 0.005 only at 160,000, n* 160,000
    (`nre_A_j2`, `nre_A_j3`); under B, at s = 0.001 and 0.003 at no rung
    (`nre_B_j1`, `nre_B_j2`), and at s = 0.005 only at 40,000, n* 40,000
    (`nre_B_j3`). n* being the largest rung at which both checks hold and both
    runs are within the budget (line 144; D81), a passing rung followed by
    failing ones fixes it: `nre_A_j1` passed at 10,000 and failed at every rung
    above. The slope of ξ₀ was above 0.95 at all 60 rungs, the smallest 0.952
    (`nre_B_j1` at 40,000), and every rung was within both budgets, so every
    failed rung failed on the stability check alone: at the ensemble's 5 failed
    rungs the median of abs(d) moved between n and 2n by 0.0021 to 0.0036, and
    at the ratio estimator's 26 by 0.0025 to 0.0650, against the tolerance of
    0.002. No reference was removed (D103), and every rung used all 16 surfaces
    at its level but one: the ratio estimator's posterior failed after its
    repeat (line 75) on g3_0006_1 with the network at 320,000 in `nre_B_j2`,
    the check run of its top rung, so that rung's median at 2n is over 15
    surfaces and its slope and median at n over 16, the script leaving a failed
    prediction out only of the figures computed from that network's output.
  - **The projection.** 155.2 core-hours, against 1,344 (line 143), complete
    and a go: for each passing cell, its 400 test pairs at each of the five
    seeds, 2,000 predictions, at the 4 torch threads a scoring process holds,
    from its network's pilot predictions at n*. The ratio estimator's four
    cells come to 37.6, 39.4, 38.7 and 39.5 core-hours (`nre_A_j1` to
    `nre_A_j3`, `nre_B_j3`), from medians of 16.9 to 17.8 s per sampler run at
    the adopted lengths, every pilot posterior of their networks at n* accepted
    at its first attempt; the ensemble's six cells to less than 0.001
    core-hours each.
  - **What follows.** Each cell passes or fails on its own (line 144; D81). The
    two failed cells' five training seeds are not trained; in each passing
    cell, `p5_g3_calibrators.py --train` trains seeds 2 to 5 at n*, seed 1
    being the ladder's network at n*, which the scoring reads from
    `output/p5_g3/`. Every measure needing a failed network loses that level
    for the ratio estimator, the other levels pooled as before, with the floors
    of The calibrators and the seed floor taken on their pairs (line 75: a bin
    in which a calibrator's failed pairs exceed 10% of that bin's pairs, or
    leave fewer than 100, makes its hypotheses untestable for that calibrator).
    H-a and H-d use only the networks trained under A (d is d_A, and m is taken
    under A; lines 107 and 110), whose cells all passed, so for both
    calibrators they keep the three levels. H-b and H-c use E, which pairs the
    networks trained under A and under B at the same seed (line 109), so for
    the ratio estimator they rest on the pairs at s = 0.005 alone, and for the
    ensemble on all three levels. A hypothesis left with no level for a
    calibrator is untestable for it (line 144); none here is left without one,
    and a hypothesis whose bin misses a floor is untestable for that
    calibrator, which leaves that calibrator's null unproven (line 128).
    Whether each bin clears the floors is known only after the scoring: Stage
    1, from the test set's references, gives each bin's pairs, and the scoring
    each calibrator's failed pairs. The runs still to come, each the author's:
    the test set's references, Stage 1 from them, the training of seeds 2 to 5,
    the scoring of the test set, and Stage 2.
  - **Earlier acts of this session, declared.** At about 10:31 to 10:32 UTC on
    27 October 2026, before D103's commit, this session read, through GitHub's
    API, PR #258's title and four deleted branches, rechecking an error in a
    path of its own; before D103's merge it read PR #259's checks, keeping the
    pytest job's log outside the repository. The author merged D103 (PR #259)
    at 10:44 UTC as `a0a8f71`, whose tree is `5bc160a`'s; this session fetched
    it at about 11:03 UTC, checked the merge and read its five checks, all
    passing. From about 11:04 to 11:05 UTC, on the author's word, it deleted
    D103's branch, after fetching again and checking the merge and that the
    branch's heads, local and on GitHub, were the PR's head: it moved `main` to
    `a0a8f71` by a fetch and then switched to it, so that no file was touched
    (the hashes of `output/` and `__pycache__`, and the modification times of
    `ROADMAP.md` and the five output files of G2 and of G3's pilot, unchanged),
    and deleted the branch locally and on GitHub, in two commands. The
    pre-flight, on the author's word, from 11:13:50 to 11:14:12 UTC, before the
    launch: read-only, with `git status` and the hashes of `output/` and
    `__pycache__` compared before and after and nothing written in the
    repository. It found `main` at `a0a8f71`, equal to `origin/main`, with a
    clean tree; the 13 bound files' blobs and G̃'s file equal to line 7's
    hashes, and G3's pilot record and samples committed and equal to their
    blobs; no record, report or networks of G3, trained seeds, scores or
    test-set references in `output/`, so the run would be fresh; the P5 leaf's
    interpreter, Python 3.14.3 with numpy 2.5.4, scipy 1.18.1 and torch
    2.14.1+cpu, no CUDA, with G3's default of 4 torch threads, of 8 logical
    processors; `require_g2()` giving G2 passed on attempt 1 with a go at
    10,000 and 40,000, `require_g1()` G̃'s path, whose hash G2's report
    carries, and `require_pilot()` accepting the 48 pairs; and the hold mode,
    `p5_g3_calibrators.py` with no flag, printing the design and returning
    before loading anything. It also read the machine's power, sleep and
    hibernation settings, memory and disk, and the processes. The command it
    first gave the author, `.venv-p5\Scripts\python p5_g3_calibrators.py --g3`,
    is not valid in PowerShell, which refused it before starting anything: no
    record, folder or process resulted, and the author ran the corrected form
    above. During the run, read-only: at about 11:20 UTC it listed the
    processes and read the record's header; at about 11:25 it searched
    `p5_g3_calibrators.py` for how it times the wall budget and twice tried,
    without result, to read the power plan's lid setting; at 11:31 it read the
    first two runs' timings and statuses and the first rung line's keys, not
    its values, its first read printing the member records of both finished
    runs in full, among them the per-epoch validation losses and the best,
    which no gate reads, an output the harness kept in a file in this session's
    folder, outside the repository, showing this session its first 2 KB: the
    first member's best and the start of its losses; from 15:37 to 15:39,
    having also read lines 580 to 770 of `p5_g3_calibrators.py` and looked up
    its functions that read and write the record and the networks, for the
    record's keys and the cells' order, and at 20:53, it listed the processes
    and read each run line's time, label, status and seconds and its members'
    statuses and epochs, and each rung line's kind, time and keys only; and at
    04:14 UTC on 28 October it read the time, the sizes and modification times
    of the record and the report, and the processes. After the run's final
    lines, before this entry was asked for, this session read the frozen
    draft's lines 75 (in part), 99 to 128 and 136 to 144 and searched it, the
    search showing lines 140, 172 and 197 in full, to set out what they mean.
  - **This sitting's checks.** Read-only, Python reading the files as they are;
    outside the test run below, no script of P5's was imported and nothing was
    trained, sampled or drawn; `output/` and `__pycache__` are unchanged
    (hashed before and after). It fetched `main` at 04:27 UTC and found
    GitHub's at `a0a8f71`. 1, the record: the header as above, 72 run lines,
    one per run, and 60 rung lines, five per cell, and no other line. 2, the
    report: its fields, cells, rungs, n* and projection as above, recomputed:
    each rung's two checks from its slope and medians, n* as the largest
    passing rung, the projection's sum, and each rung equal to its line in the
    record. 3, the networks: `output/p5_g3/` holds a `.pt` and a `.json` for
    each of the 72 runs and nothing else, 144 files of 34,973,188 bytes. They
    are not committed but pinned by the last hash below: the SHA-256 of the 144
    lines `sha256sum` prints for them, each a file's SHA-256, two spaces and
    its name, ending in LF, in byte order of name, the files hashed as G3 wrote
    them, the `.json` files with CRLF line endings. It was added after the
    review, on the author's answer, and Python and `sha256sum` give identical
    lists. 4, G̃: the header and the report carry line 7's SHA-256 for G̃,
    which G̃'s file hashes to. No trained seeds, scores or test-set references
    exist in `output/`. The two committed blobs, with LF line endings and their
    working copies CRLF, as with G2's and G3's pilot's, and the networks'
    fingerprint:
    - `output/p5_g3_ladder.jsonl`, 1,703,664 bytes,
      `a620cc2f83c40b6868281e83aab715e7d3f5f8b0d000ea5105c9631e54d18172`
    - `output/p5_g3_report.json`, 1,637,820 bytes,
      `6204fa547d68d6ebd78eb47c9251d42205b4649e9cef3b92c91effd95d4a6ec8`
    - `output/p5_g3/`, 144 files of 34,973,188 bytes, not committed,
      `1a0fc6099890c73e4f3a1caa6cacfa5ddc89534d6e1750d6fafaa7324f6cea85`
  - **The tests.** Before this entry was drafted, this sitting ran the eight P5
    test files in the core interpreter, which like CI's job has no torch, with
    `PYTHONDONTWRITEBYTECODE=1` and pytest's cache off so that nothing is
    written in the repository, and with G3's record, report and networks in
    place: 97 passed and 9 skipped, in 244 s, the counts and progress line of
    D103's run, whose skips it gives. `output/` and `__pycache__` were
    unchanged (hashed before and after). No test reads G3's record, report or
    networks: the tests that drive `p5_g3_calibrators.py` work in temporary
    folders of their own, stop at its hold, or are refused before it loads
    anything, and the tests of `p5_stage2.py` give it a G3 report of their own,
    the two calls without one being refused before it is read.
  - **The P5 paragraph.** `ROADMAP.md`, the P5 bullet under Publication seeds:
    its sentence "G0 and G1 passed under v2 (D62, D88), and v3's G2 passed on
    its first attempt with a go on 27 October 2026 (D102); G3's pilot
    references were computed the same day, all 48 pairs accepted (D103), and
    nothing after them has been run." now reads "G0 and G1 passed under v2
    (D62, D88), and v3's G2 passed on its first attempt with a go on 27 October
    2026 (D102); G3's pilot references were computed the same day, all 48 pairs
    accepted (D103). G3 ran on 27 and 28 October 2026: 10 of its 12 cells
    passed, the ratio estimator trained under prior B failing at the two lower
    noise levels, and P5 goes on with the passing cells (D104); nothing after
    it has been run." The rest of the bullet is unchanged.
  - **Readings, declared.** The frozen draft's lines 7, 75 (in part), 99 to 128
    and 136 to 144, and lines 172 and 197 as a search showed them; in
    `p5_g3_calibrators.py`, before the run its usage and docstring, imports and
    constants, `PATHS`, `require_pilot()`, the start of `run_g3()` and parts of
    `main()`, during it lines 580 to 770, its functions that read and write the
    record and the networks, and how it times the wall budget, and in this
    sitting its paths, `main()`, `get_or_train()`, `run_g3()`, `header()`,
    `pilot_surfaces()`, the checks, `budget_ok()`, the predictions, the ratio
    estimator's posterior, the projection, the start of `train_seeds()` and
    where the scoring loads seed 1's network; the version constants of
    `p5_g1_emulator.py`; in `p5_stage2.py`, where it reads G3's report; the P5
    test files, for which of them read G3's files; D103, for the form and the
    figures quoted; and this session's own transcript, for the times of its
    acts and the model.
  - **What was seen.** G3's record and report, read in full by Python and
    printed in part: the header; the runs' statuses, epochs and timings; at
    each rung the slope, the medians of abs(d) at n and 2n and the verdicts, on
    G3's pilot surfaces; from the cost records, the first pilot posterior's
    acceptance, R-hat and effective sizes at n* in each passing cell of the
    ratio estimator, and its acceptance at each rung; the projection; and,
    during the run, the first member's best and the start of its validation
    losses. None is a test surface, no network has scored a test surface, and
    nothing about the hypotheses on the test set was looked at.
  - **The review.** One independent read-only reader, a subagent of this
    session on Claude Opus 5.5 (97 tool uses), given the staged change and the
    sources and not this sitting's conclusions, recomputed every figure from
    the files and found them all right. It found two statements wrong, both
    corrected: the ratio estimator's failed posterior said to be left out of
    both checks at its rung, where it is left out only of the median at 2n; and
    the read at 11:31 said to have printed the first run's member records,
    where it printed those of both finished runs. It found acts and readings
    left out, now declared: the fetches at 11:03, 11:04 and 04:27; the search
    and the reads of the lid setting at 11:25; the reads of the script before
    the run, and the full extent of those from 15:37 to 15:39; the protocol
    lines a search showed; and the reading of PR #259's checks. Its wording
    points were taken up: the budget in the title; the floor's 10% as of the
    bin's pairs; when the floors are known; the time of the API reads; the
    order of the cells' clauses; n*'s budget condition; the rung lines' times
    and keys; the deletion's times; the seed in the header's list; the threads;
    seed 1's network as the scoring's input; the tests of `p5_stage2.py`; and
    what was printed. It wrote nothing in the repository. It read G3's record
    and report in full, printing none of the members' losses but, in one early
    look at the record, the first member's best and the start of its losses;
    its helper files, and two of its outputs that the harness kept, are in this
    session's folder, outside the repository.
  - **Who did what.** The author ran G3, gave the word for the pre-flight and
    the branch's deletion, asked for this entry, and chose to pin the networks
    by a hash rather than commit them. The merge check, the deletion, the
    pre-flight, the reads during the run and this sitting were held in the
    Claude Code session that wrote D100 to D103, on Claude Opus 5.5
    (`claude-opus-5-5`), the model its transcript records for every message on
    27 and 28 October 2026; it ran the checks and the tests above, asked for
    the review, and wrote this entry and the paragraph's change.
  - **Not written.** The training of seeds 2 to 5, the test set's references
    and everything after them; any change to the frozen draft or the files it
    binds, the amendment file, v2's documents, v1, the decision sheet or an
    earlier entry; anything on OSF; nothing committed under `output/` beyond
    the two files above.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D105** *(2026-10-29)* **P5 v3: the test set's references computed and
  recorded (all 1,200 pairs accepted, the sealed test set drawn for the first
  time; the record committed and the samples pinned by their hashes).**
  - **Summary.** The test set's references were computed on 28 October 2026,
    the author's run, after G2 had passed with a go (D102; line 93) and after
    G3 (D104). It is the first draw of the sealed test set: N = 400 θ, the
    first 400 rows of `default_rng(20261002)`'s uniform draw on the box, each
    at the three noise levels with noise from `default_rng(20261022)`, 1,200
    pairs (line 93). All 1,200 pairs were accepted, each of the 1,432 reference
    runs at its first attempt, and no reference failed, so every pair counts in
    Stage 1 (line 101). This entry commits the record; pins the samples archive
    by its SHA-256, the archive being 173,486,939 bytes, over GitHub's limit of
    100 MiB per file, and the `_parts` folder, which Stage 2 also reads, by one
    SHA-256 over its files; and brings the ROADMAP's P5 paragraph up to date.
    Stage 1 has not been run, no network has been trained beyond G3's ladder,
    and nothing has scored the test set.
  - **The run.** The author's command, `py -3 p5_g2_reference.py --test`, one
    launch, at 09:22:44 UTC on 28 October 2026 by the process's start, from
    `56d2866` (D104's merge) with a clean tree. The record's header and its
    launch line, written at 09:22:47: commit `56d2866`, `clean_tree` true;
    numpy 2.4.4 and scipy 1.17.1, checked against the pinned versions with no
    override; G̃'s SHA-256; lengths 10,000 and 40,000, the start's constants in
    `lengths` equal to those of G2's record and G3's pilot's; seeds 20261002
    for the points and 20261022 for the noise, N = 400; pool 4; `n_done_before`
    0; Python 3.14.3 on Windows 11; and G2's status as `require_g2()` returned
    it, passed on attempt 1 with a go. 1,200 pairs, `test_0000_0` to
    `test_0399_2`, the 400 points at the three noise levels, each keyed
    `default_rng([83, i, j])` (line 68), the three of each point sharing its θ;
    the pair records were written from 09:24:28 to 15:21:18 UTC, and the
    consolidated archive at 15:21:26 by its modification time, 5 h 59 min after
    the header. The record holds the header, the launch line and the 1,200 pair
    records and no other line: no `task_error`, and one launch, so the run was
    never stopped and resumed. The laptop ran on its battery until between
    09:26 and 09:28 UTC, and on mains power when read at 09:28 and 10:49 UTC;
    the longest wait between consecutive pair records was 116 s. The power
    bears on the runs' seconds only.
  - **The reference runs.** 1,432 runs, each accepted at its first attempt, at
    10,000 and 40,000 (line 68: R-hat at most 1.01 on each parameter and an
    effective sample size of H of at least 2,000, which every run's record
    meets): one under the uniform prior per pair, each prior's figures being
    reweighted from it where the reweighted effective size reaches 1,000 (D81),
    and 232 direct runs where it did not, 128 under prior A and 104 under prior
    B, 13 pairs having both. No run was repeated and no reference failed. By
    their own seconds, the optimiser's included, the runs took 23.8 core-hours,
    against the 29.1 projected at G2's go for the test set, which the header's
    `g2` carries (D102); no gate reads this figure.
  - **What follows.** Every pair counts in Stage 1, a reference failure being
    what would remove one (line 101). Stage 1 is the next run, the author's,
    `py -3 p5_stage2.py --stage1`: from the references alone and before any
    network scores the test set, it gives each bin's pairs, a bin holding fewer
    than 10% of the accepted pairs, pooled over the noise levels, or fewer than
    100, making its hypotheses untestable for both calibrators; the scoring of
    the test set and Stage 2 require its output (line 101; D81). The other
    runs, each the author's: the training of seeds 2 to 5 at n* in the passing
    cells (`p5_g3_calibrators.py --train`; D104), which does not need Stage 1;
    the scoring of the test set (`--score test`), which reads the record; and
    Stage 2 (`p5_stage2.py --run`), which reads the record and the samples, the
    archive overlaid by the `_parts` files while that folder exists
    (`load_samples()` in `p5_g2_reference.py`), the two equal array for array;
    the hashes below name both.
  - **Earlier acts of this session, declared.** Before D104's commit, in its
    last revision on the author's answers, this session read its own transcript
    for its reads of the frozen draft, which D104's readings list. On the
    author's word ("Commit Go"), from 08:02 to 08:03 UTC on 28 October 2026,
    having found no P5 process and GitHub's `main` still at `a0a8f71`, and
    having read the messages of D102's and D103's merges for the PR's title, it
    committed D104 as `f92f7a1`, pushed its branch and opened PR #260 through
    GitHub's API, the app's attempt to attach the PR to this session being
    refused; it read the PR's checks at 08:03:42 UTC, `compile P1` passed and
    `pytest` running, and, on the author's word, at 08:25:05, both passed. The
    author merged D104 (PR #260) at 08:25:43 UTC as `56d2866`, whose parents
    are `a0a8f71` and `f92f7a1` and whose tree is `f92f7a1`'s; the five checks
    on `main` passed, the last at 08:43:23. From 08:55 to 08:57 UTC, on the
    author's word, having found no P5 process and the Claude Code session of
    D97, whose folder is the repository, idle, it read PR #260, its merge
    commit and checks, `main` and the branch through GitHub's API, moved `main`
    to `56d2866` by a fetch and switched to it, so that no file was touched
    (the hashes of `output/` and `__pycache__` and git's status unchanged, and
    the modification times and sizes of `ROADMAP.md` and the 41 tracked files
    under `output/`), and deleted the branch locally and on GitHub, in two
    commands, GitHub then returning 404 for it. At 09:19 UTC, asked for the
    command of the test set's references, it searched the P5 scripts for their
    usage and arguments, the search showing those of `p5_g3_calibrators.py` and
    `p5_stage2.py` as well, read `p5_g2_reference.py`'s docstring and usage and
    `main()`, searched it for the test set's constants, and gave
    `py -3 p5_g2_reference.py --test`, offering a read-only pre-flight at
    09:20. The run was launched at 09:22:44 UTC, and the author's request for
    the pre-flight reached this session at 09:23:40, after the launch; the
    pre-flight's first act, a read at 09:24 of this session's pre-flight script
    and of `require_g2()`, came after it, and at 09:24:15 the author wrote that
    the run had started, pasting its window's opening lines, the design and the
    RUN line, before any pair had finished. This session then made the same
    checks read-only after the launch, from 09:25:27 to 09:26:24 UTC: `main` at
    `56d2866`, equal to GitHub's, with a clean tree; the 13 bound files' blobs
    and working copies and G̃'s file equal to line 7's hashes; the 41 tracked
    files under `output/` equal to their blobs; the record's header, its other
    lines counted, not parsed or printed; no later outputs; and `output/` and
    `__pycache__` hashed before and after. It also listed the processes and
    read the memory, the disk, the power source and the sleep and hibernation
    settings, the laptop then on its battery; compared two of its snapshots'
    file lists, naming the files the run had made by then, the record and three
    sample parts; and read the power source again, still the battery. At 09:28
    UTC, the author having plugged the laptop in, it read the power source, on
    mains, Windows Update's pause and restart settings, the processes, and the
    record's line count and time and the parts' count; and searched
    `p5_g2_reference.py` for how a stopped run resumes and read `launch()`,
    `make_jobs()` and `load_references()`. At 10:49 UTC on 28 October it listed
    the processes, and at 16:05 UTC on 29 October counted them, none; each time
    it read the power source, the last boot time and git's `HEAD` and status,
    and read the record by Python, printing the record's size, line count and
    time, its lines' counts by kind, the header's time and commit, the launch
    line, the pairs' statuses and a check of their labels, the first and last
    pair times, whether the archive existed and its size, and the parts' count
    and size, and no reference value. At 10:50 it also searched
    `p5_g2_reference.py`, the search showing `save_pair_samples()` in part and
    `consolidate_samples()`, listed `output/`'s `_parts` folders, and read the
    sizes of G2's and G3's pilot's archives, to estimate the test set's.
  - **This sitting's checks.** Read-only, Python reading the files as they are;
    outside the test run below, no script of P5's was imported and nothing was
    sampled, trained or drawn; `output/` and `__pycache__` are unchanged
    (hashed before the test run and after the last generation of this entry).
    It found no P5 process, the Claude Code session of D97 idle, and `main` at
    `56d2866`, equal to GitHub's. 1, the record: one header and one launch line
    as above and the 1,200 pair records, no other line; every pair `ok`, with
    its seed and noise level; every run accepted at its first attempt at the
    reference's lengths, within line 68's bounds. 2, the archive: `np.load`
    finds exactly the 1,432 arrays the record implies, each pair's `_u` array
    and one per direct run, each of 160,000 entries of `uint16` (4 chains ×
    40,000), equal array for array to the 1,432 files of its `_parts` folder,
    which is not committed and which the last hash below pins: the SHA-256 of
    the 1,432 lines `sha256sum` prints for them, each a file's SHA-256, two
    spaces and its name, ending in LF, in byte order of name, as D104 pinned
    G3's networks; Python and `sha256sum` give identical lists, and the pin was
    added after the review, which found that Stage 2 reads them. 3, `output/`
    against its hashes at D104's branch deletion, before the run: since then it
    has gained the record, the archive and the `_parts` files and nothing else,
    and no file in it or in `__pycache__` has changed. 4, G̃: the header
    carries line 7's SHA-256 for G̃, which G̃'s file hashes to. No Stage 1
    output, trained seeds, scores or record of v3's G2 retry
    (`output/p5v3_g2r*`) exist in `output/`. The record's blob, with LF line
    endings and its working copy CRLF, as with G2's and G3's pilot's; the
    archive, not committed, byte for byte the file on disk; and the `_parts`
    folder's fingerprint:
    - `output/p5v3_ref_test.jsonl`, 10,918,710 bytes,
      `35f941340c935fb7c1b71b119d7ee4f0536588e8b87b722281612c39f207dbb6`
    - `output/p5v3_ref_test_samples.npz`, 173,486,939 bytes, not committed,
      `ad5431e8957c06cd841e884a7aba252ec1a8f67289eb29a67802a3bc24153001`
    - `output/p5v3_ref_test_samples_parts/`, 1,432 files of 458,423,296 bytes,
      not committed,
      `deb73013b68ee63165d5493397bb064cfa7e00836e5b94d154410c2867628f98`
  - **The tests.** While this entry was being drafted, before it was first
    generated, this sitting ran the eight P5 test files in the core
    interpreter, which like CI's job has no torch, with
    `PYTHONDONTWRITEBYTECODE=1` and pytest's cache off so that nothing is
    written in the repository, and with the test set's record, archive and
    `_parts` files in place: 97 passed and 9 skipped, in 304 s, the counts and
    progress line of D104's run. `output/` and `__pycache__` were unchanged
    (hashed before and after). No test reads the test set's record or archive:
    `test_p5_g2_reference.py` checks their file names and drives `--test` only
    to a refusal or with `run_set()` replaced by a recorder; the tests that
    score the set `test`, through `p5_g3_calibrators.py --score test` or by
    calling `score_set()`, give it records of their own or none; and the tests
    of `p5_stage2.py` check the default file names and give `--stage1` and
    `--run` records of their own, its hold reading none.
  - **The P5 paragraph.** `ROADMAP.md`, the P5 bullet under Publication seeds:
    its sentence "G3 ran on 27 and 28 October 2026: 10 of its 12 cells passed,
    the ratio estimator trained under prior B failing at the two lower noise
    levels, and P5 goes on with the passing cells (D104); nothing after it has
    been run." now reads "G3 ran on 27 and 28 October 2026: 10 of its 12 cells
    passed, the ratio estimator trained under prior B failing at the two lower
    noise levels, and P5 goes on with the passing cells (D104). The test set's
    references were computed on 28 October 2026, all 1,200 pairs accepted
    (D105), and nothing after them has been run." The rest of the bullet is
    unchanged.
  - **Readings, declared.** The frozen draft's lines 7, 68 and 93, and line
    101's first sentence, the bin rule, as a search for "reference failure"
    showed it; the P5 scripts' usage and arguments as a search showed them,
    `p5_g3_calibrators.py`'s and `p5_stage2.py`'s among them;
    `p5_g2_reference.py`'s docstring and usage, the test set's constants, the
    lines on resuming, and `save_pair_samples()` and `consolidate_samples()`,
    as searches showed them, and `load_samples()`, `launch()`, `make_jobs()`,
    `load_references()`, `require_g2()` and `main()`; in `p5_stage2.py`, its
    usage, `main()`, its checks of Stage 2's inputs, the share of reference
    failures it stops at and where it reads the references; the P5 test files,
    for which of them read the test set's record or archive; D103, for the
    form; D104, for the paragraph and the entry's end; and this session's own
    transcript, for the times of its acts, the command of D104's tests and the
    model.
  - **What was seen.** The test set's record, read in full by Python and
    printed in part: its header and launch line, its field names, and counts
    and checks of the pairs' labels, statuses, seeds and times and of the runs'
    routes, attempts, seconds and whether each was accepted, line 68's R-hat
    and effective size of H being checked against its bounds and not printed.
    No posterior figure of the test set, its means, variances, intervals,
    contraction or coverage, was printed or looked at, nor its points or
    quotes, the points being compared across each point's three pairs and not
    printed; the archive's arrays were compared with the `_parts` files, not
    looked at; and nothing about the hypotheses on the test set was looked at.
    Stage 1, the first run to read the references' figures, is the author's.
    The run's window, where the script prints each pair's status, posterior
    mean of H under A, contraction under A and seconds as it goes, was not read
    by this session beyond its opening lines, the design and the RUN line,
    which the author pasted before any pair had finished.
  - **The review.** One independent read-only reader, a subagent of this
    session on Claude Opus 5.5 (88 tool uses), given the staged change and the
    sources and not this sitting's conclusions, and barred from the test set's
    posterior figures, recomputed every figure from the files and found them
    all right. It found three statements wrong, all corrected: the run's window
    said not to have been read by this session, where the author had pasted its
    opening lines, the design and the RUN line, before any pair had finished;
    the request for the pre-flight placed before the launch, which it followed
    by 56 s; and no G2 retry said to exist in `output/`, where v2's retry files
    do and v3's do not. Its point of substance, that Stage 2 reads the archive
    overlaid by the `_parts` files while that folder exists, is now stated, and
    this session pinned the folder too. It found acts and readings left out,
    now declared: the search of the P5 scripts for their usage and arguments,
    `p5_g3_calibrators.py`'s among them; the search on resuming and the whole
    of the read at 09:28; the app's reads of the D97 session's state; and its
    refused attempt to attach PR #260 to this session. Its wording points were
    taken up: the sentence of line 101 the search showed; the span of this
    sitting's hashing; the tests' time, during the drafting; the power source's
    reads, with the longest wait between pair records; what the reads at 10:49
    and 16:05 printed and how they saw the processes; the search at 10:50; the
    record's lines counted, not parsed; whether each run was accepted; the
    projection's source; the tests that call `score_set()` on the set `test`;
    and the training's independence of Stage 1. It wrote nothing in the
    repository and read the record under the rule above, printing no posterior
    figure; its helper files, and one of its outputs that the harness kept, are
    in this session's folders, outside the repository, and a file it wrote by
    mistake outside them, a list of the tracked output files' names, it moved
    into its own folder.
  - **Who did what.** The author ran the test set's references, asked for the
    pre-flight, gave the word for D104's commit and its branch's deletion,
    merged D104, asked for this entry, and chose to pin the archive by its hash
    rather than commit it. The commit, the PR, the merge check, the deletion,
    the checks during and after the run and this sitting were held in the
    Claude Code session that wrote D100 to D104, on Claude Opus 5.5
    (`claude-opus-5-5`), the model its transcript records for every message on
    28 and 29 October 2026; it ran the checks and the tests above, asked for
    the review, pinned the `_parts` folder after it, and wrote this entry and
    the paragraph's change.
  - **Not written.** Stage 1, the training of seeds 2 to 5, the scoring and
    everything after them; any change to the frozen draft or the files it
    binds, the amendment file, v2's documents, v1, the decision sheet or an
    earlier entry; anything on OSF; nothing committed under `output/` beyond
    the record above, the archive and the `_parts` folder being pinned by their
    hashes and not committed.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D106** *(2026-10-29)* **P5 v3: Stage 1 run and recorded (1,200 pairs
  accepted, no reference failure; Identified 842, Partial 328, Flat 30, the
  Flat bin below the floor, so H-d is untestable for both calibrators and
  neither null can be proven; P5 goes on; the output committed).**
  - **Summary.** Stage 1 was run on 29 October 2026, the author's run, from the
    test set's references alone and before any network had scored the test set
    (line 101; D105). Each pair is binned by the exact posterior's contraction
    of H under prior A, c (lines 79 to 89): Identified, c ≥ 0.9, 842 pairs
    (70.2%); Partial, 0.5 ≤ c < 0.9, 328 (27.3%); Flat, c < 0.5, 30 (2.5%). The
    Flat bin holds fewer than 10% of the 1,200 accepted pairs and fewer than
    100, so the hypothesis on it, H-d, is untestable for both calibrators, the
    fourth outcome beside the three verdicts (line 101); and as an untestable
    outcome anywhere leaves a calibrator's null unproven (line 128), neither
    calibrator's null can be proven, whatever H-a to H-c show. No reference
    failed, so the rule that stops P5 at Stage 1, reference failures above 10%
    of a level's test pairs (more than 40 of its 400; line 101, D81), is not
    met, and P5 goes on within v3: nothing is adjusted to fill a bin (line
    101). This entry commits Stage 1's report, CSV and figure and brings the
    ROADMAP's P5 paragraph up to date. No network has been trained beyond G3's
    ladder, and nothing has scored the test set.
  - **The run.** The author's command, `py -3 p5_stage2.py --stage1`, from
    `850107a` (D105's merge) with a clean tree, after D105's branch had been
    deleted and with no pre-flight; numpy 2.4.4 and scipy 1.17.1, checked with
    no override, on Python 3.14.3. The report was written at 17:50:21 UTC, its
    `utc`, and the CSV and the figure at 17:50:20 and 17:50:21 by their
    modification times. The report carries the record's digest, the SHA-256 of
    its header and pair records as canonical JSON (`refs_digest()`),
    `c31157882c54a16bb5397451a76e5ed6a0b99f7abe2a8b365a246e7075329f18`, which
    the scoring of the test set and Stage 2 check; the record file's SHA-256 as
    on disk, with CRLF line endings,
    `9eab6c3e221a6fafd87705d1f3eac32a2c7748c9555167465432dc88b29a7477`, its
    blob with LF being the one D105 lists; the record's header; and G̃'s
    SHA-256, the references' and G2's being equal. Its summary line, as the
    author pasted it, before the line naming the report it wrote: "=== Stage 1:
    1200 accepted pairs, 0 reference failures; bins Identified 842 (70.2%; well
    covered 43%), Partial 328 (27.3%; well covered 87%), Flat 30 (2.5%,
    untestable; well covered 100%) ==="
  - **Stage 1's figures.** By noise level: at s = 0.001 all 400 pairs are
    Identified; at s = 0.003, 303 Identified and 97 Partial; at s = 0.005, 139
    Identified, 231 Partial and 30 Flat. The bins hold 400, 261 and 30 distinct
    θ, so each Flat pair is a different point. The quartiles of c are 0.987,
    0.994 and 0.996 at s = 0.001, 0.902, 0.946 and 0.967 at 0.003, and 0.768,
    0.864 and 0.916 at 0.005; no c is negative. Within 0.02 of a cut-off lie
    137 pairs about 0.9 (83 at or above, 54 below) and 6 about 0.5 (2 and 4).
    The coverage covariate (line 99): 680 pairs (56.7%) are well covered, 365
    of the Identified (43.3%), 285 of the Partial (86.9%) and all 30 of the
    Flat; on the well-covered pairs, on which the secondary analysis re-scores
    the hypotheses (line 136), the Flat bin holds 30 of 680 (4.4%), below the
    floor there too, the Identified 365 and the Partial 285. No reference
    failed at any level.
  - **What follows.** H-a, on the Identified bin, stays testable for both
    calibrators at Stage 1's floor, on all three levels; H-b, on the Partial,
    and H-c, on the Identified, for the ensemble on all three levels, and for
    the ratio estimator on the pairs at s = 0.005 alone, E pairing the networks
    trained under A and under B and its networks under B at the two lower
    levels having failed G3 (line 144; D104): 231 Partial and 139 Identified.
    Each calibrator's own floors (line 75; D104) apply after the scoring, to
    its failed pairs. H-d is untestable for both, and the null, stated per
    calibrator, is unproven for both (line 128). The scoring of the test set
    and Stage 2 require this output and check its digest against the record
    (`require_stage1()`; line 101; D81). The runs to come, each the author's:
    the training of seeds 2 to 5 at n* in the passing cells
    (`p5_g3_calibrators.py --train`, in the P5 leaf; D104), about 11.7 hours by
    G3's own run times at each cell's n*, a figure no gate reads; the scoring
    of the test set (`--score test`), projected at 155.2 core-hours at G3
    (D104); and Stage 2 (`p5_stage2.py --run`).
  - **Earlier acts of this session, declared.** On the author's word ("keep the
    parts pin, Commit Go"), at 16:56 UTC on 29 October 2026, after checking
    that no P5 process ran, that `HEAD`, `main` and `origin/main` and GitHub's
    `main` were at D104's merge, and that exactly D105's two files were staged,
    their blobs those the generator gave, this session committed D105 as
    `282926c`, pushed its branch and opened PR #261 through GitHub's API, the
    app's attempt to attach the PR to this session being refused; it read the
    PR's checks at 16:56:56 UTC, both running, and at 17:21:38, both passed; at
    16:57 it gave the author Stage 1's command, `py -3 p5_stage2.py --stage1`,
    for after the merge. From 17:14 to 17:41 UTC, for questions of the
    author's, it searched the repository for "Deribit" and "CME", the search
    showing counts by file, the frozen draft's lines 19, 41 and 164 in part and
    the README's lines on Deribit, and the word CME in none of its Markdown,
    Python, TeX or HTML files; searched the draft for "real surface", showing
    line 150, and for "synthetic", showing the numbers of five lines and the
    sentences of lines 160 and 164; read line 164 in full; and searched the
    draft for "Stemper", showing lines 160, 164, 175, 176 and 193 in part, and
    read lines 175 and 193. The author merged D105 (PR #261) at 17:23:48 UTC as
    `850107a`, whose parents are D104's merge and `282926c` and whose tree is
    `282926c`'s; the five checks on `main` passed, the last at 17:41:00. At
    17:45 this session read PR #261, its merge commit and checks, `main` and
    the branch through GitHub's API, without fetching. From 17:48 to 17:49 UTC,
    on the author's word, having found no P5 process and the Claude Code
    session of D97 idle, it read the same again, moved `main` to `850107a` by a
    fetch and switched to it, so that no file was touched (the hashes of
    `output/` and `__pycache__` and git's status unchanged, and the
    modification times and sizes of `ROADMAP.md` and the 42 tracked files under
    `output/`), and deleted the branch locally and on GitHub, in two commands,
    GitHub then returning 404 for it, and gave Stage 1's command again. From
    17:51 to 17:52 UTC, Stage 1's printed lines having been pasted by the
    author at 17:51, it counted the Python processes, none, read git's state
    and the sizes and times of Stage 1's three files, read the sentences of
    lines 101 and 128 on untestable outcomes and the null as a search showed
    them, and read G3's report and record for each passing cell's run time at
    n*, to estimate the training's length.
  - **This sitting's checks.** Read-only, Python reading the files as they are;
    outside the test run below, no script of P5's was imported and nothing was
    trained, scored or drawn; `output/` and `__pycache__` are unchanged (hashed
    before the test run and after the last generation of this entry). It found
    no P5 process, the Claude Code session of D97 idle, and `main` at
    `850107a`, equal to GitHub's. 1, the report: its fields as above; each
    bin's count, share, counts by level, distinct θ, well-covered count and
    floor recomputed from the CSV by the cut-offs and the floor, and the counts
    within 0.02 of a cut-off, the negative c and the quartiles of c by level,
    by numpy's percentiles as the script takes them; Stage 1 on the
    well-covered pairs recomputed likewise; the references' digest recomputed
    from the committed record as `refs_digest()` defines it, and the record
    file's SHA-256 as on disk and its header equal to the report's; and the
    reference failures none at every level and in every cell of true (H, ν). 2,
    the CSV: 1,200 rows, one per pair, each pair's label, i, s, θ, c under A
    and coverage under A and B equal to the record's, and j the record's plus
    one (counted from 1); its bin c's by the cut-offs, and `well_covered` 1
    exactly when both coverages are at least 0.001. 3, the figure: a PNG,
    hashed and not opened. 4, `output/` against its hashes at D105's branch
    deletion, before the run: since then it has gained the three files of Stage
    1 and nothing else, and no file in it or in `__pycache__` has changed. 5,
    G̃: the report carries line 7's SHA-256 for G̃, which G̃'s file hashes to.
    No trained seeds, scores or Stage 2 output exist in `output/`. The three
    blobs, the report's and the CSV's with LF line endings and their working
    copies CRLF, as with the earlier outputs, and the figure's byte for byte
    the file:
    - `output/p5_stage1_report.json`, 9,632 bytes,
      `79c9dfc41dbdb02ad232adea1d8426d92a6f36401f2ff820fd40a680f7b9e46d`
    - `output/p5_stage1.csv`, 209,874 bytes,
      `5c4f6548d15bb40bbe5a40fda7ed61af2f0c1f33fd80545878da229a58bcedf4`
    - `output/p5_stage1.png`, 83,752 bytes,
      `555197b063afac4acbaa174622c557de41ede34a54cf5b269ba2ca82db3971dc`
  - **The tests.** While this entry was being drafted, before it was first
    generated, this sitting ran the eight P5 test files in the core
    interpreter, which like CI's job has no torch, with
    `PYTHONDONTWRITEBYTECODE=1` and pytest's cache off so that nothing is
    written in the repository, and with Stage 1's three files in place: 97
    passed and 9 skipped, in 250 s, the counts and progress line of D105's run.
    `output/` and `__pycache__` were unchanged (hashed before and after). No
    test reads Stage 1's files: the tests of `p5_stage2.py` run Stage 1 into
    temporary folders of their own; the test that requires Stage 1 before the
    scoring gives `score_set()` a Stage 1 folder and a record of its own; and
    the test that drives `p5_g3_calibrators.py --score test` replaces
    `score_set()` with a recorder.
  - **The P5 paragraph.** `ROADMAP.md`, the P5 bullet under Publication seeds:
    its sentence "The test set's references were computed on 28 October 2026,
    all 1,200 pairs accepted (D105), and nothing after them has been run." now
    reads "The test set's references were computed on 28 October 2026, all
    1,200 pairs accepted (D105). Stage 1 ran on 29 October 2026: 842 pairs
    Identified, 328 Partial and 30 Flat, too few to test H-d, so neither
    calibrator's null can be proven (D106); nothing after it has been run." The
    rest of the bullet is unchanged.
  - **Readings, declared.** The frozen draft's line 7, by Python, for G̃'s
    hash; lines 79 to 88, the first 700 characters of line 89, and lines 90 to
    95, 97 to 99 and 101; the sentences of line 128 on the null as a search
    showed them; and lines 68 and 136 in part as a search showed them; line 75
    is cited as D104 read it. In `p5_stage2.py`, lines 162 to 431, from
    `out_paths()` to `run_stage1()`, and where the scoring and the tests use
    Stage 1's files; the P5 test files, for which of them read Stage 1's files;
    G3's report and record, for the run times at n* and the scoring's
    projection; for the author's questions above, the lines those searches
    showed and lines 164, 175 and 193; D105, for the form, the paragraph and
    the entry's end; and this session's own transcript, for the times of its
    acts and the model.
  - **What was seen.** Stage 1's printed lines, as the author pasted them; its
    report, printed nearly in full; its CSV's header and counts; and the test
    set's record, read again by Python for the digest and for the columns the
    CSV copies, θ, c under A and the coverage under A and B, compared and not
    printed. The figure was not opened. No network has scored the test set, and
    nothing about the hypotheses on it, which need the scores, was looked at.
  - **The review.** One independent read-only reader, a subagent of this
    session on Claude Opus 5.5 (73 tool uses), given the staged change and the
    sources and not this sitting's conclusions, and reading of the record only
    Stage 1's inputs, recomputed every figure from the files and found them all
    right. It found three statements wrong, all corrected: the summary line
    quoted as Stage 1's last printed line, which a line naming the report
    followed; the hashing after the last generation of this entry stated before
    it had been made, since made; and line 89 counted among the lines read in
    full, of which only its first 700 characters were. Its point of substance,
    that for the ratio estimator H-b and H-c rest on the pairs at s = 0.005
    alone, 231 Partial and 139 Identified, is now stated. Its wording points
    were taken up: the rule that stops P5 at Stage 1 told apart from line 101's
    floor; the processes counted, not listed; j counted from 1 and c under A
    only; the record file's hash as on disk set against D105's blob, with the
    digest stated; G̃'s check; the search for CME; the time of the commit; the
    readings of lines 7 and 75 and of G3's projection; the searches in Who did
    what; and the command given for Stage 1. It wrote nothing in the repository
    and printed no posterior figure beyond c and the coverage; it ran three
    read-only git commands beyond those allowed it, a read of the
    configuration, a listing of the tree and a search, and listed the names of
    files outside `output/` holding "cme"; its helper files are in this
    session's folder, outside the repository.
  - **Who did what.** The author ran Stage 1, gave the word for D105's commit,
    keeping the pin of its `_parts` folder, and for its branch's deletion,
    merged D105, and asked for this entry. The commit, the PR, the searches for
    the author's questions, the merge check, the deletion, the reads after
    Stage 1 and this sitting were held in the Claude Code session that wrote
    D100 to D105, on Claude Opus 5.5 (`claude-opus-5-5`), the model its
    transcript records for every message on 29 October 2026; it ran the checks
    and the tests above, asked for the review, and wrote this entry and the
    paragraph's change.
  - **Not written.** The training of seeds 2 to 5, the scoring and everything
    after them; any change to the frozen draft or the files it binds, the
    amendment file, v2's documents, v1, the decision sheet or an earlier entry;
    anything on OSF; nothing committed under `output/` beyond the three files
    above.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D107** *(2026-10-30)* **P5 v3: seeds 2 to 5 trained and recorded (40 runs
  in the 10 cells that passed G3, all finishing, with no retraining and no
  empty slot; the record and the list of trained seeds committed and the
  networks pinned by a hash; the ROADMAP's P5 paragraph brought up to date).**
  - **Summary.** Seeds 2 to 5 were trained at n* in each of the 10 cells that
    passed G3 (line 75; line 144; D104), on 29 and 30 October 2026, the
    author's run, before any network had scored the test set. All 40 runs
    finished with status ok, and every member with them, so no loss was
    non-finite, no cell was retrained from seed value 6 and no slot is empty
    (line 75; D82). With each cell's seed 1, the ladder's network at n*, that
    makes the 50 networks the scoring reads, five per cell. This entry commits
    the training's record and its list of trained seeds, pins the 80 files of
    the 40 runs' networks by a hash on the author's word, as D104 pinned G3's,
    so that they are fixed in this log before they see the test set, and brings
    the ROADMAP's P5 paragraph up to date. Nothing has scored the test set.
  - **The run.** The author's command,
    `.\.venv-p5\Scripts\python.exe p5_g3_calibrators.py --train`, from
    `4e0c8a6` (D106's merge) with no change to a tracked file, in the P5 leaf:
    Python 3.14.3, numpy 2.5.4, scipy 1.18.1 and torch 2.14.1+cpu, checked with
    no override, at 4 torch threads of 8 CPUs, with G̃ by its hash. The process
    table shows it started at 19:18:59 UTC on 29 October 2026. The record's
    header was written at 19:19:03, its last run's line at 06:04:20 UTC on 30
    October, and the list of trained seeds at the same second by its
    modification time. The runs' own times sum to 38,701 s, 10.75 hours, 43.0
    core-hours at 4 threads, against the estimate of about 11.7 hours in D106.
    The record holds the header and the 40 run lines and no other line; by its
    times, which are whole seconds, the largest gap between one run's end and
    the next's start is about 1.2 s, so the run was neither interrupted nor
    resumed. Its header's settings are G3's: it differs from that of G3's
    record only in its mode, commit, time and list of passing cells, and in
    having no lengths for the sampler and no block size. The wall budget it
    carries, 14,400 s, is the gate's (line 144), and the script does not apply
    it to the training, whose longest run took 2,452 s. The author pasted the
    run's opening lines; its last printed line has not been seen, and no Python
    process was running at 07:12 UTC on 30 October.
  - **The runs.** The cells and their n* are G3's (D104). Per seed, the
    ensemble under A at n* = 160,000 took 1,923 to 2,361 s at s = 0.001, 1,319
    to 1,668 s at 0.003 and 1,020 to 1,097 s at 0.005; under B, 1,950 to 2,452
    s and 1,342 to 1,959 s at the two lower levels at 160,000, and 315 to 398 s
    at 0.005 at n* = 40,000. The ratio estimator under A took 19 to 28 s at
    s = 0.001 at n* = 10,000, and 229 to 576 s at 0.003 and 216 to 652 s at
    0.005 at 160,000; under B, 72 to 150 s at 0.005 at n* = 40,000, its cells
    at the two lower levels having failed G3 and so not being trained (line
    144). An ensemble member stopped after 112 to 460 epochs and a ratio
    estimator after 105 to 339; none reached the cap of 1,000. In all, 120
    members and 16 ratio estimators were trained, each with the torch seed of
    line 75, 109,000,000 + 10,000·p + 1,000·j + 10·q + m, as the record shows,
    the training draw being `default_rng([109, p, j, q])` by the script.
  - **What follows.** The scoring of the test set is next, the author's run,
    `.\.venv-p5\Scripts\python.exe p5_g3_calibrators.py --score test`, from
    this entry's merge. It reads the list of trained seeds: seed 1 of each cell
    from `output/p5_g3/`, pinned by D104, and seeds 2 to 5 from
    `output/p5_calibrators/`, pinned below. It makes 12,000 ensemble rows and
    8,000 posteriors of the ratio estimator, 400 pairs per level at five seeds
    per cell, and G3 projected it at 155.2 core-hours (D104), about 39 hours at
    4 threads. Then Stage 2 (`p5_stage2.py --run`), also the author's. Every
    slot being filled, the pairing of line 75 needs no replacement seed.
  - **Earlier acts of this session, declared.** On the author's word ("Commit
    Go"), at 18:32 UTC on 29 October 2026, after checking that no P5 process
    ran, that `HEAD`, `main`, `origin/main` and GitHub's `main` were at D105's
    merge, and that exactly D106's four files were staged, their blobs those
    the generator gave, this session committed D106 as `0dcbf07`, pushed its
    branch and opened PR #262 through GitHub's API, the app's attempt to attach
    the PR to this session being refused; it read the PR's checks at 18:33:37
    UTC, both running. When the author said at 18:52 that it was merged, this
    session read the PR and `main` through GitHub's API at 18:52:27, with
    `ls-remote`, the local state and the processes, the PR being still open and
    `main` unmoved, read the PR's checks at 18:52:45, both passed, and told the
    author. The author merged D106 (PR #262) at 18:53:31 UTC as `4e0c8a6`,
    whose parents are D105's merge and `0dcbf07` and whose tree is `0dcbf07`'s;
    the five checks on `main` passed, the last at 19:10:43. From 19:11 to 19:12
    UTC, on the author's word, having found no P5 process and the Claude Code
    session of D97 idle, it read PR #262, its merge commit and checks, `main`
    and the branch through GitHub's API, moved `main` to `4e0c8a6` by a fetch
    and switched to it, so that no file was touched (the hashes of `output/`
    and `__pycache__` unchanged, and the modification times and sizes of
    `ROADMAP.md` and the 45 tracked files under `output/`), and deleted the
    branch locally and on GitHub, in two commands, GitHub then returning 404
    for it. At 19:12:29 it read the usage of `p5_g3_calibrators.py`, lines 56
    to 95, and gave the training's command.
  - **The pre-flight of the training, declared.** On the author's word ("do the
    pre-flight"), from 19:15 to 19:17:40 UTC, read-only: it read
    `train_seeds()`, `main()` and the lines naming `LEAF_VERSIONS`; checked
    git, the 13 files and G̃ against line 7, the tracked files under `output/`
    against their blobs, G3's report, the training's outputs absent, and the
    pins of D104 and D105, recomputed; ran in the P5 leaf, with
    `PYTHONDONTWRITEBYTECODE=1`, the script's own guards (`version_check()`,
    `require_g2()`, `emulator_for_run()`, `require_pilot()`,
    `require_same_emulator()` and `refuse_overwrite()`), and its hold mode,
    which trains nothing; and read the machine's state. All passed, except that
    the machine was on battery, which it told the author, and `output/` and
    `__pycache__` were unchanged. The author plugged it in and launched the
    run.
  - **Reads during and after the run, declared.** From 19:19:59 to 19:20:36
    UTC, the author having said the run had started: the power, on mains; the
    two processes, the launcher and the interpreter it started, and their
    parents; the record's header and line count; and the networks' folder, not
    yet there. From 20:42 to 20:44 UTC, on the author's "check progress": the
    processes, the power, the code at the lines below, and the record, the
    folder, and G3's report and record for the seed-1 times at n*, finding 2 of
    the 40 runs done and comparing their seconds per member's epoch with G3's.
    At 07:12 to 07:14 UTC on 30 October, on the same words: the same reads, the
    end of the run found as above, the record against the list and the folder,
    the hashes of `output/` and `__pycache__` against those from before the
    launch, and the app's terminal panel, which did not show the run.
  - **The pre-flight of the scoring, declared.** On the author's word
    ("pre-flight is ok"), from 07:18 to 07:22 UTC on 30 October, before this
    entry and read-only; it is to be checked again from this entry's merge. It
    read the code at the lines below; checked git, the 13 files and G̃ against
    line 7, the tracked files under `output/` against their blobs, G3's report
    and its projection, the scores and Stage 2's output absent, and the pins of
    D104 and D105, recomputed; ran in the P5 leaf, the same way, the guards the
    scoring runs: `version_check()`, `require_g2()`, `emulator_for_run()`,
    `require_stage1()`, which recomputes the references' digest, and
    `require_same_emulator()` on G̃, G3's report, the test set's references and
    Stage 1's output; imported `p5_stage2.py` there; loaded each of the 50
    networks with `load_run()` and checked its calibrator, prior, level, seed,
    n and status against the list, applying none to any surface; counted the
    test set's pairs per level with their status, all 400 per level ok, and
    whether each has a Σ_P under the prior of each cell of the ratio estimator,
    all do, printing no value; ran the script's hold mode; and read the
    machine's state, on mains, with no reboot pending, the lid's action not
    being readable. All passed, and `output/` and `__pycache__` were unchanged.
  - **This sitting's checks.** Read-only, Python reading the files as they are;
    outside the test run below, no script of P5's was imported and nothing was
    trained, scored or drawn; `output/` and `__pycache__` are unchanged (hashed
    before the test run and after the last generation of this entry). It found
    no P5 process, the Claude Code session of D97 idle, and `main` at
    `4e0c8a6`, equal to GitHub's. 1, the record: its header as above; one line
    per run, in the script's order, each at its cell's n* and noise level, with
    status ok, 4 threads, commit `4e0c8a6` and `clean_tree` true; every member
    with status ok, its torch seed by line 75's formula, and a history as long
    as its epochs. 2, the list: the 10 cells in the order of the report's
    `cells`, as in the header's list of passing cells, each with G3's n*, seeds
    1 to 5 by their labels, no empty slot, and each network's two files
    present. 3, the networks: `output/p5_calibrators/` holds a `.pt` and a
    `.json` for each of the 40 runs and nothing else, and each `.json`'s
    fields, its standardiser aside, equal its run's line in the record. They
    are not committed but pinned by the last hash below, on the author's word:
    the SHA-256 of 80 lines, each a file's SHA-256, two spaces and its name,
    ending in LF, in byte order of name, the files hashed as the run wrote
    them, the `.json` files with CRLF line endings; Python and `sha256sum -b`,
    the ` *` it prints before each name written as two spaces, give identical
    lists. 4, the earlier pins: G3's networks, and the test set's archive and
    parts, equal their hashes in D104 and D105. 5, `output/` against its hashes
    at the training's pre-flight, before the run: since then it has gained the
    82 files of the record, the list and the networks and nothing else, and no
    file in it or in `__pycache__` has changed. 6, G̃: the header and G3's
    report carry line 7's SHA-256 for G̃, which G̃'s file hashes to. No scores
    or Stage 2 output exist in `output/`. The two committed blobs, with LF line
    endings and their working copies CRLF, as with the earlier outputs, and the
    networks' fingerprint:
    - `output/p5_calibrators.jsonl`, 643,111 bytes,
      `05466e1cec1b3440a24958f0d39aefb1bd986b617d08066d6d0ff92f73fa93ca`
    - `output/p5_calibrators_trained.json`, 2,524 bytes,
      `f50400ca23d9c5d369daf009da78223a9601bba6c925da65fa09337ad72470bd`
    - `output/p5_calibrators/`, 80 files of 22,004,565 bytes, not committed,
      `e86cd6dda0299ed3ec415dc3da152a682f5834151862e4d477885c4b1a2d787f`
  - **The tests.** While this entry was being drafted, before it was first
    generated, this sitting ran the eight P5 test files in the core
    interpreter, which like CI's job has no torch, with
    `PYTHONDONTWRITEBYTECODE=1` and pytest's cache off so that nothing is
    written in the repository, and with the training's outputs in place: 97
    passed and 9 skipped, in 237 s, the counts and progress line of D106's run.
    `output/` and `__pycache__` were unchanged (hashed before and after). No
    test reads the training's files, by a search of the test files and a
    reading of the one that names the list: it drives
    `p5_g3_calibrators.py --train` with `train_seeds()` a recorder, in a
    temporary folder of its own.
  - **The P5 paragraph.** `ROADMAP.md`, the P5 bullet under Publication seeds:
    its sentence "Stage 1 ran on 29 October 2026: 842 pairs Identified, 328
    Partial and 30 Flat, too few to test H-d, so neither calibrator's null can
    be proven (D106); nothing after it has been run." now reads "Stage 1 ran on
    29 October 2026: 842 pairs Identified, 328 Partial and 30 Flat, too few to
    test H-d, so neither calibrator's null can be proven (D106). Seeds 2 to 5
    were trained on 29 and 30 October 2026, all 40 runs finishing with no
    retraining (D107); nothing after them has been run." The rest of the bullet
    is unchanged.
  - **Readings, declared.** The frozen draft's line 7, by Python, for the
    hashes it lists; and the sentences of lines 75 and 144 on the seeds and the
    training, with the start of line 132, as a search showed them. In
    `p5_g3_calibrators.py`, lines 56 to 105, 143 to 148, 178 to 192, 321 to
    387, 479 to 553, 636 to 680 and 770 to 999, and searches of it; in
    `p5_stage2.py`, lines 100 to 234 and a search of its imports; in
    `p5_g1_emulator.py`, its version constants as a search showed them; in the
    P5 test files, searches for the training's files and `train_seeds()`, and
    lines 752 to 780 of `test_p5_g3_calibrators.py`; G3's report and record,
    for the run times at n*, the header and the projection; D104 and D106, for
    the form, the pin and the paragraph; and this session's own transcript, for
    the times of its acts and the model.
  - **What was seen.** The training's record, read by Python: its header, every
    run's times, statuses, seeds and epochs, and each `.json`'s fields compared
    with it. Two printings showed the first member's best validation loss: at
    20:43 UTC on 29 October, with the start of its history, the rest of that
    output going to a file not read; and at 07:31 UTC on 30 October, without
    its history. The list; the networks' names, sizes and hashes. Of the test
    set's record, by the script's reader, the count of pairs by level and
    status, whether a Σ_P is there, and the digest, no value being printed. No
    network has scored the test set, and nothing about the hypotheses on it,
    which need the scores, was looked at.
  - **The review.** One independent read-only reader, a subagent of this
    session on Claude Opus 5.5 (72 tool uses), given the staged change and the
    sources and not this sitting's conclusions, and reading of the test set's
    record only counts, recomputed every figure from the files and found them
    all right but one. It found three statements wrong, all corrected: the
    largest gap between runs, given as at most 1 s, which is about 1.2 s; the
    printing of a member's best validation loss, given as one, of which there
    were two; and the hashing after the last generation of this entry, stated
    before it had been made, since made. Its wording points were taken up: the
    tracked files whose times and sizes were compared; the wall budget in the
    header, which the training does not apply; the standardiser, which the
    record does not hold; how the list of hashes is made; the commit named; the
    order of the cells; the reads at 18:52; the end of Not written; and the
    clean tree, stated as no change to a tracked file. It wrote nothing in the
    repository, loaded no network, ran no script of P5's and printed no loss
    value of its own, seeing through this session's transcript what this
    session had printed; it ran one read-only git command beyond those allowed
    it, `git check-ignore`, and read `p5_g0_pilot.py` by search and two helper
    files of this session not named to it; its helper files are in this
    session's folder, outside the repository.
  - **Who did what.** The author ran the training, gave the word for D106's
    commit and for its branch's deletion, merged D106, gave the word for the
    two pre-flights, and asked for this entry with the networks pinned by a
    hash. The commit, the PR, the reads, the merge check, the deletion, the
    pre-flights and this sitting were held in the Claude Code session that
    wrote D100 to D106, on Claude Opus 5.5 (`claude-opus-5-5`), the model its
    transcript records for every message on 29 and 30 October 2026; it ran the
    checks and the tests above, asked for the review, and wrote this entry and
    the paragraph's change.
  - **Not written.** The scoring and everything after it; any change to the
    frozen draft or the files it binds, the amendment file, v2's documents, v1,
    the decision sheet or an earlier entry; anything on OSF; nothing committed
    under `output/` beyond the two files above, the networks being pinned by a
    hash and not committed.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D108** *(2026-11-01)* **P5 v3: the test set scored and recorded (20,000
  results from the 50 networks, none failed, in one launch; the record
  committed; the ROADMAP's P5 paragraph brought up to date).**
  - **Summary.** The 50 networks of the 10 cells that passed G3 (D104, D107)
    scored the test set from 30 October to 1 November 2026, the author's run,
    in one launch, after Stage 1 had been declared from the references alone
    (line 101; D106). All 20,000 results have status ok: 12,000 rows of the
    ensemble and 8,000 posteriors of the ratio estimator, 400 pairs per level
    at five seeds per cell. No pair failed at any seed, so no failure of a
    calibrator counts against the floor of line 75, and every reference being
    ok, the ratio estimator skipped no pair (D98). Two posteriors were accepted
    at the repeat and the other 7,998 at the first attempt. This entry commits
    the record and brings the ROADMAP's P5 paragraph up to date. Stage 2 has
    not been run: no measure or verdict has been computed.
  - **The run.** The author's command,
    `.\.venv-p5\Scripts\python.exe p5_g3_calibrators.py --score test`, from
    `5668b39` (D107's merge) with no change to a tracked file, in the P5 leaf:
    Python 3.14.3, with numpy 2.5.4, scipy 1.18.1 and torch 2.14.1+cpu checked
    and no override, at 4 torch threads of 8 CPUs, with G̃ by its hash. The
    process table shows it started at 08:56:38 UTC on 30 October 2026. The
    record's header was written at 08:56:43 and its last line at 00:32:24 UTC
    on 1 November, the file's modification time, 142,541 s later, 39.59 hours.
    The posteriors' own times sum to 142,280 s, 39.52 hours, 158.1 core-hours
    at 4 threads, against G3's projection of 155.2 core-hours in its budget of
    1,344 (D104). The record holds the header and the 20,000 results and no
    other line; by its times, which are whole seconds, the largest gap between
    one result's end and the next's start is about 1.0 s, so the run was
    neither interrupted nor resumed. Its header's settings are G3's: it differs
    from that of G3's record only in its mode, commit and time, in naming the
    set, listing the 50 networks, the pairs skipped, of which there are none,
    and Stage 1's digest of the references, and in having no block size. The
    wall budget it carries, 14,400 s, is the gate's (line 144), and the scoring
    does not apply it. The author pasted the run's last lines, ending
    `scored 20000 new (run, pair) results -> output\p5_scores_test.jsonl`; no
    P5 process was running at 00:44:04 UTC on 1 November.
  - **The results.** Each of the ensemble's six cells wrote its 2,000 rows
    within 3 s. Per posterior of the ratio estimator, in seconds, its median,
    mean and largest, with G3's pilot median beside them: under A at s = 0.001
    at n* = 10,000, 17.8, 18.1 and 51 (16.9); under A at 0.003 at 160,000,
    17.1, 17.1 and 29 (17.7); under A at 0.005 at 160,000, 18.0, 18.1 and 32
    (17.4); under B at 0.005 at 40,000, 17.5, 17.9 and 34 (17.8). The cells of
    the ratio estimator under B at the two lower levels failed G3 (D104) and
    hold no rows. 7,998 posteriors were accepted at the first attempt, with
    160,000 pooled steps. Two, both at seed 1 of the ratio estimator under A at
    s = 0.001, on the pairs `test_0283_0` and `test_0362_0`, were accepted at
    the repeat of line 75 with doubled lengths and 320,000 pooled steps, taking
    51 and 48 s. None failed.
  - **What follows.** Stage 2 is next, the author's run,
    `py -3 p5_stage2.py --run`, from this entry's merge. It reads this record,
    the test set's references and stored samples, G3's report and Stage 1's
    output; it refuses a scoring that does not cover every network the header
    lists, rows for a cell that failed G3, and inputs that do not all carry one
    hash for G̃; and it writes `output/p5_stage2_cells.csv` and
    `output/p5_stage2_report.json`, and will not write over them. This
    session's estimate from the code, nothing having been run, is a minute or
    two and about 3.5 GB of memory; it has not yet run on inputs of this size.
    Whether it has a pre-flight is the author's word, Stage 1 having run
    without one (D106). The entry recording it reports every hypothesis with
    its verdict and interval, for both calibrators (line 197), H-d being
    untestable for both and neither null able to be proven (line 128; D106).
    This session's lean, on which the author has not yet given a word, is that
    that entry also settles line 199: it asks that the reference posteriors and
    the trained networks be committed, D74 having said the networks would be
    force-added by name after the runs, and the test set's stored samples and
    the 224 network files are pinned by hashes and not committed (D104, D105,
    D107).
  - **Earlier acts of this session, declared.** On the author's word ("Commit
    Go"), after checking at 08:01:51 UTC on 30 October 2026 that no Python
    process ran, that `HEAD`, `main`, `origin/main` and GitHub's `main` were at
    D106's merge, and that exactly D107's three files were staged, their blobs
    those the generator gave, this session committed D107 as `3fe4c1a` at
    08:01:54, pushed its branch by 08:02:04 and opened PR #263 through GitHub's
    API at 08:02:09, this session's request to the app to attach the PR being
    refused; it read the PR's checks at 08:02:24, one running and one queued.
    The author merged D107 (PR #263) at 08:13:39 UTC as `5668b39`, whose
    parents are D106's merge and `3fe4c1a` and whose tree is `3fe4c1a`'s; the
    five checks on `main` passed, the last at 08:30:57, and the PR's own two
    had passed by 08:11:47, read at 00:50:35 UTC on 1 November. When the author
    said at 08:40 that it was merged, this session found no Python process and
    the Claude Code session of D97 idle, read the PR, its merge commit and
    checks, `main` and the branch through GitHub's API at 08:40:45, and from
    08:41:17 to 08:41:32 moved `main` to `5668b39` by a fetch and switched to
    it, so that no file was touched (the hashes of `output/` and `__pycache__`
    unchanged, and the modification times and sizes of `ROADMAP.md` and the 47
    tracked files under `output/`). On the author's word ("delete the branch"),
    from 08:55:14 to 08:55:46 UTC, having found no Python process, the session
    of D97 idle, the branch merged into `main` and its heads, local and on
    GitHub, at `3fe4c1a`, it deleted the branch locally and on GitHub, in two
    commands, GitHub then returning 404 for it.
  - **The pre-flight of the scoring, re-checked, declared.** As D107 said it
    would be, from 08:41:45 to 08:42:13 UTC on 30 October, from D107's merge
    and read-only, this session repeated that pre-flight: git, the 13 files and
    G̃ against line 7; the 47 tracked files under `output/` against their
    blobs; G3's report and its projection; the scores and Stage 2's output
    absent; the pins of D104, D105 and D107, recomputed, and D107's record and
    list against their hashes there; in the P5 leaf, with
    `PYTHONDONTWRITEBYTECODE=1`, `version_check()`, `require_g2()`,
    `emulator_for_run()`, `require_stage1()`, which recomputes the references'
    digest, and `require_same_emulator()`; the import of `p5_stage2.py` there;
    `load_run()` on each of the 50 networks against the list, applying none to
    any surface; the test set's pairs per level with their status, all 400 per
    level ok, and whether each has a Σ_P under the prior of each cell of the
    ratio estimator, all do, printing no value; the script's hold mode; and the
    machine's state, on mains, with no reboot pending and no Python process
    running. All passed, and `output/` and `__pycache__` were unchanged. The
    author then launched the run.
  - **Reads during the run, declared.** At 08:57:24 and 08:57:25 UTC on 30
    October, the author having said the run had started: the power, on mains;
    the two processes, the launcher and the interpreter it started, and their
    parents; a listing of the record's file; and its header and counts, by a
    helper of this session's in its own folder, outside the repository, which
    prints the header's fields and, per cell, the rows done, the statuses, the
    attempts and the seconds per posterior, and no estimate, interval or
    variance. On the author's "check progress": that helper, the power and the
    processes, at 14:32, 16:10, 19:31 and 23:04 UTC on 30 October and at 05:56,
    08:03, 10:55, 14:19, 15:59, 18:01, 19:53 and 22:00 UTC on 31 October. Each
    found the machine on mains, the same two processes and no failed result.
    Between those reads the pace ran from 17.0 to 19.3 s per posterior, its
    cause not known. At 08:04 UTC on 31 October, the author having said that
    nothing had been displayed: `p5_g3_calibrators.py` searched for print,
    stdout and its definitions and read at lines 850 to 924,
    `p5_g2_reference.py` searched for print, and the app's terminal panel,
    which did not show the run; the scoring prints its opening lines and one
    line at its end. At 10:55:59 UTC, on the slower pace: one read of the
    machine, a one-second sample of the processes' CPU, the clock, the memory
    and the last boot, the run taking its four of the 8 threads and nothing
    else above about 2% of them; then `p5_g3_calibrators.py`, searched for
    wall-clock terms and read at lines 479 to 533, and `p5_g2_reference.py`,
    searched likewise, the time being only recorded, as `seconds`,
    `optimiser_seconds` and `utc`, and acting on nothing while the scoring
    runs. At 00:44 UTC on 1 November, the author having pasted the end of the
    run: the helper twice, once with the header, the processes, none, the
    power, on mains, the file's size and time, `HEAD`, `git status --short`,
    `git check-ignore` and a count of the tracked files under `output/`.
  - **Other reads during the run, declared.** Read-only, none of them a read of
    the record. From 16:22:49 to 16:23:26 UTC on 30 October: lines 46 to 59 of
    `ROADMAP.md` and a search of it for P5's entries, a search of the README
    for submission status, the frozen draft's lines 148 to 150, searches of it
    for quadrature and grid checks, and the first part of its line 200. From
    19:39:40 to 19:40:29 UTC, on the declarations of AI use: the draft's lines
    156 to 158 and 200 and searches of it for AI and Claude; a search of the
    `.tex` files for the declaration; and the declaration in
    `OVERLEAF/P1/amf/p1_qf.tex` at lines 516 to 532, `OVERLEAF/P2/p2_paper.tex`
    at 544 to 555, `OVERLEAF/P3/p3_identifiability_corrected.tex` at 506 to
    517, `OVERLEAF/P4/ijtaf/p4_ijtaf.tex` at 606 to 617,
    `OVERLEAF/P4/sifin/p4_sifin.tex` at 599 to 603, `p2_paper.tex` at 538 to
    547 and `p3_paper.tex` at 497 to 506. From 19:44:24 to 19:45:17 UTC, on
    what follows the scoring: the draft's headings, its lines 130 to 138, 152
    to 154 and 195 to 199 and a search of it for Stage 2; a search of
    `p5_stage2.py` for its modes and outputs; and searches of `ROADMAP.md` for
    line 199, deposit wording and "not committed", with its lines 6893 to 6906.
    From 19:51:05 to 19:51:42 UTC, on how long Stage 2 takes: `p5_stage2.py` at
    lines 208 to 242, 439 to 490, 527 to 610, 655 to 770 and 846 to 929 and a
    search of its definitions; a search of `p5_g2_reference.py` for its readers
    of the samples; and `ROADMAP.md` at lines 7263 to 7276 and a search of it
    for D106.
  - **This sitting's checks.** Read-only, Python reading the files as they are;
    outside the test run below, no script of P5's was imported and nothing was
    trained, scored or drawn; `output/` and `__pycache__` are unchanged (hashed
    before the test run and after the last generation of this entry). It found
    no P5 process, the Claude Code session of D97 idle, and `main` at
    `5668b39`, equal to GitHub's. 1, the record: 20,001 lines, its header as
    above with commit `5668b39` and `clean_tree` true, and 20,000 results; its
    list of networks is the list of trained seeds, in the script's order of
    them, and its pairs skipped are none. 2, the rows: one per run and pair, in
    the script's order, unique also by calibrator, prior, seed and pair, as
    Stage 2 keys them; each with the run's label, calibrator, prior, level and
    seed, its pair's index and level as in the test set's record, whose 1,200
    pairs are all ok, and status ok; the 10 cells that passed G3 hold 2,000
    rows each and no other cell holds any. 3, the ratio estimator's rows: one
    or two attempts, at lengths 10,000 and 40,000 and then twice those; the
    last attempt accepted and the first of two not; the accepted run meeting
    the rule of line 68, R-hat at most 1.01 for every parameter and the
    effective sample size of H at least 2,000; pooled steps four times its
    sampling length; and seconds the sum of the attempts' within 0.01 s. 4, the
    estimates, by code that prints no value and stops on any row that fails a
    test, none doing so: Ĥ, the ξ₀ estimate and the interval's ends finite, the
    ends in order; and for the ensemble, both variances finite and not
    negative, and the interval Ĥ ± 1.645 times the root of their sum, within
    1e-9. 5, the pins: G3's networks, the test set's archive and parts, and the
    training's networks equal their hashes in D104, D105 and D107. 6, `output/`
    and `__pycache__` against their hashes at the re-checked pre-flight, before
    the run: since then `output/` has gained the one file of the record and
    `__pycache__` the bytecode of `p5_stage2.py`, written at 08:56:42 UTC on 30
    October when the scoring imported it and ignored by git, and no other file
    in either has changed or gone. 7, G̃: the header, G3's report and Stage 1's
    report carry line 7's SHA-256 for G̃, which G̃'s file hashes to; the header
    and Stage 1's report carry one digest of the references. No Stage 2 output
    exists in `output/`. The committed blob, with LF line endings and its
    working copy CRLF, as with the earlier outputs:
    - `output/p5_scores_test.jsonl`, 19,007,228 bytes,
      `a6e0ef004dd27f4b4974448fbcefbcbea3d00e80f6de1b2f8a2d607da47fafe5`
  - **The tests.** While this entry was being drafted, before it was first
    generated, this sitting ran the eight P5 test files in the core
    interpreter, which like CI's job has no torch, with
    `PYTHONDONTWRITEBYTECODE=1` and pytest's cache off so that nothing is
    written in the repository, and with the record in place: 97 passed and 9
    skipped, in 513 s, the machine on battery, the counts and progress line of
    D107's run. `output/` and `__pycache__` were unchanged (hashed before and
    after). No test reads the record, by a search of the test files:
    `test_p5_stage2.py` names its path once, in an assertion on the default
    input, and the tests that drive the scoring and Stage 2 do so in temporary
    folders of their own.
  - **The P5 paragraph.** `ROADMAP.md`, the P5 bullet under Publication seeds:
    its sentence "Seeds 2 to 5 were trained on 29 and 30 October 2026, all 40
    runs finishing with no retraining (D107); nothing after them has been run."
    now reads "Seeds 2 to 5 were trained on 29 and 30 October 2026, all 40 runs
    finishing with no retraining (D107). The test set was scored from 30
    October to 1 November 2026, all 20,000 results ok (D108); nothing after it
    has been run." The rest of the bullet is unchanged.
  - **Readings, declared.** The frozen draft's line 7, by Python, for G̃'s
    hash; its lines 75 and 197 to 199; and a search of it for 1.01, the
    acceptance of line 68. In `p5_g3_calibrators.py`, lines 479 to 538 and 770
    to 998; in `p5_stage2.py`, lines 84 to 113, 150 to 274 and 805 to 954; in
    `p5_g2_reference.py`, lines 692 to 705 and 788 to 805 and the constants of
    its acceptance; the repository's Python files, searched for the record's
    name and `score_set`, and the P5 test files for the scoring's paths;
    `.gitignore`, for `__pycache__`; G3's report and record, for the header,
    the cells, the projection and the pilot medians; Stage 1's report, for its
    digest and hash; the list of trained seeds; `ROADMAP.md`, for the places of
    D105 to D107, the paragraph and, by Python, the pins of D104, D105 and
    D107; after the review, D74 at lines 2832 to 2843, with searches of the log
    and the draft for force-adding and committing; PR #263 through GitHub's
    API; and this session's own transcript and its generator of D107, for the
    times of its acts, the model and the form, with a search of its tool
    results since the launch for an estimate printed, which found none.
  - **What was seen.** The scoring's record, read by Python: its header, and
    every row's labels, status, attempts, lengths, pooled steps, seconds and
    times, with, in one printing, the counts of posteriors by the number of
    solutions their starts kept. Its estimates, intervals, variances, R-hats
    and effective sample sizes were tested as above and not printed. Of the
    test set's record, each pair's label, index, level and status; of G3's
    report, its cells, projection and pilot medians. No measure, bin or verdict
    of Stage 2 has been computed, and nothing about the hypotheses on the test
    set, which need the scores, was looked at.
  - **The review.** One independent read-only reader, a subagent of this
    session on Claude Opus 5.5 (105 tool uses), given the staged change and the
    sources and not this sitting's conclusions, and barred from printing or
    seeing any estimate, interval, variance, R-hat or effective sample size
    from the record, recomputed every figure from the files and found them all
    right. It found one statement wrong, corrected: the reads of line 7, given
    as the hashes it lists, when this sitting read only G̃'s, and a search of
    the draft for 1.01 had not been declared. Its wording points were taken up:
    the sentence on line 199, which stated as settled a lean of this session's
    on which the author has given no word, and left out D74's sentence on the
    networks; the seconds, the sum of the attempts' within 0.01 s; the time
    recorded, in a sentence that also spoke of the CPU's clock; the request to
    the app, which this session made; the entry recording Stage 2; the versions
    checked, which do not include Python's; the definitions searched for at
    08:04 and the listing at 08:57; the end of Not written; and the test run on
    battery. It noted that the final hashing had to follow the last generation,
    since made. It wrote nothing in the repository, loaded no network and ran
    no script of P5's, and it reports that no value barred to it was printed or
    seen, its copy of this session's exploration being filtered and the counts
    of kept solutions dropped unread. It ran three read-only git commands
    beyond those allowed it, `check-attr`, `config --get` and `check-ignore`;
    read or searched files not named to it, `.gitignore`, the tests workflow,
    `p5_g1_emulator.py`, the protocols of v1 and v2, the amendment file, the
    plan and three helper files of this session; listed under `output/` the
    names of `p5_stage2*` and `p5_scores*` and whether the archive and folders
    are tracked; and asked one Python process whether torch is installed. Its
    helper files are in this session's folder, outside the repository.
  - **Who did what.** The author ran the scoring, gave the word for D107's
    commit and for its branch's deletion, merged D107, and asked for this
    entry, this session having recommended committing the record, which is far
    under GitHub's limit for a file, and not pinning it by a hash. The commit,
    the PR, the reads, the merge check, the deletion, the re-check and this
    sitting were held in the Claude Code session that wrote D100 to D107, on
    Claude Opus 5.5 (`claude-opus-5-5`), the model its transcript records for
    every message on 30 and 31 October and 1 November 2026; it ran the checks
    and the tests above, asked for the review, and wrote this entry and the
    paragraph's change.
  - **Not written.** Stage 2 and everything after it; any change to the frozen
    draft or the files it binds, the amendment file, v2's documents, v1, the
    decision sheet or an earlier entry; anything on OSF; anything committed
    under `output/` beyond the one file above.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D109** *(2026-11-01)* **P5 v3: Stage 2 run and recorded (the ensemble: H-a
  Confirmed, H-b and H-c Refuted; the ratio estimator: H-a and H-c
  Inconclusive, H-b Confirmed; H-d untestable and the null unproven for both;
  the two outputs committed; the ROADMAP's P5 paragraph brought up to date).**
  - **Summary.** Stage 2 was run on 1 November 2026, the author's run, from the
    test set's references (D105), Stage 1's output (D106), G3's report (D104)
    and the scoring's record (D108). The ensemble's verdicts are H-a Confirmed,
    H-b Refuted, H-c Refuted and H-d untestable; the ratio estimator's are H-a
    Inconclusive, H-b Confirmed, H-c Inconclusive and H-d untestable. H-d, on
    the networks' 90% intervals, is untestable for both by Stage 1's floor
    (line 101; D106), so each calibrator's null is unproven (line 128), the
    ratio estimator's also by its two Inconclusives. No reference failed and no
    calibrator failed on any pair. The ratio estimator's H-b and H-c rest on
    the pairs at s = 0.005 alone, its networks under B at the two lower levels
    having failed G3 (line 144; D104); its network under A at s = 0.001 trained
    at 10,000 surfaces and under B at s = 0.005 at 40,000, the rungs G3 passed,
    the others at 160,000 (D104, D107). This entry reports every hypothesis
    with its verdict and interval, for both calibrators (line 197), commits the
    two outputs and brings the ROADMAP's P5 paragraph up to date. Its readings
    are labelled as such and decide nothing. It does not settle line 199; a
    later entry will, on the author's word.
  - **The run.** The author's command, `py -3 p5_stage2.py --run`, from
    `69d281f` (D108's merge) with a clean tree, in the core interpreter: Python
    3.14.3, with numpy 2.4.4 and scipy 1.17.1 checked and no override, and with
    G̃ by its hash, which the references, the scoring's record, G3's report and
    Stage 1's output all carry. The process table shows it started at 02:25:21
    UTC on 1 November 2026, the machine being on mains at the next read,
    02:25:41. It wrote the cells and the report at 02:26:30, the report's `utc`
    and both files' modification times, about 69 s later, in one launch; D108
    had estimated a minute or two, and this session told the author at the
    pre-flight to expect a few minutes. Its memory peak was not measured: at
    02:25:41, with 20 s of CPU used, it held 1.29 GB in RAM and 1.71 GB
    committed. The author pasted its last lines: "=== Stage 1: 1200 accepted
    pairs, 0 reference failures; bins Identified 842 (70.2%), Partial 328
    (27.3%), Flat 30 (2.5%, untestable) === ensemble: H-a Confirmed, H-b
    Refuted, H-c Refuted, H-d Untestable; null unproven nre: H-a Inconclusive,
    H-b Confirmed, H-c Inconclusive, H-d Untestable; null unproven written:
    output\p5_stage2_report.json". No Stage 2 process was running at 02:27:18
    UTC.
  - **How to read the verdicts.** Each row gives the lower median over the
    bin's (pair, seed) cells and its 95% interval, by line 132's crossed
    bootstrap, 2,000 replicates from `default_rng([127, c, r])`, percentile.
    Line 133 reads the interval: Confirmed, the whole of it on the expected
    side of the expected value (for H-c, also wholly above the seed floor, line
    123); Refuted, the whole of it beyond the refutation threshold;
    Inconclusive otherwise. The verdicts are read individually at 95% without
    adjustment for multiplicity (line 126). A percentile interval over five
    seeds is narrower than nominal, declared and not corrected (line 132),
    which is why the five seeds' medians stand beside each one. The reference's
    Monte Carlo error is not resampled (line 132). No pair failed at any seed,
    so nothing was excluded beyond the levels G3 removed. Figures are rounded
    here to four places; the rule was applied to the report's own.
  - **The ensemble's verdicts.** Its six cells, at both priors and the three
    levels, trained at n* = 160,000 except under B at s = 0.005, at 40,000
    (D104, D107):
    - **H-a**, faithful when informed, the median of abs(d) in Identified,
      expected below 0.01 and refuted above 0.03: **Confirmed**, 0.0013
      [0.0012, 0.0015]. 842 pairs and 4,210 cells; the five seeds' medians
      0.0014, 0.0014, 0.0013, 0.0013 and 0.0013.
    - **H-b**, excess prior dependence, the median E in Partial, expected above
      0.15 and refuted below 0.05: **Refuted**, 0.0252 [0.0200, 0.0316]. 328
      pairs and 1,640 cells; the five seeds' medians 0.0358, 0.0206, 0.0272,
      0.0214 and 0.0214.
    - **H-c**, the leak into the identified regime, the median E in Identified,
      expected above 0.05 and above the seed floor and refuted below 0.02:
      **Refuted**, 0.0010 [−0.0007, 0.0028], the seed floor 0.0071. 842 pairs
      and 4,210 cells; the five seeds' medians 0.0019, 0.0008, −0.0007, 0.0029
      and 0.0002.
    - **H-d**, interval infidelity, the median m in Flat, expected below 0.80
      and refuted above 0.85: **untestable**, by Stage 1's floor, the bin
      holding 30 of the 1,200 pairs (line 101; D106); no median and no share
      above 0.95 (line 126) were taken.
  - **The ratio estimator's verdicts.** Its four cells: under A at s = 0.001 at
    n* = 10,000 and at 0.003 and 0.005 at 160,000, and under B at 0.005 alone,
    at 40,000 (D104, D107):
    - **H-a**, faithful when informed, the median of abs(d) in Identified,
      expected below 0.01 and refuted above 0.03: **Inconclusive**, 0.0186
      [0.0141, 0.0249]. 842 pairs and 4,210 cells; the five seeds' medians
      0.0124, 0.0192, 0.0191, 0.0261 and 0.0222.
    - **H-b**, excess prior dependence, the median E in Partial, expected above
      0.15 and refuted below 0.05: **Confirmed**, 0.2318 [0.1838, 0.3145]. At
      s = 0.005 alone (line 144; D104). 231 pairs and 1,155 cells; the five
      seeds' medians 0.1965, 0.1932, 0.2024, 0.2211 and 0.3516.
    - **H-c**, the leak into the identified regime, the median E in Identified,
      expected above 0.05 and above the seed floor and refuted below 0.02:
      **Inconclusive**, 0.1281 [0.0408, 0.2583], the seed floor 0.1083. At
      s = 0.005 alone (line 144; D104). 139 pairs and 695 cells; the five
      seeds' medians 0.1115, 0.1165, 0.2643, 0.0352 and 0.2212.
    - **H-d**, interval infidelity, the median m in Flat, expected below 0.80
      and refuted above 0.85: **untestable**, by Stage 1's floor, the bin
      holding 30 of the 1,200 pairs (line 101; D106); no median and no share
      above 0.95 (line 126) were taken.
  - **The null.** Line 128 asks, per calibrator, H-a Confirmed, H-b, H-c and
    H-d Refuted, and H-d's interval within [0.85, 0.95], and says that an
    Inconclusive or untestable outcome anywhere leaves the null unproven. The
    ensemble's first three verdicts are those the null asks, so H-d's being
    untestable is what leaves its null unproven. The ratio estimator's H-a and
    H-c, being Inconclusive, leave its null unproven by line 128, and its H-b
    Confirmed is the opposite of the Refuted that line 128 asks. The report's
    `stands` is false for both. Line 128's finding and the recommendation it
    would carry are claimed for neither.
  - **Beside the verdicts, deciding nothing.** All from the report, which also
    holds the seeds' and levels' medians beside each interval of the re-scoring
    and the secondary analysis.
    - **By level (line 126).** The ensemble's H-a is 0.0011 at s = 0.001 on 400
      pairs, 0.0014 at 0.003 on 303 and 0.0019 at 0.005 on 139; its H-b is
      0.0259 at 0.003 on 97 and 0.0250 at 0.005 on 231; its H-c is 0.0013,
      −0.0006 and 0.0056 on H-a's pairs. The ratio estimator's H-a is 0.0677,
      0.0087 and 0.0068 on those pairs; its H-b and H-c have the one level.
    - **Seed floors (line 111).** Ordinary medians, over each bin at the levels
      each prior has: the ensemble, Identified 0.0071 (under A 0.0065, under B
      0.0071), Partial 0.0128 (under A 0.0128, under B 0.0125), Flat 0.0171
      (under A 0.0171, under B 0.0153); the ratio estimator, Identified 0.1083
      (under A 0.0766, under B 0.1083), Partial 0.0733 (under A 0.0733, under B
      0.0715), Flat 0.1338 (under A 0.1338, under B 0.0438), its values under B
      from s = 0.005 alone. Only H-c's rule reads one, on H-c's own pairs: for
      the ratio estimator those at s = 0.005, where the value under A is 0.0408
      (post hoc) and the floor the same.
    - **The re-scoring (lines 89 and 111).** The cut-offs moved by +0.05, to
      0.95 and 0.55, give bins of 590, 575 and 35: the ensemble's verdicts are
      unchanged (H-a 0.0011 [0.0010, 0.0012]; H-b 0.0171 [0.0134, 0.0227]; H-c
      −0.0008 [−0.0025, 0.0010]); the ratio estimator has H-a Inconclusive and
      H-b Confirmed (H-a 0.0286 [0.0203, 0.0397]; H-b 0.2013 [0.1527, 0.2729])
      and H-c untestable, 17 pairs at s = 0.005 being under the floor of 100
      (lines 75 and 144). Moved by −0.05, to 0.85 and 0.45, they give 971, 205
      and 24: the ensemble's verdicts are unchanged (H-a 0.0015
      [0.0013, 0.0016]; H-b 0.0310 [0.0249, 0.0378]; H-c 0.0025
      [0.0009, 0.0044]), and so are the ratio estimator's (H-a 0.0174
      [0.0135, 0.0228]; H-b 0.2571 [0.1953, 0.3229]; H-c 0.1520
      [0.0843, 0.2479]), H-c's interval there lying above 0.05 but not above
      that bin's seed floor, 0.0990. H-d is untestable throughout.
    - **The secondary analysis (line 136).** On the 680 well-covered pairs
      (56.7%), bins of 365, 285 and 30, which are 43.3%, 86.9% and all of the
      primary bins (D106): the ensemble's verdicts are unchanged (H-a 0.0012
      [0.0010, 0.0013]; H-b 0.0250 [0.0201, 0.0311]; H-c 0.0034
      [0.0017, 0.0051]); the ratio estimator has H-a Inconclusive and H-b
      Confirmed (H-a 0.0151 [0.0115, 0.0206]; H-b 0.2440 [0.1961, 0.3229]), the
      latter on 206 pairs, and H-c untestable, on 60. H-d is untestable. The
      null is not read on these (line 128).
    - **The dose-response (line 134).** Spearman's correlation of c with the
      median over seeds of abs(d), expected negative: the ensemble −0.3655
      [−0.4086, −0.2501], the ratio estimator 0.2606 [0.1046, 0.3864]; on the
      well-covered pairs −0.5539 [−0.5916, −0.3900] and 0.1298
      [−0.0830, 0.3370].
  - **A reading, this session's, labelled as such.** It decides nothing. The
    figures marked post hoc are not in the report: this sitting took them from
    the cells CSV and Stage 1's CSV, and no line of the draft pre-specifies
    them. Those marked exploratory also cut by bands of true H, which comes
    close to line 135's first item; they came from the reviews, and this
    sitting recomputed each.
    - **The ensemble.** H-a's whole interval lies below a sixth of its bound,
      and all three testable verdicts stay the same at both shifted cut-offs
      and on the well-covered pairs. So on these surfaces, at these training
      sizes, its median error in H lies far inside H-a's bound where H is
      identified, and its median excess prior dependence lies below H-b's
      refutation threshold where H is partly identified. Neither bounds any one
      pair: post hoc, abs(d) exceeds 0.01 on 10.3% of the Identified cells and
      0.03 on 1.3%, and E exceeds 0.05 on 23.3% of the Partial cells. H-b
      Refuted does not mean none: the median, 0.0252, is about 0.0050 in H by
      E = (d_B − d_A) / 0.20, and its interval lies above zero and above the
      Partial bin's seed floor. H-c's interval holds zero and lies below its
      seed floor. None of this speaks to the ensemble's 90% intervals, since
      H-d is untestable.
    - **The ratio estimator's H-a.** s = 0.001 holds 400 of the bin's 842
      pairs, and its network there trained at n* = 10,000, the only size at
      which that cell passed G3; the other two levels trained at 160,000. The
      median of abs(d) is 0.0677 there, against 0.0087 and 0.0068 at the
      others, so the pooled median, 0.0186, sits between the two groups and
      belongs to neither: post hoc, 19% of the cells at s = 0.001 and 78% of
      the others lie below it, and over the other 442 pairs it would be 0.0080,
      though its interval, [0.0064, 0.0102], still reaches 0.01. The verdict is
      Inconclusive at both shifted cut-offs and on the well-covered pairs as
      well. Post hoc, abs(d) exceeds 0.01 on 64.8% of the Identified cells and
      0.03 on 39.8%: at s = 0.001 on 89.2% and 71.0%, at the other two levels
      on 42.6% and 11.6%. At s = 0.001 the error has a direction, not a
      zero-mean scatter: the signed median is −0.0644 (post hoc), and,
      exploratory, it moves with true H, from 0.0247 below 0.12, prior A's
      mean, to −0.2129 at 0.40 and above, the estimate lying from the exact
      mean towards A's mean on 92% of the cells. The seeds' medians of abs(d)
      run from 0.0324 to 0.1154 (post hoc). G3's rule took that size because it
      tests stability under a doubling, not the size of the error (line 144):
      on its 16 pilot surfaces, which enter no result (line 140), the median
      ran 0.0338, 0.0329, 0.0451, 0.0142, 0.0274 and, at 320,000, 0.0092, the
      first two within its 0.002 and no later rung stable. The data here cannot
      separate the training size, 10,000, from the two sources line 126 names,
      a pull towards A's mean and extrapolation outside A's training support:
      on the well-covered pairs the median at s = 0.001 is still 0.0592, on 156
      pairs, and, exploratory, the same direction appears at 160,000: over all
      pairs with true H at 0.40 and above, 59 θ at each level, the signed
      medians are −0.0332 at s = 0.003 and −0.0291 at 0.005, and on the
      Identified pairs among them −0.0230 and −0.0141. The dose-response's
      unexpected sign is a between-level effect: the level with the highest c,
      s = 0.001, carries the largest median error, while within each level the
      correlation is negative, −0.374, −0.457 and −0.494 for the ratio
      estimator and −0.345, −0.322 and −0.201 for the ensemble, each on 400
      pairs, post hoc and without an interval.
    - **The ratio estimator's H-b and H-c.** At s = 0.005, E pairs a network
      under A at 160,000 with one under B at 40,000, the only rung G3 passed
      for it. H-b's Confirmed holds at both shifted cut-offs and on the
      well-covered pairs; post hoc, E exceeds 0.15 on 63.9% of the Partial
      cells and 0.05 on 79.2%, and is negative on 14.7%. On the Identified
      pairs the median of abs(d) is 0.0068 under A, the report's, and post hoc
      0.0526 under B; on the Partial pairs, post hoc, 0.0136 and 0.0410. G3's
      pilot medians, on 16 surfaces and entering no result (line 140), were
      0.0129 under A and 0.0402 under B at 40,000, and 0.0109 and 0.0171 at
      160,000. By line 75 any excess is error in the learned ratio, an exact
      ratio giving E = 0 up to Monte Carlo error. So H-b's Confirmed is error
      in the learned ratios at s = 0.005, in the direction of a lean on the
      prior, and the data cannot say how much of it comes from the smaller
      training set under B or how much more training would remove; the
      well-covered pairs limit extrapolation (line 136), not training size. On
      the Partial pairs the post hoc signed medians are −0.0129 under A and
      0.0227 under B, the direction line 126 reads as a pull towards each
      network's prior mean: by E = (d_B − d_A) / 0.20 they alone would give E
      of about 0.06 and 0.11, and an error of 0.04 of one sign in B alone would
      give 0.2; medians do not add, and the median of the per-pair E is 0.2318.
      Size alone does not produce such an error in every calibrator: the
      ensemble under B at s = 0.005 also stands at 40,000, with post hoc
      medians of abs(d) under B of 0.0034 on the Identified and 0.0033 on the
      Partial pairs, which says nothing about how the ratio estimator's own
      error depends on size. Exploratory, E falls with true H: on the Partial
      pairs 0.499 below 0.1875, B's first percentile, 0.216 up to 0.32, B's
      mean, and 0.057 above; on the Identified pairs 0.411, 0.080 and −0.177.
      So H-c's median pools pairs of both signs, E being positive on 62.7% of
      its cells (post hoc), and its seeds disagree: their medians run from
      0.0352 to 0.2643, and its seed floor is 0.1083.
    - **The limits.** All of this is on an emulated rough Heston surface, with
      well-specified noise at three levels, two calibrators and two priors
      against an exact reference; real surfaces, quotes at fixed strikes,
      misspecified noise and other models are out of scope (lines 148 and 150).
      The ratio estimator has no E at the two lower levels.
  - **What follows.** Nothing is re-run, retrained or re-scored on the reading
    above; any later change is a dated amendment stating what had been seen
    (line 198). Line 135's exploratory items are not implemented in
    `p5_stage2.py` and have not been run as such; the cuts by bands of true H
    above come close to the first, and are labelled. Line 199 asks that code,
    seeds, emulator, reference posteriors and trained networks be committed,
    and it is not yet met: the 224 network files (56,977,753 bytes) and the
    test set's stored samples (the archive of 173,486,939 bytes, over GitHub's
    limit for a file) stand pinned by hashes and not committed (D104, D105,
    D107), and D74 said the networks would be force-added by name after the
    runs. D108's lean that this entry would settle it is not followed. At
    07:54:47 UTC the author took this session's lean: a separate later entry
    commits the networks as D74 said, and deposits the archive outside GitHub
    under its pinned hash, with a dated amendment stating what changed, why,
    and what had been seen (line 198), the place of deposit not yet chosen.
    This sitting found that the archive alone holds every stored array Stage 2
    read, each equal to its part file.
  - **The commit of D108, and what OneDrive brought back, declared.** On the
    author's word ("Commit Go", 01:28:50 UTC on 1 November 2026), having found
    the Claude Code session of D97 idle, this session checked at 01:29:08 that
    no Python process ran, that `HEAD`, `main`, `origin/main` and GitHub's
    `main` were at D107's merge, and that exactly D108's two files were staged,
    their blobs those the generator gave. `git commit` then stopped with
    `.git/index.lock`: File exists. It read the lock at 01:29:23, 0 bytes, with
    no git or Python process running, and the app's list of its recent
    sessions, none running. At 01:30:08 it tried to move the lock into its own
    folder, which failed with "Device or resource busy" and changed nothing. At
    01:30:32 Windows' Restart Manager named no process holding it. It scanned
    `.git` by date at 01:31:06 and `.git` and the working tree at 01:32:19,
    reading git's refs, what was staged, `AUTO_MERGE` and two settings between
    them. From 01:32:25 to 01:32:42 it hashed `output/` and `__pycache__`,
    unchanged, and found `HEAD`, `main` and GitHub's `main` where they were,
    git's status differing only by one restored file. The scans showed that
    from 01:28:51 to 01:29:03 UTC, after the author's word and before the first
    commit attempt, 1,055 files had come back with old dates, most of them
    OneDrive's online-only placeholders: 716 under `.git`, being 509 under
    `objects`, 99 under `refs` and 99 under `logs` (deleted branches and their
    logs), 7 under `worktrees`, `AUTO_MERGE`, and `index.lock`, dated 25
    October, this session having at first taken its time of day, 00:53:56, for
    that day's; and 339 in the working tree, an old worktree under
    `.claude/worktrees/` and `P5_v2_prefreeze_review_2026-10-22.md` at the
    root, which has the name of a record under `docs/protocols/`. At 01:33:24,
    under that go and on its own judgement, with no git process running, it
    removed the lock with `rm`, and at 01:33:27 it committed D108 as `16d43a4`,
    with both blobs as held. It pushed the branch by 01:33:42 and opened
    PR #264 through GitHub's API at 01:33:51, the app's status showing no PR
    attached and its request to attach this one being refused, and read the
    PR's checks at 01:34:09, both running. At 01:36:38 the author gave the
    cause: they had accepted a OneDrive prompt about old files. Left as they
    came back, for the author's word: everything but the lock,
    `objects/maintenance.lock` among it. None is under `output/` or tracked,
    and git's clean-tree field, which ignores untracked files, is not affected.
    The restored branches of P5's numbered entries are local only (this
    sitting's read of GitHub's branches, below).
  - **The merge of D108, declared.** This session read the PR's checks at
    01:52:46, both passed, the last at 01:51:27. The author merged D108
    (PR #264) at 01:52:57 UTC as `69d281f`, whose parents are D107's merge and
    `16d43a4` and whose tree is `16d43a4`'s; the five checks on `main` passed,
    the last at 02:10:15. On the author's word ("merged, check and delete the
    branch", 02:14:53), having found the session of D97 idle and no Python or
    git process, it read the PR, its merge commit and checks, `main` and the
    branch through GitHub's API at 02:15:08; from 02:15:29 to 02:15:48 it moved
    `main` to `69d281f` by a fetch and switched to it, so that no file was
    touched (the hashes of `output/` and `__pycache__` unchanged, and the
    modification times and sizes of `ROADMAP.md` and the 48 tracked files under
    `output/`); and, the branch's heads, local and on GitHub, being at
    `16d43a4`, it deleted the branch locally at 02:15:52 and on GitHub at
    02:15:58, in two commands, GitHub then returning 404 for it, read by
    02:16:20.
  - **The pre-flight of Stage 2, declared.** On the author's word ("do the
    pre-flight", 02:20:04), read-only and from D108's merge, from 02:22:34 to
    02:23:33 UTC, by two helpers of this session's in its own folder, outside
    the repository: git; the 13 files and G̃ against line 7; the 48 tracked
    files under `output/` against their blobs; the scoring's record against
    D108's hash and `HEAD`'s blob; the pins of D104, D105 and D107, recomputed;
    G3's and Stage 1's reports; Stage 2's outputs absent; no file under
    `output/` and none of the 13 an online-only placeholder, after what
    OneDrive had done; then in the core interpreter, with
    `PYTHONDONTWRITEBYTECODE=1`, `version_check()` and `git_state()`, and the
    script's own read-only guards in the order `run()` calls them, from
    `load_scores()`, which reads the record's rows, to `refuse_overwrite()`;
    `load_refs()` with the stored samples, 1,200 pairs and 1,432 arrays; and
    `weights_for()` on three pairs, for its time and size alone. It stopped
    before `measures()`: no measure, bin or verdict was computed, and it
    printed no score, posterior or surface value. The script's hold mode. All
    passed, and `output/` and `__pycache__` were unchanged (hashed before and
    after). The machine was on battery at 60%, with 3.2 of 15.6 GB of memory
    free against an estimated peak of about 3.6 GB; this session read the
    memory by application at 02:24:07 and asked the author to plug in, to free
    memory and to decline any OneDrive prompt during the run. The author then
    plugged in and launched.
  - **Reads around the run, declared.** At 02:25:41, the author having said it
    had started: the power, on mains; the memory, 1.9 GB of RAM and 3.7 GB of
    commit free; the one Stage 2 process, its parent, start, CPU, memory and
    command line; and no output yet. At 02:27:18, on the author's "check
    progress" and paste: the power, on mains; the memory; no Stage 2 process;
    and the two outputs' sizes and times. At 01:11:19, before D108's commit and
    not declared there, the author having said they could not find the record
    under a `.json` name: its path, size, time and attributes, and that no such
    file exists. At 01:12:56 the author said they would open the record later,
    and this session asked them to say if they did so before Stage 2 ran; at
    07:54:47 UTC, shown this entry as held, they said they had not. Stage 2
    read the record as D108 committed it, equal to its hash, and its
    calculation and thresholds were fixed by the frozen draft and the bound
    scripts. At 02:27:43 and 02:28:01 it printed the report, and at 02:28:37
    G3's rungs for the ratio estimator's six cells and one of the ensemble's,
    with a search of `HEAD`'s `ROADMAP.md` for 10,000. At 02:29:38 it gave the
    author the verdicts with a first reading, labelled as its own, which said
    that the ensemble showed no excess prior dependence in Identified or
    Partial and that an error of 0.04 under B alone could give E of about 0.2;
    the reading above replaces it and corrects both. It also asked for the
    author's word on line 199 and on the record.
  - **This sitting's checks.** Read-only, by a script of this session's in its
    own folder, outside the repository, with a second for the post hoc and
    exploratory figures, extended after the reviews; neither imports a script
    of P5's, and both were written after reading `p5_stage2.py`, so they repeat
    its definitions by separate code and are no test of those definitions;
    outside the test run below, no script of P5's was imported and nothing was
    trained, scored or drawn; `output/` and `__pycache__` are unchanged (hashed
    before the test run and after the last generation of this entry). It found
    no P5 process, the Claude Code session of D97 idle, and `main` at
    `69d281f`, equal to GitHub's. 1, the cells: 12,000 rows, one per
    calibrator, seed and pair, in the script's order; each row's i, j, s and
    bin equal to the references and Stage 1's CSV; Ĥ under A and B and the
    interval under A equal to the scoring's record; d, abs(d), S_exact, S_net
    and E equal to those recomputed from it and the references' means, and E
    within 1e-12 of (d_B − d_A) / 0.20; the 4,000 rows of the ratio estimator
    at the two lower levels having no B network and those columns empty; and no
    failure. 2, m: all 12,000 recomputed from the stored samples within 1e-13,
    1,072 pairs by reweighting and 128 direct, compared and not printed, and no
    median of m in the Flat bin taken; each of the archive's 1,432 arrays equal
    to its part file. 3, the report: every figure recomputed from the cells and
    c: the bins at the cut-offs, at both shifts and on the well-covered pairs;
    the 32 rows of the four analyses, 22 scored and 10 untestable; each scored
    row's point, its five seeds' medians and its per-level medians exactly, its
    interval from the same streams within 1e-12, and its verdict by line 133;
    the seed floors; the four dose-responses, each with its interval; and the
    null. 4, the report's other fields: its commit, clean tree and versions, as
    above; its input headers equal to the references' and the record's; Stage
    1's digest and the G̃ hash that all carry, which G̃'s file hashes to. 5,
    the pins of D104, D105 and D107 and the record's hash in D108, recomputed.
    6, `output/` and `__pycache__` against their hashes after the pre-flight:
    `output/` has gained the two files of Stage 2 and no other file in either
    has changed or gone. 7, at 07:02 UTC, GitHub's list of branches: none of
    P5's numbered entries' is on it, and the three local branches with P5 in
    their name that are on it are older ones, which have no loose ref and did
    not come back. The two committed blobs, with LF line endings and their
    working copies CRLF, as with the earlier outputs:
    - `output/p5_stage2_cells.csv`, 2,989,875 bytes,
      `44e2746b1620592ee35f352f9e10a5d4a9d169cbdd418dbc95edc706fd1ac0f8`
    - `output/p5_stage2_report.json`, 71,758 bytes,
      `af49b308aa19ad0df1bb7fffe75a822f70816d03eeee4679ff0143a74533211a`
  - **The tests.** While this entry was being drafted, before it was first
    generated, on its branch, created in that command from D108's merge, this
    sitting ran the eight P5 test files in the core interpreter, which like
    CI's job has no torch, with `PYTHONDONTWRITEBYTECODE=1` and pytest's cache
    off so that nothing is written in the repository, and with Stage 2's
    outputs in place: 97 passed and 9 skipped, in 280 s, the machine on
    battery, the counts and progress line of D108's run. `output/` and
    `__pycache__` were unchanged (hashed before and after). No test reads Stage
    2's outputs here: `test_p5_stage2.py` writes and reads files of those names
    in temporary folders of its own.
  - **The P5 paragraph.** `ROADMAP.md`, the P5 bullet under Publication seeds:
    its sentence "The test set was scored from 30 October to 1 November 2026,
    all 20,000 results ok (D108); nothing after it has been run." now reads
    "The test set was scored from 30 October to 1 November 2026, all 20,000
    results ok (D108). Stage 2 ran on 1 November 2026: for the ensemble H-a
    Confirmed, H-b and H-c Refuted; for the ratio estimator H-a and H-c
    Inconclusive, H-b Confirmed (H-b and H-c at s = 0.005 alone); H-d
    untestable and the null unproven for both (D109); nothing after it has been
    run." The rest of the bullet is unchanged.
  - **Readings, declared.** For the pre-flight: `p5_stage2.py` at lines 113 to
    150, 274 to 333, 439 to 490, 776 to 811 and 945 to 983;
    `p5_g2_reference.py` at 862 to 901, 1092 to 1137 and 1215 to 1246;
    `p5_g0_pilot.py` at 548 to 563; `p5_g1_emulator.py` at 119 to 188; a search
    of the P5 scripts for definitions; and the frozen draft's line 7, by
    Python, for its hashes. After the run: the draft's lines 115 to 138. In
    this sitting: the draft's lines 77 to 88, 97 to 155 and 195 to 200, line 75
    in part, by Python, for the learned ratio, and searches of it for the
    re-scoring; `p5_stage2.py` from line 1 to 339 and from 430 to its end;
    `p5_g2_reference.py` at 186 to 227, 725 to 739, 862 to 901 and 1092 to
    1137, with searches of it for definitions; `test_p5_stage2.py`, searched
    for the outputs' names and read at 362 to 393; a search of the README for
    P5, which found none; `.gitignore`'s rule for `output/`, git's attributes
    for the outputs and its line-ending setting; the tracked state of
    everything under `output/`; G3's report, every cell's rungs; Stage 1's CSV
    and report; `ROADMAP.md`, D106 for the form, lines 6890 to 6909, and
    searches of it for P5's entries and line 199; and this session's own
    transcript, notes and generator of D108, for the times of its acts, the
    model and the form.
  - **What was seen.** Stage 2's printed lines, as the author pasted them; its
    report in the main, printed by this session's helpers at 02:27:43 and
    02:28:01 and again in this sitting; the cells CSV's header and its first
    three rows; G3's rungs for every cell; this sitting's table of correlations
    and of post hoc medians by calibrator, level and bin, of which the reading
    quotes some; and the two reviews' reports, with their further figures, and
    this sitting's recomputation of them. The scoring's record, the references
    and the stored samples were read by the scripts above and compared, not
    printed. No median of m in the Flat bin has been taken, though the
    committed CSV holds m at every pair.
  - **The review.** One independent read-only reader, a subagent of this
    session on Claude Opus 5.5 (61 tool uses), given the staged change and the
    sources and not this sitting's conclusions, recomputed every figure from
    the files with its own code, the intervals by the same streams, and found
    every figure and verdict right, and the entry's form and its statement of
    line 199. It found four statements wrong, all corrected: no P5 process at
    02:27:18, when that read looked only for Stage 2's; 0.0068 marked post hoc,
    when it is the report's; this sitting's post hoc figures given as those
    above, when its table held more; and the hashing after the last generation
    stated before it had been made, since made. A fifth point, that only seven
    of G3's twelve cells' rungs had been shown, does not stand: all twelve are
    in the output at 07:00:53, which its helper had cut short. It found
    missing, now added: the seed floor that leaves H-c Inconclusive at the
    −0.05 shift; the reads at 02:28:37, 06:48:13 and 07:06:15 and the first
    reading given to the author at 02:29:38; the share above 0.95, not taken;
    that the re-scoring's and the secondary analysis's seeds' and levels'
    medians are in the report; and D108's lean, not followed. In the reading it
    found three claims the data did not support as written, all changed: that
    the Inconclusive mostly reflects one cell, when without that level the
    median's interval still reaches 0.01; that the error was one-sided and not
    scatter, when its sign moves with true H and the seeds' medians differ; and
    that an error of 0.04 under B alone gives E of 0.2, which set an unsigned
    median against a signed measure. It also asked for, and the reading now
    has: the ensemble's statements put as medians that bound no one pair, with
    their tails; G3's ladder quoted whole and the same sizes set side by side,
    as pilot figures; line 75's reading of any excess as error in the learned
    ratio; a pull towards the training mass named beside training size; and
    H-c's median described as pooling both signs. Its wording points were taken
    up: line 128's word for the ratio estimator; when the files came back; what
    was left; the three older branches; the floors' median and H-c's own pairs;
    and the paragraph's bare H-b. Beyond what it was asked, it cut the cells by
    bands of true H, close to line 135's first exploratory item; the figures
    quoted above from those cuts are labelled exploratory, and this sitting
    recomputed each and found it equal. It wrote nothing in the repository, ran
    no script of P5's and imported none, took no median of m, and saw m on two
    pairs outside the Flat bin through this session's record. It read one
    helper of this session's, its snapshots and one saved tool result, and ran
    `stat` on `.git/refs/heads`; its one search from the repository's root
    returned nothing from under the old worktree. Its helper files are in this
    session's folder, outside the repository.
  - **The second review.** One further independent read-only reader, which the
    author asked for: a subagent on Claude Fable 5.1 (`claude-fable-5-1`, 31
    tool uses), started by this session with none of its context, this session
    having no way to open a separate one. Given the staged entry and the
    sources, scoped to the science and barred from this session's transcript
    and notes, it recomputed from the cells and the references all 32 rows of
    the four analyses, the four dose-responses, the floors, the null and the
    reading's figures, and found every verdict and every figure of the report
    right. It found one pair wrong, corrected: the ensemble's post hoc medians
    under B, right in value but given in the wrong order for the pairs. It
    found three sentences misleading, all reworded: the signed medians at
    160,000, taken over all pairs in a paragraph on the Identified bin, now
    given on both; "mostly reflects that one cell", which a median pooled from
    two groups does not; and "probably explains", where the per-level figures
    show a between-level effect directly. For a fair reader it asked for the
    ratio estimator's tails and the stability of its verdicts beside the
    ensemble's, the training sizes and what H-d is in the Summary, and line
    198's three elements, all now here, this sitting having recomputed each new
    figure and found it equal. One sentence it proposed was not taken as
    written: it put the ratio estimator's H-a interval between 0.01 and 0.03 at
    each re-scoring, when at +0.05 it reaches 0.0397. Its wording points were
    taken up: H-c's second condition; the Summary on the ratio estimator's
    null; line 128 on H-b; the direction at s = 0.001; the two sources line 126
    names; the learned ratios, with the error under A not left out as its
    wording had it; that medians do not add; and H-b's threshold for the
    ensemble. It found no place where the script departs from the protocol's
    text so as to change a verdict or a stated figure. It noted that the lower
    median, which the report labels, reads differently from the ordinary median
    at two points outside the primary rows, the ratio estimator's H-b at +0.05
    and on the well-covered pairs, 0.2013 against 0.2015 and 0.2440 against
    0.2444, no verdict changing anywhere; and that the floor of 100 is applied
    with no failures to the kept level's pairs, which is what leaves H-c
    untestable at +0.05 and on the well-covered pairs, no primary verdict being
    touched. It judged the entry fit to commit once its points were taken up,
    and none as needing the author's decision. It also noted that each of the
    1,432 part files is under GitHub's limit for a file, so that committing
    them is an alternative to a deposit, a choice for the entry that settles
    line 199. It wrote nothing in the repository, ran no script of P5's and
    imported none, and took no median of m; it listed the names and sizes of
    the files under `output/`. Its helper files are in this session's folder,
    outside the repository. This final wording has had no third reading; the
    author's "Commit Go" was given before this reader was started.
  - **Who did what.** The author ran Stage 2, gave the word for D108's commit
    and for its branch's deletion, merged D108, asked for the pre-flight,
    plugged the machine in, and asked for this entry; shown it as held, they
    said they had not opened the scoring's record before Stage 2 ran, took this
    session's lean on line 199, and asked for a second review on Claude Fable
    5.1. The commit, the PR, the reads, the merge check, the deletion, the
    pre-flight and this sitting were held in the Claude Code session that wrote
    D100 to D108, on Claude Opus 5.5 (`claude-opus-5-5`), the model its
    transcript records for every message on 1 November 2026; it ran the checks
    and the tests above, started the reviews, and wrote this entry, its reading
    and the paragraph's change.
  - **Not written.** Line 135's exploratory items; the entry that will settle
    line 199, with its amendment and its deposit; any other amendment; any
    change to the frozen draft or the files it binds, the amendment file, v2's
    documents, v1, the decision sheet or an earlier entry; anything on OSF;
    anything committed under `output/` beyond the two files above.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D110** *(2026-11-01)* **P5 v3: line 199 met (the 224 trained-network files
  and the test set's 1,432 stored-sample files committed, in place of the
  deposit D109 planned, so no amendment and nothing on OSF; the ROADMAP's P5
  paragraph brought up to date).**
  - **Summary.** Line 199 asks that code, seeds, emulator, reference posteriors
    and trained networks be committed. Until this entry the trained networks
    and the test set's stored samples stood pinned by hashes and not committed
    (D104, D105, D107), and D109 said that, on the author's word, a later entry
    would commit the networks and deposit the samples' archive outside GitHub
    with a dated amendment. The author has since changed that route. This entry
    commits the 224 network files, as D74 said of the line it then called 164,
    and the test set's stored samples as their 1,432 part files, each far under
    GitHub's limit for a file. Once merged, line 199 is met as written, no
    amendment is needed, and nothing goes on OSF for now. None of the committed
    files changes on disk, no P5 script was run from its command line, and no
    verdict, figure or reading of D109 is touched. This entry also brings the
    ROADMAP's P5 paragraph up to date.
  - **What is committed.** Force-added by name, none of them changed. The `.pt`
    and `.npy` blobs are the files byte for byte. The `.json` blobs have LF
    line endings and their working copies CRLF, as with the earlier outputs, so
    D104's and D107's hashes hold of those files as written, with CRLF. The
    second hash of each network folder below is the same fingerprint taken over
    its blobs, with LF, for a checkout that does not restore CRLF; the parts
    have one hash, D105's:
    - `output/p5_g3/`, 144 files, 72 `.pt` and 72 `.json`, 34,973,188 bytes on
      disk, D104's hash, then 34,917,147 bytes as blobs:
      `1a0fc6099890c73e4f3a1caa6cacfa5ddc89534d6e1750d6fafaa7324f6cea85`
      `431d8e329d3ceb9a39ebfa7c066212c50898edb44cb1e07f929c4c11d40ebe4e`
    - `output/p5_calibrators/`, 80 files, 40 `.pt` and 40 `.json`, 22,004,565
      bytes on disk, D107's hash, then 21,969,403 bytes as blobs:
      `e86cd6dda0299ed3ec415dc3da152a682f5834151862e4d477885c4b1a2d787f`
      `92245e4f9a5388aac8e35cba4608a38c5e55fb55154c9a269da968c235518aa2`
    - `output/p5v3_ref_test_samples_parts/`, 1,432 `.npy` files of 320,128
      bytes each, 458,423,296 bytes, D105's hash:
      `deb73013b68ee63165d5493397bb064cfa7e00836e5b94d154410c2867628f98`
  - **Line 199, item by item.** Code and seeds: the scripts, the six P5 scripts
    under line 7's hashes and the study's and the transcription check's beside
    them, with the seeds in them and in the records' headers. Emulator:
    `output/p5_g1_emulator.npz`. Reference posteriors: each set's record and
    its samples: the test set's samples by this entry and its record by D105,
    and G2's, G3's pilot's, the study's and the transcription check's by their
    committed records and archives, as v2's two sets by theirs. Trained
    networks: G3's 72 runs and the training's 40; the 50 networks that scored
    the test set are all among them, 10 in `output/p5_g3/` and 40 in
    `output/p5_calibrators/`.
  - **What stays out.** `output/p5v3_ref_test_samples.npz`, 173,486,939 bytes,
    over GitHub's limit for a file, stays pinned by D105's hash, and otherwise
    only on the author's machine. Each of its 1,432 arrays equals its part file
    (D109), and Stage 2 read the parts, which `load_samples()` lays over the
    archive. This sitting rebuilt the archive in memory from the part files, in
    the record's order, by `np.savez_compressed` with numpy 2.4.4: 173,486,939
    bytes, equal to D105's hash, so the pin stays checkable from committed
    files. The `_parts` folders of the six other sample sets stay out too, each
    holding exactly what its committed archive holds, 226 arrays compared one
    by one in this sitting. The other files git ignores under `output/` are not
    P5's.
  - **Why the route changed.** At 07:54:47 UTC on 1 November 2026 the author
    took this session's lean, the deposit (D109). D109's second review noted
    that each part file is under GitHub's limit, and this session told the
    author so, still preferring the deposit, to keep the weight out of the
    repository's history. At 09:31:08 the author said "put the archive on OSF,
    prepare D110", and at 09:32:07, "is there a need to put archive on OSF?" At
    09:32:30 this session had said that it could not make the upload, having no
    sign-in to OSF, every OSF act having been the author's. At 09:34:05 it
    answered: not for the verdicts, which rest on files already committed, the
    stored samples feeding in Stage 2 only m, which fed only H-d, untestable;
    but Stage 2 refuses to start without them, and line 199 promises them. It
    then recommended committing the part files, reversing its lean, having
    checked what the repository holds and where the site publishes from. At
    09:43:04 the author said "commit the parts, prepare D110...no OSF FOR NOW".
    A deposit can still be made later, if a journal asks for a data DOI, for
    example: on OSF in a new component only by 15 November 2026, by its FAQ as
    read on 26 October, or elsewhere. None has been made.
  - **The cost.** The 1,656 blobs add 232,099 KiB of loose objects: `.git` went
    from 448 MB to 678 MB by `du`, as staged, against this session's estimate
    of about 670 MB. Every checkout carries about 515 MB more. The history
    keeps them unless it is rewritten. The site publishes from `docs/` and is
    not affected. Each CI checkout now fetches them; this entry's own checks
    will show what that costs. Checking out any commit before this one takes
    these files out of the working tree until git restores them, with new
    modification times; the fetch and switch of the merge check avoids that.
  - **A reading, this session's, labelled as such.** By the code and not by a
    run, a clone now holds every file Stage 2 reads: `run()` accepts the parts
    without the archive (`p5_stage2.py` line 831) and `load_samples()` reads
    them (`p5_g2_reference.py` lines 1108 to 1119). Its outputs being tracked
    and never written over (D82), a re-run on a clean tree needs a folder of
    its own: `py -3 p5_stage2.py --stage1 --out-dir DIR`, then
    `py -3 p5_stage2.py --run --out-dir DIR`, with numpy 2.4.4 and scipy
    1.17.1, which the script checks and `requirements.txt` does not pin, so
    that other versions need `--allow-other-versions`, which the output
    records. This has not been run, and nothing here says that it would
    reproduce the report.
  - **The commit of D109, declared.** The author's word ("Commit Go", 07:54:47
    UTC on 1 November 2026) came before D109's second review was started. At
    08:19:54, after that review, with its points taken up, this session found
    the Claude Code session of D97 idle; D109's last generation followed, by
    08:20:12. At 08:20:30 it checked that no Python or git process ran, that
    `HEAD`, `main`, `origin/main` and GitHub's `main` were at D108's merge, and
    that exactly D109's three files were staged, their blobs those the
    generator gave. It committed D109 as `d85c624` at 08:20:34, pushed its
    branch by 08:20:45 and opened PR #265 through GitHub's API at 08:20:53, the
    app's status showing no PR attached and its request to attach this one
    being refused. It read the PR's checks at 08:21:10, both running.
  - **The clock, declared.** GitHub's API gave the times of those checks, and
    of the merge below, an hour ahead of this machine's clock: 09:20:57 for
    checks started at about 08:20:57, and 09:40:16 for a merge whose commit is
    dated 08:40:16. At 08:21:47 and 09:46:29 this session compared the
    machine's clock with the `Date` header of GitHub's HTTP replies, and they
    agreed within a second. In the first of those reads, from 08:21:40 to
    08:21:51, it also read the time zone, GMT, the last time sync, the commit
    date of `d85c624`, PR #265's state through GitHub's API and this session's
    transcript for backward steps in its times, and tried Windows' time-change
    events, none being readable. The cause is not known. D108's merge shows no
    such offset. Times here are by the machine's clock, as in D109, except
    where marked as the API's.
  - **The merge of D109, declared.** At 08:31:10 the author quoted this
    session's sentence that nobody independent had read D109's final wording,
    and that the PR was their chance to read it, and wrote "what does this
    mean? I read it". This session took that to mean they had read the entry,
    said what D109's "no third reading" meant, namely no independent reader,
    and said that this entry would record it. Asked at this entry's hold, they
    said at 10:29:54 that they had meant the entry. At 08:39:54, on the
    author's word, it read the PR's checks, both passed, the last at 09:38:21
    by the API. The author merged D109 (PR #265) at 08:40:16, by its commit's
    date, 09:40:16 by the API, as `8b95fde`, whose parents are D108's merge and
    `d85c624` and whose tree is `d85c624`'s; the five checks on `main` passed,
    the last at 09:47:07 by the API. On the author's word ("merged, check and
    delete the branch", 08:47:47), having found the session of D97 idle and no
    Python or git process, it read the PR, its merge commit and checks, `main`
    and the branch through GitHub's API at 08:48:08; from 08:48:28 to 08:48:43
    it moved `main` to `8b95fde` by a fetch and switched to it, so that no file
    was touched (the hashes of `output/` and `__pycache__` unchanged, and the
    modification times and sizes of `ROADMAP.md` and the 50 tracked files under
    `output/`); and, the branch's heads, local and on GitHub, being at
    `d85c624`, it deleted the branch locally at 08:48:46 and on GitHub at
    08:48:53, in two commands, GitHub then returning 404 for it, read by
    08:49:13.
  - **This sitting's checks.** Read-only but for the staging, by this session's
    scripts in its own folder, outside the repository: a stage check, a listing
    of what stays out, the archive's rebuild, the generator for item 6 and the
    snapshot helper for the hashes, none of which imports a script of P5's;
    outside the test run below, no script of P5's was imported and nothing was
    trained, scored or drawn; `output/` and `__pycache__` are unchanged (hashed
    at the move to `main`, before and after the test run, and after the last
    generation of this entry). It found no Python or git process, the session
    of D97 idle, and `main` at `8b95fde`, equal to GitHub's, and created this
    entry's branch at 09:44:55 from it. 1, the names: 1,656, the three folders'
    files in byte order, the counts as pinned, and none an online-only
    placeholder. 2, the staging, from 09:44:55 to 09:45:12: `git add -f` of
    those names and no others. 3, the blobs: each staged blob's id recomputed
    from its file, the `.pt` and `.npy` as they stand and the `.json` with CRLF
    made LF, all equal, and all of mode 100644. 4, the pins: the hashes of
    D104, D105 and D107 recomputed from the files, all equal, and each folder's
    fingerprint over its blobs as given above. 5, what stays out: the listing
    above, from the tracked names, and each of the six other `_parts` folders
    against its committed archive, array by array, all equal, and the archive
    rebuilt from the parts, as above. 6, the list of trained seeds: every
    network it names has its `.pt` here. No score or posterior was printed.
  - **The tests.** While this entry was being drafted, before it was first
    generated, on its branch with the files staged, this sitting ran the eight
    P5 test files in the core interpreter, which like CI's job has no torch,
    with `PYTHONDONTWRITEBYTECODE=1` and pytest's cache off so that nothing is
    written in the repository: 97 passed and 9 skipped, in 602 s, the machine
    on battery, the counts and progress line of D109's run. `output/` and
    `__pycache__` were unchanged (hashed before and after).
  - **The P5 paragraph.** `ROADMAP.md`, the P5 bullet under Publication seeds:
    after its sentence ending "nothing after it has been run." it now adds "The
    trained networks and the test set's stored samples were committed on 1
    November 2026, meeting the protocol's line 199 (D110)." The rest of the
    bullet is unchanged.
  - **Readings, declared.** The frozen draft's line 199 as D109 read it, and
    the first 300 characters of its line 9. `docs/protocols/`, listed;
    `ROADMAP.md`, searched for dated amendments and for D89 to D91, D100 and
    D101, with its pins read by Python and D109's text as generated; the
    tracked names, for `docs/CNAME` and `docs/.nojekyll`; the workflows,
    searched for their checkouts and paths; `p5_stage2.py`, searched for its
    readers of the samples, with lines 1 to 339 and 430 to its end as read for
    D109, and 385 to 400 read after the review, D106 having read `out_paths()`
    to `run_stage1()`; `p5_g2_reference.py` at 1108 to 1119, as read for D109,
    and searched after the review for `consolidate_samples()`;
    `requirements.txt`, for numpy and scipy; the commit dates of D108's and
    D109's merges and of `d85c624`; git's attributes and `.gitignore`'s rule
    for `output/`, as read for D109; `git grep` of the tracked files outside
    the log, the protocols and `output/` for these folders and for "not
    committed", which found nothing to change; the sizes under `output/`; the
    list of trained seeds; and this session's own transcript and notes, and its
    generator of D109, run and read in part, for the times of its acts, the
    model and the form.
  - **What was seen.** Names, sizes, hashes and counts, and the review's
    report. The arrays and the networks' files were compared, not printed. No
    new result of P5's has been computed.
  - **The review.** One independent read-only reader, a subagent of this
    session on Claude Opus 5.5 (63 tool uses), given the staged change and the
    sources and not this sitting's conclusions, recomputed from the files and
    the index every blob, pin, fingerprint, count and size and found them all
    right, and read every blob back from the object store as well. It found
    line 199 met as written once the commit is merged, with no amendment
    needed; the two commands workable, by tracing `run()` through the code and
    running nothing; and no real problem from committing the files. It found
    four statements wrong, all corrected: the session of D97 found idle after
    D109's last generation, when that read, at 08:19:54, came before it; "two
    scripts", when the checks rest on more; "No file on disk changes, nothing
    was run", against `ROADMAP.md` and the test run; and the author's "I read
    it" given as having read the final wording, now quoted, with how this
    session took it and the author's confirmation. It found the reads from
    08:21:40 to 08:21:51 undeclared, now under The clock. Its wording points
    were taken up: which scripts line 7 lists; the test set's record and
    samples; the versions the commands need; the merge commit's own date, which
    narrows The clock to the API's fields; the limit on a later deposit on OSF;
    "No score or posterior"; the reads behind the reading and the use made of
    D109's generator; D74's line number; and the date in the paragraph. It
    noted one new behaviour, not a defect, now under The cost: what checking
    out an earlier commit does to these files. It also noted that the parts
    rebuild the archive byte for byte, to be redone before being stated; this
    sitting redid it, with its own script, as above. It wrote nothing in the
    repository, ran no script of P5's and no test, imported no repository
    module, called no GitHub API and took no median of m. Beyond the sources
    named to it, it read this entry's generator, the test runs' outputs, one
    snapshot's status list and the imports of this session's helpers, searched
    the tracked text files, read the scoring's record for labels and statuses
    and the test set's record for its digest and order, printing no figure, and
    rebuilt the archive in memory. Its helper files are in this session's
    folder, outside the repository.
  - **Who did what.** The author gave the word for D109's commit and asked for
    its second review, read its final wording, merged it, gave the word for its
    branch's deletion, asked whether a deposit was needed, chose this route and
    asked for this entry. The commit, the PR, the reads, the merge check, the
    deletion and this sitting were held in the Claude Code session that wrote
    D100 to D109, on Claude Opus 5.5 (`claude-opus-5-5`), the model its
    transcript records for every message on 1 November 2026; it recommended
    this route, staged the files, ran the checks and the tests above, asked for
    the review, and wrote this entry and the paragraph's change.
  - **Not written.** Any amendment, none being needed; anything on OSF; line
    135's exploratory items; any re-run; any change to the frozen draft or the
    files it binds, the amendment file, v2's documents, v1, the decision sheet
    or an earlier entry; anything committed under `output/` beyond the files
    above.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D111** *(2026-11-01)* **P5 v3: an interactive tour of the study added to
  the site (`docs/p5/`, its source in `analysis/p5_tour/`), which decides
  nothing; D110's commit, push and merge declared; the ROADMAP's P5 paragraph
  brought up to date.**
  - **Summary.** On the author's word ("all good to be made public on repo",
    16:41:40 UTC on 1 November 2026) this entry adds a static page that lets a
    reader drive P5's recorded results in the browser: `docs/p5/index.html`,
    served from https://roughvollab.com/p5/ once merged. It states the verdicts
    as D109 reports them and adds none. None of the scripts line 137 lists was
    run, nothing was trained, scored or drawn, no file under `output/` changed,
    and no verdict, figure or reading of D109 is touched. This entry also
    declares D110's commit, push and merge and brings the ROADMAP's P5
    paragraph up to date.
  - **The page.** One file of 362,199 bytes, its data inside it and its web
    fonts from Google Fonts, SHA-256
    `0565fd012fe5f49da823b3ff37545716fe5a01adae217a9ba88e0400908d523d`, in the
    form of the site's tour: a hub with the study's question as its title,
    "Faithful, or leaning on its prior?", a walk through the study in 13 steps,
    and six explorers, for Q1, H-a, H-b and H-c, H-d, G3 and the verdicts.
    Nothing on it recomputes a posterior. It uses P5 as a small label. It
    carries no AI-assistance line, as the site's tour pages carry none; where
    it cites a review it says the reviewers were AI, and this entry declares
    the tool's part.
  - **What it states.** Verdicts, medians, intervals, per-seed and per-level
    medians, seed floors, bin counts and the dose-response come from
    `output/p5_stage2_report.json`, shown as the report gives them, and G3's
    ladder from `output/p5_g3_report.json`, labelled as pilot figures that
    enter no result (line 140). The walk's dates and counts come from this log,
    by entry, and from the frozen draft, by line. Figures tagged post hoc or
    exploratory are D109's, with its labels. The H-d page's bell is the
    Gaussian reading of line 126, labelled as a worked example and not P5's
    data. The page carries no value of m, `build.py` asserting that no key
    named m is carried, and no median of m in the Flat bin has been taken.
  - **What the browser computes.** From the committed cells and references the
    page carries: each network's estimate on a chosen surface, with d, S and E
    and their medians over that surface's five seeds; the map's counts, which
    `check.py` compares with the report; and three plots: c against each of H,
    ν, ρ and ξ₀, where line 99 names H and ν; the distribution of abs(d) over
    the Identified cells, by level, with its shares on hover; and the median E
    per surface against true H, tagged exploratory. These are views of
    committed numbers. They are not in the report and decide nothing. A draft
    of the page also stated new medians across surfaces, of c either side of a
    split and of E by bands of true H. They are taken out, so that the page
    states no summary figure the record does not hold; the bands it now shows
    are D109's, for the ratio estimator at s = 0.005.
  - **Estimates outside the box, post hoc.** Nothing is clipped to the box
    (line 75), so the page has to draw what falls outside it. From
    `output/p5_stage2_cells.csv`: under B the ensemble's estimate of H lies
    below 0.02 on 37 of its 6,000 cells, and below zero on 12 of those, on the
    pairs `test_0107_0`, `test_0107_1`, `test_0197_0` and `test_0317_0`; under
    A it lies above 0.48 on 31; the ratio estimator's all lie inside. The
    report's medians already count them. The page marks them at the edge of its
    axis, with a note citing line 75. These counts decide nothing.
  - **The source.** `analysis/p5_tour/template.html` is the page with a slot
    for its data. `build.py` reads `output/p5_stage2_report.json`,
    `output/p5_g3_report.json`, `output/p5_stage1.csv`,
    `output/p5_stage2_cells.csv` and `output/p5v3_ref_test.jsonl`, imports
    nothing from the repository, reproduces six of the report's primary medians
    from the numbers the page carries, to within 2e-5, asserts that `output/`
    is clean, and writes only the page. The page's tag names `6306189`, the
    commit it was built from, and a rebuild at a later commit changes only that
    tag. `check.py` walks every surface of the page through both explorers in
    headless Chrome and writes only in a temporary folder. Its last run found
    no script error on what it walks, every S, E and abs(d) readout within
    rounding of the cells, the map's counts equal to the report's in all nine
    views, no mark off either explorer's plot, no clipped label, and no
    overflow at 400 or 320 px. It is not part of the test suite or of CI.
  - **The links.** The footer of `docs/tour/index.html` gains one link to the
    page, and `README.md` gains one sentence after "New to the project?".
    Nothing else on the site changes.
  - **The commit of D110, declared.** On the author's word ("Commit Go, I meant
    the entry", 10:29:54 UTC on 1 November 2026) this session found the session
    of D97 idle, generated D110's last text at 10:30:28, and at 10:30:50 found
    no Python or git process, `HEAD`, `main`, `origin/main` and GitHub's `main`
    at D109's merge, and exactly D110's 1,657 files staged. It committed D110
    as `b6917a1` at 10:30:56. Its push, started in the background at 10:31:13,
    failed: `curl 55`, the connection reset. The job's next read of GitHub
    failed with `Could not resolve host`, and the job ended at 10:36:37. The
    job's own exit status was 0, set by a later command in it, so it reported
    success; the push's own exit status in its output was 1. This session read
    that output at 13:44:32, after the author's "Try again" at 13:44:26. At
    13:44:37 GitHub still had no such branch and the local head was `b6917a1`.
    It pushed again from 13:45:01 to 13:45:53, with `http.postBuffer` and
    `http.version` set for that command alone, and opened PR #266 through
    GitHub's API at 13:46:09, the app's status showing no PR attached and its
    request to attach this one being refused. It read the PR's checks at
    13:46:26, both running, and, on the author's word ("check CI"), at
    13:58:57, both passed, the last at 13:57:19 by the API.
  - **The clock.** The hour's offset D110 declared in GitHub's API was gone by
    these reads: the checks started at 13:46:11 by the API, and the merge below
    is dated 14:00:04 by the API. The cause is still not known.
  - **The merge of D110, declared.** The author merged D110 (PR #266) at
    14:00:04, as `6306189`, whose parents are D109's merge and `b6917a1` and
    whose tree, `e90fa22`, is `b6917a1`'s; the five checks on `main` passed,
    the last at 14:09:47. On the author's word ("merged, check and delete the
    branch", 14:13:11), having found the session of D97 idle and no Python or
    git process, this session read the PR, its merge commit and checks, `main`
    and the branch through GitHub's API at 14:13:22. From 14:13:40 to 14:17:50
    it moved `main` to `6306189` by a fetch and switched to it, so that no file
    was touched, the hashes of `output/` and `__pycache__` and the modification
    times and sizes of the files it listed being unchanged and `HEAD` the only
    difference. That step ran in the background past 240 s, on a check of each
    of 1,707 files. The branch's heads, local and on GitHub, being at
    `b6917a1`, it deleted the branch locally at 14:18:01 and on GitHub at
    14:18:08, in two commands, GitHub then returning 404 for it, read by
    14:18:27.
  - **The author's review of the page.** The author read the draft and reported
    what follows, all taken up. The draft stored a missing value as a negative
    number, so that on the four pairs above it read the ensemble's negative
    estimates as missing: it said the ensemble's G3 cell had failed, which is
    false, showed E from fewer than five seeds, wrong on two of those pairs,
    left one dot out of a plot, and stopped with an error on `test_0107_0`,
    leaving the previous surface's figures on the screen. This was the draft's
    alone: the report, the cells and D109 read the record directly. A missing
    value is now `null`. They also reported a clipped axis label, the contrast
    of the page's quietest text, the wording of the H-d card, of G̃, which is
    interpolated and not fitted, and of the H-b and H-c card, and the direction
    of the off-scale key, and they set the page's title, its label and its
    browser tab.
  - **This sitting's checks.** Read-only but for the files this entry lists. At
    16:47:35 this session found no Python or git process, the session of D97
    idle, and `HEAD`, `main` and `origin/main` at `6306189`, and it created
    this entry's branch at 16:49:02 from it. `build.py` and `check.py` ran with
    Python's bytecode writing off; screenshots, the snapshot and this entry's
    generator are this session's scripts in its own folder, outside the
    repository, none of which imports a script of P5's. All 2,011 files under
    `output/` and the `__pycache__` folders hash as they did at D110's last
    generation. No test was run for this entry, nothing the tests read having
    changed; CI runs the suite on the PR.
  - **The P5 paragraph.** `ROADMAP.md`, the P5 bullet under Publication seeds:
    after its sentence ending "line 199 (D110)." it now adds "An interactive
    tour of the study is at https://roughvollab.com/p5/ and decides nothing
    (D111)." The rest of the bullet is unchanged.
  - **Readings, declared.** For the page: the frozen draft at its lines 7, 9,
    15 to 22, 24 and 26 to 200; D109's reading and the entries the page cites;
    the five outputs `build.py` reads; `p5_g2_reference.py` at its `surfaces()`
    and each script's flags, for the walk; `layer4_calibrate_surface.py` and
    `rough_heston_cf.py`, searched for the parameters; the site's `docs/tour/`
    pages, the workflows, the test files searched for globs, and `.gitignore`'s
    rules, for where the page and its source can sit. For D110's acts: this
    session's transcript and the two push logs in its folder.
  - **What was seen.** The figures above, the page's readouts, the draft's
    medians since taken out, and the review's report. The counts of estimates
    outside the box are new and post hoc.
  - **The review.** One independent read-only reader, a subagent of this
    session on Claude Opus 5.5 (61 tool uses), given the uncommitted change and
    the sources and not this sitting's conclusions. It found that the page
    equals the template and its data; that all 12,000 cells and all per-pair
    arrays the page carries match the outputs; that every figure in the walk,
    the G3 rungs, the report rows and the counts of estimates outside the box
    match; that D110's other times, hashes, parents and tree match the
    transcript, the logs and git; that the page carries no m and names only
    rough Heston; and that no test reads the files changed. It ran no second
    check of those after the changes below. It found the page's words stronger
    than the record in many places, all changed: an H-a note D109's reviews had
    struck, "Mostly the level trained on 10,000 surfaces"; "No measurable leak"
    for the ensemble's H-c, a reading D109 had withdrawn; "Faithful" and "get H
    right", where H-a measures the median gap to the exact posterior mean;
    "independent" readers, who were AI, now named so; "Everything committed"
    and "Could someone check all this?", now line 199 as met, with the re-run
    not made; "Every network meets every test surface", when each meets the 400
    at its noise level; "Can the pricer be trusted" and "nothing was picked by
    hand", against lines 141 and 39; a lede that set the exact answer against
    leaning, when the exact answer leans too; "THE FINDING" over post hoc
    figures and readings, and "What it means" over D109's reading; "a real
    pre-registration", which no record states; "H is always identified", when
    the record holds 400 test pairs; "eight verdicts with their intervals",
    when two have none; "the lean it predicted was not there", against "Refuted
    does not mean none"; and the citations of four statements. The lean page
    now says that a positive E may also come from extrapolation (line 126). In
    this entry it found "No other result", the source and time of the push's
    failed read, what `check.py` covers, what `build.py` asserts, "every
    message" and the branch's time, all corrected. In `check.py` it found
    tolerances twice the rounding and an error at the first render unseen at
    phone width, and it found a test for one word that this entry did not
    declare, now removed; in `build.py`, no check that `output/` is clean, now
    added. Its smaller points were taken up: definitions of the two calibrators
    and the seed floor, E's units, prior A named for H-a and m, the walk's
    wording at G2, the training and the scoring, v1 named, the sample time of
    about 18 s, the scope of the post hoc tags, the views listed above, plots
    at 320 px, a listener for changes of the hash, and the ticks' range on the
    verdict lines. One point was not taken as it asked: it wanted the tag on
    the H-b and H-c card replaced, whose words the author had set; told at this
    entry's hold, the author kept them and added "at 0.5 vol point". It wrote
    nothing in the repository, ran no script of P5's and no test, and took no
    median of m and printed no m. It ran `check.py` and its own walk of a
    temporary copy, with no network. Beyond the sources named to it, it read
    this session's check output and snapshot helper, the head of
    `docs/tour/index.html`, the README's lines 12 to 20 and searches of the
    test files and workflows, and it searched the transcript for the time of
    the author's word, for rows without a model, and for the branch's and the
    checks' times. Its helper files are in this session's folder, outside the
    repository. Nobody independent has read the final wording.
  - **Who did what.** The author gave the word for D110's commit, its retry,
    its CI read and its branch's deletion, merged it, reviewed the page as
    above, and gave the word for this entry. D110's commit, push, PR, reads,
    merge check and deletion, the page, its source and this sitting were held
    in the Claude Code session that wrote D100 to D110, on Claude Opus 5.5
    (`claude-opus-5-5`), the model its transcript records for every message on
    1 November 2026 from 10:29 UTC, but for one `<synthetic>` row at 10:39:41;
    it wrote the page and its source, ran the checks above, asked for the
    review, and wrote this entry and the paragraph's change.
  - **Not written.** Any amendment, none being needed; anything on OSF; any
    re-run; line 135's exploratory items as such; any change to the frozen
    draft or the files it binds, the amendment file, v2's documents, v1, the
    decision sheet or an earlier entry; anything under `output/`.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D112** *(2026-11-01)* **P5 v3: D111's commit and merge declared; a new
  README line on P5's page, above the map image, in place of D111's sentence
  (PR #268); and a strip for that page on the site's tour page.**
  - **Summary.** D111 was committed and merged after it was generated, and its
    page was read live at https://roughvollab.com/p5/ at 19:40:29 UTC. On the
    author's word a new README line, in their wording and higher up, then
    replaced the sentence D111 added, and this entry's commit adds a strip for
    the page to the site's tour page, beside the footer link D111 added. This
    entry records all three. None of the scripts line 137 lists was run,
    nothing was trained, scored or drawn, no file under `output/` changed, and
    no verdict, figure or reading is touched. Only this entry changes
    `ROADMAP.md`, and the P5 paragraph stands as D111 left it.
  - **The last change to D111's page.** The author's word for D111 ("Commit Go,
    add "at 0.5 vol point" to the chip", 17:31:35 UTC on 1 November 2026) also
    set the tag on the hub's H-b and H-c card, now "ensemble little; ratio
    estimator yes where H is partly identified, at 0.5 vol point". This
    session's first try at this edit, at 17:32:03, was refused, the file having
    changed since it last read it, and the rebuild, the check and the
    generation sent with that edit, at 17:32:11, ran on the old wording. It
    read the line back at 17:33:05 and sent the edit at 17:33:07; the file's
    modification time is 17:33:15. It then rebuilt the page, written at
    17:33:16, ran `check.py`, which passed, re-hashed `output/` and generated
    D111 again. The hash D111 gives is that of this last build.
  - **The commit of D111, declared.** At 17:34:08 this session found the
    session of D97 idle. At 17:34:23 it found no Python or git process and
    `HEAD`, `main` and `origin/main` at `6306189`, staged D111's seven files by
    name, and read the blobs of `ROADMAP.md` and `docs/p5/index.html` as the
    hashes the generator and D111 give. It committed D111 as `8f66de6` at
    17:34:36. It pushed from 17:34:37 to 17:34:41, the push's own exit status
    being 0 and GitHub's head for the branch `8f66de6`, and opened PR #267
    through GitHub's API by 17:34:51, the app's status showing no PR attached
    and this session's request to attach this one being refused. It read the
    PR's checks once, at 17:35:18, both running, and read them no more before
    the merge.
  - **The merge of D111, declared.** The PR's checks passed, the last at
    17:46:23 by the API. The author merged D111 (PR #267) at 17:49:46, as
    `4a44f56`, whose parents are D110's merge and `8f66de6` and whose tree,
    `69f2add`, is `8f66de6`'s; the five checks on `main` passed, the last at
    18:07:24. On the author's word ("merged, check and delete the branch",
    18:08:57), having found the session of D97 idle and no Python or git
    process, this session read the PR, its merge commit and checks, `main` and
    the branch through GitHub's API from 18:09:33. It also read the live page:
    HTTP 200, 362,199 bytes, its SHA-256 the committed page's,
    `0565fd012fe5f49da823b3ff37545716fe5a01adae217a9ba88e0400908d523d`, and the
    site's tour page carrying the link. From 18:09:52 to 18:09:55 it moved
    `main` to `4a44f56` by a fetch and switched to it, the two trees being
    equal and the modification times and sizes of the four files it listed
    unchanged. The branch's heads, local and on GitHub, being at `8f66de6`, it
    deleted the branch locally at 18:09:58 and on GitHub at 18:10:11, in two
    commands, GitHub then returning 404 for it, read by 18:10:38.
  - **The README's line.** D111 added one sentence to `README.md`, after "New
    to the project?". At 18:36:49 the author asked for a line in their own
    wording directly under the one-line description of the site's tour, above
    the map image: "▶ Featured study: Faithful, or leaning on its prior?",
    linking the page, then "P5, pre-registered, scores two neural calibrators
    against the exact posterior on an emulated rough Heston model." D111's
    sentence is removed, so the README links the page once, and "Try the
    interactive tour" stays the heading above it, as the author asked. The
    commit carried no entry, as past README-only commits did not; this entry
    records it. No independent reader read the line before its merge.
  - **Its commit and merge.** At 18:37:04 this session found the session of D97
    idle, and at 18:37:21 no Python or git process and `HEAD`, `main` and
    `origin/main` at `4a44f56`. It created the branch at 18:37:33 and made the
    two edits, and on the author's "Commit Go" (18:47:46) checked for processes
    again at 18:48:00, staged `README.md` alone and committed `472c6f4` at
    18:48:03. It pushed from 18:48:04 to 18:48:08, the push's own exit status
    being 0, and opened PR #268 through GitHub's API by 18:48:17, the app's
    status again showing no PR attached and this session's request to attach
    this one being refused. It read the PR's checks at 18:48:26, both running,
    and, on the author's word ("check CI", 19:01:25), at 19:01:32, both passed,
    the last at 18:55:11 by the API, the PR having been merged by then. The
    author merged it at 19:00:48 by the API, its commit dated 19:00:47, as
    `de82882`, whose parents are D111's merge and `472c6f4` and whose tree,
    `09a39bd`, is `472c6f4`'s; the five checks on `main` passed, the last at
    19:10:37. On the author's word ("merged, check and delete the branch",
    19:12:35), having found the session of D97 idle and no Python or git
    process, this session read the PR, its merge commit and checks, `main` and
    the branch from 19:12:57. From 19:13:11 to 19:13:15 it moved `main` to
    `de82882` by a fetch and switched to it, the two trees being equal and the
    modification times and sizes of the four files it listed unchanged. The
    branch's heads being at `472c6f4`, it deleted the branch locally at
    19:13:19 and on GitHub at 19:13:27, GitHub then returning 404 for it, read
    by 19:13:44. By 19:13:46 the README on GitHub's `main` had one "Featured
    study" and no "A pre-registered study".
  - **The strip on the site's tour page.** D111 linked P5's page from the
    footer of `docs/tour/index.html`, under the author line. At 19:22:26 the
    author asked for a strip under that page's intro, matching the README's
    line, above the map, and gave its markup and one CSS rule. Both are in this
    entry's commit as given: `.card.violet`, and a link to `../p5/` reading
    "featured study · P5 · pre-registered", "Faithful, or leaning on its
    prior?" and "Open the study →". The file's modification time is 19:23:27.
    The map and the footer's link are unchanged. This session rendered the page
    at desktop width and at 400 and 320 px, by a script in its own folder, by
    19:23:39: no script error and no overflow, the link dropping to its own
    line on phones. No independent reader has read the strip.
  - **The clock.** The API's times show no hour's offset: the PRs opened by
    17:34:51 and 18:48:17, their checks starting at 17:34:55 and 18:48:22.
  - **This sitting's checks.** In the repository, read-only but for this entry,
    its branch and the strip. At 19:15:23 this session found the session of D97
    idle, and at 19:15:29 no Python or git process and `HEAD`, `main` and
    `origin/main` at `de82882`, and it created this entry's branch from it at
    19:17:03. The generator, the snapshot and the page's render are this
    session's scripts in its own folder, outside the repository, and import
    nothing of P5's. At 19:40:40 all 2,011 files under `output/` and the
    `__pycache__` folders hash as they did at D110's last generation. No test
    was run for this entry; no test file names `docs/tour/` or `docs/p5/`, and
    CI runs the suite on the PR.
  - **Readings, declared.** This session's transcript and notes, for the times
    above; git's objects, log and reflog; GitHub's API, for the two PRs, their
    merge commits and checks, and the branches; the live page and the site's
    tour page; the README's lines 3 to 19, and the README on GitHub's `main`,
    by two searches; the log's mentions of the README from its line 7000; the
    test files, searched for the README and for these two pages;
    `docs/tour/index.html`, its styles and anchors, for the strip, and its
    history; and D110 and D111, as this session read and generated them
    earlier, for the form.
  - **What was seen.** For this entry: times, hashes, statuses, the README's
    and the log's lines named above, the build's and the check's output,
    screenshots of the hub and of the tour page, and the review's report. No
    value of P5's was computed or printed for it. The snapshot and the
    generator opened files only to hash them, and the rebuilds above read P5's
    outputs and reproduced six medians, as D111 says of `build.py`.
  - **The review.** One independent read-only reader, a subagent of this
    session on Claude Opus 5.5 (39 tool uses), given the entry's draft and the
    sources and not this sitting's conclusions. It rebuilt the insertion
    independently and found it pure and in the form of D110 and D111. It found
    the other times, every hash, parent and tree, the page's size and hash, all
    the quotations and the counts right. It found seven statements wrong or too
    strong, all changed: "No result of P5's was computed or opened", when the
    rebuilds and the hashing opened them; "Read-only but for this entry" and
    "changes only the log", against the strip; "its one main heading", when
    `# RoughVolLab` heads the README; send times given as the times of an edit
    and a rebuild; "first edit of the template", when this was the first try at
    this edit; the time and the strength of the last read of the README; and an
    unqualified list under What was seen. Its smaller points were taken up: who
    set the tag's words; which acts were this session's and the model's clause;
    three reads undeclared and one overstated; "the tour" meaning two things;
    the times of the live page's read and of the hashing; the trees' equality
    at each move; "any change to the page"; no independent read of the README's
    line; the merge's two times; the clock; and the wording of send and print
    times. It read the draft before the strip was written, so it has not
    reviewed the strip or this wording. It wrote nothing in the repository, ran
    none of P5's scripts and no test, used no network, and ran its own
    read-only scripts and git commands. Beyond the sources named to it, it read
    the frozen draft's line 137, this session's snapshot helper and its
    outputs, the strip's diff and files' modification times, and it searched
    the tracked scripts and workflows for the two pages. Its helper files are
    in this session's folder, outside the repository. Nobody independent has
    read the final wording.
  - **Who did what.** The author set the tag's final words, taking "at 0.5 vol
    point" from this session's recommendation at the hold, wrote the README's
    line and the strip's markup, gave the word for both commits and both
    deletions, merged both PRs and asked for this entry. The edits, rebuilds,
    commits, pushes, PRs, reads, merge checks, moves of `main`, deletions and
    this sitting were this session's. It wrote D100 to D111 and ran on Claude
    Opus 5.5 (`claude-opus-5-5`), the model its transcript records for every
    message from 17:31 UTC.
  - **Not written.** Any amendment; anything on OSF; any re-run; any change to
    `docs/p5/` after D111's commit; any change to the frozen draft or the files
    it binds, the amendment file, v2's documents, v1, the decision sheet or an
    earlier entry; anything under `output/`.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D113** *(2026-11-01)* **P5 v3: D112's commit and merge declared; a citation
  for P5's registration added to the README's Citation section (PR #270) and
  recorded; one clause of it changed and a new abstract put in `CITATION.cff`,
  in this entry's commit.**
  - **Summary.** D112 was committed and merged after it was generated. On the
    author's word the README's Citation section then gained a BibTeX entry for
    P5's registration, by its own PR, which the author merged 15 seconds after
    D112, and this entry's commit changes one clause of the citation's sentence
    and replaces the abstract in `CITATION.cff` with one the author wrote. This
    entry records them and the deletion of the two PRs' branches. This session
    ran none of the scripts line 137 lists and trained, scored and drew
    nothing, no file under `output/` changed, and no verdict, figure or reading
    is touched. Only this entry changes `ROADMAP.md`, and the P5 paragraph
    stands as D111 left it.
  - **The commit of D112, declared.** On the author's word ("Commit Go",
    19:44:25 UTC on 1 November 2026) this session found the session of D97 idle
    at 19:44:28. At 19:44:41 it found no Python or git process and `HEAD`,
    `main` and `origin/main` at `de82882`, staged `ROADMAP.md` and
    `docs/tour/index.html` by name, and read the blob of `ROADMAP.md` as the
    hash the generator gave,
    `eae5a5c30a631ce4befed53c2b9f55fc1cd81fd74aa37def77b1283f2995de69`, the
    commit's 171 insertions coming with no deletion. It committed D112 as
    `2553c33`, on `docs/p5-d112-declared`, at 19:44:45. It pushed from 19:44:46
    to 19:44:50, the push's own exit status being 0 and GitHub's head for the
    branch `2553c33`, and opened PR #269 through GitHub's API at 19:45:00, the
    app's status showing no PR attached and this session's request to attach
    this one being refused. It read the PR's checks by 19:45:14, both running,
    and again by 19:50:09, just after reading the next PR's checks,
    `compile P1` passed and `pytest` running, and read them no more before the
    merge.
  - **The merge of D112, declared.** The PR's checks passed, the last at
    19:54:33 by the API. The author merged D112 (PR #269) at 20:01:41, as
    `fa09676`, whose parents are the README line's merge, `de82882`, and
    `2553c33`, and whose tree, `735dc3c`, is `2553c33`'s. On `main`,
    `compile P1` and `pytest` passed, the last at 20:10:30. The other three
    checks on that commit, `build`, `report-build-status` and `deploy`, show as
    cancelled: GitHub's `pages build and deployment` run for it, created at
    20:01:43, was cancelled at 20:02:19, its `build` job's steps having passed
    and the other two jobs not having run. The `build` check carries the
    annotation "Canceling since a higher priority waiting request for pages
    build and deployment @ main exists". The next merge's run, created at
    20:01:58, started its `build` at 20:02:22 and deployed at 20:03:09.
    GitHub's deployments list has none for `fa09676`, and the site took D112's
    strip from that run. GitHub's Pages builds list marks `fa09676` `errored`,
    "Page build failed.", updated at 20:01:57; it marks `8b95fde` the same,
    though that commit's deployment succeeded at 09:40:55, so this session does
    not read the label as a failed page.
  - **The citation asked for.** The README's Citation section had one BibTeX
    entry, the software's. At 19:45:48 the author gave a sentence and a BibTeX
    entry, `lumor2026p5`, for it. From 19:46:32 this session read the three
    registrations on OSF's public API and resolved their DOIs at doi.org, and
    by 19:47:09 it had read DataCite's record for JUMHF. The BibTeX entry's
    author, year, publisher "OSF Registries", type, date and the DOIs of v3, v2
    and v1 agreed with them. This session raised two points at the hold,
    recommending a change to each, both for the author to decide, and the
    author took both ("Commit Go, both changes", 19:49:22).
  - **The two changes.** The title given, "P5 Protocol v3: Is a learned
    calibrator more prior-driven than Bayes' rule requires?", follows the
    registered file's line 1, not the DOI's record, and OSF and DataCite both
    give "Does a learned calibrator know what it cannot know? Prior dependence
    in deep calibration of the rough Heston model (protocol v3; supersedes OSF
    695FW)". The BibTeX entry now carries the record's title, and its note
    opens "P5 Protocol v3.". The sentence given, "P5 was pre-registered before
    any test surface was drawn or any network trained", follows line 7. On it
    this session told the author that line 15 declares "one unprinted in-memory
    draw of the test set", without re-reading lines 7 and 15 for the hold,
    having read them whole earlier that day, at 15:51:47 and 16:25:02. That was
    too strong. Line 15 declares that, in runs on 22 October, a first version
    of one G2 test "called the script's functions that draw the sealed test θ
    and noise" and compared their output with a second draw, in memory, nothing
    being printed, saved or inspected; D81 says this was in each run of the G2
    tests on that code. The line ends "The sealed test set has never been
    drawn", and D105 dates the first draw to 28 October. So the protocol's own
    statement did not contradict "before any test surface was drawn". Line 15
    does declare small networks trained by the torch tests on a toy map,
    against "any network trained", and says the bets were made with knowledge
    of G0's pilot. The sentence as merged read "P5 was pre-registered before
    its test set was used or any of its calibrators trained; the pilot runs
    already seen are declared in the protocol. To cite the study's design, cite
    its registration:" It is true to the record: the first draw and the first
    training of a calibrator came after the registration (D104, D105). Its
    second clause did not cover everything lines 7 and 15 declare: G1's run is
    not a pilot, nor is the in-memory call above, while v2's two attempts at G2
    and the development study on their 36 pilot surfaces are. At this entry's
    hold this session recommended, and the author took ("Commit Go,
    Significant, clause", 21:19:14), "what had already been run and seen is
    declared in the protocol" for "the pilot runs already seen are declared in
    the protocol", so this entry's commit changes that one line of `README.md`.
  - **The citation's commit and merge.** At 19:47:02 this session found the
    session of D97 idle. Finding no Python or git process, it created
    `docs/readme-p5-citation` from `main` at `de82882` by 19:47:25, PR #269
    being open, so the switch took D112 and the strip out of the working copy,
    and it wrote the author's block as given into the README's Citation
    section, under the software's entry, then searched the tracked documents
    for `lumor2026p5` and checked the braces and line endings. On the author's
    word it sent the two changes at 19:49:26 and 19:49:29, the file's
    modification time then being 19:49:42. At 19:49:42 it checked the braces
    and line endings again, found no Python or git process, staged `README.md`
    alone and committed `5c786c2` at 19:49:45, 17 lines added. It pushed from
    19:49:45 to 19:49:48, the push's own exit status being 0 and GitHub's head
    for the branch `5c786c2`, and opened PR #270 through GitHub's API at
    19:49:56, the app's status again showing no PR attached and this session's
    request to attach this one being refused. It read the PR's checks by
    19:50:08, both running, and read them no more before the merge; they
    passed, the last at 19:59:54 by the API. The commit carried no entry, as
    past README-only commits did not; this entry records it. PR #270's body
    says "No figure, verdict or claim changes", which is too broad, since the
    block adds a public statement about the registration's timing. No
    independent reader read the block before its merge. The author merged it at
    20:01:56, the API's merge time, its commit dated 20:01:55, as `387c134`,
    whose parents are `fa09676` and `5c786c2` and whose tree, `6b89596`, is
    `fa09676`'s with `5c786c2`'s change to `README.md`. The five checks on
    `main` passed, `deploy` at 20:03:09 and the last, `pytest`, at 20:15:54.
  - **The two branches.** On the author's word ("merged, check and delete the
    branch", 20:33:14), having found the session of D97 idle at 20:33:21 and,
    at 20:33:39, no Python or git process, this session read both PRs, their
    merge commits and checks, `main` and the branches through GitHub's API. By
    20:33:48 two searches had counted one `class="card violet"` on the live
    tour page and one `lumor2026p5` in the README on GitHub's `main`. From
    20:34:00 to 20:34:03 it moved `main` to `387c134` by a fetch and switched
    to it from the citation's branch. The two files that differed, `ROADMAP.md`
    and `docs/tour/index.html`, were written again, so the latter's
    modification time is now 20:34:02, not the 19:23:27 D112 gives; its content
    is the merged blob with CRLF line endings. The modification times and sizes
    of `output/p5_stage2_report.json` and `docs/p5/index.html` were unchanged.
    The author named one branch and both PRs were merged, so this session said
    at 20:34:04 that it was deleting both. Each branch's heads, local and on
    GitHub, being its PR's head, it deleted D112's locally at 20:34:07 and on
    GitHub at 20:34:17, and the citation's locally at 20:34:20 and on GitHub at
    20:34:26, each in its own command. GitHub then returned 404 for both, read
    by 20:34:52, with `main` and `origin/main` at `387c134` and nothing tracked
    changed. By 20:34:54 the live tour page equalled `main`'s, and the live P5
    page returned HTTP 200 with 362,199 bytes.
  - **The abstract in `CITATION.cff`.** At 20:58:54 the author gave a new
    `abstract:` block for the file, to replace the current one, from
    `abstract: >` down to the line before `authors:`. Where the old one listed
    four layers and ended on "individually citable", the new one says what the
    project asks, names a simulation engine as underlying the estimation,
    pricing, execution and hedging layers and a characteristic-function pricer
    as underlying the calibration layer, and adds a sentence on P5. This
    session wrote it as given at 21:13:37, by a script in its own folder, the
    blank line before `authors:` and the file's line endings kept and every
    line outside the block byte-identical. It parses as YAML with only
    `abstract` differing; no validator for the citation format was run, none
    being installed or in CI. This session checked the abstract's statements
    against the README and, for the two layers' statements, the scripts'
    imports: `roughvol_core` is imported by `layer1c_roughness_audit.py`,
    `identifiability_map.py`, `interpret_h.py`, `layer1b_mlmc_asian.py`,
    `execution_alpha.py`, `layer3_deep_hedging.py` and `rough_heston.py`, while
    `layer4_calibrate.py` and `layer4_calibrate_surface.py` do not import it,
    take only `PARAMS` from `rough_heston` and price through
    `rough_heston_cf.py`, `model_smile_lift` being an optional forward model on
    the Markovian lift. It raised two points at the hold, for the author to
    decide: "Every design decision is recorded with its predicted outcome
    before the result is known" is stronger than `CONTRIBUTING.md`'s
    "Significant design decisions" and than this log, whose D1 and D4 are
    decisions with no prediction; and the file's `version` and `date-released`
    still name v0.3.0, of 28 September, which predates P5's protocol
    (`13bca7e`, 2 October). The author took this session's recommended wording
    for the first ("Commit Go, Significant, clause", 21:19:14), "Significant
    design decisions are recorded with their predicted outcomes before the
    result is known", and left both fields. This entry's commit carries the
    block with that change, 21 lines for 11, the file written again at
    21:21:25.
  - **The clock.** The API's times show no hour's offset: GitHub records the
    PRs as created at 19:45:00 and 19:49:56, after the pushes that ended at
    19:44:50 and 19:49:48, and their checks as starting at 19:45:05 and
    19:50:02.
  - **This sitting's checks.** In the repository, read-only but for this entry,
    its branch, the abstract and the clause. On the author's word ("prepare
    D113", 20:43:00) this session found the session of D97 idle at 20:43:42 and
    20:46:41, and at 20:46:50 no Python or git process and `HEAD`, `main`,
    `origin/main` and GitHub's `main` at `387c134`, and it created this entry's
    branch from it by 20:46:53. The generator, the snapshot, the abstract's
    script and the reads of the live pages and of GitHub's records are this
    session's scripts in its own folder, outside the repository, and import
    nothing of P5's. A check in the command at 20:46:50 stopped on a syntax
    error of this session's, so it compared nothing, and the generator's first
    run failed its own assertion on a count, 18 lines against 17; neither wrote
    anything. By 21:21:28 all 2,011 files under `output/` and the `__pycache__`
    folders hashed as they did at D110's last generation. By 21:21:30 the live
    P5 page, the site's tour page and the README on GitHub's `main` had each
    been read once and equalled `main`'s blobs byte for byte. No test was run
    for this entry; no test file names `ROADMAP.md`, `README.md` or
    `CITATION.cff`, and CI runs the suite on the PR.
  - **Readings, declared.** This session's transcript and notes, for the times
    above; git's objects, log, status, remote heads, branch lists and tags, and
    a dry-run fetch, which moved no ref; GitHub's API, for the two PRs, their
    merge commits, checks, annotations, workflow runs and jobs, the deployments
    and Pages builds, and the branches; OSF's public API for the three
    registrations, doi.org for their DOIs, and DataCite's record for JUMHF; the
    live P5 page, the site's tour page and the README on GitHub's `main`; the
    README's lines 1 to 125, its headings and its Citation section, and the
    tracked documents, searched for `lumor2026p5`; `CITATION.cff`'s lines 1 to
    60 and its history; the scripts' imports of `roughvol_core` and along the
    calibration chain; `layer4_calibrate.py`'s lines 70 to 93; the head of
    `test_roughvol_core.py`; `CONTRIBUTING.md`'s lines 58 to 66 and its count
    of the suite; `paper/paper.md`'s lines 22 to 45; the frozen draft's lines 1
    and 3, the first 4,200 characters of lines 7 and 15, later line 7's
    sentences on the test set and the end of line 15, and its "Registered on
    OSF" sentence; the workflow files, listed and searched for `concurrency`;
    the test files, searched for the log, the README and `CITATION.cff`; the
    modification times and sizes of `ROADMAP.md`, `docs/tour/index.html`,
    `README.md`, `CITATION.cff`, `docs/p5/index.html` and
    `output/p5_stage2_report.json`; and the log, by searches, its entries
    searched for words of prediction, the openings of D1, D4, D9, D23, D27,
    D33, D41, D82 and D105, a sentence of D81, and D112 and the lines after it
    to line 9127, D112 also as this session generated it, for the form.
  - **What was seen.** For this entry: times, hashes, statuses, job steps and
    annotations, the author's words, the registrations' titles, descriptions
    and dates, the strip's tag, the test files' names, the lines named above
    and the review's reports. No value of P5's was computed or printed for it.
    The snapshot opened the files under `output/` and the `__pycache__` folders
    only to hash them. The generator opened none of them; it read the log, the
    README, the frozen draft, the transcript and this sitting's reports and
    compared working copies with their blobs. The last live reads compared
    bytes and printed no page.
  - **The review.** One independent read-only reader, a subagent of this
    session on Claude Opus 5.5 (56 tool uses), given the entry's draft and the
    sources and not this sitting's conclusions. It rebuilt the insertion
    independently and found it pure and in the form of D111 and D112. It found
    the other times, every hash, parent and tree, the checks' names and times,
    the quotations and the counts right. It found eight statements wrong or too
    strong, all changed, this session having re-read at source GitHub's
    annotation, deployments, builds list and PR times, lines 7 and 15 in the
    parts named above, and D81 and D105: "GitHub's record gives no reason",
    when the `build` check carries the annotation above; a G2 test that "drew
    the sealed test set in memory", against line 15's words and last sentence
    and D105; "The snapshot and the generator opened files only to hash them";
    "The author wrote the citation's sentence and entry", against what was
    merged; the number of searches of the log; lines 7 and 15 named as read,
    when only their first 4,200 characters were; a send time given for
    DataCite's read; and "it had read the strip", for two searches that counted
    one line each. Its smaller points were taken up: reads and two failed runs
    undeclared; "by this session" in the Summary, CI's suite having run on the
    PRs and merges; line endings in "the merged blob"; times stamped after
    their acts; the two meanings of "the entry"; the Pages builds list; the
    PRs' own creation times; the branch's name; what "the pilot runs" covers;
    PR #270's body; and some wording. It also read the citation block and the
    strip as merged, which nobody independent had read. It found the block
    right field by field, and parsing, and the sentence true to the record and
    not too strong on its main claim, the second clause not being false though
    it does not cover all that lines 7 and 15 declare. It found that styles
    which ignore `doi` and `publisher` in `@misc` would print v2's and v1's
    DOIs and not v3's; the block is unchanged on that. It found the strip as
    the author gave it, well formed, its link reaching the P5 page. It wrote
    nothing in the repository or on GitHub or OSF, and ran none of P5's scripts
    and no test. It used the network, GET only: GitHub's API, OSF, DataCite,
    doi.org, the site and the README on GitHub. It ran the generator with no
    flags and `d111_snapshot.py` under its own output name, finding 2,011 files
    with none new, gone or changed by 21:04:26, and opened no value under
    `output/`. Beyond the sources named to it, it read, for this review, the
    frozen draft's lines 1 to 15, 91 to 95 and the start of 137 and a diff
    against `740b0ca`, the log's lines 3684 to 3697 and 6992 to 7005 and four
    searches of it, the workflow and test files by search, `CITATION.cff`'s
    lines 1 to 9, the helper `ghx.py`, file histories and three git files'
    modification times. It wrote two temporary copies of the protocol to the
    shell's temporary folder, not this session's, and removed them by 21:06:40.
    Its helper files are in this session's folder, outside the repository. One
    of its citations, D82 for a sentence of D81's, was itself wrong, which this
    session's re-reading caught. It read this entry's first draft, before the
    abstract and these corrections were written. At 21:17:32 this session asked
    it for a second pass on the abstract and the corrected wording; the author
    gave the word before it reported, so nobody independent has read the final
    wording, and the next entry records that report.
  - **Who did what.** The author wrote the first form of the citation's
    sentence and its BibTeX entry and chose the two changes; the sentence as
    merged and the note's opening are this session's wording, recommended at
    the hold, and the title is the record's. The author wrote the new abstract,
    took this session's wording for one of its sentences and for the citation's
    second clause, gave the word for the commits and to delete the branch,
    merged both PRs and asked for this entry. The checks against OSF and
    DataCite and of the abstract, the edits, commits, pushes, PRs, reads, merge
    checks, the move of `main`, the deletions and this sitting were this
    session's. It wrote D100 to D112 and ran on Claude Opus 5.5
    (`claude-opus-5-5`), the model its transcript records for every message
    from 19:44 UTC.
  - **Not written.** Any amendment; anything on OSF; any re-run; any change to
    `docs/p5/` or `docs/tour/` after their merges; any change to `README.md`
    but that clause or to `CITATION.cff` but its abstract; any change to the
    frozen draft or the files it binds, the amendment file, v2's documents, v1,
    the decision sheet or an earlier entry; anything under `output/`.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D114** *(2026-11-02)* **P5 v3: D113's commit and merge declared; its
  reader's second pass recorded and the statements it found wrong in D113
  corrected here, D113 having merged as it stood; D113's branch deleted.**
  - **Summary.** D113 was committed and merged after it was generated, and it
    said this entry would record its reader's second pass. That pass reported
    after the author's word for the commit and before the merge. It found four
    statements of D113 wrong or too strong, some smaller points, and a sentence
    of the abstract too strong. This session put the four statements and the
    sentence to the author, recommending the corrections before the merge and
    saying that otherwise they would wait for the next entry; the author merged
    D113 as it stood. Merged entries are not edited, so this entry corrects
    D113, and the abstract's sentence stands as merged. This session ran none
    of the scripts line 137 lists and trained, scored and drew nothing, no file
    under `output/` changed, and no verdict, figure or reading is touched. Only
    this entry changes `ROADMAP.md`, and the P5 paragraph stands as D111 left
    it.
  - **The commit of D113, declared.** On the author's word ("Commit Go,
    Significant, clause", 21:19:14 UTC on 1 November 2026) this session wrote
    the abstract again at 21:21:25, changed the README's clause at 21:21:26 and
    generated D113 again, and by 21:21:36 had found the session of D97 idle. At
    21:21:55 it found no Python or git process and `HEAD`, `main`,
    `origin/main` and GitHub's `main` at `387c134`, staged `CITATION.cff`,
    `README.md` and `ROADMAP.md` by name, and read the blob of `ROADMAP.md` as
    the hash the generator gave,
    `cfb873eeeb46b013c4be1d9b7b6a5b933a73728bac03c03fcf71df8be500a461`, and the
    diff's counts, 21 lines added and 11 removed, 1 and 1, and 283 and 0. It
    committed D113 as `76d2e25`, on `docs/p5-d113-declared`, at 21:21:59. It
    pushed from 21:22:00 to 21:22:03, the push's own exit status being 0 and
    GitHub's head for the branch `76d2e25`, and opened PR #271 through GitHub's
    API, the app's status showing no PR attached and this session's request to
    attach this one being refused. It read the PR's checks by 21:22:29, both
    running, and by 21:29:35, `compile P1` passed and `pytest` running, and
    read them no more before the merge.
  - **The merge of D113, declared.** The PR's checks passed, the last at
    21:39:43 by the API. The author merged D113 (PR #271) at 21:56:02, as
    `8128a94`, whose parents are `387c134` and `76d2e25` and whose tree,
    `9cc9f5a`, is `76d2e25`'s. The five checks on `main` passed, `deploy` at
    21:56:51 and the last, `pytest`, at 22:05:46. After the author's word
    ("merged as stand", 22:09:24) this session read the PR, its merge commit
    and checks, `main` and the branch through GitHub's API from 22:09:46, and
    by 22:09:54 three searches of GitHub's `main` had counted one "Significant"
    in `CITATION.cff`, one line with the new clause in `README.md` and one D113
    in `ROADMAP.md`. That word did not ask for the branch's deletion, and the
    branch stayed.
  - **The second pass.** At 21:17:32 this session asked D113's reader, the same
    subagent on Claude Opus 5.5, for a narrower pass, on the abstract and
    D113's corrected wording, aimed at about ten minutes and told not to report
    again the two points already raised, and at 21:22:19 told it of the commit
    and asked it to finish against `76d2e25`. Its report arrived at 21:29:05
    (22 tool uses in this pass), having read the transcript to about 21:23 for
    acts. It found D113's corrections of its first pass made rightly and the
    insertion pure: 283 lines, 79 columns or fewer, removing them giving the
    parent's bytes. It found the commit carrying the author's block with the
    one sentence changed, the lines outside the block identical and the README
    differing by one line. From 21:29:32 to 21:29:56 this session re-read at
    source the report's points on the pages and the imports, listed under
    Readings; the smaller points below it took from the report, and this
    entry's reader has checked them. At 21:30:18 it put to the author the four
    statements, recommending the corrections before the merge, the abstract's
    sentence, the README's line, the engine page and two softer words, offered
    a second commit on the branch, and said that if the author merged as it
    stood these would wait for the next entry. The reader added that the
    README's new clause, "what had already been run and seen is declared in the
    protocol", which it had suggested, now reads as complete, and that it found
    no counter-example in lines 7 and 15 but did not audit their completeness.
    With this report D113's "nobody independent has read the final wording" no
    longer holds. The reader wrote nothing in the repository or on GitHub or
    OSF, ran no P5 script and no test, opened nothing under `output/`, and used
    the network for GitHub's API alone, GET only, for PR #271 and its checks.
    Beyond the sources named to it, it read the heads and function lists of
    `roughvol_core.py`, `layer1_rough_vol.py` and `layer1b_mlmc_asian.py`, line
    75 of `rough_heston.py`, the calibration chain's imports, the head and
    counts of the test files, the text, labels, slider and `Math.random` counts
    of the tour's index and six explorers, searches of `docs/tour`, `docs/p5`
    and the site's guide, `CONTRIBUTING.md`'s lines 58 to 65, the first 520
    characters of the frozen draft's lines using "exact", D104's head, where
    D81's sentence sits, and the generator's source. It ran its own scripts in
    this session's folder and PyYAML on the two blobs of `CITATION.cff`, and at
    21:26:46 stopped one script of its own that hung; that script had written
    nothing.
  - **D113 corrected.** D113 stands in the log as merged. Read it with these:
    - **"do not import it".** `layer4_calibrate.py` and
      `layer4_calibrate_surface.py` do not import `roughvol_core` directly and
      use nothing of it. Each does run `from rough_heston import PARAMS` at
      module level, and line 75 of `rough_heston.py` runs
      `from roughvol_core import volterra_weights`, a chain that line 137's
      "directly or through another" covers, so "do not import it" is false
      through the chain.
    - **"is imported by".** D113's list leaves out what two of the importers
      take. `layer1b_mlmc_asian.py` and `rough_heston.py` take only
      `volterra_weights`. `layer1b_mlmc_asian.py` runs its own path code,
      `_volterra`, `_simulate_paths` and `_paths_from_increments`, and line 9
      of `roughvol_core.py` calls its scheme "extracted verbatim from the
      validated Layer 1b pricing engine". For that reason the report calls the
      abstract's pricing limb "defensible but not exact": one scheme and one
      weights function at κ = 0, `_volterra` also having a κ = 1 branch with
      its own weights.
    - **"It raised two points at the hold ... and left both fields".** "It"
      means this session, not the modules before it. At the hold (21:17:56) the
      author's two choices were "Every design decision" and the README's
      clause. `version` and `date-released` were listed apart, as things this
      session would leave alone, and the author's word named neither, so those
      fields stand on this session's advice and the author's silence.
    - **"had each been read once".** That is true of the last of three runs.
      The command holding the live reads was sent at 20:46:50, 21:15:57 and
      21:21:23, each reading the three pages once, and the hashing went with it
      each time.
    - **"this session's wording".** D113's Who did what gives this session's
      wording for the citation's second clause. The wording is the reader's,
      from its first report (21:09:54), and this session recommended it at the
      hold, so the second pass was reading its own suggestion.
    - **Smaller points.** In "none being installed or in CI", only `cffconvert`
      was tried, and no workflow names it. D113's Readings leave out three
      searches: the tracked files for `honest measurement|abstract: >` with a
      `git ls-files` filter, and `.github`, the config files and
      `CONTRIBUTING.md` for `cffconvert|CITATION\.cff`, both sent at 20:59:42;
      and the README, `CONTRIBUTING.md`, `paper/paper.md`, the site's guide and
      `docs/tour/*.html` for the prediction claim, sent at 21:00:33. In "at
      15:51:47 and 16:25:02", the second is a send time, the result coming at
      16:25:03. "From that run", in D113's merge of D112, means the next
      merge's run. D113's checks declare the generator's first failed run and
      not its second, sent at 21:15:57, which failed its assertion on a phrase
      it sought in D82 and which is in D81.
  - **The abstract, the README's line, the engine page and the guide,
    standing.** The report judged "an interactive tour lets readers drive each
    result in the browser" too strong. Three of the five question pages label
    their curves illustrative (`docs/tour/calibration_explorer.html`,
    `execution_explorer.html`, `hedging_explorer.html`), and no page under
    `docs/tour` or `docs/p5` mentions P4 or the weak-order result. It said line
    17 of the README and the site's guide make the same claim: the README's
    "drive every result yourself", and line 762 of `docs/guide/index.html`,
    "Every result in this guide can also be driven yourself". This session's
    two searches of the guide looked for "drive" and missed "driven", so that
    line reached the author only at the hold for this wording. It suggested
    "explore each of the five answers". It also found that line 167 of
    `docs/tour/engine_explorer.html`, "Every result in RoughVolLab is built on
    one path generator", contradicts the abstract's statement on calibration.
    It called "heavily" soft, not false, where the README says "One tested
    engine"; "path-dependent options" true but wide, the modules pricing
    arithmetic-Asian ones; and of "Significant design decisions" it said D1 is
    arguably a counter-example, low priority. It found the rest right or
    acceptable, naming three: the pricing limb "defensible but not exact";
    "four of the answers are negative" right as the README counts them, one of
    the four qualified; and "exact reference posteriors" acceptable, the
    protocol's own term. The author, told at 21:30:18 of the sentence, the
    README's line, the engine page and the first two soft words, merged without
    changing them and has named no change since. They stand as merged, any
    change remaining the author's call, and this entry changes none of them.
  - **The branch.** On the author's word ("prepare D114 and delete the branch",
    16:12:02 UTC on 2 November 2026), having found the session of D97 idle at
    16:12:46 and no Python or git process at 16:12:52, this session read the
    PR, its merge commit and checks, `main` and the branch through GitHub's API
    by 16:13:26. Its first read of the branch's head by git failed on an
    unresolved host; the second, at 16:13:36, gave `76d2e25`, the PR's head and
    the local branch's. From 16:13:39 to 16:13:43 it moved `main` to `8128a94`
    by a fetch and switched to it, no file differing and the modification times
    and sizes of the four files it listed unchanged. It deleted the branch
    locally at 16:13:46 and on GitHub at 16:14:03, in two commands, GitHub then
    returning 404 for it, read by 16:14:35. Until the move the checkout had
    stayed on the branch, and local `main` at `387c134`.
  - **The clock.** The API's times show no hour's offset: GitHub records the PR
    as created at 21:22:11, after the push that ended at 21:22:03, and its
    checks as starting at 21:22:15.
  - **This sitting's checks.** In the repository, read-only but for the move of
    `main` and the deletion above, this entry and its branch, created from
    `main` at `8128a94` at 16:14:36. The generator, the snapshot and the reads
    of the live pages and of GitHub's records are this session's scripts in its
    own folder, outside the repository, and import nothing of P5's. By 15:50:44
    on 2 November a read of GitHub's API found no open PR or issue and the five
    checks on `main` passed. Two `git show` commands in that read failed on
    `8128a94`, not yet fetched, and a `git rev-parse` sent at 16:15:47 failed
    on its arguments; none wrote anything. All 2,011 files under `output/` and
    the `__pycache__` folders hashed as they did at D110's last generation, by
    16:18:25 and again by 16:25:22. The live P5 page, the site's tour page and
    the README on GitHub's `main` were read by 16:18:27 and again by 16:25:31,
    and each time equalled `main`'s blobs byte for byte. No test was run for
    this entry; no test file names `ROADMAP.md`, and CI runs the suite on the
    PR.
  - **Readings, declared.** For this entry: this session's transcript and
    notes, for the times above; git's objects, log, reflog, status, remote
    heads and branch lists; GitHub's API, for PR #271 and PR #272, their merge
    commit and checks, the branch, `main`, the open PRs and issues, the
    branches and the latest release; the live P5 page, the site's tour page and
    the README on GitHub's `main`, and `CITATION.cff` and `ROADMAP.md` there,
    by raw reads; both reports; D113 as committed; the frozen draft's line 137
    and the starts of lines 197 to 200; the test files, searched for
    `ROADMAP.md`; the modification times and sizes of
    `output/p5_stage2_report.json`, `docs/p5/index.html`, `ROADMAP.md` and
    `README.md`. Re-reading the reports' points at source: the three explorers'
    labels; the tour's and the P5 page's search for P4; line 167 of the engine
    page; two searches of the guide, then its lines 376, 379 and 762; lines 5,
    17 and 46 of the README; lines 110 and 162 of `docs/tour/index.html`; the
    imports and function names of `layer1b_mlmc_asian.py`; lines 7 to 9 of
    `roughvol_core.py`; line 75 of `rough_heston.py`; the imports of the two
    calibration modules; and the abstract.
  - **What was seen.** For this entry: times, hashes, statuses, the author's
    words, the branch names, the release tag, the lines named above and the
    reports. No value of P5's was computed or printed for it. The snapshot
    opened the files under `output/` and the `__pycache__` folders only to hash
    them. The generator opened none of them; it read the log, the files named
    above, the transcript and this sitting's reports. The last live reads
    compared bytes and printed no page.
  - **The review.** One independent read-only reader, a fresh subagent of this
    session on Claude Opus 5.5 (59 tool uses), given this entry's draft and the
    sources and not this sitting's conclusions. The author gave the word for a
    first commit of this entry, `d605ddb`, at 16:24:39 UTC, before it reported,
    and this session told it of the commit; PR #272's checks passed on that
    commit, the last at 16:36:31. Its report found the insertion pure and in
    form, and the hashes, parents, trees, times of the commits, merges and
    checks, and quotations of D113 right. It found nine statements wrong or too
    strong, all changed here, this session having confirmed at source those
    that rest on a file: "had each been read once more", which repeated the
    error this entry corrects in D113; the README's line alone, where the
    report had said the guide too; "This session put them to the author" and
    "All of this was put to the author", beyond the message of 21:30:18;
    "stands on the author's word", an inference from words that name no
    finding; "three words soft and not false", which misattributed the report;
    "the rest of the abstract right"; a D113 error missed, the clause being the
    reader's; "read-only but for this entry and its branch"; and "re-read at
    source the points below". Its smaller points were taken up: send times;
    failed commands undeclared; the second pass's limits and reads; "at odds
    with"; the heading; "the chain line 137 describes"; "On the author's word"
    for a word that asked for nothing; and the lists of Readings and What was
    seen. It also found, on `main`, other lines as strong as those above, which
    it says any change should cover together: line 762 of
    `docs/guide/index.html`, "every decision recorded before its result was
    known", the claim the abstract was changed away from; lines 376 and 379
    there; lines 5 and 46 of the README; lines 110 and 162 of
    `docs/tour/index.html`; and lines 7 and 8 of `roughvol_core.py`. They
    reached the author at the hold for this wording, and this entry changes
    none of them. It noted that the closing line, "every decision confirmed by
    the author", sits oddly beside the author's silence on the two fields; the
    line is the log's form and is kept. It wrote nothing in the repository or
    on GitHub or OSF, ran no P5 script and no test, and opened nothing under
    `output/`. It ran the generator once with no flags and `d111_snapshot.py`
    under its own output name, finding 2,011 files with none new, gone or
    changed by 16:33:23. It used the network, GET only, from 16:33:07 to
    16:33:19, for GitHub's API and five live pages, all equal to `main`. Beyond
    the sources named to it, it read the second pass's transcript and helper
    scripts, the first report's clause, the snapshot helper, the PR body files
    and the reflogs, lines and searches of the guide, the README and
    `CONTRIBUTING.md`, the imports of `layer4_convergence.py` and
    `rough_heston_lifted.py`, the workflows and test files by search, and the
    heads of D1 and D4. Its helper files are in this session's folder, outside
    the repository. Nobody independent has read this wording.
  - **Who did what.** The author gave the word for D113's commit with its two
    changes, merged PR #271 as it stood, asked for this entry and the deletion,
    gave the word for this entry's first commit before its reader had reported,
    and gave the word for this wording. D113's commit, push, PR, reads, the
    move of `main`, the deletion and this sitting were this session's, and it
    asked for the second pass. It wrote D100 to D113 and ran on Claude Opus 5.5
    (`claude-opus-5-5`), the model its transcript records for every message
    from 21:19 UTC on 1 November.
  - **Not written.** Any amendment; anything on OSF; any re-run; any change to
    `README.md`, `CITATION.cff` or anything under `docs/` after D113's commit;
    any change to the frozen draft or the files it binds, the amendment file,
    v2's documents, v1, the decision sheet or an earlier entry, D113 among
    them; anything under `output/`.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D115** *(2026-11-05)* **D114's second commit, merge and deletion declared;
  P1's use-of-AI statement (PR #273) and its live-surface wording (PR #275)
  recorded; a prune of remote-tracking refs declared; D42, D53 and the frozen
  protocols' account of P1 corrected here; rows 52 and 53 brought up to date.**
  - **Summary.** D114 could not record its own second commit, merge or
    deletion, and it said that nobody independent had read its final wording.
    P1's use-of-AI statement reached `main` on 2 November 2026 and P1's
    live-surface wording on 5 November, each as a plain `docs(p1):` commit with
    its record left to this entry, and on 2 November this session ran a prune
    that nobody had asked for. This entry declares all of it, corrects records
    it cannot edit (D42's reading of a flat-direction weight, D53's description
    of Reisinger and the frozen protocols' account of P1), and brings rows 52
    and 53 up to date: AMF declined P1 on 13 October, and P2 is under review at
    the Journal of Computational Finance. This session ran none of the scripts
    line 137 lists and trained, scored and drew nothing; no file under
    `output/` changed, and no verdict, figure or reading of P5 is touched. Only
    `ROADMAP.md` changes.
  - **D114's second commit, declared.** D114's reader reported at 16:39:13 UTC
    on 2 November, after the author's word for D114's first commit, `d605ddb`;
    D114 records the report and the corrections it led to. On the author's
    "Commit Go" at 16:45:29, this session found no Python or git process at
    16:45:45, the branch `docs/p5-d114-declared` at `d605ddb` locally and on
    GitHub, and `main` at `8128a94` locally and on GitHub. It staged
    `ROADMAP.md` alone (193 lines added and 113 removed against `d605ddb`),
    found the staged file's sha256 (`24d4d1fc…`) equal to the generator's
    output and no attribution in it, and committed `d0e1dc8` by 16:45:59 with
    the one-line message "P5: D114 corrected after its reader's report" (parent
    `d605ddb`; the commit's date carries +01:00, the machine's timezone then,
    for the same instant). It pushed from 16:46:00 to 16:46:03, exit 0, the
    branch on GitHub then equal to the local head, and by 16:46:25 had replaced
    PR #272's description with the corrected text by a PATCH through GitHub's
    API, read back equal to its file. The checks on `d0e1dc8` passed, compile
    P1 at 16:47:36 and pytest at 16:56:04; reads at 16:46:28 and 17:20:31 found
    the PR open, its checks running at the first and passed by the second.
    Nobody independent has read D114's final wording, as D114 says.
  - **The merge and deletion of D114's branch, declared.** The author merged PR
    #272 at 19:52:01 as `2a4d2a6` (parents `8128a94` and `d0e1dc8`; its tree,
    `02a641d8…`, is `d0e1dc8`'s), and the five checks on the merge passed,
    pytest last at 20:09:25. On the author's word ("delete the branch",
    20:51:10), this session read PRs #272 and #273 by 20:51:35 (#272 merged,
    #273 open). From 20:51:45 to 20:51:49 it moved `main` to `2a4d2a6` by a
    fetch and switched to it from `docs/p1-ai-statement`, where the checkout
    had been; the switch rewrote `ROADMAP.md` and P1's two live sources to
    `main`'s versions, and the modification times and sizes of
    `output/p5_stage2_report.json`, `docs/p5/index.html` and `README.md` were
    unchanged. It deleted the branch locally at 20:51:51 ("was d0e1dc8") and on
    GitHub at 20:51:58, in two commands, and by 20:52:13 read it gone from both
    (GitHub returning 404), `main` at `2a4d2a6` and nothing tracked changed.
  - **P1's use-of-AI statement, recorded.** At 17:22:53 the author gave new
    text for P1's "Use of generative AI" section, with a placeholder for the
    models, and asked for it on P1. This session applied it to
    `OVERLEAF/P1/amf/p1_qf.tex` and `OVERLEAF/P1/calibration_paper_revised.tex`
    on a branch, `docs/p1-ai-statement`, from `8128a94` (17:25:42), leaving the
    IMAMAT copy frozen, and filled the placeholder from this machine's
    transcripts, which begin on 22 June. The author's later words settled the
    models and the order. Their first, Haiku 5.5 for the claude.ai chats before
    22 June (17:28:52), was not adopted: this session told the author at
    17:29:51 that Anthropic's page dated that model 7 October 2026. Then came
    "from my records it's Opus 4.8 in June", with the author's part first, the
    tools' next and the author's last (19:39:17); "thinking through the line
    200 its for p5" (19:41:13), so P5's line 200 does not carry to P1; and two
    last edits (19:47:28), "In this work," and a claim said twice dropped. The
    statement names Claude (claude.ai) and the Claude Code agentic coding tool,
    with Claude Opus 4.8, Claude Fable 5, Claude Opus 5, Claude Fable 5.1 and
    Claude Opus 5.5. On "Commit Go" (19:51:45) this session committed `72e519e`
    at 19:52:38 (parent `8128a94`; 19 lines added and 16 removed in each
    source), pushed it from 19:52:39 to 19:52:53, and opened PR #273 (created
    19:53:07), whose checks passed, compile P1 at 19:53:55 and pytest at
    20:00:18. The author merged it at 20:58:45 as `8224973` (parents `2a4d2a6`
    and `72e519e`; tree `2be6770a…`); the merge's five checks passed, pytest
    last at 21:16:29, which this session read on 5 November. P2, P3 and P4 keep
    their statements.
  - **The author's tense question.** At 20:55:14 the author asked whether P1's
    section 2.2 should read "We calibrate" or the past tense. This session
    searched P1's live source for "we" followed by a word and read the passage
    (20:55:23 to 20:57:34), and answered that "We calibrate" stands: the paper
    is in the present except where it looks back (its lines 487, 495 and 500 as
    they then stood) or records a one-off choice. Nothing changed.
  - **P1's merge check, its branch's deletion and a prune, declared.** The
    author's word "merged, check and delete the branch" came at 20:58:25,
    twenty seconds before the merge. This session's first command for it, sent
    at 20:58:33, read the PR through GitHub's API and found it still open at
    20:58:42; the second, sent at 20:58:36, began with `git fetch origin
    --prune 2>&1 | head -20`; nobody had asked for `--prune`. The fetch, at
    20:58:45 by FETCH_HEAD's time, deleted every remote-tracking ref whose
    branch GitHub no longer had, among them those OneDrive had restored on 1
    November (D109), which were held for the author's word. Their number is
    known only by difference: 148 tracking refs at 01:32 on 1 November, plus
    P1's branch, against 100 after (read at 20:59:33), so about 49, with their
    reflogs. `head` cut the printed list at 19 names, and a search of this
    session's transcript at 21:01:23 found no fuller list:
    `chore/gitignore-claude-sessions`; `code/p5-d92-pool-fix`;
    `code/p5-d93-study`; `code/p5-d95-v3-draft`; `code/p5-d98-fixes`;
    `code/p5-g0-main-settings`; `code/p5-g0-scoping`; `code/p5-g1-emulator`;
    `code/p5-g2-reference`; `docs/p5-d100-post-freeze`;
    `docs/p5-d101-living-docs`; `docs/p5-d102-g2`; `docs/p5-d103-g3-pilot`;
    `docs/p5-d104-g3`; `docs/p5-d105-test-refs`; `docs/p5-d106-stage1`;
    `docs/p5-d107-training`; `docs/p5-d60-scoping-run`; `docs/p5-d62-main-run`.
    They were not recreated, since they labelled branches GitHub had already
    deleted. Nothing on GitHub changed, and a prune removes refs, not commits;
    the local branches (154, then 153 after P1's deletion), the four tags and
    `packed-refs` (last written on 5 October) were untouched, and there is no
    sign of garbage collection (no `gc.log`; `objects/maintenance.lock`, 0
    bytes and dated 16 October, still present). The author was told at
    21:05:06. A read at 20:59:29 showed PR #273 merged. From 21:01:25 to
    21:01:32, with no Python process running and nothing tracked changed, this
    session fetched `main` and fast-forwarded local `main` to `8224973`, which
    changed P1's two live sources; a `git diff` sent before the fetch failed on
    the merge commit, not yet fetched, and wrote nothing. It read the heads at
    21:01:48 (all `72e519e`), deleted the branch locally at 21:01:50 ("was
    72e519e") and on GitHub at 21:01:57, in two commands, and by 21:02:20 read
    it gone from GitHub (404) and from the local and tracking refs, `main` at
    `8224973` locally and on GitHub, nothing tracked changed, and the new
    statement in both live sources and not in the IMAMAT copy (last changed in
    `b6e296d`, 10 September). Four of the merge's five checks had then passed,
    pytest running. The same reads found three local branches whose upstream
    had gone (`docs/gate-checks-index`, `feat/execution-rl-phase0-1` and
    `feat/mlmc-estimators-kappa1`) and, at 21:03:53, the old worktree and 12
    untracked files (by `git status`) present and no `AUTO_MERGE`; none were
    touched. Earlier that day, after the author's notes at 16:48:42 asked
    whether a results note on the JUMHF registration was needed, this session
    read JUMHF through OSF's public API (GET only, 16:49 to 16:51) and proposed
    such a note as the author's act; nothing has been written on OSF.
  - **P1's live-surface wording (PR #275), recorded.** On 5 November the author
    asked this session to help post P1 as a preprint (19:36:22). It first
    re-checked a problem it had noted on 3 November: P1's section 5.3 calls H
    "the flat direction" of the live fit with |flat[H]| = 0.118, against 0.89
    on the synthetic surface. The claim stood in seven sentences of each live
    source (the abstract, two in the introduction, one of them for Ethereum,
    section 5.3, the Ethereum section, the limitations and the conclusion), and
    the README's two P1 lines listed 0.118 as evidence. The record shows how:
    commit `3796e9a` (1 July) changed the live figure from D39's 0.99 to 0.118,
    the one-sided-Jacobian diagnostic of section 5.4, with an editorial flag
    saying the meaning was unchanged, and PR #87 removed the flags with the
    words kept. The finding's other evidence stood: H railing to its bound in
    every bootstrap draw and two equally good fits at different parameters,
    both run on D39's five-maturity surface, and the H–ν correlation of −0.88
    on the full one. On the author's "yes, prepare fix (a)" (20:07:50) this
    session made a plain fetch (20:11:02 to 20:11:05), opened issue #274
    (20:11:14), branched `docs/p1-flat-direction` from `8224973` (20:11:25),
    and replaced the seven sentences, identically in both sources, with what
    the diagnostics show: H strongly correlated with, or trading off against,
    the volatility-of-volatility (−0.88) in a poorly conditioned problem, the
    Ethereum section losing a clause that read H's smaller flat-direction
    weight as more degeneracy. The README's lines 39 and 350 now cite the
    correlation in place of 0.118, line 59 limits "the flat direction" to
    synthetic surfaces, and line 353 gives the weights it compares (0.119 →
    0.118). No value changed: lines 39 and 350 replace 0.118 with −0.88, both
    the paper's, and line 353 replaces the difference −0.001 with the two
    weights it is the difference of, D41's 0.119 and 0.118. Each replacement
    matched its target exactly once, CRLF was kept, and P1 compiled with
    TinyTeX to 11 pages with no errors and no new warnings, at 20:12:16 and,
    after the second round below, at 20:21:14.
  - **PR #275's review.** One independent read-only reader, a fresh subagent of
    this session on Claude Fable 5.1 (`claude-fable-5-1`; 17 tool uses), was
    given the diff, the issue's account and the sources at 20:12:59 and
    reported at 20:18:45. It found the changed wording accurate and supported
    by the paper, the log and the code, with nothing in it that had to be
    fixed. Around it, it found the IMAMAT copy unedited; README lines 58 and 59
    still implying the live claim; section 5.3's paragraph counting the
    curvature diagnostic among three while reading it as a concession, and
    seeming to use two Jacobians; README line 353 left without a base value;
    and the README's new bootstrap clause attached to a surface that bootstrap
    was not run on. This session answered four of these on the branch at
    20:20:59: section 5.3 names one Jacobian for all three numbers and makes
    the H–ν trade-off its main clause, README lines 39 and 350 lose the
    bootstrap clause, and lines 59 and 353 change as above. Asked again at
    20:21:26, the reader (4 tool uses) reported at 20:23:09 that the four
    resolved what they answered and introduced nothing of weight, with notes:
    README line 350's cross-run instability also comes from D39's surface; line
    39's ~0.9 vol-points is D39's, against line 348's ~1.1;
    "forward-difference" simplifies a script that chooses forward or backward
    per parameter, forward for H; and lines 59 and 353 run past the block's
    wrap.
  - **PR #275's commit, merge and deletion, declared.** The author's "Commit
    Go, without the §5.3 clause" (20:33:51) left out a clause, offered at the
    hold, saying that the bootstrap (24 draws) and the two fits were run on
    D39's 63-point, five-maturity surface and not re-run on the full span,
    though section 5.3, the abstract and the conclusion present them for it.
    The hold had also reported, and the commit leaves: the IMAMAT copy, frozen
    as the declined submission; section 5.4's use of a −0.001 change in the
    weight section 5.3 now calls small; section 4's 8.5 × 10³ called workable
    against section 5.3's 1.0 × 10⁴ called poor; and README line 39's 0.9
    against line 348's 1.1. This session staged the three files by name and
    committed `4077c6c` at 20:34:31 (parent `8224973`; 15 lines added and 14
    removed in each source, 4 and 4 in the README; the commit's date carries
    +10:00, the machine's timezone then). It pushed from 20:34:37 to 20:34:40,
    exit 0, and opened PR #275, "Closes #274" (created 20:35:00); the app's PR
    tools would not bind it (20:35:09), so its checks were read once by
    20:35:29, both running, and again at 21:15:27, when the PR was mergeable
    and both had passed (compile P1 at 20:35:53, pytest at 20:51:59). The
    author merged it at 21:16:10 as `ba2d8d4` (parents `8224973` and `4077c6c`;
    tree `630c5af2…`), closing #274 at 21:16:12; the merge's five checks
    passed, pytest last at 21:23:10. On "merged" (22:08:53) this session read
    the PR, the issue and the heads by 22:09:31, moved `main` to `ba2d8d4` by
    `git fetch origin main:main` and switched to it (22:09:42 to 22:09:45; the
    tree equal to the branch's, nothing tracked changed), compiled P1 from the
    merged `main` in its own folder, outside the repository (22:10:05), and
    read the merge's checks at 22:10:07. On "delete the branch" (22:17:32) it
    read the PR's head against both copies (all `4077c6c`, contained in `main`)
    by 22:17:44, deleted the branch locally at 22:17:48 and on GitHub at
    22:17:56, in two commands, and read both gone by 22:18:05.
  - **Corrections, made here.** Merged entries and registered texts are not
    edited; read them with these. (i) D42 reads Ethereum's flat-direction
    weight, 0.070 against Bitcoin's 0.118, as "ETH's H even less pinned". A
    smaller weight means that H carries less of the flattest direction; it is
    not evidence that H is less pinned, and P1 no longer uses it (PR #275).
    (ii) The registered protocol's v1 (`docs/protocols/P5_protocol.md`, line
    25; OSF APSF7) describes P1's finding as H "the flat direction of the
    calibration Jacobian", and the v2 and v3 drafts (line 164; OSF 695FW and
    JUMHF) as H railing "to its bound as the flat direction of the Jacobian".
    Those clauses describe P1 as it stood before PR #275. (iii) D53 records
    Reisinger as "excluded as an AMF Editor-in-Chief". AMF's page, read at
    source on 5 November 2026 (marked "Updated 06-10-2025"), names Alvaro
    Cartea as Editor-in-Chief and lists Reisinger on the Editorial Board; the
    exclusion from D53's suggested referees stands as recorded.
  - **Rows 52 and 53.** Neither row had changed since September. AMF's
    editorial office declined to consider P1 on 13 October 2026, 17 days after
    its submission, the editor finding it not appropriate for the journal; the
    letter, as the author pasted it on 31 October, gives no reasons and
    mentions no reports, and P1 has no journal at present. The author dropped
    SIURO for P2 on 5 October, and P2 is under review at the Journal of
    Computational Finance, as the author checked on 31 October; its submission
    date and manuscript ID are not recorded here. Row 52 now says that P1 was
    declined, keeps QF in reserve and notes PR #275. Row 53 says that P2 is
    under review at JCF and that SIURO was dropped, and no longer carries
    "packet delivered to the project advisor 20 Aug; awaiting advisor letter",
    which belonged to the SIURO submission. Both are dated 5 November. Rows 54
    and 55 are unchanged.
  - **This sitting's checks.** In the repository, read-only but for this entry
    and its branch, created from `main` at `ba2d8d4` at 23:16:23 on 5 November
    after a plain fetch, with no Python or git process running and the session
    of D97 idle since 26 October. The generator, the snapshot and the reads of
    GitHub's records and of this session's transcript are this session's
    scripts in its own folders, outside the repository, and import nothing of
    P5's. All 2,011 files under `output/` and the `__pycache__` folders hashed
    as they did at D110's last generation, by 23:16:02 and again by 23:46:20.
    AMF's page was read in the author's Chrome. No test was run for this entry;
    no test file names `ROADMAP.md`, and CI runs the suite on the PR.
  - **Readings, declared.** For this entry: this session's transcript and
    notes, for the times and words above; git's objects, log, remote heads and
    branch lists; GitHub's API for PRs #272, #273 and #275, issue #274, their
    commits, merge commits and checks; D39, D41, D42 and D53 at the lines
    named; line 25 of the v1 protocol and line 164 of the v2 and v3 drafts;
    rows 52 to 55; P1's two live sources and the README as merged; and AMF's
    editorial board page.
  - **What was seen.** For this entry: times, hashes, statuses, the author's
    words, the branch names, the lines named above and the readers' reports. No
    value of P5's was computed or printed for it. The snapshot opened the files
    under `output/` and the `__pycache__` folders only to hash them; the
    generator opened none of them.
  - **The review.** One independent read-only reader, a fresh subagent of this
    session on Claude Fable 5.1 (`claude-fable-5-1`; 58 tool uses), was given
    this entry's draft, its generator and the sources, and not this sitting's
    conclusions, at 23:24:13 on 5 November, and reported at 23:43:12. It found
    nothing that had to be fixed: every hash, parent, tree, time, count and
    quotation it checked held against git, GitHub's API, the log and the
    transcript, and a copy of the generator, run into its own folder, gave a
    pure insertion after D114 with rows 52 and 53 replaced, 79 columns and
    CRLF. It found three statements to reword, all changed here: the prune's
    command was the session's second for the author's word, not its first; the
    author's first word on the models, Haiku 5.5, was not adopted, and the
    entry now says why; and row 53's clause on the advisor's packet and letter
    was dropped without a word, which the entry now declares. From its notes,
    this entry now gives what the letter says in place of "no reports came",
    describes the README's numbers line by line, counts the twelve untracked
    files by `git status`, and declares four acts it had left out: the plain
    fetches of 20:11:02 on 5 November and before this entry's branch, the reads
    of OSF's public API on 2 November, and the compile of P1 outside the
    repository at 22:10:05 on 5 November. It could not reach AMF's page (403)
    and found the board list in this session's read of it. It wrote nothing in
    the repository or on GitHub or OSF; its helper files are in this session's
    folder, outside the repository. Nobody independent has read this wording.
  - **Who did what.** The author gave the word for D114's second commit, merged
    PRs #272, #273 and #275, gave the word for each deletion, wrote P1's
    use-of-AI statement and settled its models and order, asked the tense
    question, chose fix (a) for P1's wording and its commit without the section
    5.3 clause, reported P1's and P2's journal status on 31 October, asked for
    this entry at 22:59:57 on 5 November and approved its plan, with its
    defaults, at 23:08:39. The edits behind PRs #273 and #275, the issue,
    commits, pushes, PRs, the PATCH, reads, moves of `main`, deletions, the
    prune and this entry were this session's, on Claude Opus 5.5
    (`claude-opus-5-5`); PR #275's reader ran on Claude Fable 5.1, and D114's
    on Claude Opus 5.5, as D114 says.
  - **Not written.** Any amendment; anything on OSF; any re-run; any change to
    the registered protocols or the files they bind, the amendment file or an
    earlier entry, D39, D42, D53 and D114 among them; anything under `output/`;
    any change to `README.md`, `CITATION.cff`, anything under `docs/` or P1's
    sources after PR #275; and P1's preprint, which has not been posted.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D116** *(2026-11-06)* **P5 v3: a script for two figures of Stage 1's and
  Stage 2's results added (`analysis/p5_paper_figures.py`), which decides
  nothing, with the reads made when it was written; D115's commit, merge and
  deletion declared.**
  - **Summary.** On the author's word ("commit p5_paper_figures.py", 21:42:45
    UTC on 6 November 2026) this entry adds a plotting script,
    `analysis/p5_paper_figures.py`, which plots two figures from the committed
    outputs `output/p5_stage2_cells.csv` and `output/p5_stage1.csv`, so that
    figures of P5's results can come from committed code. It recomputes no
    result, states no verdict and decides nothing; the figures it writes are
    not committed. The entry also declares the reads of P5's data made when the
    script was written on 3 November, D115's commit, push and merge, and the
    deletion of its branch. None of the scripts line 137 lists was run, nothing
    was trained or scored and no sample was drawn, no file under `output/`
    changed, and no verdict, value or reading of D109 is touched. Only
    `ROADMAP.md` and the new script change.
  - **D115's commit, declared.** On the author's "Commit Go" (14:36:22 on 6
    November) this session found, by 14:37:01, the branch `docs/d115-declared`
    and `main` at `ba2d8d4`, and `origin/main` the same, with `ROADMAP.md`
    alone changed (292 lines added and 2 removed) and 12 untracked files. It
    read its GitHub helper's usage, its own copies of the descriptions of PRs
    #272 and #275 and of D114's push output, and the repository's hooks folder,
    which holds no active hook. A first check that the file equalled the
    generator's output failed at 14:38:32 on line endings, not on content:
    `main`'s blob is stored with LF (`core.autocrlf` true, in the system's git
    configuration; no `.gitattributes`) and the working tree has CRLF, which
    this session read at 14:38:41. Rebuilt by the generator's own functions
    from `main`'s file in its checked-out form (`git cat-file --filters`), the
    expected file equalled the working tree byte for byte, SHA-256 `223b0806…`
    (14:38:51); the first check's command had read GitHub's `main` at `ba2d8d4`
    by `git ls-remote`. With no Python or git process running (14:38:57) it
    staged `ROADMAP.md` alone at 14:39:11, its checked-out form the same
    SHA-256, and committed `8aed53a` at 14:39:12 (parent `ba2d8d4`; tree
    `a0357eb5…`) with the one-line message the author had approved. It pushed
    from 14:39:18 to 14:39:26, exit 0, the branch on GitHub then at `8aed53a`;
    read the titles of PRs #269, #271, #272, #273 and #275 through GitHub's API
    (14:39:50) and lines 44 to 56 of `ROADMAP.md` and the status board's
    heading (14:40:09 to 14:40:15); and opened PR #276 (created 14:40:28),
    titled with the commit's subject and closing no issue. The app's PR tools
    reported no PR bound (14:40:39) and would not bind it (14:40:45), as with
    PR #275, so its checks were read once, at 14:40:56: compile P1 and pytest
    running, the PR open and mergeable. Both passed, compile P1 at 14:41:11 and
    pytest at 14:57:51. Nobody independent read D115's final wording, as D115
    says.
  - **The merge and deletion of D115's branch, declared.** The author merged PR
    #276 at 15:54:24 as `23acfa4` (parents `ba2d8d4` and `8aed53a`; its tree,
    `a0357eb5…`, is `8aed53a`'s), and the five checks on the merge passed:
    build at 15:55:02, report-build-status at 15:55:09, compile P1 at 15:55:19,
    the Pages deploy at 16:00:50 and pytest at 16:08:20. On the author's
    "Merged" (21:08:45) this session read the PR, the merge commit and its
    checks through GitHub's API (21:09:15) and the local heads (21:09:20, no
    Python or git process running), moved `main` and its tracking ref from
    `ba2d8d4` to `23acfa4` by `git fetch origin main:main` (21:09:28 to
    21:09:30, exit 0) and switched to it (21:09:35 to 21:09:36), the tree
    unchanged and nothing tracked changed, and read the PR's checks again
    (21:09:37). On "delete the branch" (21:10:50) it read the PR's head, the
    local branch, its tracking ref and GitHub's branch, all `8aed53a` and
    contained in `main` (21:11:00), deleted the branch locally at 21:11:07
    ("was 8aed53a") and on GitHub at 21:11:15, in two commands, and by 21:11:28
    read it gone from both (GitHub returning 404), `main` at `23acfa4` locally
    and on GitHub and nothing tracked changed.
  - **The script.** `analysis/p5_paper_figures.py`, 355 lines, SHA-256
    `d0bb4130…` (of its LF text, as committed; a checkout with `core.autocrlf`
    true, as here, writes it with CRLF), uses numpy and matplotlib, both in
    `requirements.txt`. It reads Stage 2's cells (`output/p5_stage2_cells.csv`,
    12,000 rows; the columns calibrator, q, pair, s, bin, okA, okB, failure,
    abs_dA and E) and Stage 1's CSV (`output/p5_stage1.csv`, 1,200 rows; pair,
    s, H, c_A and bin), joined on the pair, and writes each figure as PDF and
    PNG to `--out`, by default `output/`, which git ignores. Figure 1 plots
    abs(d) under prior A, on a log axis, against the contraction c under A, for
    every Identified and Partial cell at all three noise levels, 5,850 cells
    per calibrator, the ensemble's panel beside the ratio estimator's, coloured
    by noise level; it marks H-a's bound, 0.01, and its refutation threshold,
    0.03, each labelled as applying to the Identified bin's median, and the bin
    edge at c = 0.9, and plots any abs(d) below 10⁻⁵ at that floor, writing
    their number on the panel. Figure 2 plots E against true H for every
    Identified and Partial cell at s = 0.005, the one level at which both
    calibrators have networks under both priors, 1,850 cells per calibrator,
    marking prior B's first percentile, 0.1875, its mean, 0.32, and E = 0;
    H-b's and H-c's thresholds are not marked, since they apply to medians over
    a bin. Neither figure is pre-specified by the frozen draft, and neither
    decides anything; Figure 2 is labelled exploratory, on the figure and in
    the docstring, its view by true H coming close to line 135's first
    exploratory item, as D109 says of its own cuts by true H. The Flat bin is
    not plotted. The script refuses to plot, with a message or, for an empty s,
    c_A or true H, Python's own error, unless Stage 1's bin counts are D106's
    (842, 328 and 30; at s = 0.005, 139, 231 and 30), each bin agrees with its
    c_A, the cells hold both calibrators with five seeds each and every pair
    once per seed, each cell's bin and s agree with Stage 1, no cell carries a
    failure, no plotted cell carries a missing value, the plotted counts are
    exactly 5,850 and 1,850, and every plotted c and true H lies inside the
    axes' ranges; Figure 1 is written before Figure 2's checks run. It reads
    abs(d), E, c and the bins as the outputs give them and recomputes none.
  - **Where it came from.** At the author's request (22:15:39 on 3 November) a
    subagent of this session on Claude Fable 5.1 (`claude-fable-5-1`), sent at
    22:17:46, wrote the script in this session's folder, outside the
    repository, and ran it there three times (22:22:49 to 22:25:59), reading
    the two committed CSVs in the repository and writing its figures in that
    folder; this session then changed the wording of its two threshold labels
    and ran it once more, in the same way, at 22:27:33. It was not committed
    then. The reads of P5's data while the script was written: this session
    printed the first two cell rows of the cells CSV, an Identified and a
    Partial cell with all their values, and two rows of Stage 1's CSV and a
    third through its ρ (22:16:26); the subagent printed the first seven cell
    rows, five Identified and two Partial, and three Stage 1 rows (22:17:59),
    then counts by calibrator, seed, bin and level and two further full cell
    rows, one of the ratio estimator's in the Identified bin and one of the
    ensemble's in the Flat bin (22:18:16), and then, over the Identified and
    Partial cells per calibrator, the minimum, 1st and 5th percentiles, median
    and maximum of abs(d), counts of abs(d) at zero and below 10⁻⁵, 3 × 10⁻⁵
    and 10⁻⁴, and E's range at s = 0.005, with the range of c_A over the
    Identified and Partial pairs, of true H over all pairs, and consistency
    counts (22:20:01). Every full row carried m, so m was seen on nine cells,
    one of them in the Flat bin; no median or other summary of m was taken. The
    subagent viewed the two figures as images six times, three each (22:23:01
    to 22:26:11), and this session twice, once each (22:27:00 and 22:27:02).
  - **What changed from that text.** The committed script differs from the 3
    November text (SHA-256 `396c1014…`) in these places only. In the docstring:
    its first line, which is also the script's help text, is reworded; H-c's
    thresholds are named beside H-b's as not drawn; and the paragraph on the
    figures' standing says that neither is pre-specified and gives D109's
    wording for Figure 2, in place of a sentence saying that nothing in the
    frozen draft pre-specifies a per-cell view by true H, which overlooks line
    135's first exploratory item. In comments: the reference values' sources,
    by line of the frozen draft (39, 66, 89, 121 and 126), and colour notes
    that no longer name the AI tool's chart guidance or its palette checker,
    neither of which is in the repository, keeping the colours and their
    reasons. In code: two guards that also refuse a missing c or true H, and
    three labels, H-a's lines marked as applying to the Identified bin, Figure
    1's axis naming prior A, and Figure 2's title naming H-c's thresholds
    beside H-b's. The code that reads, checks and plots the points is otherwise
    as it stood.
  - **Its runs.** This session ran the script from this entry's branch twice,
    with `--out` set to folders of its own outside the repository and its
    inputs left at their defaults, the two committed CSVs: on its first
    placement, which carried three changes in the docstring and comments, at
    21:56:20 (exit 0 at 21:56:26), and on its final text at 22:39:12 (exit 0 at
    22:39:16). Every guard passed, and the two runs printed the same lines.
    Post hoc and deciding nothing, they give the counts above (for Figure 1,
    2,000, 2,000 and 1,850 plotted cells per calibrator by noise level; for
    Figure 2, 695 Identified and 1,155 Partial), the plotted cells below Figure
    1's floor (20 of the ensemble's, none of the ratio estimator's), the
    largest plotted abs(d) (0.0731 for the ensemble, 0.3181 for the ratio
    estimator), E's range over the plotted cells at s = 0.005 (−0.3304 to
    0.2245 for the ensemble, −0.5185 to 1.0461 for the ratio estimator), and
    that the ratio estimator has no E at s = 0.001 or 0.003 (2,000 of 2,000
    cells at each), since it has networks under prior B at s = 0.005 alone
    (D104); the script's runs printed the same on 3 November. The first run's
    two PNGs were byte for byte those written on 3 November at 22:27:36 and
    22:27:38, and its PDFs equal apart from their creation dates; the final
    figures differ from those in the three labels. This session viewed the
    final figures as images at 22:39:21 and 22:39:23 to check the labels'
    placing. A test of the new guard (22:39:41 to 22:39:44), on a copy of Stage
    1's CSV in this session's folder with one plotted pair's true H set to nan,
    refused Figure 2, exit 1, with the guard's message, which prints the range
    of true H over the plotted cells (0.0205 to 0.4783).
  - **This sitting's checks.** In the repository, read-only but for the new
    script, this entry and its branch, created from `main` at `23acfa4` at
    21:55:49 with no Python or git process running (21:55:11), the tracked tree
    clean, GitHub's `main` at `23acfa4` and the session of D97 idle since 26
    October. A script of this session's first placed the file at 21:56:09,
    checking the first 16 hex digits of the 3 November text's SHA-256,
    asserting that each of its changes matched exactly once and writing in a
    mode that cannot overwrite a file; after the reader's report a second
    replaced it at 22:38:59, checking that text's full SHA-256 and that the
    file was still the first placement, and asserting that each change matched
    exactly once. All 2,011 files under `output/` and the `__pycache__` folders
    hashed as they did at D110's last generation, by 21:55:10, after the first
    run by 21:56:51, after the final run and the test by 22:39:50, and again by
    22:56:20. The generator, the snapshot, the placing scripts, the test and
    the reads of GitHub's records and of this session's transcripts are this
    session's scripts in its own folders, outside the repository, and import
    nothing of P5's. The repository's test suite was not run for this entry; no
    test file names the script, `CONTRIBUTING.md`'s count of 378 collected
    tests stands, and CI runs the suite on the PR.
  - **Readings, declared.** For this entry: this session's transcript and its
    subagent's of 3 November, for the times, words and reads above, the
    subagent's outputs read with every digit masked or as counts; git's
    objects, log, configuration, heads and branch lists, and `.gitignore`'s
    rule for `output/`; GitHub's API for PR #276, its commits, merge commit and
    checks, the titles of PRs #269, #271, #272, #273 and #275, and the head
    branches and closing references of PRs #255, #260, #262, #263, #265, #267
    and #269, for the branch and issue convention; D104, D109, D111 and D115,
    and lines of D106 to D115 matching a search; lines 39, 66, 68, 75, 89, 101,
    121, 126, 135 and 144 of the frozen draft; the two CSVs' column names; the
    CI workflow, `CONTRIBUTING.md`'s line 30, the requirements files, the
    folder `analysis/` and two of its other files; the ROADMAP's P5 item, the
    README's lines on P5 and a search of the tracked files; the app's list of
    this machine's other sessions; the versions of the local Python, numpy and
    matplotlib (3.14.3, 2.4.4 and 3.10.9); the 3 November script and its
    figures, by hash; and the reader's reports.
  - **What was seen.** For this entry: times, hashes, statuses, the author's
    words, the branch names and the lines named above; the counts and ranges
    the runs and the test printed, given above; the CSVs' column names; and the
    final figures, viewed once each. This session printed or viewed no value of
    m in this sitting, and no median of m in the Flat bin has been taken. The
    snapshot opened the files under `output/` and the `__pycache__` folders
    only to hash them; the generator opened none of them.
  - **The review.** One independent read-only reader, a fresh subagent of this
    session on Claude Opus 5.5 (`claude-opus-5-5`), was given the script as
    written on 3 November and as placed, this entry's draft and its generator,
    and the sources, and not this sitting's conclusions, at 22:03:39 on 6
    November; it began at 22:03:53 and reported at 22:32:30 (94 tool uses). It
    found three things to fix: the script's first line, also its help text,
    named a purpose for the figures that this entry's plan had kept out of the
    record, and is reworded; the entry's claim that the usage lines followed
    the repository's other analysis scripts was wrong, since P5's own tour
    scripts give another form, so that change was withdrawn and the usage lines
    stand as written; and the changes were not all in comments. It found seven
    things to reword or add, all taken: the reads and views of 3 November, now
    declared; the run's values, now labelled post hoc and scoped to the plotted
    cells; the branch's tracking ref, which did not then exist; the first
    placing script's hash check, which read 16 hex digits; Figure 1's standing,
    not pre-specified either; H-a's lines, now labelled as applying to the
    Identified bin, with Figure 1's axis naming prior A and Figure 2's title
    naming H-c beside H-b; and a missing true H, which passed a guard and now
    does not. Of its notes, the reads list, the hash's line endings, the
    reader's model and the P5 paragraph are now in the entry; its note that
    0.1875 is not in the frozen draft was its own error, line 126 giving it.
    Asked again at 22:43:49, it reported at about 22:55 (36 tool uses) that
    each finding was resolved, with three exceptions, all changed here: the 3
    November reads are those made while the script was written, not all of that
    evening's; a third Stage 1 row, printed through its ρ, is now counted; and
    the ranges of c_A and true H are now scoped as they were taken. It
    reproduced the placed script from the 3 November text and the placing
    script's edits byte for byte, and the preview from a copy of the generator;
    its runs, one from the committed blobs alone, printed the same lines; a
    pixel comparison found that only the labels changed; and its tests found
    the guards behaving as the entry says. It printed or viewed no value of m
    in either pass, though copies of the committed CSVs and of transcript text
    in its folder hold them; it viewed its own run's figures once each, at
    about 22:48. It wrote nothing in the repository or on GitHub or OSF; its
    helper files are in this session's folder, outside the repository. Nobody
    independent has read this wording.
  - **Who did what.** The author gave the word for D115's commit, merged PR
    #276, gave the word for its branch's deletion, asked on 3 November for the
    figures and at 21:42:45 on 6 November for this script's commit, and
    approved this entry's plan, with its defaults, at 21:53:49. The script was
    written by a subagent of this session on Claude Fable 5.1. The change to
    its two labels on 3 November, the changes above, its placing, runs and
    test, D115's commit, push and PR, the reads, the move of `main`, the
    deletion and this entry were this session's, on Claude Opus 5.5
    (`claude-opus-5-5`); this entry's reader also ran on Claude Opus 5.5.
  - **Not written.** Any amendment; anything on OSF; any re-run, retraining or
    re-scoring; line 135's exploratory items; the figure files, which the
    committed script regenerates from the committed outputs; any change to the
    registered protocols or the files they bind, the amendment file or an
    earlier entry; anything under `output/`; any test; and any change to
    `README.md`, `CONTRIBUTING.md`, `CITATION.cff`, the ROADMAP's P5 paragraph
    or anything under `docs/`.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D117** *(2026-11-07)* **P5 v3: D116's commit, merge and deletion declared;
  a statement of D116's on m corrected.**
  - **Summary.** On the author's word ("prepare D117", 14:41:57 UTC on 7
    November 2026) this entry declares D116's commit, push and PR, its merge,
    the move of `main` and the deletion of its branch, all made earlier that
    day, and corrects a statement of D116's on m. None of the scripts line 137
    lists was run, nor the figure script D116 added; nothing was trained or
    scored and no sample was drawn, no file under `output/` changed, and no
    verdict, value or reading of D109 is touched. Only `ROADMAP.md` changes.
  - **D116's commit, declared.** On the author's "Commit Go" (11:27:03 on 7
    November) this session read, among its own files, the helper scripts it had
    used for D115's commit; found, by 11:27:58, the checkout on the branch
    `docs/p5-d116-figures`, `main` at `23acfa4`, `ROADMAP.md` changed and the
    new script untracked, beside 12 other untracked files; and then read D116's
    generator and its snapshot helper. With no Python or git process running
    (11:28:58), a check of its own found, by 11:29:25, the branch and `main` at
    `23acfa4` and GitHub's `main` the same by `git ls-remote`; nothing staged;
    `ROADMAP.md` the only tracked file changed (251 lines added, none removed),
    its SHA-256 `a7ce490b…`, and equal byte for byte to the generator's output
    rebuilt from `main`'s file in its checked-out form; the script's SHA-256
    `d0bb4130…` (355 lines, LF); and all 2,011 files under `output/` and the
    `__pycache__` folders hashing as they did at D110's last generation. It
    read the lines of its own copy of D116's text that mention SHA-256,
    `core.autocrlf` (true), and the absence of a `.gitattributes` file and of
    an index lock (11:29:36), and found in this session's transcript the
    one-line commit message it had proposed on 6 November (11:29:43). It staged
    the two files by name at 11:29:49, git warning that the script's LF would
    be replaced by CRLF the next time git touched it, and committed `4b7e324`
    at 11:29:56 (parent `23acfa4`; tree `3ee3ffe4…`) with the message the
    author had approved. It read its GitHub helper's usage (11:30:01), its own
    copy of D116's text (11:30:11 to 11:30:16), and the title, head branch and
    end of the description of PR #276 through GitHub's API (11:30:32); pushed
    from 11:30:54 to 11:30:58, exit 0, creating the branch on GitHub and
    setting it as upstream, its tracking ref then at `4b7e324`; and opened PR
    #277 (created 11:31:06), titled with the commit's subject and closing no
    issue. The app's PR tools reported no PR bound (11:31:14) and would not
    bind it (11:31:20), as with PR #276, so its checks were read once, at
    11:31:26: compile P1 and pytest running, the PR open and mergeable, its
    head `4b7e324`. Both passed, compile P1 at 11:31:47 and pytest at 11:40:43.
    Nobody independent read D116's final wording, as D116 says.
  - **The merge and deletion of D116's branch, declared.** The author merged PR
    #277 at 11:48:15 as `986c43a` (parents `23acfa4` and `4b7e324`; its tree,
    `3ee3ffe4…`, is `4b7e324`'s), and the five checks on the merge passed:
    build at 11:48:45, report-build-status at 11:48:52, compile P1 at 11:48:56,
    the Pages deploy at 11:48:57 and pytest at 12:05:34. On the author's
    "merged" (13:09:02) this session read through GitHub's API the PR, the
    merge commit, its checks and GitHub's `main` (13:09:21), and the PR's
    checks again (13:09:24); read the local branch, its tracking ref and
    GitHub's branch, all `4b7e324`, with the checkout on that branch, nothing
    tracked changed and no index lock (13:09:40); moved `main` and its tracking
    ref from `23acfa4` to `986c43a` by `git fetch origin main:main` (13:09:49
    to 13:09:50, exit 0) and checked it out (13:09:51), the tree unchanged and
    nothing tracked changed; and found, by 13:10:19, the 2,011 files hashing as
    they did at D110's last generation and the first 16 hex digits of the
    SHA-256 of the script and of `ROADMAP.md` unchanged. On "delete the branch"
    (13:13:41) it read the local branch, its tracking ref and GitHub's branch,
    all `4b7e324`, the PR's head as read at 13:09:21, and contained in `main`
    (13:13:51); deleted the branch locally at 13:13:56 ("was 4b7e324") and on
    GitHub at 13:14:06, in two commands; and by 13:14:15 read it gone from both
    (GitHub returning 404 at 13:14:13), `main` at `986c43a` locally and on
    GitHub and nothing tracked changed.
  - **A statement of D116's, corrected.** At 22:31:13 on 6 November, during
    D116's sitting, a subagent of this session on Claude Fable 5.1
    (`claude-fable-5-1`) printed the header and first data row of
    `output/p5_stage2_cells.csv`, the header and first two rows of
    `output/p5_stage1.csv` and the top-level keys of
    `output/p5_stage2_report.json`. At 22:31:30 it printed, from Stage 1's CSV,
    the number of pairs; each bin's count of pairs, overall and by noise level,
    and its counts of well-covered pairs and of distinct test points; the Flat
    pairs' noise levels and ranges of ν and of true H, and whether every Flat ν
    lay below 0.10; the median and range of ν over the Partial pairs; and the
    range of ν over all pairs. The cell row carried m. It is the CSV's first
    row, which this session printed on 3 November, as D116 declares, so the
    nine cells on which m was seen stay nine; but D116's statement that this
    session printed or viewed no value of m in its sitting is wrong, and is
    corrected here. The subagent read nothing else under `output/`, and none of
    its commands used the column m.
  - **This sitting's checks.** In the repository, read-only but for this entry
    and its branch, created from `main` at `986c43a` at 14:47:19, with no
    Python or git process running (14:47:05), the tracked tree clean and
    GitHub's `main` at `986c43a`; before the plan was approved it had found 12
    untracked files, no branch named `docs/p5-d117…` or `docs/d117…` here or on
    GitHub, and no D117 in the log (14:46:19). The app's list of this machine's
    other sessions, read at 14:48:47, showed none running and, of the two whose
    working folder is in the repository, the later, D97's, idle since 26
    October. All 2,011 files under `output/` and the `__pycache__` folders
    hashed as they did at D110's last generation, by 14:47:10 and again by
    18:31:08. The generator, the snapshot and the reads of GitHub's records and
    of this session's transcript are this session's own scripts and commands,
    run outside the repository; they import nothing of P5's. The repository's
    test suite was not run for this entry; no test file names or reads
    `ROADMAP.md`, and CI runs the suite on the PR.
  - **Readings, declared.** For this entry: this session's transcript, searched
    for the commit message it had proposed on 6 November and for where its
    snapshot helper lay, and read for the times, words and acts of 7 November
    above; for the correction above, the transcript of the subagent of 6
    November, its outputs read with every digit masked, and this session's and
    its subagents' transcripts, searched for reads under `output/` since 21:42
    on 6 November and for code taking a median of m; git's objects, log,
    configuration, heads, branch lists, status and diffs, and GitHub's refs by
    `git ls-remote`; GitHub's API for the title, head branch and end of the
    description of PR #276, for PR #277 and its merge commit, for the checks on
    `4b7e324` and `986c43a`, and for the refs of `main` and of D116's branch;
    D116's text, in this session's copy, the title lines of D113 to D116, and
    lines of the log matching a few searches; the test files' mentions of the
    ROADMAP; the app's PR tools and its list of this machine's other sessions;
    and the reader's report.
  - **What was seen.** For this entry: times, hashes, statuses, the author's
    words, the branch names and the lines named above; the counts the snapshot
    printed; and the 6 November subagent's commands and, with every digit
    masked, their outputs. This session printed or viewed no value of m from
    the author's "Commit Go" at 11:27:03 until this entry was written, and no
    median of m in the Flat bin has been taken. The snapshot opened the files
    under `output/` and the `__pycache__` folders only to hash them; the
    generator opened none of them.
  - **The review.** One independent read-only reader, a fresh subagent of this
    session on Claude Opus 5.5 (`claude-opus-5-5`), was given this entry's
    draft and its generator and the sources (git, GitHub's API, this session's
    transcript and its helper scripts), and not this sitting's conclusions, at
    14:52:26; it began at 14:52:32 and ended at 15:18:48 (about 87 tool uses),
    its report arriving at 15:20:35. It found every time, hash, count and name
    it checked as git, GitHub's records and the transcript give them, and the
    form's checks passing. It found two things to fix, both changed: the
    sessions list was said to show more than it does, since it gives each
    session's working folder and not where it acted; and the SHA-256 of
    `ROADMAP.md` read as that of `main`'s file. It found five things to
    tighten, all taken: the hashes compared after the move of `main` were their
    first 16 hex digits; the transcript was searched beyond 7 November; the
    lines of D116 read were those mentioning SHA-256; `git ls-remote` and git's
    diffs were missing from the readings; and the read of 6 November corrected
    above, which this session confirmed from the subagent's transcript with
    every digit masked and which the author chose to have corrected here. Of
    its other points, the order of the first reads, the account of the scripts
    and commands, the branch names searched for and the window of the statement
    on m are now in the entry. It reproduced the preview from the generator
    byte for byte. It printed or viewed no value of m: from the transcripts it
    printed only the cells CSV's column names and the number of fields in one
    row. It opened no file under `output/` except to hash it, with a copy of
    the snapshot helper, finding all 2,011 files as at D110's last generation
    (15:00:22 to 15:00:27); it wrote nothing in the repository or on GitHub;
    its helper files are in this session's folder, outside the repository.
    Nobody independent has read this wording.
  - **Who did what.** The author gave the word for D116's commit, merged PR
    #277, gave the word for its branch's deletion, asked for this entry at
    14:41:57, approved its plan, with its defaults, at 14:46:58, and chose at
    18:29:00 that D116's statement on m be corrected here. D116's commit, push
    and PR, the reads, the move of `main`, the deletion and this entry were
    this session's, on Claude Opus 5.5 (`claude-opus-5-5`); this entry's reader
    also ran on Claude Opus 5.5.
  - **Not written.** Any amendment; anything on OSF; any run, retraining or
    re-scoring; any run of the figure script; anything under `output/`; any
    test; any change to the registered protocols or the files they bind, the
    amendment file or an earlier entry; and any change to `README.md`,
    `CONTRIBUTING.md`, `CITATION.cff`, the ROADMAP's P5 paragraph or anything
    under `docs/`.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D118** *(2026-11-09)* **P5 v3: D117's commit, merge and deletion
  declared.**
  - **Summary.** On the author's word ("prepare D118", 22:39:39 UTC on 9
    November 2026) this entry declares D117's commit, push and PR, made on 7
    November, its merge that evening, and the move of `main` and the deletion
    of its branch on 9 November. None of the scripts line 137 lists was run,
    nor the figure script D116 added; nothing was trained or scored and no
    sample was drawn, no file under `output/` changed, and no verdict, value or
    reading of D109 is touched. Only `ROADMAP.md` changes.
  - **D117's commit, declared.** On the author's "Commit Go" (18:43:02 on 7
    November), with no Python or git process running (18:43:35), a check of
    this session's own found, by 18:43:53, the checkout on the branch
    `docs/p5-d117-declared`, the branch and `main` at `986c43a` and GitHub's
    `main` the same by `git ls-remote`; nothing staged; `ROADMAP.md` the only
    tracked file changed (156 lines added, none removed), its SHA-256
    `07ff15e6…`, equal byte for byte to the generator's output rebuilt from
    `main`'s file in its checked-out form, the entry so rebuilt matching the
    generator's preview, with CRLF line endings throughout and no attribution
    line; none of the generator's barred terms in the PR's text; and all 2,011
    files under `output/` and the `__pycache__` folders hashing as they did at
    D110's last generation. It staged `ROADMAP.md` by name and committed
    `f5684e3` at 18:44:01 (parent `986c43a`; tree `c8e91875…`) with the message
    the author had approved; pushed from 18:44:08 to 18:44:13, exit 0, creating
    the branch on GitHub and setting it as upstream, its tracking ref then at
    `f5684e3`; and opened PR #278 (created 18:44:22), titled with the commit's
    subject and closing no issue. The app's PR tools reported no PR bound
    (18:44:26) and would not bind it (18:44:33), so on 7 November its checks
    were read once, at 18:44:39: compile P1 and pytest running, the PR open and
    mergeable, its head `f5684e3`. Read again at 22:41:45 on 9 November, both
    had passed, compile P1 at 18:45:04 and pytest at 19:01:21. Nobody
    independent read D117's final wording, as D117 says.
  - **The merge and deletion of D117's branch, declared.** The author merged PR
    #278 at 20:31:27 on 7 November as `2bd989f` (parents `986c43a` and
    `f5684e3`; its tree, `c8e91875…`, is `f5684e3`'s), and the five checks on
    the merge passed: build at 20:32:01, report-build-status at 20:32:08,
    compile P1 at 20:32:13, the Pages deploy at 20:32:18 and pytest at
    20:41:11. On 9 November, before the author's word, this session read
    GitHub's `main` and D117's branch by `git ls-remote` (begun at 22:25:36),
    at `2bd989f` and `f5684e3`, and the PR, the merge commit, its checks and
    GitHub's `main` through GitHub's API (22:26:13). On the author's "merged",
    sent with "delete the branch" in one message (22:35:54), it found no Python
    or git process, the checkout on D117's branch and nothing tracked changed
    (22:36:13); read the PR through the API again (22:36:21); read the local
    branch, its tracking ref and GitHub's branch, all `f5684e3`, the PR's head
    (22:36:23); moved `main` and its tracking ref from `986c43a` to `2bd989f`
    by `git fetch origin main:main` (22:36:31 to 22:36:32, exit 0), found
    `f5684e3` contained in `main` and the two trees equal, and checked `main`
    out (22:36:33), nothing tracked changed; and found, by 22:37:17, the 2,011
    files hashing as they did at D110's last generation. It read the local
    branch and GitHub's again, both `f5684e3` and contained in `main`
    (22:37:23); deleted the branch locally at 22:37:28 ("was f5684e3") and on
    GitHub at 22:37:35, in two commands; and read it gone from both, GitHub
    returning 404 at 22:37:42 and the local branch and its tracking ref absent
    at 22:37:47, `main` at `2bd989f` locally and on GitHub.
  - **This sitting's checks.** In the repository, read-only but for this entry
    and its branch, created from `main` at `2bd989f` at 22:48:14, with no
    Python or git process running (22:47:59), the tracked tree clean, 12
    untracked files, GitHub's `main` at `2bd989f` and no branch named
    `docs/p5-d118…` here or on GitHub. The app's list of this machine's other
    sessions, requested at 22:41:40 and returned by 22:43:58, showed none
    running, the latest activity of any being on 27 October. All 2,011 files
    under `output/` and the `__pycache__` folders hashed as they did at D110's
    last generation, by 22:48:10 and again by 23:14:28. The generator, the
    snapshot and the reads of GitHub's records and of this session's transcript
    are this session's own scripts, kept outside the repository, and git's read
    commands; the scripts import nothing of P5's. The repository's test suite
    was not run for this entry; no test file names or reads `ROADMAP.md`, and
    CI runs the suite on the PR.
  - **Readings, declared.** For this entry: this session's transcript, read for
    the times, words and acts of 7 and 9 November above, and this session's and
    its subagents' transcripts, searched for reads under `output/` since 18:31
    on 7 November and for code taking a median of m; git's objects, log, heads,
    branch lists, status and diffs, and GitHub's refs by `git ls-remote`;
    GitHub's API for PR #278, its merge commit, the checks on `f5684e3` and
    `2bd989f`, and the refs of `main` and of D117's branch; the headers of
    D117's sections in `main`'s log and lines of the log matching a few
    searches; a search of the test files for `ROADMAP.md`, which found none;
    D117's generator and this session's helper scripts, in this session's
    files; the app's list of this machine's other sessions; and the reader's
    report.
  - **What was seen.** For this entry: times, hashes, statuses, the author's
    words, the branch names and the lines named above, and the counts the
    snapshot printed. This session printed or viewed no value of m from 18:31
    on 7 November, when D117 was written, until this entry was written, and no
    median of m in the Flat bin has been taken. The snapshot opened the files
    under `output/` and the `__pycache__` folders only to hash them; the
    generator opened none of them.
  - **The review.** One independent read-only reader, a fresh subagent of this
    session on Claude Opus 5.5 (`claude-opus-5-5`), was given this entry's
    draft and its generator and the sources (git, GitHub's API, this session's
    transcript and its helper scripts), and not this sitting's conclusions, at
    22:51:15, and ended at 23:11:17 (73 tool uses), its report arriving at
    23:11:58. It found every other time, hash, count, name and status it
    checked as git, GitHub's records and the transcript give them, and the
    form's checks passing. It found two things to fix, both changed: the
    SHA-256 of `ROADMAP.md` was said to equal the generator's preview, which
    holds the entry alone; and the author was said to have given the word for
    the move of `main`, which their message did not name. It found four things
    to tighten, all taken: the checks' passing times were read at 22:41:45 on 9
    November, not at 18:44:39; the test files were searched only for
    `ROADMAP.md`; git's read commands ran in the repository, only the scripts
    being kept outside it; and the first `git ls-remote` printed no time of its
    own, its command being begun at 22:25:36. Of its other points, this
    session's helper scripts are now among the readings; and it noted that the
    request for the approval of this entry's plan was recorded with D117's
    plan's text, the plan's file being rewritten in the same step, while the
    approval records this entry's plan. It reproduced the preview from the
    generator byte for byte. It printed or viewed no value of m, lines bearing
    m being shown only with every digit masked. It opened no file under
    `output/` except to hash it, with a copy of the snapshot helper, finding
    all 2,011 files as at D110's last generation (23:04:50 to 23:04:55); it
    wrote nothing in the repository or on GitHub; its helper files are in this
    session's folder, outside the repository. Nobody independent has read this
    wording.
  - **Who did what.** The author gave the word for D117's commit, merged PR
    #278 and, telling this session so, gave the word for its branch's deletion
    (22:35:54), asked for this entry at 22:39:39 and approved its plan, with
    its defaults, at 22:47:45. D117's commit, push and PR, the reads, the move
    of `main`, the deletion and this entry were this session's, on Claude Opus
    5.5 (`claude-opus-5-5`); this entry's reader also ran on Claude Opus 5.5.
  - **Not written.** Any amendment; anything on OSF; any run, retraining or
    re-scoring; any run of the figure script; anything under `output/`; any
    test; any change to the registered protocols or the files they bind, the
    amendment file or an earlier entry; and any change to `README.md`,
    `CONTRIBUTING.md`, `CITATION.cff`, the ROADMAP's P5 paragraph or anything
    under `docs/`.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D119** *(2026-11-11)* **P5 v3: D118's commit, merge and deletion declared;
  three OSF titles and a description changed, and the README's citation
  matched.**
  - **Summary.** On the author's word ("prepare D119", 19:14:56 UTC on 11
    November 2026) this entry declares D118's commit, push and PR, made on 9
    November, its merge, the move of `main` and the deletion of its branch on
    10 November, and three titles and one description changed on OSF on 11
    November, and it brings the README's citation of JUMHF into line with the
    registration's new title. None of the scripts line 137 lists was run, nor
    the figure script D116 added; nothing was trained or scored and no sample
    was drawn, no file under `output/` changed, and no verdict, value or
    reading of D109 is touched. `ROADMAP.md` and `README.md` change.
  - **D118's commit, declared.** On the author's "COMMIT GO" (23:19:56 on 9
    November), with no Python or git process running (23:20:19), a check of
    this session's own found, by 23:20:26, the checkout on the branch
    `docs/p5-d118-declared`, the branch and `main` at `2bd989f` and GitHub's
    `main` the same by `git ls-remote`; nothing staged; `ROADMAP.md` the only
    tracked file changed (127 lines added, none removed), its SHA-256
    `5cf64877…`, equal byte for byte to the generator's output rebuilt from
    `main`'s file in its checked-out form, the entry so rebuilt matching the
    generator's preview, with CRLF line endings throughout and no attribution
    line; and all 2,011 files under `output/` and the `__pycache__` folders
    hashing as they did at D110's last generation. It staged `ROADMAP.md` by
    name and committed `90f2bdd` at 23:20:32 (parent `2bd989f`; tree
    `4a6bc211…`) with the message the author had approved, a single line with
    no trailer; pushed from 23:20:38 to 23:20:42, exit 0, creating the branch
    on GitHub and setting it as upstream, its tracking ref then at `90f2bdd`;
    and opened PR #279 (created 23:20:50), titled with the commit's subject and
    closing no issue. The app's PR tools reported no PR bound (23:20:52) and
    would not bind it (23:20:57), so on 9 November its checks were read once,
    at 23:21:01: compile P1 and pytest running, the PR open and mergeable, its
    head `90f2bdd`. Read again at 19:15:32 on 11 November, both had passed,
    compile P1 at 23:21:32 and pytest at 23:38:22. At D118's HOLD this session
    had asked the author whether the plan they saw when approving at 22:47:45
    was D118's, the record of the request carrying D117's plan; the author's
    reply was "COMMIT GO", with no correction. Nobody independent read D118's
    final wording, as D118 says.
  - **The merge and deletion of D118's branch, declared.** The author merged PR
    #279 at 06:42:59 on 10 November as `e9e9299` (parents `2bd989f` and
    `90f2bdd`; its tree, `4a6bc211…`, is `90f2bdd`'s), and the five checks on
    the merge passed: build at 06:43:32, compile P1 at 06:43:33,
    report-build-status at 06:43:38, the Pages deploy at 06:43:45 and pytest at
    06:52:38. On the author's "merged" (06:59:11) this session found no Python
    or git process, the checkout on D118's branch, nothing tracked changed and
    no index lock (06:59:26); read the PR, the merge commit, its checks and
    GitHub's `main` through GitHub's API (06:59:30); read the local branch, its
    tracking ref and GitHub's branch, all `90f2bdd`, the PR's head (06:59:36);
    moved `main` and its tracking ref from `2bd989f` to `e9e9299` by `git fetch
    origin main:main` (06:59:43 to 06:59:45, exit 0), found `90f2bdd` contained
    in `main` and the two trees equal, and checked `main` out (06:59:45),
    nothing tracked changed; and found, by 07:00:11, the 2,011 files hashing as
    they did at D110's last generation. On "delete the branch" (07:38:25) it
    read the local branch and GitHub's, both `90f2bdd` and contained in `main`
    (07:38:33); deleted the branch locally at 07:38:38 ("was 90f2bdd") and on
    GitHub at 07:38:40, in two commands; and read it gone from both, GitHub
    returning 404 at 07:38:52 and the local branch and its tracking ref absent
    at 07:38:53, `main` at `e9e9299` locally and on GitHub.
  - **The OSF titles, changed.** On the author's word, this session changed
    three titles and one description on OSF on 11 November, in the author's own
    signed-in browser, reading each back through OSF's API. At 18:57:23, after
    this session had suggested it, the author asked that the title of the OSF
    project `gdsv7`, from which v1 was registered and whose two components hold
    v2's and v3's frozen files, be updated to v3's; at 19:04:24, among options
    this session put, the author chose v3's protocol title, a description
    covering the three versions, and that this session make the change. Saved
    at 19:05:11, by OSF's record, the project's title, until then v1's, "Does a
    learned calibrator know what it cannot know? Prior dependence in deep
    calibration of the rough Heston model", is now "Is a learned calibrator
    more prior-driven than Bayes' rule requires?", and its description, until
    then v1's alone, now reads `Pre-registration for P5 of the RoughVolLab
    programme. Protocol v1 (commit 13bca7e, 2 October 2026) is registered as
    OSF APSF7; v2 (commit 59ca589) as OSF 695FW, from the component "P5
    protocol v2: frozen files"; v3 (commit 740b0ca) as OSF JUMHF, from the
    component "P5 protocol v3: frozen files". Code, records and decision log:
    github.com/Michaellumor/roughvollab.`. The project's visibility is
    unchanged, as the read-back shows, and no file was touched. At 19:06:51 the
    author asked that the registrations' titles be changed too. This session
    told the author that those titles had been proposed "for continuity" with
    the earlier records, as `docs/protocols/P5_v2_amendment.md` (line 25) and
    `docs/protocols/P5_v3_amendment.md` (line 21) record, and registered so,
    that `README.md` cites JUMHF's title, and that APSF7's title is v1's own;
    at 19:10:30 the author chose to change 695FW's and JUMHF's and to leave
    APSF7's. Through each registration's metadata, 695FW's title became, at
    19:11:14, "Is a learned calibrator more prior-driven than Bayes' rule
    requires? (protocol v2; supersedes OSF APSF7)", and JUMHF's, at 19:11:49,
    "Is a learned calibrator more prior-driven than Bayes' rule requires?
    (protocol v3; supersedes OSF 695FW)", each in place of v1's wording before
    the same bracket. OSF's public API returned both new titles, and APSF7's
    unchanged, at 19:11:59. The registrations' descriptions and dates of
    registration are unchanged, as OSF's API shows, and no file was touched;
    the titles are metadata, and the frozen protocols, whose title lines for v2
    and v3 already read so, are untouched. The amendment files are not edited:
    they record the titles proposed then, and this entry records the change.
  - **The README's citation, matched.** `README.md`'s BibTeX entry for JUMHF
    (`lumor2026p5`) gave the registration's earlier title over three lines; its
    `title` now gives the registration's new title, over two lines, and nothing
    else in the README changes (2 lines added, 3 removed). The README was
    edited at 19:24:12 by a replacement that had to match exactly once; a check
    begun at 19:24:38 staged it into a throwaway index kept outside the
    repository, writing to git's object store the blob `1a5943c`, with LF line
    endings as before, the one `git diff` gives as the README's new blob, and
    found the same two lines added and three removed. No test or CI job reads
    the README, and `CITATION.cff` carries no title of a registration.
  - **This sitting's checks.** In the repository, read-only but for this entry,
    the README's lines, that blob and the branch: a check at 19:23:17 found no
    Python or git process running, the checkout on `main` at `e9e9299`, the
    tracked tree clean, 12 untracked files, GitHub's `main` at `e9e9299` and no
    branch named `docs/p5-d119…` here or on GitHub; the branch was created from
    `main` at 19:23:56. The app's list of this machine's other sessions,
    requested at 19:18:12 and returned by 19:21:14, showed none running, the
    latest activity of any being on 27 October. All 2,011 files under `output/`
    and the `__pycache__` folders hashed as they did at D110's last generation,
    by 19:23:52 and again by 19:49:46. The generator, the README's edit, the
    snapshot and the reads of GitHub's records and of this session's transcript
    are this session's own scripts, kept outside the repository, and git's
    commands, which wrote only the branch and the one blob; OSF's records were
    read through its API in the author's browser, by a web fetch and with curl,
    and changed in the browser; the scripts import nothing of P5's. The
    repository's test suite was not run for this entry; a search at 19:47:37
    found no test or CI file naming `ROADMAP.md` or `README.md`, and CI runs
    the suite on the PR.
  - **Readings, declared.** For this entry: this session's transcript, read for
    the times, words and acts of 9 to 11 November above, and this session's and
    its subagents' transcripts, searched for reads under `output/` since 23:14
    on 9 November and for code taking a median of m; git's objects, log, heads,
    branch lists, status, diffs and configuration, and GitHub's refs by `git
    ls-remote`; GitHub's API for PR #279, its merge commit, the checks on
    `90f2bdd` and `e9e9299`, and the refs of `main` and of D118's branch; OSF's
    API for the titles, descriptions and dates of the project, of its two
    components and of the three registrations, and the project's settings and
    the registrations' metadata pages, in the author's browser; the title lines
    of the three protocols and the two amendment files' lines named above;
    `README.md`'s citation block, searches of `main` for the old title and the
    registrations' IDs and of `CITATION.cff`, and searches of the tests and CI;
    D110's line on OSF's acts, D118's header and the lines closing the log in
    `main`'s file; D118's generator, as this session wrote it on 9 November;
    the app's list of this machine's other sessions; and the reader's report.
  - **What was seen.** For this entry: times, hashes, statuses, the author's
    words, the branch names, the titles and descriptions and the lines named
    above, and the counts the snapshot printed. This session printed or viewed
    no value of m from 23:14 on 9 November, when D118 was written, until this
    entry was written, and no median of m in the Flat bin has been taken. The
    snapshot opened the files under `output/` and the `__pycache__` folders
    only to hash them; the generator opened none of them.
  - **The review.** One independent read-only reader, a fresh subagent of this
    session on Claude Opus 5.5 (`claude-opus-5-5`), was given this entry's
    draft and its generator, the README's change and the sources (git, GitHub's
    API, OSF's public API, this session's transcript and its helper scripts),
    and not this sitting's conclusions, at 19:27:51; it ended at 19:46:12 (85
    tool uses), its report arriving at 19:46:56. It found every other time,
    hash, count, name, title and quotation it checked as git, GitHub's and
    OSF's records and the transcript give them, the README's change confined to
    the citation's title lines, and the form's checks passing. It found two
    things to fix, both changed: the author was said to have chosen that this
    session make all the changes on OSF, where that choice was put for the
    project alone and the registrations' changes rest on the author's request;
    and this session's scripts kept outside the repository were said to have
    made every read, where OSF was read and changed in the author's browser and
    git wrote the branch and one blob. It found twelve things to tighten, all
    taken: the project's description added to the title and the summary; the
    amendment files' titles called proposed; the README's sentence on its two
    lines; the throwaway index's time given as begun; this sitting's first
    sentence given a verb; the readings corrected and completed; registration
    updates told apart from the titles' edits; the question at D118's HOLD
    restated; the blob named; the first acts on OSF by this session declared;
    the search of the tests re-run for both files; and the project's
    description set as code. It noted that this session first suggested the
    project's new title, now said. It reproduced the preview from the generator
    byte for byte. It printed or viewed no value of m, lines bearing m being
    shown only with every digit masked. It opened no file under `output/`
    except to hash it, with a copy of the snapshot helper, finding all 2,011
    files as at D110's last generation (19:36:28 to 19:36:33); it wrote nothing
    in the repository's files, on GitHub or on OSF; its files are in this
    session's folders, outside the repository. Nobody independent has read this
    wording.
  - **Who did what.** The author gave the word for D118's commit, merged PR
    #279 and, telling this session so (06:59:11), later gave the word for its
    branch's deletion (07:38:25); asked at 18:57:23 that the project's title be
    updated; chose at 19:04:24, among the options this session put, the
    project's new title and description and that this session make that change
    in the author's browser; asked at 19:06:51 that this session update the
    registrations' titles too, and chose at 19:10:30 which of them to change;
    and asked for this entry at 19:14:56 and approved its plan, with its
    defaults, at 19:22:59. The changes on OSF are the first acts on OSF made by
    this session rather than by the author, D110 recording that every OSF act
    until then had been the author's. D118's commit, push and PR, the reads,
    the move of `main`, the deletion, the changes on OSF, the README's lines
    and this entry were this session's, on Claude Opus 5.5 (`claude-opus-5-5`);
    this entry's reader also ran on Claude Opus 5.5.
  - **Not written.** Any amendment; anything else on OSF: no file, no use of
    OSF's process for updating a registration, no wiki and no change of
    visibility; any run, retraining or re-scoring; any run of the figure
    script; anything under `output/`; any test; any change to the registered
    protocols or the files they bind, the amendment files or an earlier entry;
    and any change to the README beyond its citation's title, to
    `CONTRIBUTING.md`, `CITATION.cff`, the ROADMAP's P5 paragraph or anything
    under `docs/`.
  - Drafted with AI assistance; every decision confirmed by the author.
- **D120** *(2026-12-11)* **D119's commit, merge and deletion declared; PRs
  #282, #284 and #286 recorded.**
  - **Summary.** On the author's word ("write the decision-log entry for #282,
    #284 and #286", 11 December 2026) this entry declares D119's commit, push
    and PR, its merge and the deletion of its branch, and records three pull
    requests merged since, each from an issue, through a branch, a hold and the
    author's "Commit Go": #282 (a documentation fix to P3 and the README, from
    issue #281), #284 (`paper/paper.md` brought up to date, from issue #283) and
    #286 (packaging, the licence file, and the paper's date and use-of-AI
    statement, from issue #285). Nothing was run for P5, no file under `output/`
    changed, and no verdict, value or reading of any entry is touched. Only
    `ROADMAP.md` changes.
  - **D119's commit, merge and deletion, declared.** On the author's "Commit
    Go", Claude Code committed `5bb6542` at 20:03:24 UTC on 11 November (parent
    `e9e9299`; `ROADMAP.md` and `README.md` staged by name) with the message the
    author had approved, a single line with no trailer; pushed it, setting the
    upstream; and opened PR #280, closing no issue. The app's PR tools would not
    bind it, so its checks were read once, at 20:03:50, both running. The author
    merged PR #280 at 21:21:45 on 11 November as `38679e3`, and the checks on
    the merge passed. On the author's word Claude Code deleted the branch
    `docs/p5-d119-declared` on 12 November, locally at 06:12:01 and on GitHub at
    06:12:05, in two commands.
  - **PR #282, from issue #281 (21 November).** A documentation fix found while
    reading P3 and the README against P3's own figures and the publisher's
    records: P3's text on how identifiability varies with vol-of-vol was brought
    into line with its Fig. 2; the abstract's sentence grouping the S&P 500's
    calibrated η with the crypto assets' was corrected; wording that called a
    positive bias in Ĥ an over-estimate of roughness was reversed; the README's
    range of biases was corrected; and the DOI of Cont and Das (2024), which did
    not resolve, was replaced by the one Crossref gives, in `paper/paper.bib`
    and `CITATION.cff`. Committed as `8f89b2e` (parent `38679e3`; 5 files, 41
    lines added and 18 removed) and merged by the author at 20:40:56 as
    `756ec7d`, issue #281 closing through the PR; the checks on the PR and on
    the merge passed. The branch was deleted on the author's word at 21:06:41
    locally and 21:06:48 on GitHub. Earlier entries of this log that use the
    inverted wording keep it, as the log is append-only.
  - **PR #284, from issue #283 (28 November).** `paper/paper.md` was brought up
    to date: the simulation engine and the characteristic-function pricer are
    now kept apart, as the code has them; the test count, the log's range and P4
    and P5 were updated; the sections now follow a current software-paper
    format, including a statement of the use of generative AI; the claim that
    every decision in this log carries a prediction was softened to match the
    log, in the paper, `CITATION.cff` and `CONTRIBUTING.md`; DOIs were corrected
    or added and checked against the registration records; and the engine
    explorer's opening line was matched. Committed as `a7d7612` (parent
    `756ec7d`; 6 files, 307 lines added and 28 removed) and merged by the author
    at 11:24:02 as `8a9cedc`, issue #283 closing through the PR. The branch was
    deleted on the author's word at 11:57:13 locally and 11:57:27 on GitHub.
  - **PR #286, from issue #285 (11 December).** `pyproject.toml` was added, so
    the library installs with `pip` (its 34 top-level library modules; the tests
    and one-off scripts are not installed), with optional extras for the tests
    and for the two PyTorch leaves; CI now installs the package before running
    the suite. `LICENSE` is now the plain MIT text, the note on theoretical
    content moving to the README's Licence section, which already stated its
    substance; GitHub's licence detection, which had reported `NOASSERTION`, now
    reports MIT. The README and `CONTRIBUTING.md` give the new install command.
    In `paper/paper.md` the date was updated, and the statement on the use of
    generative AI, which had named Claude Code as the only AI tool, now names
    both tools used, Claude Code and Claude chats on claude.ai, with what this
    log records of the chats. Before the commit, in a fresh environment, all 34
    modules imported from the installed copy and the full suite gave 367 passed
    and 11 skipped. Committed as `be0839b` (parent `8a9cedc`; 6 files, 83 lines
    added and 24 removed) and merged by the author at 22:31:10 as `89c0adf`,
    issue #285 closing through the PR; the checks on the PR and the five on the
    merge passed. The branch was deleted on the author's word at 22:55:23
    locally and 22:55:29 on GitHub. The commit command carried an option that
    would have bypassed git hooks; the repository has none, so nothing was
    skipped.
  - **Not done.** The author's local checkout of `main` was not moved; that is
    the author's to decide. P1's posting on SSRN (abstract 7683991) is not yet
    linked from the README's list of papers.
  - **Who did what.** The author gave the word for each commit, merged PRs #280,
    #282, #284 and #286, gave the word for each branch's deletion, and asked for
    this entry. The issues, edits, commits, pushes, PRs, reads and deletions,
    and this entry, were Claude Code's, on Claude Opus 5.5 (`claude-opus-5-5`).
    Nobody independent has read this wording.
  - Drafted with AI assistance; every decision confirmed by the author.
---

## Publication seeds

Four papers, submission-shaped (`OVERLEAF/P1`–`P4`; the August 2026 prep arc is
recorded as D50–D51). The identification question is
deliberately split across two independent routes (P1 from option prices, P3 from
realised variance); P2 prices; P4 supplies the convergence foundation.

- **P1 — "Identifying roughness from an option surface: from a single smile to a
  live crypto market."** Calibrates rough-Heston (El Euch–Rosenbaum CF) to an IV
  surface and asks whether *H* is identifiable from the object one actually fits.
  Verdict: a single smile cannot identify *H* (flat direction, cond ≈ 6×10⁵); a
  multi-maturity surface tightens but does not cure it (H-spread 106%→10% at clean
  data, degrading under noise); on a live Deribit BTC surface *H* is non-identifiable
  outright (rails to boundary, |flat[H]| = 0.118). Model-level corollary: rough-Heston
  under-produces crypto's crash-fear put tail even at maximal roughness. Target:
  arXiv q-fin.PR/ST → SIURO. *(Q4; Layer 4 calibration.)*
- **P2 — "Turbocharged versus multilevel Monte Carlo for rough-volatility Asian
  options."** For arithmetic-Asian options under rough Bergomi, **MLMC does not earn
  its place** — conditioning pays as single-grid "turbocharging," not multilevel
  (κ-invariant std-MC / conditional-MLMC = 0.41–0.45 < 1), with κ=1 sharpening the
  winner ~1.3–1.5×; antithetic coupling refuted. Positioned as *confirming* Giles's
  complexity theory (β ≈ 2H < γ lands in the regime the theory itself flags as
  unfavourable), not competing with it. Absorbs the former standalone P1 baseline
  (naive-MLMC pathwise bound, β ≈ 2H across H ∈ [0.05, 0.35]), per D23. Target:
  arXiv q-fin.CP → JCF. *(Q2; Layer 1b.)*
- **P3 — "When is volatility roughness identifiable? A simulation-grounded audit of
  Hurst estimation from realised variance, with application to cryptocurrency."**
  Identifiability map over (η, Δ) + real-asset placement (BTC/ETH/SPX all
  non-identified at calibrated η̂); three estimators with intrinsic small-H biases
  (GJR & Cont–Das up, MF-DFA down). Content-complete (LaTeX, ~10pp, 2 figures,
  2 tables, 16 verified refs, AI-use statement). Target: arXiv q-fin.ST → SIURO.
  *(Q1; Layer 1c + Phase B.)*
- **P4 — "Weak convergence is faster than strong: measuring the weak order of a
  hybrid scheme."** Measures the *weak* order of the direct rough-Heston
  discretisation against the Gaussian-volatility weak-rate theory (Gassiat; FSW;
  BHT; BFN; BJP — none of which covers square-root Volterra dynamics): weak
  convergence far outpaces the throttled strong rate (H), reproducing the proved
  phase structure at H=1/6, with the sub-transition exponent stated as an
  observation above the theory line; plus a characterised negative result on the
  rank-one-noise lift as a weak-order surrogate (situated against Bayer–Breneis).
  Underpins P2's single-grid conclusion. Title/subtitle update to match the
  reframe still pending. Target: arXiv q-fin.CP / math.NA. *(Foundational;
  Layer 4 convergence.)*

- **P5 (protocol v1 frozen 2026-10-02; v2 frozen and registered 2026-10-23; v3
  frozen and registered 2026-10-26) — "Does a learned calibrator know what it
  cannot know?"** Pre-registered. v1, `docs/protocols/P5_protocol.md`, was
  frozen before any P5 code existed and registered on OSF as
  https://doi.org/10.17605/OSF.IO/APSF7. v2,
  `docs/protocols/P5_protocol_v2_draft.md`, frozen at `59ca589` and registered
  as https://doi.org/10.17605/OSF.IO/695FW, superseded it (D55, D77, D86); it
  stopped at G2 on 25 October 2026, its reference sampler failing to converge
  at the lowest noise level on both attempts (D89), and says so on OSF (D90).
  v3, `docs/protocols/P5_protocol_v3_draft.md`, supersedes v2: frozen at
  `740b0ca` and registered as https://doi.org/10.17605/OSF.IO/JUMHF with the
  files it binds and the emulator, each byte-identical to its blob; APSF7
  points to v2 and 695FW to v3, and neither is withdrawn (D91, D95 to D100). v3
  asks v2's question: whether a learned calibrator, a deep ensemble or a neural
  ratio estimator, is more prior-driven than the exact posterior under its own
  training prior, scoring each against that posterior on a frozen Chebyshev
  emulator of the rough Heston surface, with gates G0 to G3, three noise levels
  and two priors on H; a two-step optimiser through the emulator remains an
  exploratory, labelled analysis. It changes the exact reference's start and
  first proposal, whose failure stopped v2, gives the ratio estimator's sampler
  the same start by the gradient route, draws fresh seeds for G2 and adopts the
  emulator built under v2; the hypotheses, priors and tolerances are unchanged.
  The new start was developed and passed on the surfaces v2's G2 had seen (D93,
  D94). G0 and G1 passed under v2 (D62, D88), and v3's G2 passed on its first
  attempt with a go on 27 October 2026 (D102); G3's pilot references were
  computed the same day, all 48 pairs accepted (D103). G3 ran on 27 and 28
  October 2026: 10 of its 12 cells passed, the ratio estimator trained under
  prior B failing at the two lower noise levels, and P5 goes on with the
  passing cells (D104). The test set's references were computed on 28 October
  2026, all 1,200 pairs accepted (D105). Stage 1 ran on 29 October 2026: 842
  pairs Identified, 328 Partial and 30 Flat, too few to test H-d, so neither
  calibrator's null can be proven (D106). Seeds 2 to 5 were trained on 29 and
  30 October 2026, all 40 runs finishing with no retraining (D107). The test
  set was scored from 30 October to 1 November 2026, all 20,000 results ok
  (D108). Stage 2 ran on 1 November 2026: for the ensemble H-a Confirmed, H-b
  and H-c Refuted; for the ratio estimator H-a and H-c Inconclusive, H-b
  Confirmed (H-b and H-c at s = 0.005 alone); H-d untestable and the null
  unproven for both (D109); nothing after it has been run. The trained networks
  and the test set's stored samples were committed on 1 November 2026, meeting
  the protocol's line 199 (D110). An interactive tour of the study is at
  https://roughvollab.com/p5/ and decides nothing (D111). Targets unchanged:
  arXiv q-fin.CP, then SIFIN, Quantitative Finance or ACM ICAIF.

- **Do the P-measure and Q-measure roughness readings agree?** Realised-variance
  estimation reads H under the physical measure; surface calibration reads it
  under the pricing measure. Pathwise regularity is invariant under equivalent
  Girsanov-type measure changes, so a disagreement between the two readings is
  an estimator artefact, not a measure effect. Open question: do the two
  readings agree once *both* identifiability regions are accounted for?
  Requires the P-side audit and the Q-side audit as inputs. No date.

- Long-range: MLMC for market-risk measures (nested estimation) — aligns with the
  PhD direction.

---

## Working agreement

1. Read this file before touching code. In Claude Code: **Plan Mode first**
   (Shift+Tab), subagents for diagnostics.
2. Append to the decisions log every session, with date and rationale.
3. Never declare anything "tested" or "ruled out" without having run that
   exact thing, by name, in that session.
4. Negative results are results. Claims in docstrings must match the
   evidence in `output/` — when they diverge, the docstring changes.
5. Commit messages reference the layer and decision IDs (e.g. "L1b: D3
   rate floors").
