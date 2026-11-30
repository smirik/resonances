# Rejected approaches (do not retry without new evidence)

Each row was built or measured and rejected. Retrying one needs a new argument or a new measurement that answers the
reason given. Sources in `tmp/` are local and git-ignored.

## Classification strategy

| Approach | Why rejected | When | Source |
|---|---|---|---|
| Episode-based rewrite (raw angle, coverage-gap episodes, σ–a confirmation) | Lost obvious transients; recall on transients matters more | Jul | program history |
| Separate portrait classifier (rules or CNN/ViT on phase portraits) | The portrait is a function of σ(t) by the a↔σ identity: no independent evidence. ML at most ranks a review queue; transient recall dropped from 0.85 to 0.6 | Oct 13 | `tmp/status-design-2026-10-13/CHECKS-RESEARCH.md` §0 |
| "σ and a share a period", σ–a ellipses, secular portraits as proof of resonance | Automatic by the identity σ̇ = Σk n + k n(a) + p ϖ̇; σ was reconstructed from a within 1–2 % in all 121 atlas cases, forced ripples included | Sep 25 | atlas; `PROPOSAL.md` |
| Turning-point counts ("7 TP") to separate transient from near_separatrix | Not physical; residence times in a chaotic layer are heavy-tailed | Oct 15 | `research/SEPARATRIX.md` §2.6 |
| Pattern B from the share of turns slowest at the top (with every h_rev within reach) | Every rotating branch is slowest at the top: four free 2J-1 rotations (pilot, 50 kyr) were near_separatrix; the fraction of minima at the top tracks e (Spearman 0.92) | Nov 20 | `docs/physics/geometry.md` near the separatrix |
| An energy-gap convention ε = 0.10 above the separatrix for pattern B (Codex) | A convention hiding the cause; the author: fix the cause | Nov 20 | `benchmark/DECISIONS.md` 2026-11-20 |
| The resonant integral pΛ + kΓ = const to remove the own e line from the zone | The multiplet members and the residual near 2Ω̄ still pump the trial librations (pilot J_lo 0.2–0.8) | Nov 20 | `docs/physics/geometry.md` the separatrix zone |
| The zone's external-motion rule (low-pass at LIBRATION_CENTRE_CYCLES × P_own, members only after one turn) applied to the frames of V_E too | A frame is judged by its R², not a prediction of the pulsation: it removed the members' frame in which R0 passed (pass → not_measured on 7 rows: 10123, 115978, 117306 11M-20, 2003 UG22 10E-17 and 5M-9S-4, 433 0.5-yr step; 1627 13E-33 changed frame; the other way on 17886, 48017, 285637) and moved 17886 36M-61 medium → low | Nov 20 | `zone.modulations` |
| Pattern B's top energy h_top = 1 + (h − 1) s\|s\|, s = r_min / r_pend(h) (84af9cd) | Assumes T_obs = T_pred(h) on exactly the turns that leave their branch (wrong by (T_pred/T_obs)², a 1.46 turn: 1.058 for a true 1.027) and signs a kinetic energy (a backward passage 10× the branch's top speed read −29). The turn's own samples are read instead (`geometry.top_passages`) | Nov 20 | Codex review of 84af9cd, F1–F2 |
| The lowest instantaneous h over the top arc as the top passage | Not a top passage: where the speed rises more slowly than V falls (any non-conserving turn) it picks the arc's edge (a synthetic 1.027 turn read 1.002), and it took the fast backward samples of 523899 (1.047 → 523899 lost). The slowest sample, or the turning points of a turn that backs up | Nov 20 | same, `tmp/fair-borderline/codex-fixes-2026-11-20` |
| Clause (i) of pattern B in the phase converted into the energies' frame | The slowest sample is found on σ̇; its phase converted into a moving-well frame is noise (12218 4M-7: stall phase R 0.99 → 0.28, frame unchanged). The frame enters the energy only | Nov 20 | same |
| The members' identifiability by time halves (fit one half, predict the other) | A multiplet of many members must extrapolate W over half of β's circle: 31935 9M-16 (7 harmonics, 1.08 turns) −1772, 65366 −1.14, though both carry 0.66/0.80 to alternate blocks of the cutoff. Blocks of the offset's cutoff instead (17886 36M-61, 26 members on one turn: −2495 either way) | Nov 20 | same |
| The members only when the slow offset sweeps ≥ 1 turn (84af9cd) | An angular range is not identifiability: a librating offset of 2.4 rad, six cycles, was dropped and the zone read a constant strength (Codex F3); an exact multiplet on half a turn is recovered | Nov 20 | Codex review of 84af9cd, F3 |
| The ×2 guard comparing pattern B's stall on a record with librating episodes | G3 runs only without episodes, so there the comparison measures nothing the verdict reads; it flipped on turns reversing inside a libration (17445 5J-2S-2: 0.58 at P_c, 0.92 at 2 P_c → filter_sensitive, tree level high → medium) | Nov 20 | `preprocess.filter_sensitivity(compare_stall=)` |
| Fixed 10 % windows, early circulation exits of the old TTO classifier as a fallback | Historical failure modes; the TTO classifier was deleted rather than kept in parallel | Oct 13–16 | review |
| Analytic union of sudden-energy and adiabatic-action separatrix zones as "conservative" | Over-zones at λ ≪ 1, misses the reach near λ = 0.5; the e^q half-range had also been doubled (52356: 0.609 → 0.304) | Oct 15 | `reviews/PHYSICS.md` B1 |
| Minimum label counts per calibration cell as a cap on the shown level (≥ 100 labels) | The author dropped it: show the physically earned level; calibration is reported only | Oct 16 | W8/W9 |
| Rule A "every maximum of σ above every minimum" | Rejects the real moving-center 2013 AS27 and the capture of 277617; at most diagnostic | Oct 17 | `impl/w17/q3-centre-rule/REPORT-fixed.md` |
| T_obs < T0(K_max) as an argument against resonance | External driving can sustain motion in a well at a faster period | Oct 17 | `impl/w17/q3-23240/REPORT-fixed.md` |
| A fitted pure 2(ϖ − ϖ_J) term in ȧ | A λ-free secular term cannot change a | Oct 17 | same |
| Frozen-potential portrait overlays on by default | Near-separatrix period agreement proves nothing; h errors 0.1–0.2 at low e; (σ, a) stretches the e origin into a line | Oct 17 | `impl/w17/q15-frozen-portrait/REPORT-fixed.md` |
| `island_switch` flag for ZLK | Not robust; 162474 over 1.5 Myr is simply transient | Oct 17 | W16 |
| Gap length (gap ≤ k × (P_l + P_r), D1b) as the criterion for joining episodes | The length of a gap says nothing about an exit: 2001 WK15 (1.5, 1.7) and 2002 XA (1.05) stay inside the band; replaced by the bounded gap | Oct 31 | W28 g06-5, A7 |
| The low-pass center track as the band's center in a gap | It is σ_f's own running mean: it follows any excursion slower than W_c = 3 P (π + 200° over 2 P overshoots it by 31°); the gap is read against the neighbors' own bands and the band carried linearly between their centers instead | Oct 31 | A7 (`tests/…/test_episode_detection.py` (x)) |
| The episode's mean center, or its first/last full cycle's midpoint (v₀ + 2v₁ + v₂)/4, as c of the MMR exit/entry test | Both mix the edge swing with the regime after it: 2016 JA 1E−1 (a horseshoe half-swing about 182°, then tadpole cycles about 282°) has its first turning point 206° from the mean and 190° from the full-cycle midpoint, so either reading saw an entry at that turning point (entry_suspected, medium); the edge half-cycle's midpoint holds it at the half-amplitude, < π (C9) | Oct 31 | `w28/scratch/impl-C9/` |
| Episode rules (b) "the claimed regular core must pass by itself" and (c) "carry a fine-scale force failure into the coarse verdict" | (c) fires on a pass that found no libration; (b) deferred | Oct 25 | `w23-work/design/spec/SPEC.md` §1 |
| Rule (b) in its current form ("the claimed regular core must pass by itself": `_find_episodes` requires `split[regular].accepted`) | Measured on 2003 TX9 3E+2J-10 at 5 yr: it turns the author's uncertain into resonant/low, because the measured objection (R0's failure) of the candidate is lost when the scale changes; it also shifts 719 55S-8's episode. Return condition: the measured objection of the same candidate must not be lost at another scale (strength and energy re-checked on every allowed scale; a conflict = uncertain with a scale-sensitivity mark). Rule (c) stays rejected | Oct 31 | W28 g11-6 B, g08-5 B |
| G2c arbitration by the checks alone: the fine identity + strength pass and the coarse one lacks a pass on either (`fs_cnp`) | Reads a coarse identity not_measured as a fail: 66652 4N-7 (resonant/medium) would go to its fine 5e reading. The guard compares origins and leaves (`centre_scale_displaced`) | Nov 20 | fix-g2c (709123) |
| G2c arbitration by the identity alone (fine passes, coarse fails, `fi_ci`) | The identity is nearly automatic (a↔σ); it moves 2003 EH16 at 30 kyr (fine leaf 5o) against the author's resonant/low | Nov 20 | fix-g2c |
| G2c arbitration by origin alone (fine dynamic, coarse unknown on any leaf) | Also displaces a coarse reading where nothing was measured (5n): not_measured is no contradiction (a pre-ladder 385533 would have gone resonant → transient). Only the objection leaves count | Nov 20 | fix-g2c |
| G2c off, or "always the shorter period" (considered in the 709123 review) | Moves 15875 high → low, 385533 resonant → transient, 136108 high → low: their slow librations are the resonance's own | Nov 20 | fix-g2c |


## Force, strength, owner

| Approach | Why rejected | When | Source |
|---|---|---|---|
| μe^q or products of masses as upper bounds (hard rejection or owner acceptance) | Order estimates only; the coefficient reaches ~10². 17886's e^25 ratio 1.6e19 became 1.05–1.30 by direct averaging | Oct 16 | `impl/W3-FIXES.md`, W6 |
| Gallardo's strength for statuses (Gallardo 2014 ρ(σ)) | Reproduced exactly (his Table 1 within 0.3 %), but it is not the resonant coefficient and its normalization is arbitrary; μ_req/μ_Gallardo varies 7× between resonances (4J-2S-1 1.0–1.1, 5J-2S-2 2.3–2.8, 3J-1S-1 1.7–2.4, 1M+1J-2 0.4–0.6), more than the e^q scale (4×) | Oct 13, measured Oct 26 | `w24-work/gallardo/REPORT.md` |
| "Force law in a clean model" (Sun + four giants) as the three-body theory | A tautology: for a pendulum with σ̇ = c(a − a*), ȧ = −(ω₀²/c) sin σ, so K = ω₀²/c is fixed by the period at any amplitude; any integration where the body librates returns μ_req | Oct 27 | `tasks/three-body-strength/TASK.md` |
| An off-resonance probe as the package's three-body strength (clones shifted in a beyond the separatrix, σ circulates, K from the forced wave of a(σ)) | Works as a check (4J-2S-1 μ_req/μ_probe 0.99–1.01, 5J-2S-2 1.0–1.1 after removing the 2:1 term; refuses the two-well 3J-1S-1), but costs 15–30 s of integration per three-body row: too expensive for runs of thousands of objects (the author) | Nov 5 | `three-body-strength-2026-11-05/REPORT.md` |
| A computed three-body coefficient (cached second-order term per resonance, Morbidelli 2002 §10.1; N&M 5-2-2 polynomial) | No general method: per-resonance work, planar and low-i only (3–5 days pilot, 2–4 weeks general per Codex); the author: not worth it without a universal route | Nov 5 | `three-body-strength-2026-11-05/codex/ANSWER.md` |
| Per-cycle period ∝ e^(−q/2) as a force test | Measured slopes −0.11…−0.27 against −0.5; fixed-slope R² negative in 5/6 rows (osculating e varies through forcing) | Oct 25 | `w23-work/design/2348/REPORT.md` |
| A per-resonance coefficient calibrated on benchmark siblings, or cycle counts, to lift `strength_scale_only` | The verdict would depend on which bodies are in the benchmark; the coefficient must come from theory | Oct 25 | same |
| Tightening co-orbital K/K_th to 0.75–1.25 | Removes real resonances (2016 HF2, WQ3, 2019 YB4, 614689 at 1.29–1.45), keeps the false 2024 WJ at 1.18 | Oct 16 | `impl/W4-REPORT.md` |
| Recovering the missed quasi-satellite runs by moving the G1q pass's cutoff (a lower `MMR_COORBITAL_PERIOD_FLOOR_FACTOR` for the pass, options B and D of the QS-floor designs) | It changes every row the pass touches, not the missed ones: at factor 0.35 469219 went resonant/certain → transient/high and 2020 CB transient/medium → uncertain/one_coorbital_leg (`followup/qs-diagnose/sweep_benchmark.jsonl`); the fix is the run's own loop floor (rule `coorbital_qs_run_floor`), the cutoff unchanged | Nov 14 | `experiments/2026-11-earth-coorbitals/storage/s4-rosengren/claude/followup/implement/CHANGES.md` |
| Deleting small turning-point pairs before estimating P_cyc | Selects the slow libration itself, so W_c = 3 P_cyc erases it (2011 KT19: 40 kyr → 120 kyr smoothing); the second center-turn scale is used instead | Oct 16 | `impl/W5-Q12.md` |
| Owner-grid frequency-coincidence veto | Fires on about half the sample by chance, real 1162/1362 included | Oct 17 | `impl/W12-REPORT.md` |
| A failed order-of-magnitude strength (eq_scale, μ_iμ_j e^q) as a measured objection (leaf 5o) | The scale is known to a factor 1–100 (the coefficient): outside [1/x, x] it is a diagnostic. Leaf 5x keeps such a row uncertain/origin_unknown ('origin not established', 79653 3M+3J-7 at 39.5 ×) without calling the strength measured; 5o keeps O1 and the directly averaged F | Oct 31 | W28 g08-6 A, B9 |
| Lifting caps for an implausible strength (R-IS, R-SP-IS) | The author changed the 2001 PG14 label; dropped | Oct 24 | DECISIONS D2 |
| A physical exit estimate for 1:1 in the "next check" (N8) | Too complex; the 4T ceiling is used for every resonance | Oct 24 | DECISIONS D18 |
| Tuning 2003 TX9's window lengths or line cap in CS12 | Helped one record; coefficients and independent halves were unstable | Oct 25 | `w23-work/design/cs12/REPORT.md` |
| G2a test 7 as `energy_level` (cycle h against the turning points' energy) | Replaced by `regime_periods`; and the first G2a version lifted TX9 only because the cut made the failed physics unmeasured | Oct 27 | `w24-work/g2a-fix`, `review-g2a` |
| G2a cut that hides a check failed on the whole record | Geometry must not override a failed measurement (W22 rule); `_action_step_guard` withholds such a cut | Oct 27 | same |
| K2 only where no episode is counted (485 Genua) | Deletes K2 on its own ripple cases (21028, 2002 BG 100 kyr), which have counted ripple episodes | Nov 14 | `tmp/genua-k2-2026-11-14` (Codex, Fable) |
| An episode whose identity and B1 pass is protected from K2's veto (485 Genua) | Works on the benchmark, but reads the identity as evidence of a resonant force (rejected above); the measurement-level fix (halves nan below two windows, K2 correlation nan below MMR_KIN_MIN_POINTS) frees Genua without it | Nov 14 | same |
| K2's correlation on the episode windows only | Genua's window was already inside its episode; the leak is the 42-kyr smoothing of the preceding circulation, and trimming W_c at the episode edges leaves no samples | Nov 14 | same |

## Jumps, filters, sampling

| Approach | Why rejected | When | Source |
|---|---|---|---|
| Jump candidates from cycle-energy changes, merging by peak distance, timing by the steepest a | False jumps (2003 UG22 at 1.87 kyr; 3.5 kyr early; the 2021 BA horseshoe's own turn) | Oct 17 | `impl/W16-REPORT.md` |
| The libration-image TP threshold patch alone | Lost UG22's early episode; accepted only with moving-center geometry | Oct 18 | `impl/W18-REPORT.md` |
| A universal 1-yr default output step | Still aliases 38/215 angles, too coarse for FAIR at P < 4.2 yr, ~70 GB/body for 10-Myr secular runs; `OUTPUT_STEP=auto` instead | Oct 15 | `research/SAMPLING.md` §9 |
| Lifting `short_period_aliased` by the a-scatter ratio (variant b) | Kept conservative: always capped; (b) only as an opt-in setting | Oct 20–23 | DECISIONS round D, Q1 |
| A turning point continued beyond the data, or read on the raw angle in the edge trim for any resonance and any run (W28 C4, g02-2) | The trim hides the turn because the filtered angle is not valid there; extrapolating the curve invents it. Only a 1:1 reversal read on the orbit-averaged raw angle is added, only to close a cycle of a run that was no episode, with its site, the crossing of a_P and the mirror of \|a − a_P\| tested (`coorbital_edge_turn`): it never extends an accepted episode (that would move its coverage) and no other resonance has a test of a single turn | Nov 1 | `w28/scratch/impl-C4/` |
| Certifying an alias from the turn count or rate the predictive unwrap produced | The unwrap inserted those turns; use the distance from resonance and branch evidence | Oct 15 | `reviews/PHYSICS.md` |

## Secular and ZLK

| Approach | Why rejected | When | Source |
|---|---|---|---|
| Amplitude floor in the free-omega gate | Unfixable: the prefit estimates e_free, not e_forced (off by ~100×); do not reintroduce an amplitude criterion | Aug | gate v4 decisions |
| tol = 2/T and unsigned rate matching in the gate | Covers everything at 500 kyr; flips signs (591986). Signed rates, strict tolerance | Aug | same |
| Ridge prefit, amplitude-selected representatives, measured/catalog hybrid and mandatory FMFT in the gate | Nonlinear free ZLK motion leaks into near-degenerate fitted modes and corrupts the contamination estimate | Aug | same |
| "The cluster representative is a free convention" | False: 3752 and 591986 change verdict; it is a modeling assumption | Aug | `secular/free_elements.py` |
| e–i coherence as the ZLK decision | Its validity band T/(5 n_seg) (25 kyr at 500 kyr) is below the real ZLK periods (27–58 kyr) | Aug 16 | coherence notes |
| Reading the (k, h) eccentricity-vector plot as a ZLK verdict | Does not discriminate | Aug | same |
| Secular non-resonance from the free divisor alone ("−2 if \|divisor\| > 2/T") | 1222 Tina (the ν6 reference) has the same 2.18″/yr signature as 19289 | Oct 13 | pairs run notes |
| Broad order-≤4 secular combination scans for status | The hits were near-commensurabilities with g1/g2/s1/s2, which the model gets wrong without GR | Oct 13 | literature list |
| Planets' osculating ϖ and Ω in secular angles | Wrong for every s_j term (see [physics-notes.md](physics-notes.md)) | Oct 12 | the Oct 12 fix |
| ZLK center comparison modulo 180° and keeping 162474 resonant across its island switch | The accepted reading is transient over the whole record | Oct 17 | W16 |
| Secular turning-centre rule without the cover condition (F3a: one return within a turn is enough) | 363, 2306 g−g6+s−s6 (4–6° waves on 42–45° of centre travel) went uncertain → transient/certain against the author's 363 label; 518 accepted waves on 144° of travel | Nov 7 | W36 F3 |
| Slow wave as "the slow motion sweeps more than the band over ±P" or "S drifts inside more than the band" | Cuts real captures out of a circulation (19289, 278067 s−s6, 455327 s−s3, 21028): a capture and a ripple both have fast motion on one side; inside drift/band separates nothing (348018 0.98, 21028 0.86) | Nov 7 | W36 F4 |
| "Carried" for a slow-swing ripple as S's displacement inside the episode ≥ A_max (or any S-range/A_max), or as the spread of its full-cycle centres | S-range/A_max overlaps: real waves 0.50–1.65 (518, 101703 below 1), Codex's stationary librations up to 0.48 (0.82 at a record edge) from the filter's leak; a 3-TP episode has one cycle centre. The rate ratio inside/beside (≥ 1/8 at a parabolic turn) is used | Nov 7 | W36 F4a |
| The slow-swing ripple rule on ZLK ω | Catches the 591986 (4 Myr) and 162474 (1.5 Myr) librations; the ratios overlap. Open, not retried without a ZLK-specific measure | Nov 7 | W36 F4 |
| Raising the secular TP prominence or filtering every secular angle harder to drop ripples | Prominence is excursion, not frequency; no lower bound on a secular libration period exists (ν6 at the free/forced beat 0.24–0.57 Myr), so a global cutoff can erase real librations. Slower scales only where the record shows the slow motion | Nov 7 | W36, Codex periods review |
| A secular episode of one centre estimate whose swing 2A_max reaches a full turn within the thin band as a stall (F4t, `SECULAR_NEAR_TURN_SWING`) | Near a full turn is not a turn: a pendulum of half-amplitude 174° is below its separatrix (H/ω₀² = −cos A = 0.995), and the rule would reject it; it fired on one record of 64 (165548 s−g5+g6−s6). Use winding, returns or a longer record | Nov 28 | Codex physics audit, the author |
| An MMR run whose centre moves tested whole in ψ = σ − c(t) before it is split (fix 2, `LIBRATION_WHOLE_RUN_PSI`, rule `whole_run_psi`; built off 2026-11-27, code removed 2026-11-29) | It joins the slow edge cycles the author counts apart (31935 9M-16, 2005 GQ107, 2004 TK14); split first and lift the moving-well stretches in the gaps (P3), which also reaches 150539 11J-5 | Nov 27 | `benchmark/DECISIONS.md` 2026-11-27 |

## Performance and engineering

| Approach | Why rejected | When | Source |
|---|---|---|---|
| Session-wide filter memo | RSS 1280 → 2084 MB on 88710_c3; per-record memo (`record_memo`) instead | Oct 26 | `w23-work/design/perf/REPORT.md` |
| Looser co-orbital retabulation (e 0.01, i 1°) | Statuses unchanged, but \|ΔK/K_th\| > 1e-3 on 211 rows, \|ΔR²\| > 1e-3 on 152, checks flip both ways; keep 0.005 / 0.5° | Oct 26 | `w23-work/impl/s6/REPORT.md` |
| Changing tolerances, detrend algebra or solvers under a "byte-identical optimisation" | Such a change is not an optimisation; it needs its own benchmark run | Oct 26 | perf report |
| `Verdict.legacy`, a nested parameter object, mandatory calibration (engineering review proposals) | Legacy code removed instead; `AnalysisSettings` through `SimulationConfig`; calibration reported only | Oct 15–16 | `reviews/ENGINEERING.md`, W3 |
| Independent per-element Gaussian clones (Keplerian or cometary diagonal) | The cometary diagonal gets σ_a wrong by 4–889×; sample the full covariance in the fit's own coordinates | Oct 27 | `docs/clones.md`, `w24-work/clones-verify` |
| Linear propagation of an NEA covariance (`.eq1`) over years | Inflates σ_λ by hundreds through encounters; start weak NEAs at the fit epoch (`.eq0`) | Oct 27 | same |
