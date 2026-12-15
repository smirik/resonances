# Benchmark v2: inventory of candidates

Date: 2026-10-13. The first `candidates.csv` and `dropped.csv` were built on 2026-10-13 by `build_candidates.py`
(raw/*.json → `candidates.csv`, `dropped.csv`), a one-off script that is no longer in the repository (see git history,
commit 8984c45): rerunning it would overwrite rows added later.

## What is in this folder

| file | contents |
|---|---|
| `raw/<source>.json` | 10 source dumps (sweeps), verbatim, 1810 records |
| `candidates.csv` | 770 rows, one per (name, resonance), the columns of the task + `confidence` |
| `dropped.csv` | 71 near-identical algorithmic rows removed by thinning; 4 rows `removed:2026-11-28:<id>`: the ZLK fixture-free-omega examples (162474, 3040, 4257, 591986 without a suffix), removed from the benchmark by the author's decision (Jacobi records only) |
| `build_candidates.py` | (removed; see git history, commit 8984c45) merge rules, normalization of names/resonances, manual OVERRIDES |

Merging (history: the rules of `build_candidates.py`): names were normalized (`1999 UJ7 (121514)` → `121514`,
`624 Hektor` → `624`), resonances brought to the full d'Alembert form (`2J-1` → `2J-1+0-1`, `4J-2S-1` →
`4J-2S-1+0+0-1`), all ZLK variants (`omega`, `lkr`, `LK (omega)`) → `LK`. The author's verdict overrides any
algorithmic label. For benchmark rows, primary/acceptable are taken directly from `benchmark/raw/old_ground_truth.csv`
(until 2026-10-16 `tests/resonances/benchmark/ground_truth.csv`). 115 cases were resolved by hand (OVERRIDES).
Thinning: when more than 5 rows share rtype, resonance and status and have no author verdict, 5 were kept. How many
were dropped, and which names, is recorded in the `notes` of the rows kept.

## Sources and reliability

| source | records | contents | reliability |
|---|---|---|---|
| tests | 134 | ground_truth.csv (37 author verdicts of 2026-07-04 + 47 "verdict:*"), slow tests, free-omega fixtures, synthetic `model:*` | author / tests |
| old-benchmark | 269 | every row of ground_truth.csv: legacy labels (`gt:D`), 38 excluded `legacy-3` | mostly algorithmic |
| claude-sessions-sep | 141 | atlas of 118 NEA cases (+3 controls), NEA pilot, fixtures | author (atlas); the rest algorithmic |
| claude-sessions-late-sep | 85 | 68 author labels on asteroid pairs (`es_manual_2026-09-30.csv`), runs over 200 kyr | author |
| claude-sessions-oct | 172 | 127 co-orbital labels (`es_status.20261008.csv`), the author's verdicts on secular resonances | author + literature |
| codex-and-remember | 228 | 118 NEAs with the author's verdicts (original Russian text), 68 pairs, ZLK/secular references | author |
| nea-mmrs | 342 | atlas + all 183 co-orbital labels + 45 from the literature (Mars) | author / literature |
| secular | 60 | secular references (z1, z2, nu6, nu5, nu16), run v4 | literature / algorithmic |
| zlk | 20 | ZLK references, lkr-ias15 scan (100 kyr, 863 thousand bodies), NEA zlk.csv | adjudicated / algorithmic |
| docs-misc | 359 | duplicates of the atlas and co-orbitals, docs/*.md, manuscript, output/batch_mmr_test | author / literature |

Totals by `best_reliability`: author 441, algorithmic 170, adjudicated 90 (verdicts of LLM judges and Claude, **not
the author's**), literature 51, model 15, unknown 3. 432 rows have an author verdict: co-orbitals 184, mmr2 126,
mmr3 104, secular 10, zlk 8.

Warnings:
- `verdict:*` in ground_truth.csv comes from an LLM judge, not the author. These rows need a fresh visual check.
- Labels `-3/-4/-5` in the old sources were set by the old classifier. Statuses `-6/-9/-2` are almost absent there.
- 2026 SZ2 (and 2026 PC6) have wrong MPC elements; they are not references. About 30 co-orbitals with a poor orbit
  (U≥5, arc <30 days) are usable only as edge cases. Their confidence is lowered to medium/low.
- 162474 and 42355 3N-4 depend on the Horizons date. 141531 and 613995 depend on the composition of the ias15 batch.
- 19289/278067 g-g6 (Tina versus kinematic libration) and 363 Padua (2 versus -6): the author has not decided yet.

## Coverage: rtype × proposed_bucket

| rtype | resonant | transient | non-res | near-sep | slow-circ | insuff-time | uncertain | chaotic | kinematic | total |
|---|---|---|---|---|---|---|---|---|---|---|
| mmr2 | 70 | 47 | 84 | 33 | 4 | 0 | 27 | 1 | 0 | 266 |
| mmr3 | 14 | 20 | 68 | 8 | 17 | 5 | 24 | 0 | 0 | 156 |
| coorbital | 38 | 67 | 103 | 2 | 10 | 0 | 6 | 0 | 0 | 226 |
| secular | 30 | 8 | 11 | 0 | 2 | 5 | 4 | 1 | 4 | 65 |
| zlk | 6 | 0 | 10 | 1 | 0 | 2 | 2 | 2 | 1 | 24 |
| model (synthetic) | 8 | 0 | 1 | 1 | 0 | 1 | 2 | 1 | 0 | 14 |
| group (summary rows) | 0 | 1 | 1 | 2 | 2 | 1 | 10 | 1 | 1 | 19 |

Confidence (that the author will agree): high 247, medium 176, low 347. Low is mostly "controversial", the author's
"no idea" labels, legacy labels and poor orbits.

Gaps in coverage:
- **kinematic-libration**: one reliable ZLK example (591986). The other secular ones (19289, 26420, 80218) are not
  confirmed. The MMR analogues (481085, 285637, 92336) the author calls controversial or non-resonant.
- **insufficient-time (-6)**: 12 rows, high confidence only for 2110 and 2005 GQ107. For MMRs there are almost no
  such rows: the atlas cases "needs a longer integration" sit in uncertain/insufficient with low.
- **chaotic**: 6 rows; new (non-ZLK) cases of -99 are needed.
- **near-separatrix for co-orbitals, secular and ZLK** is almost empty. **slow-circulation for mmr2**: 4 rows.
- **ZLK resonant**: 6 rows, 3 of them only in the 500-kyr fixtures (3040, 4257, 162474).

## Edge cases (tags, number of rows)

transient 192, three-body 120, near-separatrix 119, circulation 117, poor-orbit 116, slow-circulation 91,
high-order 84, insufficient-baseline 84, centre-drift 78, asteroid-pair 68, horseshoe 48, literature-coorbital 45,
pair-partner 43, author-unsure 36, transient-middle 35, controversial 34, short-episode 34, trojan 30, compound 30,
chaotic 28, ambiguous-label (legacy-3) 28, kinematic-libration 26, stall-less-than-1-cycle 25, drift 25,
a-sigma-frequency-match 24, quasi-satellite 24, plateau-not-resonance 23, amplitude-modulation 23, alias 22,
transient-start 22, staircase 21, author-says-nonresonant 20, stall-not-capture 19, literature-disagree 19,
modulated-libration 18, unphysical (Mercury/high order/wrong input) 18, clone 15, clone-sensitive 12,
weak-phase-portrait 11, negative-control 8, apocentric-libration 8, shared-a-event 7, encounter 7.
The full tag list is in the `tags` column.

Keep the clusters together (split train/validation **by body**, not by window): 433 Eros (#69/#70),
719 Albert (#71–74, #101), 1627, 1865, 1862, 1685; the Earth 17:10 quartet at a≈1.4244 (#4, #36, #37, #57);
7 aliases with a 5-year step (#6, #67, #83, #84, #96, #99, #100; #99 confirmed with a small step).

## What is already on disk

| data | path | span / step | columns | rows in candidates |
|---|---|---|---|---|
| NEA production | `<external>/nea-mmrs/production-T1T2+rubin-20000-forward/data-<name>.csv` | 20 kyr, ias15, 5 yr (4001) | a,e,inc,Omega,omega,M,longitude,varpi,a_filtered,times,`<res>_angle*`,LK_angle*; no planets | 125 (7 without the angle column) |
| co-orbitals | `experiments/nea-mmrs/coorbitals/output/coorbital-1000-forward/data-<key>.csv` | 1 kyr, ias15 + Moon, 0.05 yr (20001) | the same + `1X-1+0+0_angle*` | 217 |
| pairs, 50 kyr | `experiments/2026-09-binary-asteroids/output/run-50000_2026-09-30_07-34-07/` | ias15, 0.6 yr (83334) | the same, planets saved | 62 |
| pairs, 200 kyr | `.../output/long-200k_2026-09-30/`, `partners-50k_2026-09-30/` | ias15, 0.6 yr | the same | 11 |
| secular v4 | `.../output/secular-10myr-v4/data/data-<name>.csv` | 10 Myr, SABA dt 0.5, 100 yr (100001) | + `_osculating/_proper`; no planets; 125–220 MB/body | 15 |
| secular references | `.../output/secular-reference-10myr[-astdys\|-literature-z]/` | 10 Myr, 100 yr | 9 angles; **the statuses in summary.csv are old: reclassify** | 33 |
| secular 20 Myr | `.../output/test-v5-20myr/` | 20 Myr, measured phases, planets saved | 21 angles | 2 |
| secular pairs, wave 1 | `experiments/2026-11-pairs-secular-zlk/output/secular-w1[-ias15-p12]/data/data-<name>.csv` | 20 Myr, SABA dt 0.5 (ias15 for pair 12), 500 yr (40001), measured phases | `<res>_angle*`, planets in `data/`; SAVE=review: 31 of 186 bodies | 11 (W36) |
| secular pairs, pair 53 at 40 Myr | `experiments/2026-11-pairs-secular-zlk/output/secular-p53-40myr/data/data-<name>.csv` | 40 Myr, SABA dt 0.5, 500 yr (80001), measured phases, Jacobi, package f590782 | `<res>_angle*`, planets in `data/` | 1 (56232 z2, 2026-12-15) |
| ZLK fixtures | `tests/fixtures/free-omega/{3040,4257,162474,591986}.csv.gz` | 500 kyr, 100 yr (5001) | times,a,e,inc,Omega,omega,LK_angle_unwrapped | 5 |
| LK scan | `<external>/lkr-ias15/output_*/data-<name>.csv` | 100 kyr, ias15, about 16 yr (6283) | + LK_angle*; statuses from before the free-omega gate | 12 |
| 2nu6-nu5 | `output/batch_mmr_test/data-<name>-g-2g6+g5.csv` | 100 kyr, SABA dt 1 | angle, `_osculating`, `_proper` | 5 |
| atlas | `experiments/nea-mmrs/research/2026-09-classifier/` (`input/`, `combined-review-en-*`) | copy of NEA 20 kyr + npz + PNG 5120×2880 | — | (duplicates production) |

Planets of the NEA production examples (2026-10-16, W9). The NEA production run did not save planets
(SAVE_PLANETS=False at 701e34d). All 118 of its examples (116 plus the two mmr3 of 2003 UG22, which used to hold
1.9 MB copies) point to the planets of run `bench2-R-ias15-19.9999kyr-5.00122yr-jd2461297.5`: the same epoch
JD 2461297.5, ias15, nine planets, 4000 rows at the same times (|Δt| = 0). The saved angle of every example, rebuilt
from its λ, ϖ and the planets of run R, agrees to ≤ 2.5e-5°. The link is `meta.provenance.planets_run_id`
(+ `planets_link`), read by `resonances.resonance.analysis.mmr.io`; the copied files are gone. The effect on the
verdicts is in the W9 report (44 rows).

There are no saved series for the benchmark (100 kyr SABA, 269 rows): cache/tests is wiped. The path is empty for
268 rows: 254 need integration, 14 are synthetic and summary rows.

## What needs integration (batches, each for separate approval)

`needs_integration`: no 430, yes 286, partial 54 (partial: data exist but are too short for a verdict).

| batch | integrator / span | rows / bodies | who | cost estimate |
|---|---|---|---|---|
| **A** main belt, TNOs, Trojans | SABA(10,6,4), 100 kyr, astdys, Nout 6283 (as in the benchmark) | 219 / 216 | every row of ground_truth.csv, including the 1J-1 Trojans; tests 463, 490, 4177, 17346, 6489, 564160, 666184, 42355 | cheap: the whole 269-row benchmark takes ≈3 min; with save=all and combined plots ≈15–20 min; ≈30 MB |
| **B** NEAs and pairs | ias15, NEAs 100 kyr; pairs 50–200 kyr, step 0.6 yr | 23 / 15 | 88710 and clones c3/c4/c7/c8 (SABA in the benchmark: check with ias15), extensions of the atlas cases 1980, 1992 SZ, 2002 BG, 2003 TG2, 2004 YG1, controls 1980/1995 HM/2000 SF8 5J-1/6J-1; pairs 21436, 26420 (U/N three-body), 501710 | ≈17.5 s/body per 40 kyr (batches of ≥20) → 100 kyr ≈45 s/body; pairs ≈2.3 min/body per 50 kyr. In all ≈30–40 CPU min |
| **C** co-orbitals (mostly Mars) | ias15 + Moon, 20 kyr, step 0.1 yr, preset `coorbital` (`run_20kyr.sh` ready, not launched) | 32 / 32 | Martian Trojans, horseshoes, QS, a colleague's list; 2025 ON9, 613440, 2024 TY11; Earth/Venus: 524522, 2025 PN7, 2012 XE133, 2023 YO1, 141531, 2025 MV | measured: 55 s for 3 bodies → ≈18 s/body, ≈10 min; 52 MB/body full CSV (≈1.7 GB), slim ≈2.7 MB. Fix the elements of 2026 SZ2/PC6 first |
| **D** ZLK | 500 kyr: SABA dt ≤1 for safe orbits, ias15/mercurius for Earth-crossing orbits; 162474: 1.5 Myr, SABA dt 0.5 | 20 / 20 (+ lkr summary groups) | 3752, 10563, 88899, 373136, 797204, 555527, 1373, 15527, 622577, 1981, 1866, 78201, 15544, 592056, 651871, 463, 624, 88710, 189865, 477492 | SABA ≈10–30 s/body; ias15 ≈6 min/body (from the pair-12 run: 10 Myr ≈2 h/body); about 10 Earth-crossers → ≈1–1.5 CPU h, ≈20–30 min on 4 workers |
| **E** secular | SABA dt 0.5, 30–50 Myr, save_planets, measured phases, Nout ≈200 thousand (250 yr) | 22 / 19 | 363, 3701, 1020, 2110, 2005 GQ107, 2008 UZ220, 21028 (nu3), 4765, 313701, 5739, the nu6 list (143199, 295883, 337335, 759, 137335, 397488), 2335, 221, 2012 KL9 | 3–8 CPU min per body per 10 Myr (v1/v4) → 50 Myr ≈15–40 min/body, 19 bodies ≈5–13 CPU h, ≈1–3 h on 5 workers; RAM ≈1.4 GB/body at Nout 200 thousand; full CSV 0.5–1 GB/body (≈15 GB), slim ≈3–6 MB/body. A full v5 (186 bodies × 21 angles) is ≈10× more expensive: approve separately |

Total A–D: under 2 CPU h. E: 5–13 CPU h. Without E everything fits into one evening on a Mac.

## Proposed layout

```
<root>/<rtype>/<bucket>/<confidence>/<id>__<name>__<resonance>/
    series.csv.gz     only the columns the classifier needs
    combined.png      combined plot (scaled down to 2560 px wide)
    meta.json         name, resonance, rtype, bucket, confidence, author_verdict (verbatim), sources,
                      reliability, old_statuses, integrator/span/step/epoch/elements source, tags, notes,
                      sha256 of the source file
```
`rtype` ∈ mmr2, mmr3, coorbital, secular, zlk. `bucket`: the 9 folders of the task. `confidence` ∈ high, medium, low.
Keep the synthetic cases (`model:*`) apart, as generators in the tests, not as files.

Columns of `series.csv.gz` by type:
- mmr2/mmr3/coorbital: `times, a, e, <res>_angle` (angle wrapped to [0, 2π); the classifier recomputes the unwrapped
  and filtered ones itself), the original step;
- secular: `times, a, e, inc, varpi, Omega, <res>_angle` (proper). For 10–50 Myr thin to 500 yr: the fast forced
  terms (≈50–300 kyr) and librations from 300 kyr are preserved. Write the planets' phases (`g_j t + phase`) into
  meta.json or a separate `planets.csv.gz` (if `measured`);
- zlk: `times, a, e, inc, Omega, omega, LK_angle` (as the free-omega fixtures), step 100 yr.

## Size

Keep the small example files (about 3 per example) on a disk with a small cluster (APFS, ext4): on exFAT with a
1 MiB cluster and `._` files every example costs ≥2–3 MiB. The default root is `benchmark/data/`.

Measured (slim csv.gz, only the needed columns):

| type | source CSV | slim |
|---|---|---|
| NEA 20 kyr, 5 yr | 1.7 MB | 0.07 MB |
| co-orbital 1 kyr, 0.05 yr | 5.4 MB | 0.27 MB |
| pair 50 kyr, 0.6 yr | 28.6 MB | 1.1 MB |
| pair 200 kyr | 90 MB | 4.4 MB |
| secular 10 Myr, 100 yr | 220 MB | 2.9 MB; thinned ×5 0.6 MB; ×10 0.3 MB |
| LK scan 100 kyr | 1.7 MB | 0.18 MB |
| ZLK fixture 500 kyr | — | 0.15 MB |

PNG: atlas 1.4 MB (5120×2880), co-orbitals 0.7–1.3 MB, pairs 0.4–0.5 MB, secular 0.2 MB; at 2560 px ≈0.3–0.5 MB.

Estimate for the whole set (770 examples): series from existing data ≈0.25 GB (co-orbitals ≈60 MB, pairs ≈110 MB,
secular ≈30 MB, the rest small); new integrations A–D ≈0.15 GB slim, E ≈0.1 GB slim; PNG ≈0.3–0.4 GB.
**Total ≈0.8–1 GB.** Intermediate full CSVs of the new runs: C ≈1.7 GB, E ≈15 GB (delete after slicing).

## Gaps and what to add

How they were found: counts of `candidates.csv` by rtype × bucket × tags, against the branches of
`classify_from_metrics`, `secular_centre`, `omega_free_gate` and `check_chaos`; specific objects taken from
`summary.csv`/`segments.csv` of NEA production (2.2 million rows, 20 kyr) and the lkr-ias15 scan (863 thousand
bodies), literature from Zotero. The list: **`gaps.csv`** (106 rows, `name,resonance,rtype,reason,suggested_source`).
13 of its rows match `candidates.csv` by pair (3752, 4257, 490, 2335, 16712, 26420, 80218, 4177, 463, 3040, 1020,
2005 QQ87, 162474). They are not duplicates: they need a second series under other conditions (baseline, direction,
cadence, integrator) or an author verdict.

### Statuses

| status | who sets it | now | what is missing |
|---|---|---|---|
| -1 | nobody (the classifier no longer emits it) | legacy labels only | do not create a bucket; convert legacy -1 to 1/-3 |
| -2 | only the free-omega gate (ZLK) | 591986 (+ an lkr summary row) | 2–3 kinematic ZLK cases after the gate; the gate **confirms** (2) the Earth co-orbitals 2020 PN1, 2023 FW13, 2023 RS2, although the method does not apply to co-orbitals: these are needed negative examples |
| -4 | rev ≤ 1, TTO ≥ 2.5 | mmr3 17, mmr2 4 (all Neptune, low), ZLK only a summary row | 153951, 434344 (TTO 5.7: the TTO cap of 6 is not checked in this branch), 2025 RM3, 2022 QQ7; ZLK: 235756, 163693 |
| -6 | centre check, secular only | high only for 2110 and 2005 GQ107 | 2 bodies from v4 -6 with the answer at 50 Myr (whether they become 2 or 0) |
| -9 | gate: SHORT_WINDOW / PLANETARY_RESIDUAL / UNDEFINED_PHASE | 1866, 88899, an NEA summary row | SHORT_WINDOW: 3752, 4257 at 20 kyr (at 500 kyr they are 2); PLANETARY_RESIDUAL: 5496, 99942, 138925; **UNDEFINED_PHASE: none**, synthetic data needed |
| -99 | only e > 1.3 or a < 0 | 620082 (low), ZLK 189865/477492, 9068 | an MMR angle on bodies from lkr-chaotic (18916, 189865); a second secular -99 |
| chaos_flag -1 | \|Δa\|/a0 > 100%, leaves the status alone | 0 | 2003 UO12 5J-2 (status 1 with Δa 714%), 2003 HP32, 2002 CX58 (-3), 2000 DN1 (-5): decide which status is right here |

### Branches of the tree without examples

- **partial libration** (2, TTO 0.5–2.5): no tag. Take 251732 42E-55 (TTO 2.49), 311321, 3271.
- **-3 "by segments"** (good segments exist, global TTO > 3): 2017 WN28, 2006 QY5 (both exactly at 3.0).
- **-5/0 at the TTO threshold of 6**: 137044, 171839.
- transient high (≥3 good) versus medium (1+ good, TTO < 3) are not labelled. NEA production: 7155 versus 11773.

### MMR

- **Position of the transient** (by good windows of 0.1 in segments.csv): end only 6 rows (mmr3 and co-orbitals 0),
  multiple-captures 1. Add end: 99935, 159459, 2006 YP; start: 108906, 2005 AV27; middle: 141527; two captures:
  2006 RZ 3J-1, 2009 WL6, 2017 HA1, 2013 JX2.
- **Main-belt and TNO classics are missing**: Hildas 3J-2 (153, 1911, 334), Thule 4J-3 (279), Pluto 2N-3.
- **Asymmetric libration**: not a single tag. Twotino 1997 SZ10 (asymmetric; check the number and type) and
  2002 PU170 (symmetric, amplitude 154°).
- **mmr2 planets without resonant**: Saturn (0), Mercury (0), Uranus (1 low). From NEA production: 2021 CT5 9S-1;
  85275 34S-3 (order 31, check the "physically-negligible" rule); 2008 QB 2R-11, 466507 1R-4.
- **mmr3 by pairs**: resonant exists only for JS, MJ, MS. NEA production has status 2 for RE 2021 FP, RM 378526,
  RV 2022 UV27, VE 613434, VJ 513916, VM 467352, VS 2012 VM82, EJ 868894, EM 2018 TX1, ES 431775. No resonant U-N:
  take TNOs from Nesvorný 2001. 490 Veritas (the 5J-2S-2 reference) is transient/medium without a verdict.
- **slow-circulation mmr2**: 4 rows. Add rows from -4 above.
- **Direction and cadence**: backward 7 rows. Needed: forward-and-backward pairs for 4177, 463, 3040, 1020 and
  cadence pairs: 2005 QQ87 (step 0.05 and 5 yr), 466507 1R-4 (step 5 and 16 yr, Mercury aliasing).

### Co-orbitals

- Mars: no Eureka (5261). All Martian Trojans are low because of the 1-kyr baseline. Add 5261, 385250, 311999 to
  batch C (20 kyr).
- Jupiter: 6 stable Trojans, nothing else. Needed: a temporary co-orbital (2019 LD2) and a Trojan with D > 30° near
  the stability boundary.
- **Uranus and Neptune: 0 rows.** Uranus: 2011 QF99, 2014 YX49 (L4), 83982 Crantor (horseshoe ↔ QS). Neptune:
  2001 QR322, 2008 LC18, 2004 KV18 (unstable), 2007 RW10 (QS), temporary 148975, 310071 (de la Fuente Marcos 2012).
- Transitions tadpole ↔ horseshoe ↔ QS exist almost only for the Earth (compound 30). Venus, Mars and Uranus have no
  such examples.

### Secular

- ν16: 0 resonant (2335 and 127504 are transient). 2335 James is an ω-librator in ν16 (Froeschlé 1991); recheck it.
  Find 2–3 more bodies through `secular-candidates`.
- ν5: one, 11028 medium. ν3/ν4: only low (21028, 5739); Hungarias with ν4 from Milani 2010.
- Nonlinear g-type: g+g5-2g6 has 0 resonant; 2g-3g5+g6 gives 15 clean negatives (Carruba 2024).
- Kinematic libration and cases dominated by the forced term: 26420, 80218, 19289 without an author verdict. ν6 with
  free divisor ≈0 (16712, 48717): literature only.

### ZLK

- **transient: 0 rows**, although lkr has 3973 of them. Take 727639, 3552 Don Quixote (a 4.27, e 0.71), 152685
  (i≈0, suspected kinematic).
- Genuine high-i ZLK: only 4 confirmed references. Take status 2 from lkr with i 42–55° (408956, 88959, 140288,
  410778) and NEA 2010 HY22 (gate CONFIRMED, a 3.66, i 44°); run them over 500 kyr (batch D).
- ZLK inside an MMR: none. Pluto (ω ≈ 90° inside 3:2).
- Pairs by baseline and integrator: 3752 and 4257 (20 versus 500 kyr), 162474 (SABA dt 0.5 versus ias15).

**Order**: (1) ZLK transient, co-orbitals of Uranus and Neptune, Hildas/Thule/Pluto: cheap, and they fill empty
cells; (2) threshold examples of the branches from NEA production: the data are already on disk, only the author's
labels are needed; (3) -9 by gate outcomes and pairs by baseline, direction and cadence; (4) ν16/ν5/g-type: batch E.
