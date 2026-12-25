# Benchmark v2: integrating batches A–D

Script: `tools/integrate.py` (its docstring describes the modes). It writes examples to `data/examples/<id>/` per
`LAYOUT.md`, the run config to `data/runs/<run_id>/run.json` (+ `planets.csv.gz`), the package's own output
(summary.csv, segments.csv, simulation.json, data-*.csv.gz) to `runs/<batch>/<run_id>/<task>/`, and completion markers
to `runs/<batch>/done/`. Only the main process appends to `labels.csv`, under a file lock (`labels.lock`), so batches
can run at the same time. Batch E (secular) is not run here.

## Commands

From the repository root. The plan (no integration) writes `runs/<batch>/plan.csv` and `excluded.csv`:

```bash
uv run python benchmark/tools/integrate.py --batch A --plan
```

Full runs (on the Mac with 18 cores / 64 GB; 12 workers, as for the co-orbitals):

```bash
caffeinate -is uv run python benchmark/tools/integrate.py --batch A --n-cores 12 2>&1 | tee benchmark/runs/A.log
caffeinate -is uv run python benchmark/tools/integrate.py --batch B --n-cores 12 2>&1 | tee benchmark/runs/B.log
caffeinate -is uv run python benchmark/tools/integrate.py --batch C --n-cores 12 2>&1 | tee benchmark/runs/C.log
caffeinate -is uv run python benchmark/tools/integrate.py --batch D --n-cores 12 2>&1 | tee benchmark/runs/D.log
```

After each batch: reclassify from the saved files and compare with the integration's own status (for LK, together with
the free-omega gate). The result must be N of N:

```bash
uv run python benchmark/tools/integrate.py --batch A --verify   # -> runs/A/verify.csv
```

Rerunning the same command skips finished bodies (resume after a crash). A failed task writes its traceback to
`runs/<batch>/failed/<task>.txt`; the others go on. `--force` recomputes finished bodies, `--only "a,b"` restricts the
list of bodies. Dry run: `--dry-run --years 2000 --only ...`; it writes to `benchmark/dryrun/` and never touches
`data/` or `labels.csv`.

The planets for the epochs of all runs are already in `cache/` (MJD 58800 for the clones was downloaded during the dry
run). If the cache is missing, the main process downloads it from Horizons before the workers start.

## Initial conditions and modes

The element epoch of every body is checked to equal the date of `Simulation(date=...)` (an assert in the worker).
Bodies are always added as a dictionary of elements. `finder.find` is not called; `DATA_SOURCE` and the "today" date
are not used.

| batch | run | bodies / examples | elements, epoch | integrator, span, step | classifier |
|---|---|---|---|---|---|
| A | 2 | 212 / 215 | AstDyS osculating, MJD 61200 (2026-06-09) | SABA(10,6,4) dt 1, 100 kyr; step 0.5 yr when P < 4.2 yr and the angle is two-body (63 bodies), else 1 yr | package default |
| B | 7 | 19 / 27 | NEA: MPC neam00, JD 2461297.5 (as in NEA production); clones of 88710: clones.json, MJD 58800; pairs: AstDyS | ias15, 100 kyr; step P/4.2 → 0.2–0.5 yr (FAIR) for all NEAs, including those with three-body angles only (with a 1-yr step an orbit with P ≈ 0.9–1.5 yr is sampled less than once or twice per revolution: M, λ and the short-period terms of a alias); pairs with three-body angles: 1 yr; 501710: 500 kyr, step 2 yr | NEA: CLASSIFIER_NEA (cutoff 0.01); pairs: package |
| C | 1 | 32 / 32 | `coorbitals/data/sample_coorbitals.parquet`, JD 2461319.5 (MPC; JPL Horizons for 8 bodies) | ias15 + Moon, 20 kyr, step 0.1 yr (as in `run_20kyr.sh`) | CLASSIFIER_NEA, coherence off |
| D | 3 | 23 / 25 | AstDyS; 3 rechecks: MPC, JD 2461297.5 | 500 kyr, step 10 yr; SABA dt 0.5 when q ≥ 1.3 au (12 bodies), ias15 (11 bodies) | package (free-omega gate on) |

The planets (`save_planets`) are saved in A, B, C (FAIR), one `planets.csv.gz` per run. If a task's planets differ from
the run's file by more than 1e-6 rad in λ, the example gets its own file. In the trials the difference was 5e-12, which
is CSV rounding. SABA tasks put up to 8 bodies into one Simulation: test particles do not change a fixed-step
integration. ias15 uses one body per Simulation, so the orbit does not depend on its neighbors in the batch (for
chaotic bodies it did).

Decisions worth checking:
- **4 bodies with q < 1.3 au moved from A to B (ias15)**: 620082 4J-1, 5646 3M-5, 6489 3J-1, 99942 7E-6. SABA cannot
  handle Earth-crossing orbits. Their elements are taken from the MPC sample.
- Pairs 21436 (11J-3, 2M-4S-3) and 26420 (4J-5N-1) are integrated with ias15 over 100 kyr: ias15 as in the pairs run,
  and 100 kyr because the old -1 labels were obtained over 100 kyr. 501710 is extended to 500 kyr (the author decided
  to extend the time span; 200 kyr are already extracted).
- **2026 SZ2 and 2026 PC6 are not in batch C**: they are not among the C rows, and their 1-kyr series are already
  extracted. If they appear among the bodies, the script substitutes JPL elements at the same epoch from
  `research/input_check/jpl_compare.csv` for the erroneous MPC ones (`ELEMENT_OVERRIDES`).
- **ZLK rechecks** 2023 RS2, 2010 HY22, 2020 PP1 are written with `candidate_id` c0767. For 2023 RS2 (a = 0.979) and
  2020 PP1 (a = 1.006) the 1:1 angle with the Earth is integrated as well (`coorbital__2023_RS2__1E-1+0+0`,
  `coorbital__2020_PP1__1E-1+0+0__500kyr`, unlabeled). It shows whether the body is a co-orbital: the free-omega
  method does not apply to co-orbitals. 2010 HY22 (a = 3.66) is not a co-orbital and has no 1:1 angle.
- ids: `partial` rows (data of another mode already extracted) get a span variant (`__100kyr`, `__20kyr`,
  `__500kyr`); `yes` rows get no variant if the id is not taken by another run.

## Dry run (13.10.2026) and cost estimate

All batches passed on 2–4 bodies: 2–5 kyr, and for A also the full 100 kyr on 3 + 8 bodies. The reclassification from
the files matched the integration's status in every example: A 12/12, B 9/9, C 2/2, D 5/5. A rerun: 4/4 (after
fixes). The combined figure (with FAIR) is built from the files. `free_omega.csv.gz` is copied (checked on 463,
50 kyr).

Measured:
- SABA dt 1, 100 kyr, step 0.5 yr, 8 bodies per task: 80 s (integration 31 s, the rest is classification and
  writing). Peak RSS 0.86 GB. 2 bodies with a 1-yr step: 23 s.
- ias15: 1.5–2 s per body per thousand years, almost independent of the output step. 88710 1.7, 99942 2.0, 6489 1.7,
  21436 1.55, 501710 1.45, 622577 and 189865 1.55 (over 20 kyr). With the Moon: 3.8 s per thousand years.
- SABA dt 0.5, 50 kyr, 1 body: 3.1 s.
- series.csv.gz: 56.5 bytes per row (100 thousand rows ≈ 5.7 MB). The package's data-*.csv.gz is about twice as
  large; planets 9 × ~10 MB per 200 thousand rows.

| batch | tasks | CPU | wall time on 12 workers | disk (series + package + planets) |
|---|---|---|---|---|
| A | 27 (8 at 0.5 yr ≈ 80 s, 19 at 1 yr ≈ 50 s) | ≈ 25 min | ≈ 5 min | 1.6 + 3.1 + 0.1 ≈ 4.8 GB |
| B | 19 | ≈ 70 min (100 kyr ≈ 3–3.5 min per body; 501710 ≈ 12 min) | ≈ 15 min (bound by 501710) | 0.4 + 0.6 + 0.9 ≈ 2 GB |
| C | 32 | ≈ 50 min (≈ 1.5 min per body) | ≈ 5 min | 0.4 + 0.7 + 0.1 ≈ 1.2 GB |
| D | 13 (11 ias15 with one body each, 2 SABA with 8/4) | ≈ 2.5–3 h (ias15 ≈ 12–15 min per body over 500 kyr) | ≈ 15–20 min | ≈ 0.2 GB |

In total ≈ 5 CPU-h, about 45 min of wall time if the batches run one after another, and ≈ 8 GB on disk (1.4 TB free).
The largest `series.csv.gz` is 28 MB (99942, 500 thousand rows at a 0.2-yr step). Caveats:
- The cost of ias15 grows with close encounters. Extrapolating from 2–20 kyr to 100–500 kyr may underestimate it for
  the NEAs of batches B and D (99942 in 2029, 189865 and 477492 with e > 1.3 under SABA).
- `source_package_commit` in meta: the current commit; `+dirty(resonances/)` if the package is being edited in the
  working copy. The integration uses the package in this tree, not one in a worktree with fixes.

## Rows not integrated here (39, `runs/<batch>/excluded.csv`)

- 22 secular rows (`needs_integration` yes/partial): batch E, not run at present.
- 17 aggregate rows (`group:*`) that do not reduce to a single body × resonance: c0752 legacy-3, c0753
  463_elements_sample, c0754–c0759 (secular sets), c0760–c0762, c0764–c0768 (ZLK sets; only the three rechecks were
  taken from c0767), c0770 (Toro/Cruithne/...). How to expand them is to be decided separately.

## Examples from finished runs (no integration)

An example can be added from an already computed package run (data-<body>.csv, simulation.json): the reader and the
meta of `extract_existing.py` (`resolve_run`, `read_source`, `build_example`), `bench_io.write_example`. The rows of
candidates.csv and labels.csv are appended at the end; `label_source=author:<date>`. `data_path` in candidates.csv is
written relative to the repository; data on an external disk as `<external>/...`, with the mount point set by
`RESONANCES_EXTERNAL_DATA` (`extract_existing.resolve_data_path`). No absolute paths go into tracked files: the
repository is public.

- 2026-10-17 (a one-off script, not kept):
  - `mmr2__564160__3N-4+0+1__300kyr` (c0791): 300 kyr, SABA(10,6,4) dt 1, step 15.92 yr, Horizons at 2026-10-16, the
    run's 7 planets. A false alias when e passes near zero. The author's verdict is pending.
  - `zlk__162474__LK__1500kyr` (c0792): run test_zlk_coherence (Horizons 2026-06-09, SABA(10,6,4) dt 0.5, 1.5 Myr,
    step 2 yr), stored every 10 yr (LAYOUT.md, thinning with a check). The author: transient (the island changes
    270° → 90°).
- 2026-10-18 (a one-off script, not kept):
  - `mmr2__2013_AS27__31E-36+0+5` (c0793): the series of the example `mmr3__2013_AS27__4E+9S-5+0+0-8` (NEA
    production, ias15, 20 kyr, step 5 yr) with the angle 31λ_E − 36λ + 5ϖ; λ_E from the planets of run R
    (`bench2-R-ias15-19.9999kyr-5.00122yr-jd2461297.5`, the same model and the same instants); the angle is stored as
    np.unwrap(σ mod 2π). The author: resonant, libration, subtype moving_centre, high (author:2026-10-17, accepted on
    condition of the literature: Gallardo 2006 p. 30, Wisdom 1985 p. 274). The label is also in
    author_label_decisions_2026-10-15.csv.
- 2026-10-28 (a one-off script, not kept):
  - `zlk__591986__LK__4myr` (c0796): a one-off run (Horizons at
    2026-10-28, SABA(10,6,4) dt 1, 4 Myr, step 100 yr), copied to `benchmark/raw/591986-4myr-2026-10-28/` (outside
    git; `data_path` points there). The series at the run's step (40001 rows), all nine planets of the run in
    `runs/w25-zlk591986-saba-4000kyr-100yr-jd2461341.5/planets.csv.gz` (Jupiter's ϖ for the node against g5), the
    source's free-omega as `free_omega.csv.gz`. Capture of the node by g5 (Ω − ϖ5 librates 52°–129°, 1.46 Myr) under
    a kinematic libration of ω (6 kyr) and the g6−g5 beat (54 kyr). The author decided to add it to the benchmark
    (W25, Q2); his verdict is pending; proposed/claude = the package's verdict when it was added
    (non_resonant/episodic/kinematic_libration).
- 2026-11-07 (W36, `extract_existing.py --only c0797,...,c0807`; `resolve_run` reads a run with its CSVs in `data/`
  (the package's DATA_FOLDER): simulation.json, run.json and summary.csv one level up, run_id `<experiment>-<run>`):
  - 11 secular examples from wave 1 of the pairs (`experiments/2026-11-pairs-secular-zlk/output/secular-w1`, 20 Myr,
    SABA(10,6,4) dt 0.5, step 500 yr, Horizons 2026-09-29, measured phases, package 90a97d3; 455327 s-s3 from
    `secular-w1-ias15-p12`, ias15): 2012 AX10 and 33325 2s-s4-s6, 19289 and 278067 s-s6, 42946 g-g6+s-s6, 56700
    s+s7-2s6, 101703 and 142694 g-2g6+g7, 165548 s-g5+g6-s6, 348018 g-g5+s-s7. The angle was recomputed with the same
    commit (reduced_vs_src 0°). `classifier_config` is trimmed to `secular_planet_phases`, `secular_angle_mode`,
    `secular_phase_window` (the other keys equaled the defaults, and frozen defaults would keep future fixes from
    reaching the examples). The author's labels: `author_label_decisions_2026-11-07.csv`; episodes E107–E117, C55–C60.
- 2026-11-14 (`experiments/2026-11-earth-coorbitals/storage/s4-rosengren/claude/followup/fixes/bench/add_examples.py`, tables:
  `add_tables.py` in the same folder): four clones from clones100, the clone run of the Earth co-orbitals (JPL SBDB
  clones, drawn at the epoch of the orbit solution and integrated with ias15 to 2026-06-09, MJD 61200; elements
  `<x>_start` from `output/clones100/data/ensemble-<object>.csv`). The package integrated the clones in batches of 20
  per ias15 Simulation (`CLONES_BATCH=20`); the shared adaptive step of ias15 makes a chaotic clone's orbit depend on
  the batch composition, so the batch is part of the record: its composition and the command to reproduce it are in
  `data/runs/<run>/run.json` (`batch`, `reproduce`) and in `meta.source_extra.batch`. ias15 + Moon, 1000 yr forward,
  step 0.05 yr (20001 rows), the run's planets in `runs/<run>/planets.csv.gz` (Venus–Neptune). The series come from
  reruns of the batches with the code of branch qs-missed-episodes (the same statuses as in clones100, checked against
  summary.csv):
  - `coorbital__2003_YN107_c027__1E-1+0+0` (c0810), `coorbital__2003_YN107_c032__1E-1+0+0` (c0811): batch c021–c040,
    run `earth-coorbitals-clones100-2003_YN107-b021` (`followup/combined-yn107/run.py --first 21`, the series are the
    pickled `MMRSeries` of that run). The author: transient, an episode from the start of the record to ~200 yr (c027)
    and to ~350–370 yr (c032).
  - `coorbital__2024_JR16_c005__1E-1+0+0` (c0812), `coorbital__2024_JR16_c010__1E-1+0+0` (c0813): batch c001–c020,
    run `earth-coorbitals-clones100-2024_JR16-b001` (`followup/point5-jr16/verify/rerun_batch.py`, the series from its
    `sim.pkl` via `mmr_adapter.series_from_body`). The author: resonant, the episode is the whole record.
  The verdict of the saved series (`io.load_series`, default settings, as in reclassify.py) matched the run's verdict
  for all four; after writing with `%.12g` the angle and a agree with the originals to 1e-9 rad / 1e-11 relative.
- 2026-11-20 (`extract_existing.py --only c0815,c0816,c0817`): three examples from the FAIR-borderline pilot
  (`experiments/2026-11-fair-borderline/pilot/output/<run>/data/`, package 1.0.1 = c40ca38; there is no run.json, so
  `source_package_commit` is empty and the commit is recorded in `data_desc`; the runs' `settings_hash` 553e42ee7dc6 =
  the default analysis settings). run_id `pilot-1M-2` and `pilot-nea` (`resolve_run` takes the folder above `output`,
  here `pilot`).
  - `mmr2__156048__22J-7+0-15` (c0815): run 1M-2 (`run_pilot.py`), AstDyS, epoch MJD 61200, SABA(10,6,4) dt 1,
    50 kyr, step 0.5 yr (100001 rows). The author: non_resonant/high.
  - `mmr2__755140__2E-3+0+1` (c0816) and `mmr2__755140__7E-11+0+4` (c0817): run nea (`run_nea.py`), MPC neam00 at
    2026-10-25, ias15 dt 1, 20 kyr, step 0.1 yr (200000 rows); the CLASSIFIER_NEA settings (oscillations_cutoff
    0.01, periodogram_frequency_max 0.02, libration_period_min 50) are in `classifier_config`, as for the NEA
    production examples. The author: transient/low and transient/medium; a transition between two resonances with the
    Earth (episode 6.18–6.38 kyr, then 19.32–19.57 kyr).
  The verdict of the saved series (`reclassify.py`, default settings) matched the run's verdict for all three (status,
  angle_status, confidence, reason, flags, action, counted episodes); verification run `data/v2-add-2026-11-20`.
- 2026-11-20 (`extract_existing.py --only c0818 --all-planets`): `mmr2__709123__2J-1+0-1` (c0818) from the
  FAIR-borderline pilot, run 2J-1 (`run_pilot.py`), AstDyS, epoch MJD 61200, SABA(10,6,4) dt 1, 50 kyr, step 0.5 yr
  (100001 rows), package 1.0.1 (c40ca38), run_id `pilot-2J-1`. The flag `--all-planets` (new): the run's
  `planets.csv.gz` holds all saved planets (Venus–Neptune), not only Jupiter: the owner search reads 5S-1 and others,
  as in the run on which the author gave the label (with Jupiter alone W is full and the confidence is certain, not
  high). The author: resonant/high. On code c40ca38 the saved series gives resonant/low (G2c, leaf 5g at W_c 1374 yr;
  run `data/g2c-guard-before-709123`, still with Jupiter alone); after the G2c guard, resonant/high, P_cyc 458 yr
  (`data/g2c-guard-after-709123`).

- 2026-11-21 (`extract_existing.py --only c0818,c0819 --all-planets`): `mmr2__709123__2J-1+0-1__stage1-20kyr` (c0819)
  from the FAIR stage-1 reference run (`stage1/ref/run_ref.py`, one trajectory written at the FAIR output step,
  every 9th row a package row), AstDyS, epoch MJD 61200, SABA(10,6,4) dt 1, 20 kyr, step 0.5 yr (40001 rows), package
  1.0.1 (c40ca38), run_id `stage1-20kyr`. The first launch with `--only c0819` alone overwrote the c0818 folder (the
  same id, and `seen_ids` knew only the candidates of that launch); c0818 was restored by extracting it again, and
  `extract_existing.py` now does not overwrite another candidate's example on disk and gives the new one a run_id
  variant.
- 2026-11-21 (`extract_existing.py --only c0820|c0821|c0822 --all-planets`, one at a time): from the FAIR stage-1
  reference runs (`stage1/ref/run_ref.py`, folders `stage1/bench<NAME>/<variant>/`): `mmr2__13060__5S-2+0-3` (c0820,
  AstDyS, SABA(10,6,4) dt 1, 20 kyr, step 0.5 yr, run_id `stage1-13060-20kyr`), `mmr2__523683__2U-9+0+7__stage1-50kyr`
  (c0821, the same, 50 kyr, run_id `stage1-50kyr`; the id is taken by the 100-kyr c0185, hence a variant) and
  `mmr2__523616__5M-4+0-1` (c0822, MPC neam00 at 2026-10-25, ias15 dt 1, 20 kyr, step 0.1 yr, run_id
  `stage1-523616-20kyr`; the run used the NEA classifier settings, the reclassification the defaults). The
  `<NAME>/20kyr` folders of two bodies would have given one run_id `stage1-20kyr` and one planets file for both:
  `bench_io.write_run` now refuses a run_id already held by another source.

## Re-integration in another element frame (`tools/reintegrate.py`, 2026-11-27)

The whole benchmark was re-integrated in the Jacobi frame (`ELEMENTS_FRAME=jacobi`), each example in its own mode; no
heliocentric records remain. `plan` reads each example's meta.json and writes `plan.json`: the initial elements
(`meta.initial_elements`, else `initial_data` from simulation.json of the source run, else the first row of the series
at t = 0; the catalogs are not queried again), the epoch, integrator, dt, tmax and Nout of the source run (the grid is
checked against the saved t_yr), the Moon, the composition of the Simulation for ias15 (the package's batch by
`batch_size` and body order, the whole unsplit run, the clone batch; integrate.py ran ias15 one body at a time), and
the example's planet set. SABA examples of one run are packed by 8. `run` writes the examples into a separate data
root (`--root`, never `benchmark/data`) with the same ids, labels and `classifier_config`; the former `provenance`
moves to `provenance.previous_record`, and the run ids are new (`jac-<old>`). In every integration the heliocentric
elements are read alongside the frame's elements and checked against the saved series:
`provenance.reintegration.trajectory_check` (|Δλ|, |Δe|, the time when |Δλ| > 0.01 rad). `--frame heliocentric` is the
control: the series must match the saved one (2026-11-27: it matched to 5e-12 rad for the co-orbital batch, the
clones, NEA pilot, D-saba; to 1e-7 rad when starting from the first row).

```bash
uv run python benchmark/tools/reintegrate.py plan --out DIR --sources DIR/sources [--new new.csv]
nice -n 10 uv run python benchmark/tools/reintegrate.py run --plan DIR/plan.json --root ROOT --workers 4
```

Traps: the last bit of tmax shifts every output instant, and a chaotic ias15 orbit diverges (clones: tmax from
run.json, not from t_yr); the clones read their starts from the ensemble CSV with pandas, and the JSON copy in meta
differs in the last bit (divergence after 400 yr), so the starts are taken from the CSV. 4 `fixture-free-omega`
examples cannot be reproduced (mercurius; the epoch and source were not recorded).

## Reclassification and `make test-benchmark`

`tools/reclassify.py` classifies the saved examples without integration (docs/libration-analysis.md). `--workers auto`
(the default) = min(CPU − 2, available memory / 3 GB, 8): a worker peaks at ≈ 2.6 GB (v2-w21a, 37087 over 1 Myr).
When memory rather than cores limits the number of workers, the workers start with the low-memory allocator and are
counted at 1.6 GB each (`LOW_MEMORY_ALLOCATOR`, docs/config.md; on macOS this is `MallocLargeCache=0`). Measured on
2026-10-25 on all 719 with 6 workers (`run_perf.py`, W23): worker footprint p50/p90/max 406/901/2336 MB →
174/285/912 MB, CPU 1523 → 1779 s, the same results. Examples run from the longest to the shortest by the previous
run's time (`bench_io.longest_first`): wall time with 6 workers 268 → 236 s, together with the other W23 levers (memo,
gmpy2).
CSVs are read through the binary copy `data/cache/columns/` (`tools/column_cache.py`, written on the first read;
`--no-column-cache` or `BENCHMARK_COLUMN_CACHE=0` turns it off; the copy is ≈ 7.4 GB, one `.npy` per column, the
planet columns are served as read-only memory maps; old format-1 `.npz` files are not read and can be deleted).
Measured on 2026-10-23: on 20 examples loading 23.8 → 2.9 s; on all 719 with 7 workers loading 411 → 34 s CPU, wall
time 332 → 249 s (the first run, which writes the copy, 270 s). summary.csv and mmr_numbers.csv are the same (except
the timing `sep_zone_seconds`). Tests read series through the same copy (`tests/conftest.py`).

`make test-benchmark` runs reclassify into `data/test-benchmark` and reclassify_secular_zlk into
`data/test-benchmark-secular-zlk` (87 examples, seconds; `BENCHMARK_WORKERS` sets the number of workers for both) and
checks the disagreements with the author (MMR, co-orbitals, secular, ZLK) against the list `KNOWN_DISAGREEMENTS.csv`
(LAYOUT.md). After a change that moves an author row:

```bash
uv run python benchmark/tools/known_disagreements.py test-benchmark --secular-zlk test-benchmark-secular-zlk           # new / resolved / changed
uv run python benchmark/tools/known_disagreements.py test-benchmark --secular-zlk test-benchmark-secular-zlk --write   # rewrite the list
```

New rows get `category=unreviewed` without a reason; the reason is written by hand.

The same runs (one per session, fixtures `reclassified_run` and `secular_zlk_run` in
`tests/benchmark_runs.py`, registered in `tests/conftest.py`) are read by the second gate: the episodes the author asked for (`EPISODE_EXPECTATIONS.csv`,
quotes in `EPISODE_QUOTES.json`, LAYOUT.md). It takes the secular and ZLK cases (E06, E56, D01) from the secular run
(without it, from the command line, the tool analyzes them itself, `reclassify_secular_zlk.analyse_one`, ≈ 1 s for all four). The gate fails on
an unmet tier A/B case that is not in `known_fail`, on a met case that is in `known_fail` (clear the flag) and on a
record missing from the run; tiers C and D are only printed. To check any run:

```bash
uv run python benchmark/tools/episode_expectations.py test-benchmark                       # table and problems, exit code 1 on a problem
uv run python benchmark/tools/episode_expectations.py v2-w23 --secular-zlk v2-w23-secular-zlk   # secular/ZLK from a finished run
```

As of 26.10.2026 (W23, runs `v2-w23` and `v2-w23-secular-zlk`; the same with S4): A 45 PASS, 6 FAIL (all in `known_fail`: E15, E16, E17, E21, E30, E43; E16 removed after the author's answer of 26.10, Q4; E26 and E27 pass with rule a),
B 12/12, C 12 PASS and 4 FAIL, D 1 FAIL. Synthetic tests of the same mechanisms: `tests/resonances/analysis/test_episode_detection.py`.

## Figure tree for review (`tools/sort_figures.py`)

Sorts the examples' combined figures (`data/examples/<id>/combined_v2.png`; for a derived row
`combined_v2__<key>.png`; the same name for secular and ZLK) by the verdicts of a reclassification run into
`data/figures/<preset>/<levels>/<example_id>.png` (a `/` in the preset is written as `-`, e.g.
`data/figures/confidence-status/high/resonant/mmr2__12218__4M-7+0+3.png`; a derived row is
`<example_id>__<key>.png`). The levels are the package's (`resonances/simulation/layout.py`, `PLOT_LAYOUT`): status,
confidence (an empty value is `none`), type, resonance, body; the default preset is `confidence/status`. It reads
`<run>/summary.csv` and, if present, `<run>-secular-zlk/summary.csv`. The files are hard links (a copy when a link
cannot be made); nothing is written into `data/examples`; each launch clears and rebuilds only its own
`data/figures/<preset>/`. The folder is the run's verdict; the figure is what the last `reclassify.py --figures` drew
(it may be older than the run); a row without a figure is printed as missing.

```bash
uv run python benchmark/tools/sort_figures.py --run v2-w23 --dry-run --limit 20   # plan, nothing written
uv run python benchmark/tools/sort_figures.py --run v2-w23                         # confidence/status
uv run python benchmark/tools/sort_figures.py --run v2-w23 --preset status/confidence
```

## Documentation figures (`make docs-figures`)

`docs/tools/build_figures.py` rebuilds every documentation figure from the saved benchmark series, without
integration: the gallery `docs/img/gallery/<example_id>.png` (38 examples, one per status and the route to it; 82831
also has a figure of the multiplet member 13M-24+2+9) and the diagrams of the physics pages `docs/img/physics/*.png`.
Each example is analyzed anew by the installed package (`analyse_mmr` for MMR and co-orbitals; a `Simulation` from the
series and `identify_librations` for secular and ZLK, as in `reclassify_secular_zlk.py`) and drawn by the package's
code. The script writes `docs/img/gallery/verdicts.json`, rewrites `docs/physics/gallery.md` and prints where the
fresh verdicts differ from the latest saved runs (`SAVED_RUNS` in the script: currently `v2-w24-tx9b` and
`v2-w23-secular-zlk`; update them after a new run). Nothing is written to `data/` (neither `combined_v2.png` nor the
column cache); a file with the same bytes is not overwritten, so a repeated run changes nothing. Without `data/` the
gallery figures stay as they are and only the diagrams are rebuilt. The list of examples and the captions: `CASES` in
the script.

```bash
make docs-figures                                   # everything: ~2 workers, nice -n 10
make docs-figures ONLY=alias,pendulum_portrait      # selected figures (gallery anchors or diagram names)
uv run python docs/tools/build_figures.py --list    # names
```
