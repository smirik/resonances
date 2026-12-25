# benchmark — labels, gates, tools

The benchmark (MMR, co-orbital, secular, ZLK) is tracked here; series CSVs, combined plots (`benchmark/data/`,
overridable by `RESONANCES_BENCHMARK_DATA`) and the runs' package output stay outside git. How runs are made:
`tools/RUN.md` (`bench_io.py` loads an example); file layout: `LAYOUT.md`; sources: `INVENTORY.md`; paper examples: `PAPER-EXAMPLES.md`.

## Files and who owns them

- `candidates.csv`: the working catalogue. Its old `author_verdict` values are overridden by newer author labels for
  the same record (R-AV, 2026-10-24).
- `author_label_decisions_2026-10-15.csv` (later rows win; `label_source=author:<date>`; later files too, e.g.
  `_2026-11-07.csv`: the pairs secular wave 1) and the
  `author_labels_*.csv` exports: the author's labels. Free-text comments are not in git: `local/label_comments.csv`
  (git-ignored; the importers write it, no loader reads it).
- `tools/import_review_verdicts.py <export.json> --review NAME [--write]`: the author's verdicts on a review folder
  (`sort_figures.py --review NAME`; keys `example_id` or `example_id::resonance`, `verdict` agree|status) as label rows
  for `author_label_decisions_2026-10-15.csv` (`author:<date>`), the comments to the local `local/label_comments.csv`
  and proposed episode cases (tier A, empty checks) to the local `local/<NAME>_PROPOSED_CASES.csv`, printed as a diff; `--write` applies, an unknown id rejects the whole export, a
  second run adds nothing. It never writes EPISODE_EXPECTATIONS.csv: a proposed case gets its ops by hand.
- `labels.csv`: label buckets; its proposed/claude buckets are not author labels.
- Decisions on disputed cases: `dev/decisions.md` (by topic and date). The maintainer's own dated log, which the
  "DECISIONS <date>" citations name, is kept outside git, and so are the verbatim quotes behind the episode cases
  (`EPISODE_QUOTES.json`) and the free-text comments of the label files.
- `KNOWN_DISAGREEMENTS.csv`: every current disagreement with the author (MMR, co-orbital, secular, ZLK), as
  (example_id, field) with field in status, angle_status, confidence, author_verdict; its category and reason are
  Claude's reading, not labels. Empty from `v2-w24-tx9b` to `v2-w26-final`; 32 rows after W28; 109 since W29
  (`v2-w29-final`, 2026-11-02: minimal_policy 100, a label against a minimal rule the author accepted by default,
  each reason naming the rule and the RESULTS question; old_verdict 5; open_question 4); empty at W35; W36 test-first: 4 secular rows
  `unreviewed`, each naming the fix expected to clear it; empty again after W37, 2026-11-14; 4 co-orbital rows `unreviewed`
  the same day, test-first: the Earth co-orbital clones' status labels, each naming the pending co-orbital fix; cleared
  by the three co-orbital fixes, which left 2 new `unreviewed` rows: 2022 BB2 status, 2026 SZ2 confidence; both cleared
  by the author's labels of 2026-11-15, the list empty again; 2026-11-20 test-first: 709123 2J-1 confidence `unreviewed`, cleared the same day by the G2c guard; 2026-11-21 test-first: 709123 2J-1 20-kyr record (c0819) status and angle_status `unreviewed`, cleared the same day by the bounded edge continuation of G2u; the list empty again; 2026-11-27 round 3: 16017 7S-1 angle_status `unreviewed`, P3's
  barrier_crossed against the author's 'episodic'; cleared in round 3b: the author accepts either reading, the label
  `episodic|circulation` (the gates read `a|b` as alternatives), the list empty again; 2026-11-28, the switch to the
  Jacobi records: 7 rows, `frame_change` 4 (138537 confidence, 385266 angle_status and confidence, 523683
  angle_status: the same trajectory, the frame moved the reading; the author to confirm, not relabelled),
  `open_question` 1 (315180 11J-5, the four-band gap of the run-2 review), `unreviewed` test-first 2 (1036 3M-8J-4,
  165548 s-g5+g6-s6: the author's new labels, the approved fixes to come); round 4 cleared 1036 and 165548; the author's
  answers of 16:18 cleared 138537 and 385266 (relabelled), round 5 cleared 315180 (`union_gap_in_well`) and 523683
  (`MMR_OUTSIDE_WELL_ARC`): the list empty again; 2026-12-24: 269363 2J-1 20-kyr record (c0853) status `open_question`,
  cleared the same day by the author's pause rule (MMR_WELL_PAUSE_REVOLUTIONS): the list empty again).
- `EPISODE_EXPECTATIONS.csv`: 185 episode cases (E57 removed 2026-11-28 with its record zlk__162474__LK; E30, E31, E59, E87 retired by the author the same day, E56 checks its 270° episode on the 1500-kyr record; E100-E105: the author's episode notes of 2026-11-02; E107-E117 and C55-C60:
  his review of the pairs secular wave 1, 2026-11-07; C61: Codex's reading of 455327 g-s-g5+s6, the W36 F2 guard; E118: 485 Genua
  3J-1S-1, the author 2026-11-14; E119-E122: Earth co-orbital clones 2003 YN107 c027/c032 and 2024 JR16 c005/c010, the
  author 2026-11-14, `known_fail` test-first, cleared the same day by rules coorbital_well_core and
  coorbital_pair_loop_floor; E123: 2022 RD2 c075, turns inside 1-3 r_H, the author 2026-11-15; E124-E126: 709123 2J-1 20 kyr, 523683 2U-9 50 kyr, 523616 5M-4, the author's FAIR stage-1 notes 2026-11-21; E127-E134 the FAIR
  stage-2 cases of 2026-11-27; E135: 56232 2(g-g6)+(s-s6) at 40 Myr, two over-the-top half-swings are no episode, the review the author accepted 2026-12-15; E136: 269363 2J-1 20 kyr (FAIR stage 1), five pauses of a circulation are no episode, the author 2026-12-17, `known_fail` until the author's answer of 2026-12-24 (a lone loop the angle passes through is a pause, MMR_WELL_PAUSE_REVOLUTIONS) cleared it; known_fail since round 3, P3: E40, E78, E131; E40 and E131 cleared in round 3b, E78 31935 in round 3c: the author accepts the lifted episode; no known_fail left; 2026-11-28, Jacobi records: E30
  385266 and E76 523683 known_fail (the frame, same trajectory), E31 1997 GK3, E59 2002 XA, E87 5026 known_fail (the
  record left the trajectory the case describes); E30, E31, E59, E87 retired by the author, E76 cleared in round 5:
  no known_fail left) from the
  author's history (tier A 80 his words, B 39 a review he accepted, C 66 old verdicts or provisional readings), checks
  as JSON ops of `benchmark/tools/episode_expectations.py`, verbatim quotes with file:line in `benchmark/EPISODE_QUOTES.json`;
  `known_fail`/`known_reason` are Claude's reading (W28: only E67, 2007 VU6, the edge-turn threshold; W29: 13 more
  where the minimal policy counts differently, e.g. a vetoed episode is a candidate, not counted). W28 F3
  added the no-code cases of the author's 2026-10-31 answers (quotes: the answer line of the card and the s-1 approval
  of the case list), rewrote E17 (g11-4 A: two episodes allowed) and replaced C04/C11; a later WP that moves a guard
  (E66 by C5, E72 by C8, E99 by A2) updates it with a reason.
- Ops besides the episode shapes: `period_in` (decisive or any episode's period), `action` (with `min_extend_to`),
  `field` (a summary column equal / list item / at least), `flag` (present or absent) and `episode_mark` (the
  episodes.csv `marks` column, items `name`, `name@t`, `name@t0:t1`; a run without it fails with 'marks not written');
  every op takes `scale` (default main; B10a writes `scale=slow` rows). A WP that writes marks or scale rows uses these
  spellings. W28 C8 (1:1 core and inferred residence, episodes.csv `core_*`/`residence_*`): `core_near` (t0, t1,
  tol), `residence_reaches_end` (the last episode's residence bounded by the record's edge), `residence_starts_before`
  (t); a run without the columns fails ('core / residence not written'); `exit_observed` takes `value` (false: no
  exit). Sub-regime boundaries are checked with `episode_mark` on `well_change` (E70, E71).
- The ops count `accepted` runs ('plain': those without a `forced_wave` route). Since W28 C11 episodes.csv also has
  `eligible`/`ineligible_reason` (an accepted run the status does not count: `below_period_floor`, `centre_turns`,
  `forced_wave`, `induced`, `before_last_jump`); no op reads them yet, so an accepted run below the period floor
  still counts in `n_accepted` (2003 YN107, 2022 AP1). A case about the episodes the status counts needs an op on
  `eligible`.
- `resonances/data/confidence_cells.json`: calibration cells, rebuilt by `tools/calibrate.py` (reported, never a cap;
  last rebuilt on `v2-w28` + secular/ZLK, 2026-11-01).
- Review folder of an iteration (W28 s-4): `data/figures/review-<NAME>/{discussed,changed,same_rule}/` (hard links)
  + `review-<NAME>.csv`, built by `tools/sort_figures.py --review NAME --run <run> --baseline <previous>` (`LAYOUT.md`);
  `review/W28_DISCUSSED.csv` (tracked) lists the records the cards named. `review-w28`: 366 rows (discussed 132,
  changed 57, same_rule 177). The author's verdicts come back through `tools/import_review_verdicts.py`.

## Gates (`make test-benchmark`)

- One reclassification per session (`reclassified_run`, `secular_zlk_run`, `tests/benchmark_runs.py`, registered in `tests/conftest.py`):
  every saved MMR/co-orbital example (`tools/reclassify.py`) and every secular/ZLK one
  (`tools/reclassify_secular_zlk.py`, seconds); no integration; skipped without `benchmark/data`.
- Status gate: fails on any disagreement with the author not in `KNOWN_DISAGREEMENTS.csv`, on a listed one that now
  agrees, and on a listed one whose values changed (`tools/known_disagreements.py <run> [--secular-zlk <run>]
  [--write]`). Secular/ZLK: the same author labels plus the 11 verdicts of `reclassify_secular_zlk.AUTHOR_VERDICTS` (14 until
  2026-11-28, when the three fixture-free-omega records were removed).
  On v2-w26-final (2026-10-29): status 111/111, angle_status 94/94, confidence 68/68, author_verdict 198/198,
  secular/ZLK status 6/6, author_verdict 13/13. With the W28 F3 labels (1862, CB, EZ84, 373136 100 kyr, the s-1
  controls and the 44 rows of the 30.10 blanket "certain resonant/transient: all correct"), read on the same run:
  status 149/149, angle_status 96/96, confidence 115/115, author_verdict 186/186, secular/ZLK status 32/32, confidence
  26/26, author_verdict 8/8 (a newer label replaces an old author_verdict, R-AV). On the W28 final run
  (`test-benchmark`, 2026-11-01): status 173/179, angle_status 124/126, confidence 127/133, author_verdict 157/173,
  secular/ZLK status 39/40, angle_status 9/9, confidence 27/28, author_verdict 8/8; 32 listed disagreements;
  episodes A 55/55, B 34 + 1 known (E67), C 3 failing (not gating).
- Episode gate (W23): a tier A/B case that fails and is not `known_fail` fails the gate; so does a `known_fail` case
  that passes (clear the flag). C/D never gate. Synthetic companions: `tests/resonances/analysis/test_episode_detection.py`.
- Workers: `BENCHMARK_WORKERS`, else min(CPUs − 2, available RAM / 3 GB, 8), or RAM / 1.6 GB with the low-memory
  allocator when memory limits them (`LOW_MEMORY_ALLOCATOR`). Examples run longest first; workers are recycled
  (`--tasks-per-worker`, default 5). A 1-Myr record peaks at ~2.6 GB per worker.
- Series load through `tools/column_cache.py` (binary copy, planets as read-only memory maps, capitals escaped for
  case-insensitive file systems).

## Process

- A new example carries its name, resonance, integration settings, the maintainer's verdict and why it is distinct;
  its label gets `label_source=author:<date>` once the maintainer confirms it.
- The maintainer's visual verdict overrides old labels and algorithmic statuses. Labels produced by Claude or an LLM
  judge are marked as such and never count as the maintainer's.
- A label belongs to its exact record (integrator, span, step, epoch). Variant records (`__20kyr`, `__0.5yr`) are
  separate examples.
- A change that moves an author row updates `KNOWN_DISAGREEMENTS.csv` with a reason; a change that makes an episode
  case pass or fail updates its flag with a reason. Every changed verdict row is explained against the previous run.
- Run names `v2-wNN[-suffix]` in `benchmark/data/`.
- `PAPER-EXAMPLES.md`: paper-worthy cases, grouped by paper topic, numbers only from a named run's CSVs, marked as a
  candidate until the formulation is settled; no `tmp/` paths.

## Traps

- The frame of the elements (`ELEMENTS_FRAME`, docs/physics/signal.md): since 2026-11-28 `data/examples` holds Jacobi
  records only (the author: Jacobi everywhere; all 866 re-integrated, `LAYOUT.md`); the heliocentric records (meta
  `regime` without `elements_frame`) are kept aside in `data/examples-helio-2026-11-27`, never read by the gates.
  `integrate.py` and `extract_existing.py` write the key, and a new integration is `jacobi` by default (barycentric
  for a TNO). The author's labels belong to the record they were given on: at the switch the labels of the 726
  reproduced trajectories were kept, the 118 that left their old trajectory were relabelled by the author
  (`author_label_decisions_2026-11-28.csv`). The reclassification never
  converts a series (`mmr.io` reads the catalogue longitudes in the meta's frame). Run ids do not name the frame:
  never integrate into an existing run id (its records are heliocentric) without `ELEMENTS_FRAME=heliocentric`.

- `tools/reclassify.py --figures` writes `combined_v2.png` into `data/examples/<id>/` even with `--out`: trial
  renders go elsewhere, or back up and restore. Never write into `data/examples` by hand.
- Environment variables do not reach the MMR reclassification's settings (`reclassify.py` calls `settings_from_config()`
  without a source: defaults); `reclassify_secular_zlk.py` builds a `Simulation` and reads them. Pass overrides
  explicitly and check `settings_hash` in `run.json`.
- Byte-identical comparisons exclude `sep_zone_seconds` and key rows by (example_id, resonance).
- `tools/calibrate.py --run <run>` reads `<run>/secular_zlk/summary.csv`, but since W26 the secular/ZLK part is the
  sibling run `<run>-secular-zlk`: link it (`ln -s ../<run>-secular-zlk benchmark/data/<run>/secular_zlk`) or the
  secular/ZLK rows silently drop out of the cells.
- `make test-benchmark` writes the session's run to `data/test-benchmark` (+ `-secular-zlk`): it is the latest run of
  the working tree, overwritten by the next session; copy it to a named `v2-wNN` run to keep it.
- Freeze the code before a paired run: spawned workers import the working tree.
- A `benchmark`-marked test in a module (e.g. `test_episode_expectations.py`) pulls the `reclassified_run` fixture, a
  full reclassification on up to 8 workers: run a module's fast tests with `-m "not benchmark"`.
- 0 errors in 30 rows bounds the error rate at 9.5 % (95 %); agreement with every label is not an accuracy estimate.
- The repository is public: no absolute paths in tracked files. `data_path` is relative to the repository or
  `<external>/...` (mount point in `RESONANCES_EXTERNAL_DATA`, `extract_existing.resolve_data_path`).
