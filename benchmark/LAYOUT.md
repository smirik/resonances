# Benchmark v2: data layout on disk

Data root: `benchmark/data/` (outside git). Code: `tools/bench_io.py` (reading/writing, the loader; the one table of
the old buckets `BUCKET_STATUSES` and the lists of statuses/confidences/angle words for the labelling tools, W23),
`tools/extract_existing.py` (slicing runs already computed). Everything below is read without re-integrating:
the classification and all figures are built from these files.

```
benchmark/
  labels.csv                    the single source of truth about buckets (edited by hand/by the labelling scripts)
  extract_report.csv            what could not be extracted and why
  data/
    examples/<example_id>/      since 2026-11-28: Jacobi records (meta regime.elements_frame = jacobi; see below)
      series.csv.gz             the series of one example (body × resonance)
      meta.json                 regime, provenance, labels
      planets.csv.gz            (optional) symlink to ../../runs/<run_id>/planets.csv.gz
      free_omega.csv.gz         (optional) copy of the source's <name>-omega-free.csv, if there was one
      combined.png              combined figure (tools/render.py, from the saved files only)
      render.json               figure settings: cutoff and why, FAIR or why not, time, commit
    runs/<run_id>/
      run.json                  config of the source run (simulation.json/run.json, scalars) + list of files
                                (tools/rerun.py appends the body and the elements source to bodies/elements_sources)
      planets.csv.gz            planet elements of this run, if the source saved them
    cache/columns/<file path>.columns/<column>.npy
                                binary copy of series.csv.gz / planets.csv.gz for reclassify and the tests
                                (tools/column_cache.py): uncompressed float64, one file per column (a capital letter
                                is written as ^ plus the lowercase letter: otherwise Omega and omega are one file on
                                macOS), keyed by the file's real path, checked by mtime and size (__source__.npy);
                                planet columns are served as read-only memory maps; may be deleted (the old
                                <path>.npz of format 1 are no longer read)
    examples-helio-2026-11-27/  the former heliocentric records (849 examples), not read by the gates; their
                                planets.csv.gz still link to their runs in runs/ (nothing deleted)
    fixtures/free-omega/<name>.csv.gz
                                ω and free elements of 591986, 3040, 162474, 4257 over 500 kyr for the tests marked
                                benchmark (tests/resonances/local_data.py); moved from tests/fixtures on 2026-10-29:
                                ~147 KB each, over the budget of committed fixtures (a few tens of KB, 1 MB in all)
    review/<rtype>/<bucket>/<confidence>/<example_id>.png
                                symlink to combined.png; generated from labels.csv (bench_io.build_review_tree),
                                do not touch by hand; index.html in every folder (thumbnails) and in review/
    figures/<preset>/<levels>/<example_id>.png
                                hard links to combined_v2.png by the run's verdicts (tools/sort_figures.py,
                                preset confidence/status by default); every invocation rebuilds its folder
    figures/review-<NAME>/{discussed,changed,same_rule}/<status>/<confidence>/<example_id>.png
    figures/review-<NAME>/review-<NAME>.csv
                                review folder of an iteration (sort_figures.py --review, card s-4 W28) and its CSV
  review/W28_DISCUSSED.csv      (in git) records named by the W28 cards: example_id, cards (';'); built once from
                                the cards of 2026-10-31, the input of --discussed
```

Review folder: `uv run python benchmark/tools/sort_figures.py --review NAME --run <run> --baseline <previous>
[--discussed CSV] [--rules-since W28] [--shift-periods 1] [--shift-fraction 0.02] [--dry-run]`. A row of the run (and
of its `-secular-zlk`; key example_id + resonance) goes into the first folder that fits: `discussed`: the record is
in `--discussed`; `changed`: against `--baseline`, status, angle_status, confidence, reason or libration_origin
differ, the row is new, the number of accepted episodes of some scale differs, an episode has no pair, or a pair's
boundary moved by more than max(k·P, f·record length) (P is the longer of the pair's libration periods; k = 1 and
f = 0.02 are conventions of the tool, flags); `same_rule`: neither, but `rules_fired` contains a rule of iteration
`--rules-since`. Episodes are matched by the largest overlap (on a tie, the smaller boundary shift, then time order),
so the pairs do not depend on chance, even with different numbers of episodes. Other rows do not go into the folder.
CSV: the old and new verdict and episodes, why it changed (`change_why`), the rules fired (`name [id]`), the cards,
the author's previous label and empty `author_verdict`, `author_comment`. As with the presets: hard links, the folder
is rebuilt whole, nothing is written into `data/examples`.

Figures: `uv run python benchmark/tools/render.py [--only ID,..] [--rtype ..] [--sample N] [--force]
[--show-labels] [--workers N] [--tree-only]`. Skips finished ones (unless `--force`), then rebuilds `review/`.
Old labels appear on the figure only with `--show-labels` (off by default, so as not to bias the review).

## Jacobi records (2026-11-28)

The author's decision of 2026-11-28: the Jacobi frame everywhere, no heliocentric records. The whole benchmark was
re-integrated (`tools/reintegrate.py`, 274 tasks, 866 examples); the runs are `runs/jac-*`, next to the old
heliocentric ones (the names do not collide). The default root was switched as follows: `examples/` →
`examples-helio-2026-11-27/`, the Jacobi examples in `examples/`; `runs/jac-*` added to `runs/`; the column cache
likewise (`cache/columns/examples-helio-2026-11-27/`, `cache/columns/examples/`, `cache/columns/runs/jac-*`);
`fixtures/` unchanged (the free-omega series of 591986, 3040, 162474, 4257 stay heliocentric; only the tests read
them). The last heliocentric gate run of this tree is kept as `v2-w38-helio-final` (+ `-secular-zlk`), the first
Jacobi one as `v2-w38-jacobi` (+ `-secular-zlk`; gates: 609 passed, 10 xfailed). The four ZLK fixture-free-omega
examples (`zlk__162474__LK`, `zlk__3040__LK`, `zlk__4257__LK`, `zlk__591986__LK`; their source run cannot be
reproduced) were removed from the benchmark (`dropped.csv`, `removed:2026-11-28:<id>`); the records with a suffix
(`__4myr`, `__1500kyr`) stay. Of the 844 examples with a previous series, 726 reproduced the trajectory
(|Δλ| < 0.01 rad), and the author's labels on them are kept; 118 left the previous trajectory (chaotic NEAs, secular
over 10 Myr: the start differs in the last bits) and were relabelled by the author
(`author_label_decisions_2026-11-28.csv`); 22 were not compared: 21 new examples c0831–c0851 and
`zlk__162474__LK__1500kyr`.

## example_id

`<rtype>__<name>__<resonance>[__<variant>]`. Spaces → `_`, brackets and any other characters outside
`[A-Za-z0-9+-.]` → `_`; the `+` and `-` signs of the resonance are kept. Examples: `mmr2__1864__51M-50+0-1`,
`coorbital__2017_XF62__1M-1+0+0`, `secular__10__2_g-g6_+_s-s6_`, `zlk__3752__LK`. `variant` is needed only for a
second series of the same body and resonance under another regime (baseline, direction, step, integrator), e.g.
`zlk__3752__LK__500kyr`. The real name and resonance are in meta.json; the id is only a stable folder key.

## series.csv.gz

One row per output time, the step of the source run (secular series are thinned, see below). Values as in the
integration, without filters. `%.12g`.

| column | units | meaning |
|---|---|---|
| `t_yr` | yr | time from the epoch of the elements (negative backward). The conversion from REBOUND units (`times/(2π)`) is done once at extraction. The year here is Gaussian: 2π REBOUND units at G=1, AU, M☉ = 365.2569 days, not Julian (365.25). Date of a row: `epoch_jd + t_yr·365.2569` (checked on the Earth's mean longitude: with 365.25 the error over 20 kyr exceeds 100°) |
| `a` | AU | semi-major axis |
| `e` | — | eccentricity |
| `inc` | rad | inclination to the J2000 ecliptic |
| `Omega`, `omega` | rad | longitude of the node, argument of pericentre (as in the source, usually [0, 2π)) |
| `varpi` | rad | Omega + omega, not wrapped |
| `M`, `mean_longitude` | rad | mean anomaly, mean longitude (empty if the source did not store them: the free-omega fixtures). Until 2026-10-15 the column was named `lam`; the loader reads both names |
| `angle_raw` | rad | unwrapped resonant angle, unfiltered. MMR and ZLK: the source's `<key>_angle_unwrapped`. If the source did not store the angle, it is built from λ, ϖ of the body and the run's planets and written as np.unwrap(σ mod 2π); this is recorded in `meta.angles` and `provenance.derived` (`mmr2__2013_AS27__31E-36+0+5`). Secular: the angle from the body's osculating varpi and Omega (Omega from the invariable plane) against the planets' mode longitudes g_j·t + φ_j, without subtracting the forced terms (the package's `secular_angles_osculating`) |
| `angle_reduced` | rad | secular only: the angle the package classifies (reduced: the forced terms at fundamental frequencies absent from the angle subtracted), unwrapped |
| `src_angle` | rad | secular only: the angle the source run classified (`<key>_angle_unwrapped`); its meaning depends on the commit, see `meta.angles` |

The `angle_raw`/`angle_reduced` angles of secular examples were recomputed at extraction by the current package from
the body's elements at the full step (planet phases: linear law or measured from `planets.csv.gz`, see
`meta.regime.secular_phases`), then thinned. The discrepancy with the source's angle is recorded in
`meta.angles.check`.

Thinning (secular series over 10–20 Myr only): plain taking of every k-th row, no smoothing. The step is at most
500 yr and at most 1/20 of the shortest period among the body's varpi, Omega and angle. Factors and periods are in
`meta.regime.decimation`.

Another series may be stored thinned if the verdict on the thinned series has been checked and agrees with the
verdict at the source step (every verdict column of summary.csv, the accepted episodes). The check and its script
are recorded in `meta.regime.decimation.verified`. Example: `zlk__162474__LK__1500kyr`, 1.5 Myr at a 2-yr step,
stored every 10 yr (every 5th row, `impl/w16/rename/verify_thinning.py`: the same verdict, numbers differ by less
than 0.2 %).

## planets.csv.gz

A wide table: `t_yr` and `<Planet>.<field>` for the fields `a, e, inc, Omega, omega, M, mean_longitude, varpi` (units
as above; until 2026-10-15 `mean_longitude` was named `l`, the loader reads both and gives the package the key `l` of
planets_data). One file per run, the example holds only a symlink. MMR runs keep the planets that appear in the
resonances of the extracted examples (enough for FAIR); secular runs keep all of them (measured mode phases).

If the example's run did not save planets, `meta.provenance.planets_run_id` points to a run of the same model (epoch,
integrator, planets, the same grid) whose planets reproduce the saved angle; the package loader
(`resonances.resonance.analysis.mmr.io`) reads it before `run_id`. This is how the 118 NEA production examples are
linked (2026-10-16, run R 19.9999 kyr, the check in `provenance.planets_link`). For planets missing there too, the
loader supplies catalogue longitudes (`MMRSeries.catalogue_longitudes`, owner search only): λ from the first row of
the run's planet file, else from the Solar System cache at the epoch (`provenance.solar_system_cache` or run.json).

## meta.json

```
example_id, candidate_id, name, resonance, rtype, resonance_type (mmr | secular | lidov_kozai)
regime:     integrator, dt (in REBOUND units, yr/2π = 58.13 days; for ias15 only the first step), span_yr, step_yr, n_rows, direction, epoch_jd, epoch_date, elements_source,
            planets, moon, secular_phases, decimation {factor, source_step_yr, step_yr, shortest_period_yr} | null
provenance: run_id, source_files [{path, size, sha256}], source_columns {series column: source column},
            source_package_commit, extracted {script, package_commit, created},
            planets (where the planets come from), planets_run_id + planets_link {why, check, read_by, date} (optional)
labels:     old_statuses, author_verdict, reliability, sources, tags, proposed_bucket, confidence,
            source_status (the status in the source run itself, if it has a summary.csv)
angles:     description of angle_raw / angle_reduced / src_angle and check (max. discrepancy in degrees)
classifier_config: scalar settings of the source run (cutoff, periodogram, classify_*, secular_*, free_*)
source_extra: extra information from the source (e.g. the co-orbital regime from regimes_summary.csv)
notes
```

## labels.csv

`example_id, candidate_id, rtype, proposed_bucket, confidence, author_bucket, claude_bucket, comment`.
`proposed_bucket` and `confidence` come from `candidates.csv`. `author_bucket` is set only by the author,
`claude_bucket` only by Claude/an LLM judge (never counted as the author's verdict). Scripts add rows and update
`proposed_bucket`/`confidence`, but do not touch filled `author_bucket`, `claude_bucket`, `comment`.
The `review/` folders are built by `author_bucket` if present, else by `proposed_bucket`.

The author's labelling: `tools/build_review_page.py` builds `review_page/index.html` (+ `data.js`; opens from
file://, labels in the browser's localStorage). The page export `author_labels_<date>.csv` goes into `benchmark/`,
then `tools/import_author_labels.py [file] [--dry-run] [--tree]` writes the columns `author_bucket` (the status in
bucket spelling: `non_resonant` → `non-resonant`), `author_confidence`, `author_angle_status`, `author_discuss`,
`author_agreed_with_claude`, `author_labelled_at`; comments go to the local `local/label_comments.csv` (not in git),
and the export's `comment` column is empty after the import. It does not touch `claude_*` and other columns; an older
export does not override a newer label.

Known disagreements: `KNOWN_DISAGREEMENTS.csv` (in git), one row per (example_id, field), field one of status,
angle_status, confidence (the author's labels, only where he gave a value) and author_verdict (candidates.csv; not
compared for a record with the author's own status label, R-AV 2026-10-24); columns
`example_id, field, author, package, category, reason, since`. `category` and `reason` are Claude's reading
(open_question, step_aliasing, cs12, q1d, calibration, old_verdict; since W29 minimal_policy: a rule of the minimal
policy the author accepted by default on 2026-11-02, with the RESULTS question number), not the author's label.
`make test-benchmark` fails on any disagreement not in the list, on one that disappeared from the run and on one that
changed (`tools/known_disagreements.py <run> [--secular-zlk <run>] [--write]`). Secular and ZLK examples (their own
run, `tools/reclassify_secular_zlk.py`) are checked the same way: the author's labels and, as author_verdict, the
author's verdicts `reclassify_secular_zlk.AUTHOR_VERDICTS` (11 records, 14 until 2026-11-28; Claude's reading of the
author's words, with the source; a record without a row in the run = `missing`). Without the secular run, its rows of
the list are neither checked nor removed.

Episodes the author asked for: `EPISODE_EXPECTATIONS.csv` (in git, W23): 79 cases, one row per record: `case,
example_id, tier, scope, mechanism, expected, checks, sources, known_fail, known_reason`. `tier`: A, the author's
words about the episodes of this record; B, a conclusion of a review he accepted; C, an old `author_verdict` with an
interval (a hint); D, an analogy with his decision on another object; only A and B are checked. `checks` is a JSON
list of operations (`tools/episode_expectations.py`, `OPS`), `sources` the file:line of the quotes; the quotes
themselves, verbatim, with file and line, are in `EPISODE_QUOTES.json`. `known_fail=1` and `known_reason`: A/B cases
that currently fail, and Claude's reading of why (not the author's label). `make test-benchmark` fails on a failing
A/B case not in the list, on a passing one in the list and on a missing record (`tools/episode_expectations.py <run>`).

Confidence calibration: `tools/calibrate.py [--run v2] [--report FILE]` counts the cells (status, angle_status,
reason) from the author's verdicts on a run and writes `resonances/data/confidence_cells.json` and
`<run>/calibration_rows.csv` (docs/physics/confidence.md).

Buckets: `resonant, transient, non-resonant, near-separatrix, slow-circulation, insufficient-time, uncertain,
chaotic, kinematic-libration`. Confidence: `high, medium, low`.

## Loading

```python
from bench_io import load_example, to_body
ex = load_example('mmr2__1864__51M-50+0-1')       # ex.meta, ex.series (DataFrame), ex.planets (or None)
body, resonance, sim = to_body(ex)                 # resonances.Body + an object with .times/.config/.integration_engine
```
`sim` is a stub with what the plotters read (`MMRPlotter.from_body(body, resonance, sim)`,
`SecularPlotter.from_body(body, resonance, sim)`, `FreeOmegaPlotter.from_body(body)` after
`body.build_free_elements(...)`) and the classifier (`classify_resonance(body, resonance, sim.config)`).
