# Changelog

All notable changes to `resonances` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.0] - 2026-12-26

### Changed

- Requires REBOUND 5.1 (`rebound>=5.1.1,<5.2`; 5.2.0 to 5.2.5 compute the eccentric anomaly with an arcsine that gives
  NaN for the mean anomaly and longitude near E = ±π/2 and 0 at the apocentre). The integrator names stay REBOUND 4's
  (`SABA(10,6,4)` by default, `SABA(8,6,4)`, `SABACM4`, `whfast`, `whc`, `ias15`, ...; spaces and case ignored) and
  select the same method; options set on `sim.integration_engine.sim.integrator` before `run()` (IAS15's `epsilon`,
  ...) are kept, as before. Particles are named (`name=`) instead of hashed; a numeric body name becomes a string.
- The solar-system cache is written as a new file (a temporary file, then renamed), never appended to, and read by
  position: REBOUND 5 can restore particle names wrongly (seen when the file is read in the process that wrote
  it). Each position is checked from the states (the planet's distance and mass, the Moon beside the Earth,
  finite states, the units and epoch); a cache that fails is moved aside and fetched again, and the MMR catalogue reads no
  longitudes from it and logs a warning. Integrator names are compared without spaces or case everywhere (dry-run
  and orbit warnings included), and the WHFast shortcuts count as fixed-step.
- Integrations are not bit-identical to REBOUND 4: the same state and settings differ at round-off from the first step,
  ~3·10⁻⁶ AU after 2 kyr with SABA(10,6,4) or WHFast at dt = 1 (IAS15 7·10⁻⁹ AU). Chaotic and planet-crossing orbits
  therefore diverge from runs made with 1.1.0, as between any two machines. Orbital elements of the same state equal
  REBOUND 4's to 4·10⁻¹³, in the same ranges.
- All other dependencies are updated to their latest versions (astropy 8.0.3, astroquery 0.4.12, pyarrow 27,
  cryptography 51, ...).

### Upgrade notes

- Solar-system caches written by 1.1.0 and earlier (`cache/solar-*.bin`, REBOUND 4 archives) cannot be read by
  REBOUND 5. On the first run such a file is renamed to `<file>.unreadable` and the planets are fetched from Horizons
  again at the same date, with a warning ([Configuration](https://smirik.github.io/resonances/config/#integration-options), `SOLAR_SYSTEM_FILE`).
  A run that must start from exactly the old states rebuilds the cache from them with REBOUND 4.
- Finished runs (CSV series and JSON, no REBOUND archive) are read and restored as before. An interrupted batch run of
  1.1.0 resumes its remaining batches on REBOUND 5, so its bodies come from two REBOUND versions; rerun it from the
  start to keep one. An interrupted clone run is refused (its checkpoint records the REBOUND version).

## [1.1.0] - 2026-12-25

### Added

- Docs page "Organizing a study" (`docs/experiments.md`) (also in the agent skill): one layout for research studies
  built on the package (README for a person, `memory/` for an agent, `inputs/`, `runs/<run>/run.json`, `storage/` for
  the saved series, `share/` for the final figures, stage prefixes) and how to archive one.
- `make test-benchmark-portable`: the benchmark gate on a fresh copy of the repository with a data folder that holds
  only the distributed benchmark data (`examples`, `runs`, `fixtures`, `inputs`).
- `dev/measurements/planetary-frequencies/`: the scripts and text results behind the secular frequencies and mode
  phases in `resonances/data/const.py` (formerly a local study, not in the repository).
- Columns `stl_*`: the longest stall of a circulating MMR angle and what holds it, the mean-motion part (a answers
  the perihelion term, as in a libration) or the perihelion term alone (a kinematic stall); `MMR_STALL_SMOOTHING_REV`.
  The figure's Why reads them; no status does.

- Node (Ω) terms in MMR arguments: after the λ part the ϖ and then the Ω coefficients, planets first
  (`3J-1+0+0-1-1` = 3λ_J − λ − Ω_J − Ω, `6J-2S-2+0+0+0+0-1-1`), or markers `p`/`n` (`3J-1n-1-1`, `5J-1p0-2n0-2`;
  a part not written is zero). One parser (`resonances/resonance/mmr_notation.py`) for `TwoBody`, `ThreeBody`,
  `create_mmr` and `ResonanceSpec.from_key`; d'Alembert counts the nodes and needs an even node sum; an angle that
  is a multiple of another argument is refused. A nodal angle and its elements are measured from the invariable
  plane (`MMR.calc_angle`, `MMRSeries.plane`, `models.in_plane`). Nodal members of a multiplet have the positional
  key (`8J-3-1+0+0-4`, formerly `8J-3-1+0[N-4,NJ+0]`); planar keys are unchanged. `MMR.node_coeff` holds the node
  coefficients; `coeff` keeps the λ and ϖ ones.

- Episodes in the theory's moving well (P3, rule G2w, `resonances/resonance/analysis/residence.py`,
  `MMR_WELL_RESIDENCES`, `MMR_WELL_ADIABATIC_EPS`, `MMR_WELL_MEMBER_OVERLAP_MIN`): a two-body angle's residences
  between crossings of the outer barrier of its moving well (the global maximum of the directly averaged potential),
  closed cycles of psi = sigma - c(t) tested against the frozen well's loop (period law, a swing), adiabaticity and
  member overlap; on the catalogue row's main pass (not at the G2c centre scale), the pieces of holding spans outside
  the accepted runs of sigma in which sigma itself turns (`MMR_WELL_LIFT_SIGMA_TURNS`) are lifted to episodes, never
  replacing a sigma or centre-scale reading, and an accepted run is rejected (`barrier_crossed`) only when the well is
  valid and adiabatic over it and sigma goes over the barrier one way, a net revolution; a lifted episode's cycles are
  not read by the energy test R0, so a lift cannot lower a level; no circulation or drift while
  the barrier is never crossed or a residence is untested (G4w); the record ending in a residence: flag
  `terminal_capture`, extend. P2 does not apply when a residence holds. Columns `res_*`. A piece is lifted only when
  it is a libration of psi about the well: psi's centre passes sigma's own centre test over the run of psi around it,
  or, in a residence never left, turns back at least once (column `res_centre_moved` counts the refused spans); a
  span is not bridged across a contradicted cycle; a terminal capture's first half-swing goes through the minimum.
- A sigma run rejected `barrier_crossed` that stays a near-episode candidate has its own cap and flag
  `well_crossed_run` (ceiling medium, ledger line), instead of `near_episode` (a run short of turning points).
- A nodal member that wins the multiplet scan of a two- or three-body angle is accepted (`MMR_SUBRESONANCE_NODAL_ACCEPT`): its own row, and by rule C
  the catalogue row's status and resonant argument (2003 UG22 8M-4S-7 -> resonant/certain via 8M-4S-7+0+1+0+0+1+1).
- The analysis converts a <-> n with the mu of the record's element frame (`MMRSeries.primary_mass_ratio`,
  `data.frames.primary_mass_ratio`): heliocentric records unchanged bit for bit.

### Changed

- MMR, round 9 of the FAIR borderline study:
  - P3 reads a cycle as one revolution of psi = sigma_f - c(t) about the moving well's bottom: type A from a turning
    point (three TPs), type B from a bottom crossing (two TPs between crossings), the frozen well's time taken leg by
    leg (`WellLegs`); on a 2-TP run over which the well is valid and adiabatic the phase return of sigma gives way to
    the type-B revolution; F reads an episode accepted in psi in the well's frame. Column `res_n_rev_b`.
  - A transient row's N and core are those of its best episode (most cycles), not of the last one before the final
    circulation (`policy.best_episode`).
  - The capping conventions read with the thin band (`Ledger.compare_setting_within_band`); the end-arc cap
    `record_ends_unresolved` is read by the policy as a candidate span 'arc' and the extend clause A5.
  - New columns `argument_status`, `argument_confidence`, `argument_reason`: the row's own angle; on a rule-C
    catalogue row it is analysed again without the member scan. The figure's plaque shows that reading and a line
    under it the multiplet's status and the best-librating argument.
  - The figure's action chip stays beside the level on up to two lines (a number keeps its unit).
  - Audit of round 9: a centre that turns back once lifts a span only in a residence that is the whole record and
    within `LIBRATION_MODULATED_RANGE_MAX_RAD` (new setting `MMR_WELL_RECORD_CENTRE_RETURNS`, 1, a convention); a
    terminal capture's first half-swing must change sign within one visit of its cell; `MMR_COORBITAL_TURN_ZONE_MAX` is
    a convention; clause A5 reads the arc's own travel; the best episode of a transient is the one whose N and core
    allow the highest level; the plaque shows the angle's own reading only where it was computed.
- Benchmark tools read their inputs from `<benchmark data>/inputs/` (the NEA and co-orbital samples, the JPL
  comparison, the September atlas, the pairs' secular run v4), never from a local research folder. The maintainer's
  decision log, the verbatim quotes behind the episode cases, the paper plans and the free-text comments of the label
  files are local files outside git (`dev/decisions.md` stays the public record; the quote checks run with the
  benchmark tests where the quotes exist); the label importers write comments to the local `benchmark/local/`.

- The saved elements and every angle are read in the hierarchical (Jacobi) frame by default (`ELEMENTS_FRAME=jacobi`,
  `resonances/data/frames.py`): each orbit about the centre of mass of the Sun and the massive bodies interior
  to it (smaller a at the start of the run, fixed for the run; a co-orbital takes its planet's primary,
  `ELEMENTS_COORBITAL_HILL_FACTOR`), with μ = G × that mass; the planets alike. Main-belt asteroids, Trojans and NEAs
  keep heliocentric elements (to the inner planets' reflex, ≤ 4·10⁻⁵ in e); TNOs get barycentric ones, without the
  Sun's reflex about the barycentre (Jupiter, Saturn: ~0.005 in e, ~0.2 au in a) and without the wave at their own
  period. 548504 4N-7 (e ≈ 0.004, 200 kyr): invalid/undefined_phase → non_resonant/circulation/medium.
  `ELEMENTS_FRAME=heliocentric` reproduces earlier runs; a restored run keeps its saved frame (a simulation.json
  without `elements_frame`, written before 1.1.0, is refused). The dry-run pilot and the catalogue longitudes follow the frame.
- MMR rule G2c (the scale of the center) no longer displaces a fine libration of dynamic origin by a slower reading
  that a measurement contradicts at its own scale (leaves 5a, 5a*, 5b, 5e, 5f, 5g, 5o): the fine verdict stays, the
  slower motion is reported as the slow scale and in the new `geo_cs_displaced_*` columns (rule
  `centre_scale_displaced`, setting `LIBRATION_CENTRE_SCALE_OBJECTION_GUARD`, on by default). 709123 2J-1 over 50 kyr:
  resonant/low (P 3.26 kyr, the g − g5 wave of the center) → resonant/high (P 458 yr); no other benchmark row moves.
- MMR rule G2c is not tried after G5w: when the fine pass reads the slow center's two turns as half a swing of the
  resonance's own well (`insufficient_time`/`arc`), the scale of the center, where those turns are the only turning
  points, no longer counts that half-swing as libration cycles. 385458 9N-17 over 100 kyr on its Jacobi record:
  resonant/low → uncertain/insufficient_time, as on the heliocentric one.
- MMR rule F6g (`MMR_PLANET_INEQUALITY_RIPPLE`, rule `planet_inequality_ripple`): an accepted run below 45° at the
  period of a planetary inequality strong enough to force a wave (`MMR_PLANET_INEQUALITY_MIN_ARCSEC`, 30″ in its
  planets' longitudes: the Jupiter–Saturn great inequality, Uranus–Neptune 1:2; within `MMR_KIN_PERIOD_TOL`) whose
  identity does not pass is that
  inequality's forced ripple, no episode (episodes.csv `forced_wave` = the inequality's key). 1036 3M−8J−4 over 20 kyr:
  transient/low → non_resonant.
- MMR edge step (`LIBRATION_EDGE_STEP_CUT`, rule `edge_step_cut`): a run whose center moves only in a short tail at
  an end, where the tail leaves the core's band, is cut there when the tail is another regime: on a two-body angle,
  σ_f passes the outer barrier of the theory's moving well into the tail and stays out; where the well cannot be read
  (three-body, the well invalid or not adiabatic there), a half-swing at least `LIBRATION_EDGE_STEP_SWING_RATIO` (2,
  geometric segmentation) times the core's largest; the core
  is an episode, the tail an `edge` piece. 1865 5E+4M−8 over 20 kyr: non_resonant/high → transient/low (an episode
  at 18.15–18.94 kyr).
- MMR union gap in the moving well (`LIBRATION_UNION_GAP_IN_WELL`, rule `union_gap_in_well`): a gap between two
  librating episodes that leaves their band in σ joins them when σ_f crosses no outer barrier of the theory's moving
  well there (the P3 residences) and nothing goes round in ψ = σ − c(t), the argument the union already used for its
  whole span. 315180 11J−5 over 50 kyr: transient/high → resonant/libration (one residence over the record; the gap
  6.05–10.09 kyr spans 422° in σ and 256° in ψ).
- MMR P2 on one unfinished arc (`MMR_OUTSIDE_WELL_ARC`): when no counted swing lies in the resonance's well and σ_f
  makes no revolution over the window while that slow swing is one in the resonance's own well (G5w), the word is
  insufficient_time with the window as the candidate arc, and the extension reads the slow swing; the status stays
  uncertain. Without G5w (a libration about the top of the potential) P2's word stays.
  523683 2U−9 over 100 kyr: uncertain/episodic/review → uncertain/insufficient_time, extend to 400 kyr.
- MMR rule G2u: the outer episodes of a union also reach the record's edge by a bounded continuation, where σ_f
  stays inside the episode's band from its last turning point to the edge of the window, with no turn, exit or entry
  there, for at most one cycle at the episode's slowest pace. 709123 2J−1 over 20 kyr (the last turning point 1.14
  periods before the end): transient → resonant/high. A stall does not continue an episode.
- MMR rule G1w (`MMR_FORCED_WAVE_SCALE`, on by default): a two-body angle (not 1:1) that the minimal policy vetoes as
  the background's forced wave is analyzed once more at the cutoff of the shortest libration its own directly
  averaged potential admits; that reading replaces the vetoed one only when it is resonant or transient, carries no
  veto and F passes (new columns `geo_forced_wave_scale_*`). 523616 5M−4 over 20 kyr: non_resonant → transient/high
  (a 1.4-kyr libration at 1.1–8.4 kyr under the 155-yr forced wave). Three-body angles are unchanged.
- MMR rule G4w: a pause of a circulation is not a stay the moving well cannot test. A residence the angle passes
  through (it crosses the outer barrier on entry and on exit the same way), with no holding cycle and untested cycles
  of at most `MMR_WELL_PAUSE_REVOLUTIONS` (1) revolution, no longer keeps the row uncertain (`few_cycles`); a
  one-cycle capture the well cannot test reads the same (a convention). 269363 2J−1 over 20 kyr (five single
  306-yr loops between 49 crossings): uncertain/baseline_needed → non_resonant/circulation.
- The secular e-response (`check_secular_e_response`, a column) is read at its own cutoff, 3 × P_c but at most the
  libration period / 1.5 (`SECULAR_RESPONSE_CUTOFF_FACTOR`, `SECULAR_RESPONSE_LIBRATION_CUTOFFS`, new column
  `rsp_cutoff_yr`). At P_c the forced waves the filter lets through filled ė, since the derivative multiplies each by
  its frequency: 7343 2(g−g6)+(s−s6) R² 0.03 → 0.97. It passes 25 of 26 resonant benchmark rows (was 9). A window
  shorter than one response cutoff is `not_measured` (`SECULAR_RESPONSE_MIN_WINDOW_CUTOFFS`). It says whether the term
  drives e, not whether σ librates: a circulation near the resonance passes too. No status changes.
- When the libration ended before a jump of a, the jump's caveat names the exit: where σ last librates and where a
  leaves that episode's well (new columns `geo_well_exit_*`, display only). 1580 4M−7J−5: exit at 6.3 kyr, jump at
  17.7 kyr.
- MMR near_separatrix, pattern B (rule G3) is judged revolution by revolution: a turn counts only when it is slowest
  at the top, slower than a free rotation at its own energy by `LIBRATION_STALL_RATE_TOL`, and its top passage is
  within reach of the separatrix zone (new columns `geo_stall_counted_fraction`, `geo_h_top_med`, `geo_h_top_min`).
  A free rotation just above the separatrix is now a circulation. The separatrix zone reads its strength modulation
  only from motion slower than `LIBRATION_CENTRE_CYCLES` × the angle's own period; a record too short for that has a standing separatrix, zone [1, 1], flag
  `zone_external_unresolved`. The frames the potential is fitted in keep the members' own fit, so the pendulum test
  R0 is unchanged. The ×2 filter guard compares pattern B only on a record without librating episodes (else `stall`
  is in `flt_unchecked_quantities`). Benchmark: 564160 3N-4 (100 kyr) near_separatrix → non_resonant. 145480 1N-4
  (1 Myr) read near_separatrix on its heliocentric record; on the Jacobi record (the default frame since this release)
  its top passages no longer slow to the separatrix and it stays non_resonant. The standing separatrix of a record too
  short to resolve external motion is a documented convention.
- Pattern B and the separatrix zone after an independent review of the change above. The energy of a turn's top
  passage is read on its own samples, from the observed speed and the potential at the measured phase (it was the
  branch's top speed scaled by the slowest rate, wrong when the turn does not last its branch's period, and signed,
  so a fast backward passage looked below the separatrix); a turn that backs up at the top is read at its turning
  point (new column `geo_stall_reversed_fraction`). The multiplet members modulate the zone when their fit predicts
  the force on blocks it was not fitted on (new column `sep_modulation_held_out_gain`, new flag
  `zone_members_unresolved` when it does so only in sample), not only when their offset turns once: a librating
  secular offset counts. The trend of e is removed before the edge hold, so dK/K and the integrated strength agree
  (a pure trend made a zone [0.975, 1.05]); a librator whose record is too short for its slow window also gets the
  standing separatrix and `zone_external_unresolved`.

### Fixed

- The low-pass filter raised on a band edge of exactly two steps that rounding put a hair below it (a 100-body
  main-belt run crashed in the background-wave band pass); a cutoff within rounding (`NYQUIST_ROUNDING_RTOL`, 1e-9) of
  two steps now returns the series unchanged, and a clearly shorter one still raises. Inputs that ran before give the
  same results.
- `resonances check --resonances=4E-15` (and any Earth resonance such as `1E-2`) failed: the CLI read the key as the
  number 4e-15. `--resonances` values are now kept as text.

## [1.0.1] - 2026-11-16

### Fixed

- Requires `rebound<5`. REBOUND 5 (released after 1.0.0) renamed the particle `hash` to `name` and does not read the
  archives REBOUND 4 wrote, so with it a fresh install of 1.0.0 failed on the first integration.

### Changed

- Requires Python 3.11.5 or newer (the security fixes of `soupsieve`, which astroquery uses, need it).
- The development dependencies are updated for security fixes (pillow, tornado, cryptography, urllib3, black and
  others); the code is formatted with black 26.

## [1.0.0] - 2026-11-16

The first stable release, and a large one: changes since 0.5.0. One libration analysis now classifies mean-motion,
secular and Lidov-Kozai angles. Each verdict states what the angle does, what causes it and how certain the result
is, and every number the decision used is written to `summary.csv`. The documentation explains the physics behind
each status: [How the status is determined](https://smirik.github.io/resonances/physics/overview/).

### Breaking changes

Code and scripts written for 0.5.x must be updated for these changes:

- **Statuses are strings, not integers.** `body.statuses[key]` and the `status` column of `summary.csv` hold
  `resonant`, `transient`, `near_separatrix`, `non_resonant`, `uncertain` or `invalid`. Comparisons such as
  `status > 0` or `status == 2` no longer work, and the save, plot and layout code refuses an integer status
  (`TypeError`). `body.librations[key]` is the full verdict (a `Verdict` object). The old
  integer survives only in the column `status_code`, for comparison with old runs
  ([legacy codes](https://smirik.github.io/resonances/physics/status-tree/#legacy-integer-codes)).
- **The old classifier is removed.** The module `resonances.libration`, the body attributes `libration_pure`,
  `libration_metrics` and `monotony`, and the `.env` keys `LIBRATION_CRITICAL`, `LIBRATION_PERIOD_CRITICAL`,
  `LIBRATION_MONOTONY_CRITICAL`, `LIBRATION_PERIOD_MIN` and `LIBRATION_FREQ_MIN` no longer exist.
- **`summary.csv` columns renamed or removed.** `type` is now `resonance_type` (`mmr`, `secular`, `lidov_kozai`).
  The initial elements `a`, `e`, `inc`, `Omega`, `omega`, `M` are now `a0`, `e0`, `inc0`, `Omega0`, `omega0`, `M0`.
  `pure`, `num_libration_periods`, `max_libration_length`, `monotony` and `overlapping` are removed.
- **Save and plot settings.** The keys `SAVE_MODE` and `PLOT_MODE` are now `SAVE` and `PLOT` (the arguments are
  still `save` and `plot`). A mode now selects rows by their status string, and the default is `review` instead of
  `nonzero`. `candidates` has a new meaning: `resonant`, `transient`, `near_separatrix` and `uncertain`. The new
  modes are `extended`, `review` and `negative`
  ([Configuration](https://smirik.github.io/resonances/config/#saving-and-plotting)).
- **Integrator arguments renamed.** `integrator_corrector` and `integrator_safe_mode` are now `integration_corrector`
  and `integration_safe_mode` (arguments and `SimulationConfig` attributes). The old names, and the old classifier's
  `libration_period_critical` and `periodogram_critical`, are refused with a `TypeError` that names the replacement.
- **Output layout.**
    - Each saved body has one series file, `data/data-<body>.csv`, with every angle, plus
      `data/data-<body>-periodograms.csv`. Before, the run folder held one file per body and resonance.
    - Figures go to `figures/`, and the one-page verdict figures to `combined/`, both in `confidence/status`
      subfolders.
    - `simulation.json` replaces `simulation.cfg`.

    To get a flat folder, set `data_folder=''` and `plot_layout='flat'`
    ([Output data](https://smirik.github.io/resonances/output/#layout)).
- **`check` and `find`.**
    - `check` returns one `Simulation` for any mix of resonance types. Before, it returned a list of simulations
      when the types were mixed.
    - Without `type`, `find` searches MMRs, secular and Lidov-Kozai resonances. To search only one kind, pass
      `type='mmr'`, `'secular'` or `'lidov_kozai'`.
    - The `order` argument of `find` is removed.
    - `find` no longer defaults to 1 Myr: the span is the configured one (100 kyr unless set).
- **Python API.**
    - Removed from the top level: `find_asteroids_in_mmr`, `secular_check` (use `resonances.check(asteroids,
      'g-g6')`), `Nu6Resonance`, `Nu5Resonance`, `Nu16Resonance` and `GeneralSecularResonance` (use
      `SecularResonance`, or `create_secular_resonance('nu6')`), `Resonance` and `datetime_from_string`.
    - `resonances.resonance.plot` is replaced by `resonances.plotting`.
    - The MMR classes and catalogues moved to `resonances.mmr`. The top-level names `MMR`, `TwoBody`, `ThreeBody`,
      `TwoBodyMatrix`, `ThreeBodyMatrix`, `create_mmr` and `find_mmrs` stay.
- **Removed `.env` keys.** The planetary frequencies `g5`–`g8` and `s5`–`s8` are now constants of the package
  (`resonances/data/const.py`). `ASTDYS_URL`, `ASTDYS_CATALOG` and `CATALOG_PATH` are removed.
- **Packaging.** The project is built with uv and hatchling instead of Poetry. Python 3.11 or newer is still
  required. The new dependencies are `click`, `mpmath` and `gmpy2`.

### Added

- **Libration analysis.** One classifier for every resonance type. It filters the angle at a physical cutoff,
  finds turning points and episodes, and describes the geometry in `angle_status` (`libration`, `episodic`,
  `near_separatrix`, `circulation`, `drift`, `insufficient_time`). It then checks the physics:
    - the identity σ̇ = c (a − a\*);
    - the force law of the semi-major axis;
    - the energy and period law of the potential;
    - the strength from the directly averaged disturbing function;
    - for co-orbitals (1:1), their own force law, with horseshoe, tadpole and quasi-satellite regimes.

    A search for the cause tells a libration of the resonance itself from a kinematic one (driven by the perihelion
    term), from a libration induced by another resonance (owner or driver), from a member of the same multiplet
    (subresonance) and from a joint capture. The verdict columns are `status`, `angle_status`, `reason`,
    `libration_origin` (`dynamic`, `induced`, `subresonance`, `kinematic`, `joint`, `unknown`), `origin_detail`,
    `owner`, `final_regime` and `veto` ([Rule index](https://smirik.github.io/resonances/libration-analysis/)).
- **Confidence and actions.**
    - Each verdict has a confidence level (`certain`, `high`, `medium`, `low`) and an action: `none`,
      `spot_check`, `review`, `extend` (integrate longer, to `extend_to_years`) or `resample` (integrate again at
      `resample_step_yr`).
    - `review_required` marks the rows that need a look, and the `review` save/plot mode keeps them
      ([Confidence](https://smirik.github.io/resonances/physics/confidence/)).
- **The minimal policy.** The status comes from the geometry of the filtered angle. Only a measured contradiction
  (column `veto`: `owner`, `kinematic`, `forced_wave`, `strength`, `zlk_kinematic`, `zlk_free_e`, `zlk_integral`)
  turns a bounded angle `non_resonant`. Every other finding is a flag. The full status tree's own verdict is kept in
  `v2_verdict` ([minimal policy](https://smirik.github.io/resonances/physics/status-tree/#minimal-policy)).
- **Mean-motion resonances.** Retrograde two-body resonances (`1J-3r0`) of bodies with i > 90°, and co-orbitals
  (1:1).
- **Secular resonances, rebuilt.** A formula parser (`g-g6`, `2(g-g6)+(s-s6)`, aliases such as `nu6` and `z1`). Angles are
  built from the planets' proper mode longitudes in the invariable plane (`secular_angle_mode='proper'`, the
  default). `find` looks for candidates in the AstDyS synthetic proper elements
  ([Secular resonances](https://smirik.github.io/resonances/secular/)).
- **Lidov-Kozai resonances.** `LidovKozaiResonance` (key `LK`), Lidov's integrals `c1` and `c2`, and the
  quadrupole Hamiltonian `h_quad`. The free elements split the perihelion into its forced and free parts, and the
  free-ω gate decides whether a libration of ω is the body's own (`check_zlk_free_omega`): confirmed, kinematic or
  no verdict ([Lidov-Kozai resonances](https://smirik.github.io/resonances/lidov-kozai/)).
- **Cross-spectral coherence** of e and i (`coherence.csv`).
- **Clones (virtual asteroids)** drawn from the covariance of the orbit fit (AstDyS, NEODyS, JPL SBDB, MPC):
  `clones=N`. `clones.csv` gives the status shares with Wilson 95 % intervals
  ([Clones](https://smirik.github.io/resonances/clones/)).
- **Minor Planet Center as a data source** (`source='mpc'`, MPCORB), with an epoch policy that integrates rows at
  another epoch to the run's date.
- **Dry-run.** `sim.dry_run()` and `resonances dry-run` check the output step for aliasing, along with the
  integrator and the cost, before a long run. `output_step='auto'` chooses a safe step
  ([Dry-run](https://smirik.github.io/resonances/dry-run/)).
- **Command line.** `resonances check`, `find`, `dry-run`, `mpc-search`, `mpc-update`, `secular-candidates` and
  `skill install` ([Command line](https://smirik.github.io/resonances/cli/)).
- **The combined verdict figure** (`plots=['combined']`, the default). One page per verdict shows the angle, a, e,
  the counted episodes and a column that explains the verdict. A variant for papers is
  `plot_options={'combined': {'figure': 'panels'}}`. The other figure kinds are `evolution`, `ecc_vector`,
  `cross_spectrum`, `free_omega`, `clones`, `recurrence`, `fair`, `portrait`, `cycles`, `angle` and `rate`
  ([Plots](https://smirik.github.io/resonances/plots/),
  [How to read the figures](https://smirik.github.io/resonances/reading-figures/)).
- **New output.**
    - New tables: `mmr_numbers.csv`, `episodes.csv`, `candidates.csv`, `constants.csv`, `coherence.csv` and
      `clones.csv`.
    - New `summary.csv` columns: the verdict, the physical checks (`check_*`), the margins (`mrg_*`), `flags`,
      `rules_fired`, `decision_path`, the policy columns (`n_cycles`, `n_counted_episodes`, `veto`, `v2_verdict`,
      `pol_*`), `settings_hash` and `package_commit`
      ([Output data](https://smirik.github.io/resonances/output/)).
- **Large runs.** Batches on several cores (`BATCH_*`), resume of a batched run in the same folder, and
  `SimulationSerializer.restore` to read a saved run back (`recompute_librations=True` runs the analysis again)
  ([Serialization](https://smirik.github.io/resonances/serialization/)).
- **The Moon as a separate body** (`solar_system_moon`, with IAS15).
- **Agent skill.** `resonances skill install [--user] [--path DIR] [--force]` installs instructions for coding
  agents (how to set up runs and read the verdicts) into `.claude/skills/resonances`
  ([Using with AI agents](https://smirik.github.io/resonances/agents/)).
- **Time in libration.** `summary.csv` columns `lib_time_yr` and `lib_share`: the years of the record inside the
  counted episodes and their share of the record.
- **Short co-orbital episodes.** A quasi-satellite or horseshoe run shorter than the tadpole period floor counts when
  its own loops and its own 1:1 force law support it (`MMR_COORBITAL_QS_LOOP_FACTOR`,
  `MMR_COORBITAL_PAIR_LOOP_FLOOR`, `MMR_COORBITAL_PAIR_LOOP_MIN_HILL`); a 1:1 run whose late cycles leave the well
  keeps its well-holding core and ends only at a separatrix crossing. The record's end is read from the last turning
  point of any run, for mean-motion, secular and Lidov-Kozai angles alike.
- **One run per output folder.** A second run into a folder that a run (or a worker of an earlier run) is still
  writing stops with an error instead of doubling the rows of `summary.csv` (`.run.lock`). The lock is an `flock`:
  on Windows, which has none, it is not taken.
- **Settings for every threshold.** Each threshold of the analysis has an `.env` key and a line in
  [Configuration](https://smirik.github.io/resonances/config/). Thresholds that are conventions are marked as
  such.
- **A benchmark** of 833 real integrations, part of them with visual labels, on which the thresholds are tested
  ([Benchmark](https://smirik.github.io/resonances/benchmark/)).

### Changed

- Secular angles are built from the planets' secular modes (mode longitudes in the invariable plane), not from the
  planets' osculating elements, which do not give the angle of an s_j term correctly.
- The documentation is rewritten. It now includes physics pages for every status, a rule index, a guide to the
  figures, references for configuration and output, and a gallery of benchmark examples.
- Requires `astdys>=1.0.2`: the earlier versions held `pyarrow<18`, which has no wheels for Python 3.13 and later.

## [0.5.0] and earlier

See "Changes before 1.0.0" in the [README](https://github.com/smirik/resonances#changes-before-100).

[1.2.0]: https://github.com/smirik/resonances/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/smirik/resonances/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/smirik/resonances/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/smirik/resonances/compare/v0.5.0...v1.0.0
[0.5.0]: https://github.com/smirik/resonances/releases/tag/v0.5.0
