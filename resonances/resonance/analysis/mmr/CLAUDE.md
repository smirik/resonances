# resonance/analysis/mmr — the MMR analysis

`analyse_mmr` runs the steps below on one record; `decide.py`'s module docstring is the full tree (G0–G6, the 5x/6x
leaves). Each rule ID here names the date the author accepted it (the decision log; `dev/decisions.md`) and the setting that
holds its convention. Reasons and rejected alternatives: `dev/decisions.md`, `dev/rejected.md`.

## Steps (one line each)

context → sampling → preprocess → geometry (shared) → response → coorbital / quasi_satellite → kinematics, strength,
centre_track → zone, multiplet, subresonances → owner, owner_potential, owner_identity → decide → analyse (scales,
guards) → io.

- `response`: L4, L3, B1 pooled and on every librating episode; rule R: the tree reads a witness episode's response
  (`deciding_response`); a measured L3 failure disqualifies a witness, not_measured does not.
- `coorbital`: the 1:1 force law from the averaged direct + indirect potential (K/K_th = 1 is the planet's own mass;
  retrograde 1:1 too). The owner search, the e^q strength and `transient_unexplained` do not apply to 1:1; one
  predicate decides "is 1:1" everywhere (`preprocess.law_planet`).
- `quasi_satellite` (rule G1q): a second pass at the 1:1 quasi-satellite floor from that potential.
  W28 C5 trigger (cards g01-2, g02-8; rule `qs_trigger`, `MMR_COORBITAL_QS_TRIGGER_PERIODS`): the pass is tried when the
  orbit-averaged angle turns in the well (`turn_values`, reversal ≥ `MMR_TP_PROMINENCE_FLOOR_DEG`) during a stay of
  ≥ 1 loop of the averaged potential through the stay's lowest/highest turn (`coorbital_geometry.loop_period`; the
  longest P_QS along the stay when nan); acceptance unchanged; ledger entry `QS_TURN` is third (verdict_text reads the
  first two). Trap: the small-amplitude P_QS overstates a low-e loop (2002 PN: 32.5 yr vs a 17.8-yr loop with
  K/K_th 1.00). 2021 XA1 (Venus, e 0.41): P_QS ≈ tadpole period, the pass repeats the first one (not a G1q defect).
- `coorbital_geometry` (C2, W28, cards g01-8, g02-1/2/6, g03-1/9; pure helpers, no status, no threshold): the profile
  R~(θ) of a window's mean elements (`profile_at`, J2000 planet without saved elements; tables through `table_for`
  and the `record_tables` budget), `turn_site` (qs / tadpole_L4 / tadpole_L5 below the well's barrier, planet / l3
  above it), `well_of` (the minima a swing holds: horseshoe, compound), `da_max` (C1's arc definition:
  the top before the planet or L3 ahead; C6's zone tolerance is calibrated on it), `loop_period` (T_hs(θ_t), tadpole,
  QS; inf at a separatrix, nan when no loop joins the turns), `turn_conservation` (out/in), `TurnPhysics`,
  `leg_columns` (`cpl_*`, wired by C3) and `local_law` (`coorbital_law` on one window at its own cutoff). Trap: R~
  is interpolated as 1/R~ (a spline of R~ rings 1.2 % from the one-node planet peak of a near-circular orbit).
- **W28 C7 1:1 boundaries** (`coorbital_geometry.CoorbitalWells`/`coorbital_wells`, the geometry's `WellsModel`;
  rule `coorbital_well_cut`, `MMR_COORBITAL_WELL_EPISODES`; cards g03-1 A, g03-9 A, g11-5): a 1:1 episode ends only at
  a separatrix; wells of a swing on the run window's profile (`well_of`), levels R~ at turning points. The geometry
  side (acceptance in wells, joins, marks) is in `analysis/CLAUDE.md`. Here: `analyse._measure` wires the model,
  `analyse._kept_in_regime_change` lets G1q count the first pass's horseshoe inside a joined QS episode as kept,
  `decide` sets L5 not_applicable for an episode of several wells. Moves (259 co-orbitals on/off): see dev/decisions.md.
  Rule `coorbital_well_core` (`MMR_COORBITAL_WELL_CORE`, 2026-11-14): a run some of whose cycles miss the well keeps
  its well-holding cores, continued to the next crossing of the planet or L3 (geometry side in `analysis/CLAUDE.md`).
- **W28 C8 core / residence / sub-regimes** (`CoorbitalWells.legs`, `zone_max`, `law`, `reversal_indices`; models
  `residence_columns`, `described_coorbital_columns` (summary `geo_orbit_type_sequence`, `geo_residence_*` in
  `SUMMARY_FIXED_COLUMNS`); `orbit_type._coorbital_sequence` reads the sub-regimes' wells first; rule
  `coorbital_residence`; geometry side in `analysis/CLAUDE.md`): data only, no status moves (259 co-orbitals on/off,
  scratch impl-C8). The sub-regime law uses `FilteredAngle.angle_raw` (angle_unwrapped), not angle_clean: a
  description, never a decision. 2009 BE81 20 kyr's sub-regime laws pass except the horseshoe's energy (R² 0.02); the
  author's low (g02-3 A) is in KNOWN_DISAGREEMENTS (medium stays: no physical criterion gives low).
- **W28 C3 1:1 profile floor** (`coorbital_geometry.CoorbitalRunFloor`, `fast_reference_yr`,
  `fastest_horseshoe_period`, `averaged_turns`; `geometry.RunFloor`/`FilteredAngle.run_floor`/`Geometry.run_floors`;
  `decide.period_floor`, `near_episode_floor`, `run_floor_acts`; rule `coorbital_floor_profile`,
  `MMR_COORBITAL_PROFILE_FLOOR`, `MMR_COORBITAL_MIN_TURN_HILL`, `MMR_COORBITAL_TURN_SIDE_WINDOW`; cards g02-1 A, g01-6
  A, g01-8 A, q-3 A): every 1:1 run of >= 2 TPs is read on the orbit-averaged angle (the filter rounds a planet turn
  off: YN107 39/319 deg filtered, 2.0/358.3 averaged); when every turn reflects on a top (planet, l3) its floor is
  0.5 x the loop through its turns (median over <= 9 pairs: a 20-kyr QS run has 5000 turns, 163 s before the cap),
  provided the local law on the run +- one half-cycle has K/K_th > 0; else the tadpole floor (a QS-well episode keeps
  G1q's). The floor may be above the tadpole floor (a cycle faster than half its own loop is no loop of this
  potential; 53 of the 102 reflection runs of the 259 co-orbitals, none rejected). The fast residual's reference is min(tadpole floor, 0.5 x the fastest horseshoe loop turning 3 r_H
  out): measured, T_hs(3 r_H) alone is above the tadpole floor everywhere (Jupiter 235 vs 74 yr), so it would raise
  every 1:1 prominence. The near-episode needs the floor x (1 - CONFIDENCE_THIN_BAND), for every MMR. The cutoff is
  unchanged. `preprocess.profile_period_floor` has the same 1:1 branch for one episode. Moves: see dev/decisions.md.
- **QS run floor, rule `coorbital_qs_run_floor`** (`CoorbitalRunFloor.qs_pass`, `FLOOR_SOURCE_QS_LOOP`,
  `floor_of`; `analyse._run_floor_model` (one model per pass, built before the prominence), `_image_floor_of`,
  `geometry.libration_image(run_floor_of=)`; `decide.period_floor`, `run_floor_acts` (returns the rules that acted);
  ledger `quasi_satellite.QS_RUN_FLOOR`; `MMR_COORBITAL_QS_RUN_FLOOR`): only in the G1q pass (`qs_pass`, set when the
  model is built with a floor well) a run whose turns are all `qs` sites and which the well holds
  (`FloorWell.holds_span` in `read`) gets MMR_COORBITAL_QS_LOOP_FACTOR (0.7) x its own loop (median over its pairs,
  the same K > 0 guard), not below the period the pass filter keeps at MMR_L8_GAIN_FAIL (`qs_gain_floor_yr`, P_c);
  the floor is min(QS floor, that); the libration image reads only that qs_loop floor (`floor_of`: nan for
  profile_loop and any other reading, so image and decision read the same floor) for runs below the fast reference
  (its two filters stay at the reference). 0.7, not the 0.5 of P(0): the loop is the prediction at the run's own
  amplitude (counted runs P/loop 0.84-1.05); with 0.5 synthetic sines and a 3x-force loop at P/loop 0.54-0.65 counted
  (K up to 2.7, inside the force band, so neither K > 0 nor force_check separates them). One-sided only for a fixed
  geometry: the lower image re-cuts the runs (`decide.period_floor`). Why: the low-e QS well softens towards its barrier, P(0) is no lower bound (YORP c046: 11-TP QS
  run of 50.1 yr, loop 48.3 yr, QS floor 55.7 yr; without the image change the pass had 44.8 deg prominence and 2
  TPs). The first pass and G1f (`preprocess._coorbital_profile_floor`) never set `qs_pass`. Mixed qs/planet turns
  (2022 YG, 2025 DQ: a QS run whose last turn is a horseshoe reflection) stay not_reflection: Layer I flags them.
  A rejected pass writes `geo_qs_reject` and its best in-well run `geo_qs_run_*` (`analyse.qs_rejection`, reporting).
  A counted run below the QS floor is faster than 2 P_c (P_c = QS floor / 2), so its gain is < 0.94 and it can be
  `filter_too_slow` (2010 JK1; YORP c046 at G = 0.913 is just above the 0.911 thin limit), as any such libration;
  a re-run at the lower cutoff was not done (a new pass, open in dev/status.md).
- **Pair-loop floor, rule `coorbital_pair_loop_floor`** (`CoorbitalRunFloor._pair_loop_floor`, `FLOOR_SOURCE_PAIR_LOOP`;
  `decide.run_floor_acts`; `MMR_COORBITAL_PAIR_LOOP_FLOOR`; the author 2026-11-14 on 2003 YN107: amin07h + Codex's
  witness): a run that falls back (not_reflection, no_loop) gets MMR_COORBITAL_QS_LOOP_FACTOR x the median loop of
  its reflecting pairs (both turns planet/l3, a planet turn >= MMR_COORBITAL_PAIR_LOOP_MIN_HILL r_H in longitude), capped
  by the tadpole floor (`preprocess.libration_period_floor`), only when the run's local law has K > 0 and a full force
  pass (`force_check` PASS, not thin). Why each part: 0.5 let the skeptic's fast c032-geometry wave (P/loop 0.5) pass;
  the Hill limit is the Hill sphere (1 r_H), not the averaging margin 3 r_H of MMR_COORBITAL_MIN_TURN_HILL: the author
  2026-11-15 and both reviewers read 2022 RD2 c075 (turns 1-2 r_H, |delta a| kept, loops 81 yr against 76 yr
  observed, its own law passing) as a horseshoe episode; fast waves turning at 1-3 r_H stay rejected; the cap stops 2025 XN6's mixed run from getting 200 yr; the witness
  is Codex's (a floor-uncertain run counts only when the planet's force is seen moving it). G1f reads it too
  (`preprocess._coorbital_profile_floor` takes any finite floor). Moves (264 co-orbitals): see dev/decisions.md.
- **1:1 coverage audit** (`coverage_audit.py`, `analyse._coverage_audit`; `MMR_COORBITAL_COVERAGE_AUDIT`,
  `MMR_COORBITAL_AUDIT_*`): after the policy with G1w (`_forced_wave_scale`, the one step after it that can change a status), prograde 1:1 only, flags and aud_* columns, never a
  status. Layer I `floor_contradiction` (flag floor_above_own_loop, no threshold): an accepted below_period_floor run
  whose floor exceeds its loop (median over its pairs; a not_reflection run: its first pair's, kept for cost), or a G1q pass rejected for a floor reason
  (`FLOOR_REJECTIONS`: not keeps_outside, not not_accepted:*) whose stay's loop (>= 2 turns) is below the QS floor. Layer II
  `audit` (flag uncovered_bounded_run): hysteresis turning points of the raw angle averaged over
  MMR_COORBITAL_EDGE_TURN_ORBITS orbits, bounded runs by the centre test, uncovered half-cycles by midpoint against
  the policy's counted episodes and spans, missed stretches inside the window (edge stretches: columns only). The
  noise is MAD of the averaged angle less its own average (the sweep's), not MAD(raw - averaged), which holds the
  orbit's own terms. Layer II flags only a missed stretch whose local law passes `force_check` (not thin; at most
  AUDIT_LAW_STRETCHES_MAX fits): the pairwise centre test alone lets a slow drift (0.5 deg/yr under a 25-yr wave) and
  2016 JA (R^2 0.46) through. Not measured: a step >= half the 3-orbit window, non-finite samples. Both flags are
  `verdict.REVIEW_FLAGS`: review_required at any level, SAVE/PLOT=review (nominal rows only: `clone_store.ROW_FIELDS`
  keeps no flags, a schema change).
- **W28 C6 single legs, leaves G4c / G4h** (`coorbital_geometry.CoorbitalWells.single_legs`, `leg_topology`;
  `geometry.SingleLeg`/`LegTurn`/`coorbital_single_legs`, `HalfLibration`/`half_librations`/`harmonic_half_test`;
  `decide._g4c`, `leg_outcome`, `deciding_leg`, `leg_scatters`, `structural_near_episode`, `_g4h`,
  `deciding_half_libration`, `single_leg_columns`; rules `coorbital_leg`, `coorbital_near_episode`,
  `single_half_libration`; reasons `one_coorbital_leg`, `one_half_libration` (action review); cap `one_coorbital_leg`;
  `MMR_COORBITAL_SINGLE_LEG`, `MMR_COORBITAL_LEG_WINDOW_FACTOR`, `_LEG_CUTOFF_ORBITS`, `_LEG_CUTOFF_FRACTION`,
  `MMR_COORBITAL_TURN_ZONE_MAX`, `MMR_COORBITAL_LEG_FORCE_GATE` (off: q-4 A literally), `MMR_SINGLE_HALF_LIBRATION`,
  `MMR_HALF_LIBRATION_WINDOW_FACTOR`; cards g01-1/4/5/8, g02-4..7, q-4 A, q-5 i): a 1:1 circulation without an episode
  is read on the legs of its 3-orbit averaged angle (C1's measurement): clean + local law (K > 0) + energy + both turns
  reflect → transient (≤ medium); one discrepancy → uncertain; a clean edge leg whose turn reflects → extend; both
  turns kicks → circulation + near_episode; strongest leg wins; legs overlapping an accepted run are never read (C1
  rule 7: re-reading 3-TP episodes demoted 16 transients, XW2 among them). Not 1:1: a 2-TP half-swing between passages
  with its own one-harmonic law (C15's test) → uncertain (42946 43S-6 the only one, at the record end: extend).
  `short_runs(coorbital=True)` also takes over_the_top 2-TP runs whose half-swings cross at most one of 0 and pi (the
  structural near-episode, g01-8 A). Moves (259 co-orbitals): 31 rows, see dev/decisions.md; the rule against the
  author's per-object answers: 17 of 36 differ (W28 review page, d06/d07). Traps: a kick right after a turn
  barely changes |da| (the potential, not the kick, sets the speed there); the force gate moves 6 rows (138175, WZ12,
  JX1, CL1, VH2, TD); 2022 AP1's legs overlap its accepted (below-floor) run, so it stays non_resonant.
- `strength`: two-body = curvature of the directly averaged potential at the occupied centre (`averaged_potential`,
  method `direct_averaging`; only swings inside that well count; an episode accepted in psi is read in its well's
  frame, `well_frame`: psi's own half-cycle shifted by c(t), the descent seeded at c(t), round 9 step 4a, 46598
  10J-3; `plotting/well_snapshots` reads the same frame), or the resonant harmonic in extended precision
  (`direct_harmonic`) when double precision resolves no well; `DIRECT_METHODS` holds these two (a measurement).
  Three-body and 1:1 = `eq_scale`, an order estimate μμe^q used only for median e < `MMR_STRENGTH_E_MAX` (0.3) and no
  crossing of the term's planets; implausible only when the residual ratio / B² of the small-divisor envelope still
  exceeds the implausibility factor (B ≤ n·min(P, P_cyc)/2π since W22, R-DIV; rule 5s, else 5s* uncertain).
  Display only (2026-11-27, the figure's expected libration period of every row): `deepest_well_period` → columns
  `str_P_deep_theory_min/max_kyr`, `str_deep_centre_deg`, `str_deep_reason`: T0_th at the global minimum of ⟨D⟩ at the
  snapshots of the geometry's window, no observed swing read, double precision only (~10 ms; a well needing
  extended precision is a reason, not the ~1 s/snapshot mp harmonic). No decision reads them.
- `stall` (v1.1.0 2026-11-27, the author on 476403 11J-5; `MMR_STALL_SMOOTHING_REV`; `analyse._stall_diagnostic`
  after the policy): a circulating row's longest stall (slower than its mean circulation for >= half a mean
  revolution) and its rate budget, columns `stl_*` (`stl_a_answer`: the share of p varpi_dot's change a answers; 1 a
  libration, 0 kinematic); the Why of a circulation prints it (`verdict_column_why._stall_words`). No decision reads it.
- `centre_track`: the moving minimum c(t) of that potential along the record; a run whose centre moves is tested in
  ψ = σ − c(t) (subtype `moving_centre`, its L4 fitted in ψ; R0's period law in the full well). At a σ turning point
  ψ̇ = −ċ, so R0 carries ċ²/2.
- `subresonances` (`resonance/analysis/mmr/subresonances.py`, W20): members σ ± 2mω with the nodes, nodal members built in one (invariable) frame, the ranked
  table `sub_top` (E, W, N, A/W; by E and W only under `sub_strength_caveat`; `centre_pass_rad` per member in the scan
  window, card g06-8b A).
- **W28 A6a cheap numbers + T7/T8** (`subresonances.cheap_subresonances`, `theory_numbers`, `cheap_list`,
  `cheap_window`, `diagnostic_columns`; `models.SubresonanceCheap` = `MMRAnalysis.subresonance_cheap`; card g06-8a A,
  rules `subresonance_t7`/`subresonance_t8`, `MMR_SUBRESONANCE_CENTRE_MOVE_RATIO`): every first-pass prograde non-1:1
  row gets the theory (two-body: planar shares, Rouché of the catalogue member, |P|/max|P| in the gaps and at the edges
  of accepted episodes, the travel of π − arg P + j_cat β per episode) and the cheap list (planar members only, E′ and
  S1 on the centre of the longest accepted episode, the regimes before the last jump included). T7 (travel >
  ratio × half-amplitude) is a scan trigger; T8 (an accepted run with overlapping bands whose centre shift exceeds
  ratio × half-amplitude, or pending origin_unknown) alone runs `run_subresonances(diagnostic=True)`, whose result
  goes only to `sub_diag_*` (never to `decide`: `analyse._run_subresonances` returns None for it). Cost: 0.3–7 % of a
  record (145480 1 Myr 0.09 of 1.4 s). Moves: none on 12218, 31935, UG22 40 kyr, ND, EH16 (T7 rides on T1/T6 there;
  ND/EH16 diagnostics only). Trap: 12218's gap |P|/max 9e-5; UG22's flattest frames are +5+2 then +6+1 (factors
  8e-9, 2e-10), not +6+1 alone.
- **W28 A6b selection** (`subresonances.evaluate`, `_veto`, `_choose`, `TheoryCentres`, `theory_centres`,
  `episode_windows`, `scan_windows`, `_pick`; `models.SUBRESONANCE_CHOICE_*`, `SubresonanceResult.choice`/
  `episode_arguments`; `decide.composite_regime_detail`; `analyse._episode_arguments`; card g06-8c A, rule
  `subresonance_theory_select`; no new setting): every veto (step 1, E′, L, A, B; E on the window) before the choice,
  so a member B rejects hands it to the next; the choice is the flattest theoretical centre c_j = π − arg P + jβ over
  the window when the measured centre follows (D's RMS ≤ `MMR_SUBRESONANCE_THEORY_RMS_DEG`; the same RMS for every
  planar member), ties within `MMR_SUBRESONANCE_TIE_FRACTION` by W, W alone as the fallback (three-body, crossing,
  no follow; nodal members by W against the theory's winner). One window per accepted episode (its regular stretch,
  its regime's centre); the decisive episode (`status_basis`) gives the row's member, the others only episodes.csv
  `resonant_argument` (when the verdict names one) and, where their window cannot decide, `episode_undecided` (its
  flags cap the row like the decisive window's: 78085 5J-4S-1, whose decisive window passes, keeps
  `subresonance_undetermined` from its first episode, the old single window); no accepted episode → the old
  longest-TP-run window. 'composite': nothing admissible, the theory follows, range(β) >
  `MMR_SUBRESONANCE_CENTRE_MOVE_RATIO` × half-amplitude (the members are told apart) and the two flattest
  theoretical member centres tie within `MMR_SUBRESONANCE_TIE_FRACTION` (equal weights do) → check pass, an own
  libration gets origin_detail composite_multiplet and `resonant_argument` 'composite' (`roles`). The theory is now
  computed in every two-body window (also without a kept member). Measured (184 scanned rows): no status or accepted
  member moved; the theory's flattest = the accepted member on 12218, 27011, 31935, 65366, 67495 (82831 crosses Mars:
  W); 27011's first episode has D RMS 26° (no theory choice there); 12218's second episode (76–100 kyr) names none:
  β moves 63° < the half-amplitude 94°, step 1 keeps no member. Traps: "theory travel > half-amplitude" as the
  composite test flags clean 3J-2/3J-1 librations (1162: 66° over 100 kyr against 51°); "flattest ≥ ½ range(β)" flags
  2003 SL215 8J-3 (61° against 162° for the next): a dominant member is told by its neighbours, not by its own drift.
- Nodal winners accepted (v1.1.0 2026-11-27, `MMR_SUBRESONANCE_NODAL_ACCEPT`; the author on 462672 8J-3): a nodal
  member that wins the scan of a two- or three-body angle is a derived row (`analyse._derived`, its series in the invariable plane) and rule C gives
  the catalogue row its status and resonant_argument (462672 -> resonant via 8J-3-1+0+0-4); test E (the planar
  multiplet's |P|) rejects planar members only. Three-body nodal winners accepted too since round 3c (the author:
  2003 UG22 8M-4S-7 via 8M-4S-7+0+1+0+0+1+1, resonant/certain; a three-body strength is only an order of magnitude). Trap: 462672's acceptance needs P3's lifted episodes as scan windows (without
  them test A is not measured: undetermined). With the switch off: the old `nodal_subresonance_candidate`.
- Item 7, the frame's mu (`context.PRIMARY_MASS_RATIO`, `gm_primary`; set per record by `analyse_mmr` from
  `MMRSeries.primary_mass_ratio`, `data.frames.primary_mass_ratio`): every a <-> n of a Jacobi record uses G (M_sun +
  the planets interior to it); heliocentric records stay bit for bit (ratio 1). The planet's own G m_P stays GM_SUN x mu.
- `owner`: catalogue longitudes when a planet's λ is not saved (confidence ≤ medium); `run_owner` = `search_owner`,
  again on `MMR_OWNER_SHORT_WINDOW_CYCLES` windows when σ has too few 3.5-P windows (W33, flag `owner_short_windows`;
  owner-local settings, the response keeps its windows; 385533 300 kyr, 463, 7343 → certain); stage 3 (2026-11-05,
  `fitted_window_settings`, flag `owner_fitted_windows`): the measured trim `MMR_OWNER_FITTED_EDGE_TRIM` (0.75 P: the
  band-pass edge error reaches its interior level) and two windows fitted to the span, ≥ `MMR_OWNER_FITTED_MIN_CYCLES`
  P (~3.75 P of record; 385458 300 kyr). Stages 1–2 keep the 2 P trim (`MMR_OWNER_BAND_EDGE_TRIM`): trimming less
  everywhere re-split 2001 HW7 150 kyr's owner regimes (cover 1 → 0, non_resonant → transient); `owner_potential`: the owner's
  averaged force predicts ȧ (the potential route); `owner_identity` (route 'identity', W22): a three-body σ needing
  ≥ 10³ × μμe^q follows a two-body φ that librates over its episode with a passing direct strength; not run without
  saved longitudes. A candidate owner is tested by the multiplet law (coherent coefficients), never by a bare frequency
  coincidence.
- `decide`: rule C, an accepted member of the multiplet gives the catalogue row its status (the member of the decisive
  episode's window, A6b); never more than the libration it carries: a catalogue angle covering the record by itself
  (libration or G2u union, `catalogue_covers`) whose member's row does not keeps its own reading (v1.1.0 2026-11-27,
  642537 8J-3 50 kyr: transient -> resonant; the member's own row stays transient, `multiplet_status` resonant).
  Round 9 (the author's 1b): `status` stays the commensurability's answer; `argument_status`/`_confidence`/`_reason`
  are the row's own angle (`analyse._argument_reading`: on a rule-C catalogue row, `verdict.borrowed_from_member`, the
  angle analysed again outermost with `scan_subresonances=False`, policy included, the second analysis dropped; on
  every other row its own status). 462672 8J-3+0-5 reads transient/high on its own (its stretches about a centre that
  turns ~7 times are read in the moving well). The figure's plaque is that own reading, the multiplet line under it
  (`verdict_column_mmr.multiplet_line`).
- `roles` (A3a, W28, cards g04-6, g06-1..3, g05-3): splits the decision's other key (`StatusDecision.owner`) by role
  after the status: `owner` only an owner or driver that covers the deciding episode; an owner F7/P2 refused →
  `neighbours` (blocks of its regimes before/during/after the own episodes, by midpoint); a rule C member →
  `resonant_argument`; kinematic → `cause_term` = the secular part of σ (`-4varpi`); `commensurability`. Changes no
  status; `StatusDecision.owner` keeps the raw key (decision tests read it).

## Rule glossary (`resonance/analysis/mmr/decide.py` unless stated)

- **W31 background forced wave** (`background_wave.py`, the author's three B 2026-11-03, `MMR_FORCED_WAVE_BACKGROUND`,
  `..._REFERENCE_PERIODS`, `..._MIN_REFERENCE_PERIODS`, `..._ENVELOPE_QUANTILE`): every accepted run below 45° of a
  non-1:1 angle is compared with its background at its own period (σ and a band-passed at [P/f, fP], f
  `MMR_OWNER_BAND_FACTOR`; the steadiness is the median R² of a sinusoid in 3-period windows, a drifting phase is no
  unsteadiness); inside within the background's envelope band → forced. Stored on `MMRAnalysis.background_waves`,
  episodes.csv `bw_*`; the policy takes forced runs out of the count and vetoes (`forced_wave`, kinematic_libration,
  detail `forced_wave_background`) when they are all of them and the slow centre passes a revolution (less: the drift
  rule, uncertain; W32). Runs found forced join the reference of the others until none is added (W32: DE61 ep 4).
  Moves: KL9, SR158, TK84, 8306 → non_resonant; 46596 ep 8, DE61 ep 0/2/3/4/5, 67495 ripples, 501710 ep 10 leave the
  count. 2002 BG: its background σ is unsteady; B6b sets its one-cycle ripple aside (identity not measured, W32).
- **W34 stays** (`verdict_text.Episodes.stay_text`, the author's bounds on 2003 TG2 100 kyr): the text names the longest
  rejected centre-moves run as a stay (14.1-25 kyr: a ±2° ripple whose centre moves 65°). A rule that counted a slow
  swing instead of a ripple riding on it (1580) was built and removed the same day: it fired on 1580 only (the
  author, W34 bounds B: perhaps it is not needed at all).
- **W31 floor thin band** (`_eligible_floor`, `analyse.CONVENTION_FLOOR`): the conventional floor
  `MMR_LIBRATION_PERIOD_MIN_YR` is read less `CONFIDENCE_THIN_BAND` in the eligibility and the libration image; a
  measured floor (a co-orbital's tadpole or loop period) as it is (2022 AP1). 2001 WK15 (142.9 yr) → one libration.
- **W31 zone thin band** (`turn_reflects_within_band`): a 1:1 turn that would reflect but for a zone within the thin
  band above `MMR_COORBITAL_TURN_ZONE_MAX` makes the leg LEG_UNCERTAIN, not a scatter (2020 FN3 → uncertain).

- **F6** `forced_wave_episodes`: an accepted run on a lattice line with a failed identity (or a wrong-sign identity)
  is a forced wave, no episode for the status (`Geometry.forced_waves`, edges re-read by `geometry.refresh_edges`); the
  angle word keeps its loops (`forced_wave_word`). Author 2026-10-19.
- **F7 per episode + P2** (A1, W28, cards g04-0..g04-3; `owner.py` `owner_intervals`, `cover_episodes`,
  `induced_split`, `decide.owner_in_episode`): the owner's time is only its measured regimes (no slip bridge); its
  cover ≥ `MMR_OWNER_COVER_MIN` is checked on every accepted episode (`own_episode_covers`), and a librating owner
  must turn Ψ/u less than `MMR_OWNER_PSI_TURNS_PER_CYCLE_MAX` per σ cycle (P2, flag `owner_psi_too_fast`). Covered +
  P2 = induced. All induced → rule 2; none → flag owner_outside_episode, the tree goes on; mixed → a second pass
  with the induced runs out of the geometry (`Geometry.induced_ids`, `analyse._without_episodes`, `_InducedPass`: no
  G1q/G2c again), episodes.csv names the owner on the induced runs. The second capture's test window stays the hull
  of the owner intervals meeting σ's episodes (`capture_spans`, 78085 3.4–81.6 kyr), never owner time. The mixed path
  is not on the benchmark (synthetic test only).
- **Second capture, route F3** (A2, W28, cards g05-6, g05-2; `owner.second_capture`, `slow_x`, `well_selection`,
  `kinematics.secular_forcing_fit`): besides the sweep-and-energy route, the cap `second_capture_unresolved` goes when
  ẍ (x = Ψ/u low-passed at 3 P) follows the harmonics of 2ω or ϖ − g_j t (j = 5..8, mode rates, phase-free) with
  R² ≥ `MMR_OWNER_R2_MIN` and not [1, sin x, cos x] (R² < `MMR_OWNER_CAPTURE_SELF_R2_MAX`); rule
  `second_capture_f3`. Only 78085 5J-4S-1 moves (0.98 vs 0.001); HW7 stays (self 0.63). A secular term is read only
  when `MMR_OWNER_X_MIN_CYCLES` of its cycles fit in the span: a longer one fits any trend (survey 2026-10-31: R² 0.99
  'causes' at 150 kyr on 20-kyr spans before the limit). `own_x_*` (slow x and its cause) and F2's Rayleigh
  lengths (`own_capture_R_*`) are columns only. `secular_forcing_fit` is shared with B10a.
- **Both resonances at once, confirmed** (A2b, W28, card g05-8 B; `owner.joint_outcome`, `x_cycles`,
  `secular_periods`, `secular_offset`; `decide.joint_capture`, `joint_capture_origin`, `_own_read`; rule
  `both_resonances_confirmed`; no new setting): x bounded (sweep < `MMR_OWNER_CAPTURE_SWEEP_DEG`), energy R² and
  self R² ≥ `MMR_OWNER_R2_MIN`, P_x (median full period of its turns at `LIBRATION_CENTRE_TP_PROMINENCE_DEG`) off
  every secular period and harmonic by > `MMR_KIN_PERIOD_TOL`, ≥ `LIBRATION_CENTRE_MIN_ESTIMATES` cycles → `_foreign`
  steps aside, the tree's own reading gets origin joint / joint_capture / owner = the owner's key at the end of
  `decide_status` (only when it claims the libration; `own_dynamics_claimed` counts joint like unknown); one cycle →
  uncertain/baseline_needed, origin joint, rule 2j. Every block must confirm. Measured 2026-11-01 (45 owner rows):
  none confirmed. Traps: a monotonic x passes both R² trivially (single-valued ẋ(x): TW135 1.00/0.99, no turn), so
  the cycles carry the test; a small 2ω-forced sinusoid passes both fits like a pendulum, only the period refuses it;
  independent fast librations near the 3 P cut leak into ẍ (self R² drops: safe direction).
- **The rule in words** (A9, W28, card g05-7; `docs/physics/response.md`, 'Two librations are not two resonances',
  refs NM98 §2 pp. 3030–3031, Gallardo, Coito & Badano 2016 p. 89): membership is the term that moves a. A second
  librating angle, a residual after the owner, a slow centre swing at a secular period (ẍ a function of 2ω, not of x)
  or a ϖ-dominated angle is never by itself a second resonance or a veto; only the confirmed joint outcome says
  'both at once', and an owner never excludes an extra restoring term (hence unresolved caps, not exclusions).
- **K2** `slow_centre_is_kinematic`: episodes that ripple a slow centre following λ + p ϖ while every force law fails
  (every law of `force_laws`, halves and multiplet) → non_resonant/kinematic_drift, graded as a drift. Both are measurements
  only: the force-law halves are nan below `MMR_FORCE_MIN_WINDOWS` windows (`measure_pieces`; one window was copied
  into both halves, which K1's episode route read too), the
  centre correlation over ≥ `MMR_KIN_MIN_POINTS` independent points (T − 2W_c)/W_c, else nan (485 Genua 3J-1S-1,
  2026-11-14: 0.37 points and one window had vetoed a clean episode; 2897 now stops at the windows, same verdict). **K2b**
  `_kinematic_centre_moves`: a kinematic libration whose centre moves > `MMR_KIN_DRIFT_SHIFT_RATIO` × its amplitude
  goes the same way (R-KDRIFT, D10). **G4b** `centre_net_circulates`: net shift ≥ `LIBRATION_CIRCULATION_NET_REV` rev
  is circulation, also K2's word (R-NET, D14).
- **K1e** (A5, W28, card g05-3 B; `kinematics.episode_kinematics`, `decide.kinematic_episode_margin`,
  `physics_margins_of`): on the decisive episode σ and pϖ are low-passed at its response cutoff, cut and detrended;
  `kin_k1_episode` = their correlation, `kin_swing_share`/`kin_lambda_swing_share` the half-range shares. The support
  margin K1e (kinematic_libration only) is full when K1e ≥ `MMR_KIN_CORR_MIN`, B1 < `MMR_KIN_B1_CLEAR` (0.01, a
  convention) and the period offset ≤ `MMR_KIN_PERIOD_TOL`, else not_measured (a part that fails argues for no other
  status); it is a physics margin of a kinematic verdict, so a full one lifts `all_physics_not_measured` (rule
  `kinematic_high`). Moves: 285637, 481085 medium → high; 41588 (B1 0.095) stays. `kin_check_reason`: why the
  slow-angle correlation (K1) has no number (E4 prints it).
- **N8 / baseline** `baseline_period`: the estimate N (`base_extend_to_years`) from the scale that decides
  (`base_period_source`: tp_spacing, arc_slow, two_omega, stall_rate, …); `extend_years`/`next_check`: an
  insufficient_time verdict asks for the next check round_up(max(2T, min(N, 4T))) in `extend_to_years`
  (`MMR_EXTEND_MIN_SPAN_FACTOR`, `MMR_NEXT_CHECK_SPAN_FACTOR`); a budget, not a proof. No physical 1:1 exit estimate.
- **W22 rules**:
  - `promote_union`: a G2u union read as episodic becomes resonant only from a dynamic transient (6u; `union_read`);
    the rule becomes the leaf's + 'u' (`rec_rule` 5d/6u, 5c/6u; the prefix keeps the branch for `_l4`).
  - R-ALIAS-A `short_period_unmeasured`: on a folding step with F direct passing and a's short-period scatter >
    `MMR_SHORT_PERIOD_A_RATIO`, a failed L4/L3 is not_measured for the tree and the level.
  - R-F `_geometry_cap` (5u/6): reasons `geometric_libration`/`geometric_episode` since 2026-10-26 (old files'
    `dynamic_*` with origin unknown before it); `strength_scale_only` ≤ medium when the e^q
    scale passes, `geometry_only` ≤ low otherwise.
  - R-WJ `one_cycle_energy_caps`: 1:1 on one cycle with the witness's energy R² failed → ≤ medium.
  - R-O1-OWNER `owner_librates_before`: O1 n/a where the owner librates over its background.
  - R-C4 `force_law_rejected`: C4 not_measured when no force law explains ȧ.
  - R-FK `kinematic_strength_margin` (F of a kinematic verdict; `kinematic_f_applies`, the text reads it too); R-L3K:
    L3 n/a for kinematic reasons.
  - A failed O1 is uncertain (a real pendulum capture gives O1 ≈ 0.5).
- **W28 B4 O1 narrowed** (`decide.foreign_wave`, `response._onset_wave`/`OnsetWave`, cards g03-4 A = g08-3 A): a ratio
  ≥ `MMR_O1_RATIO_FAIL` fails O1 (cap `onset_failed`) only when the background a-wave is coherent at P (O1c R²), in phase
  with the episode's first 2P and NOT explained by the episode's own law (O1l: K, φ0 fixed, no refit; the 1:1 law via
  `coorbital.law_model`); otherwise thin. Leaf 5o keeps the ratio alone (`onset_ratio_fails`): narrowed it would move
  the VA14 60 kyr and TG2 100 kyr labels. Trap: 17346 (coherent, in phase, own law 0.69 of 0.79) loses the cap, against
  the s-1 control label (in KNOWN_DISAGREEMENTS).
- **W28 B6b ripple on an arc** (`decide.ripple_waves`, `_g6_ripple`, card g08-4 A, rule `ripple_on_arc`,
  `MMR_RIPPLE_ON_ARC`): before G2 an accepted run < 45° whose own identity does not pass (fails or not measured, W32: 2002 BG), on a slow centre that
  turns back 1–2 times within a turn (`unfinished_slow_swing`), goes to `Geometry.forced_waves` (route
  `unconfirmed_ripple`; not F6: `_f6_waves` and the word skip it); G6 counts the TPs outside it, none → G5a/G6 on the
  slow centre. Never a record-covering run or 1:1. Trap: "≥ 1 turn" alone would take 2003 UC22 16M-27 (43-TP 35°
  libration, identity failing through aliasing on 1 yr, 4 turns, author resonant/high). Moves: YG1 20 kyr →
  insufficient_time/arc extend 50 kyr; 2002 BG 1E-10S-1 kinematic_drift → implausible_strength (still non_resonant);
  523683 ripple set aside (B6c finishes it).
- **F6g planetary-inequality ripple** (v1.1.0 2026-11-28, every inequality since 2026-11-29 (the author: for all of them),
  `decide.planet_inequality_waves`, rule `planet_inequality_ripple`, `MMR_PLANET_INEQUALITY_RIPPLE`): after F6 and B6b,
  an accepted run < 45° at the period of any `const.PLANET_NEAR_COMMENSURABILITIES` term
  (`Context.near_commensurability_periods_yr`, within `MMR_KIN_PERIOD_TOL`, the nearest names it; whichever planets
  the angle holds) strong enough to force a wave (`const.PLANET_INEQUALITY_DLAMBDA_ARCSEC` >=
  `MMR_PLANET_INEQUALITY_MIN_ARCSEC`: GI 2808", U-N 1:2 301"; S-U 1:3, J-U 1:7, V-E 8:13 at 1.5-4.5" took 2003 TG2's
  1110-yr episode and 16126's 512-yr one by period coincidence in the ungated try) whose identity does not pass goes to `Geometry.forced_waves` (`ForcedWave.inequality` = the key,
  also the route; it IS an F6 wave: counted in `geo_n_forced_wave_*`, column `geo_forced_wave_route`; words and the
  argument (2J−5S, 8V−13E, ...) in `verdict_vocab.PLANET_INEQUALITIES`). Shared loop with B6b: `_small_unconfirmed`. Not record-covering, not
  1:1. 1036 3M-8J-4 → non_resonant (the author). The planets' own ripple is removed before (`remove_planet_ripple`):
  what remains is the body's forced response, so no amplitude bound is applied.
- **Edge step cut** (`geometry._cut_edge_step`, `_edge_step_pieces`, rule `edge_step_cut`, `LIBRATION_EDGE_STEP_CUT`,
  MMR only, the last cut of `_moving_centre_pieces` after the regime cuts): a short tail (< a measured centre's TPs)
  that leaves the core's band is cut off when it is another regime: two-body with P3, `residence.EdgeBarrier.passage`
  (sigma_f over the outer barrier between the core's boundary TP and the tail's first, the well valid and adiabatic
  there, the tail staying in the new cell; Codex 2026-11-29: no passage = no cut, never a proof of modulation); None
  (well not readable) or no P3 (three-body: 1865) -> the swing ratio `LIBRATION_EDGE_STEP_SWING_RATIO`, geometric
  segmentation. P3's residences are measured BEFORE `_find_episodes` (`geometry._well_residences`; they read no
  episode) and applied after. The tail is always `edge`, even when a lone cycle of it would pass (1865 5E+4M-8: the
  3-TP tail read a cycle of its own).
- **Union gap in the moving well** (`geometry.gap_in_well`, `_gap_joins`, rule `union_gap_in_well`,
  `LIBRATION_UNION_GAP_IN_WELL`, v1.1.0 2026-11-28): a G2u gap that fails the band test in sigma joins when the P3
  residences show no barrier crossing (valid or merged) between the facing TPs, the well valid at every node there, and
  `span_ranges_in_well` of the gap < 2pi. Needs `Geometry.well_residences` (catalogue two-body row, P3 on). 315180
  11J-5 → resonant (author: one libration). Since round 9 step 4a it fires on no benchmark or run-3 row: 315180's gap
  holds type-B revolutions of psi and is lifted (its per-record test reads the gap in the well or a lift, the author 2026-12-01).
- **P2 on one unfinished arc** (`policy._outside_well_arc`, `_slow_swing_baseline`, `MMR_OUTSIDE_WELL_ARC`): an
  uncertain row with flag outside_well whose window is one `unfinished_arc` and whose slow swing holds G5w (the tree
  measures it: `analyse._slow_swing_arc` -> `MMRAnalysis.slow_swing_arc_baseline`, None without G5w; without it a
  longer record decides nothing: the synthetic libration about the potential's top, `test_w9_strength`, keeps its
  word) gets insufficient_time; the baseline is the tree's arc reading with G5w's cycles (the policy computes nothing),
  which fires
  slow_swing_in_well on the geometry AND the verdict: the policy runs after `rules_fired` was copied). 523683 2U-9 100
  kyr: the 3.68-kyr ripple at 62-72 kyr passes the identity (any forced a-wave does), so B6b does not take it.
- **Well exit before a jump** (`analyse.well_exit_columns`, columns `geo_well_exit_*`, display only): the caveat of
  `last_regime_after_jump` names where a leaves the last pre-jump episode's well (`verdict_vocab.WELL_EXIT_CAVEAT`).
- **W28 B6c G5w slow swing in the well** (`slow_swing.py`, `decide._g5w`, `baseline_cycles`; cards g07-5/g07-6 A,
  rule `slow_swing_in_well`, `MMR_SLOW_SWING_IN_WELL`, `MMR_EXTEND_SLOW_CYCLES`): two interior turns of the slow
  centre within a turn, the slow identity passing and the half-swing's a swing and period 2 (t2 − t1) within
  √`MMR_STRENGTH_CHECK_RATIO` of the directly averaged pendulum at its amplitude (T0_th F(A), 2 ω0 sin(A/2)/|c|) →
  insufficient_time/arc, after G5a (instead of drift) and before the ripple/few_cycles G6; the extension asks for 3
  slow periods. Unmeasured (three-body, 1:1, one turn) changes nothing: 101703/142694 stay drift. Moves: 523683
  extend 400 kyr; 385458 9N-17 100 kyr few_cycles 200 kyr → arc 300 kyr. G2c is not tried after G5w
  (`decide.slow_swing_decided`, 2026-11-28): on 385458's Jacobi record the fine scale has no ripple, G2c read the two
  slow turns as 1.78 cycles (resonant/low).
- **G1w forced-wave scale** (v1.1.0, 2026-11-21; `analyse._forced_wave_scale`, rule `forced_wave_scale`,
  `MMR_FORCED_WAVE_SCALE`; the author: of two scales the one consistent with the theoretical strength): in the
  OUTERMOST `analyse_mmr`, after the policy, when the policy's veto is `forced_wave` on a two-body non-1:1 angle, the
  angle is analysed again (outer call, policy included, the rule off, no G2c/G1q/G1f) at T0_th/√ratio /
  `FILTER_MIN_LIBRATION_CUTOFFS` (T0_th = the record's `strength.period_theory_yr`); kept only when resonant or
  transient, no veto, F passes by direct averaging. The trigger is the measured veto, never T_obs < T0 (rejected).
  Moves only 523616 5M-4 (non_resonant/medium → transient/high, episodes 1.1-8.4 and 9.7-10.4 kyr at 711 yr); the four
  forced-wave rows of the benchmark are three-body. The level depends on the cutoff (400-620 yr: low, L4 fails): the
  cutoff comes from the theory, never tuned.
- **W28 B5 G1f sub-floor pass** (`analyse._subfloor_pass`, `subfloor_eligible`, `subfloor_conditions`; card g08-2 B,
  rule `subfloor_pass`, `MMR_SUBFLOOR_PASS`): the 150-yr floor stays; a two-body non-1:1 angle without a libration
  (after G1q, before G2c, first pass only) is analysed again at max(T0_th/√`MMR_STRENGTH_CHECK_RATIO`, 2 dt ×
  `FILTER_MIN_LIBRATION_CUTOFFS`), kept only when its decisive cycle is below the floor, F passes by direct averaging,
  the theoretical centre lies inside every observed swing (offset_max ≤ smallest half-amplitude) and L4 passes.
  T0_th comes from `preprocess.profile_period_floor` (the shared hook; the 1:1 branch is C3's, below; three-body None):
  `strength.theory_period` on `strength.record_swings` (σ at P_c/2 cut in snapshot parts) — the at-floor strength
  has no episode to read (VC2: no_required_strength), so the theory is taken without one. The cap
  `short_period_aliased` and its fold-free step keep the angle's own floor (`SubfloorPass.own_floor_yr`). A binding
  realisable bound gives P_c = 2 dt: no pass. Moves: 2001 VC2 16E-17 → resonant/libration/medium; of 230 non-libration
  two-body rows only 1627 11E-28, VC2, WK15, XA were eligible (WK15, XA stay A7's: their passes find no cycle below the
  floor).
- **W28 B8 direct averaged-force law** (`response.direct_force_law`, `period_large`, `judge_direct`,
  `with_direct_force`; `strength.at_large_period`; `decide.taken_direct_law`, `theory_only_caps`; card g07-2 A, rule
  `direct_force_law`, `MMR_DIRECT_FORCE_*`): after the strength, where the harmonic L4 fails or is thin on a two-body,
  non-1:1 angle with a direct strength (direct_harmonic: not measured), not on a record whose step folds short periods
  into a (R-ALIAS-A's predicate), the term's Lagrange a_dot (real planet mass, each window's elements,
  `owner_potential.derivative_profile`) and the observed a_dot are low-passed alike at 0.35 P_large and fitted with one
  scale per window; taken with two disjoint windows, a null, R² ≥ `MMR_FORCE_R2_FAIL`, every s in [1/√r, √r], R² −
  null ≥ `MMR_FORCE_NULL_GAIN`. Lifts L4 (episodes, before-jump pool, record), never lowers it; cap
  `force_law_theory_only` (≤ medium); F reads mu_eff of the large turns. P_large: the period of the turns of σ at
  0.35 P whose TP count survives the doubled cutoff (else the doubled cutoff's period is tried). Moves: 59358 8N-13 →
  transient/medium (R² 0.75, s 1.14–1.29, F 5.9 → 1.6); 2004 PY27 2E-7 L4 lifted, level unchanged. Trap: GQ107
  40M-57's E01 passes (R² 0.70/0.78, s 0.73) on two overlapping windows only: the disjoint-window guard keeps it
  uncertain (the author's label); a longer E01 would pass.
- **W28 B8b line shares** (`forced_lines.line_share`, `response.line_share_on`/`with_line_share`, card g07-3; columns
  `rsp_line_*` only): on the decisive window (`analyse.decisive_window`), ȧ at the base response cutoff is fitted with
  sin/cos of every S1 line in [0.5 cutoff, T] at once (lines closer than 1/T are one regressor, all named; each
  frequency refined within ±0.5/T: the body's n on the episode and the lines' secular terms are known only to that),
  plus P_orb and the residual's strongest peak (`P_lib` or `unidentified`). Lines at the measured n of the window, not
  n_c. Only the libration's fundamental is named, never P/h (dense on a short episode: GQ107 107 yr ≈ P/11). GQ107
  E01: 7M-10 = 57 P_M, share 0.93; 59358: 3N-5 + 5N-8 = 13 P_N, 0.44 (lattice 0.83). Text: E19a.
- **W28 B9 length-limited extend and leaf 5x** (`decide.length_limited_extension`, `EXTEND_LEAVES`,
  `force_windows_short`, `last_episode_at_end`, `force_window_extension`, `cycles_extension`; `analyse._length_limited_action`;
  cards g08-5 B, g08-6 A, g06-6 A, g06-7 A; rules `extend_length_limited`, `eq_scale_not_objection`): an uncertain row
  left at review whose leaf 5e/5g/5x is decided while L4 has < `MMR_FORCE_MIN_WINDOWS` windows, or 5n, gets extend when
  the last librating episode reaches the record end: A-FW = round_up(t_start + `MMR_EXTEND_FORCE_WINDOWS` × 3.5 P) of
  that episode, 5n the N8 next check of its missing TPs (its decisive episode must be that last one); an L4 missing
  only for a swing < 45° keeps review. Leaf 5x (before 5n/5u): a failed eq_scale is no objection (5o keeps O1 and
  the direct F). Moves (action only): TX9 ×2 30 kyr, ND 60 kyr, EH16 60 kyr, 79653 200 kyr (5o → 5x), VA14 20 kyr
  40 kyr, 23240 200 kyr, 385533 400 kyr. Trap: the kinematic point count is no cause (the slow-angle test does not
  judge a librating angle).
- **W28 C14 the record's edges** (`decide.record_edges`, `RecordEdges`, `edge_sources`, `edge_stretch_holds`;
  `geometry.EdgeStretch`/`edge_stretches`; `analyse` after `full_support_caps`; card g01-7 A, rule `end_arc_extend`,
  `MMR_RECORD_EDGE_STRETCH`, `MMR_END_ARC_SLOWDOWN_FACTOR` (2, convention), `MMR_END_ARC_MIN_FLOOR_PERIODS` (1, read
  as 2D ≥ floor)): an end slowdown after circulation (D > 2 × the pass's longest revolution, no centre turn, no
  librating episode in it) → final_regime arc/stall, flag `extend_time` forward, cap `record_ends_unresolved` (≤
  medium) only on non_resonant/circulation; a start slowdown, one edge reflection, a G4c LEG_EXTEND edge leg and a G4h
  edge half-libration → the flag only (`Verdict.extend_direction` forward/backward/both, `extend_to_years` =
  round_up(2T) unless action extend). No status or level from the flag alone (scratch ledger). Both conventions are
  read with the thin band (`Ledger.compare_setting_within_band`, round 9, the author's 5a): 733736 1M-3+0+2 (FAIR run
  3, 1.993 against 2) holds; the cap's stretch is written again on the row's ledger. The minimal policy reads the cap
  (`policy._end_arc`): the arc a candidate span 'arc' (non_resonant at most medium) and extend clause A5 (A1/A2/A5 =
  C14's leg/half/slowdown); before round 9 the cap was a flag nothing read (729890 9J-4 held, high, no action).
  Benchmark: no row has the cap. Traps: the last revolution as
  the reference made 2017 XF62 20 kyr (certain) a slowdown at 1.005 ×; the factor 1 is the bound of a steady
  circulation only.
- **W28 B7 G2c scale ladder** (`analyse._at_ladder_scale`, `_libration_period`, `_slow_scale_cap`;
  `geometry.slow_scale_rung`, `fast_period_yr`, `slow_extrema_shift`, `ladder_cutoffs`; card g07-4 A, rule
  `scale_ladder`, `MMR_SCALE_LADDER`, `MMR_SCALE_TP_TIME_TOL`): after G2c (and its retry at P / 2, which now reads the
  phase-return period when P_cyc is nan) found a slow libration whose W_c window holds fewer than
  `LIBRATION_CENTRE_MIN_ESTIMATES` slow periods, rungs W_top × f down to max(P_c, `LIBRATION_CENTRE_CYCLES` × P_fast)
  (P_fast = shortest full period of the fine TPs) are walked while their TPs at p_c match W_c and the rung above (count,
  kind, shift ≤ tol × P_slow); the last that holds is analysed when it shows more slow extrema than W_c, kept for a
  libration; L4 and R0 both not_measured there → cap `slow_scale_provisional` (≤ medium, action spot_check). Columns
  `geo_scale_ladder_*`; `geo_centre_scale_cutoff_yr` is the rung. Moves: 385533 7N-12 uncertain 5n → resonant/medium
  (W_c 22.7 → 7.95 kyr, 2 → 4 extrema, F direct T0_th 33.9–36.8 kyr). Without the window trigger 136108 (13.9 → 6.9 kyr)
  and TX9 (episode end 17.5 → 18.9 kyr) would move, verdicts equal; 182223's rung (5.98 kyr) decides no libration. A
  shift on a count-matched rung was never above 0.022 P on the 21 G2c rows: the count is what separates.
- **W28 B10a slow scale + K3s** (`kinematics.SlowTrack`, `measure_slow_scale`, `centre_scale_track`,
  `centre_track_slow`, `slower_than`, `predicted_swing_rad`; `analyse._slow_scale` (G2c's centre-scale geometries
  collected by `seen` in `_decide_at_scale`, before the covering filter); `decide.secular_cycle_kinematic`; models
  `SlowScale`; cards g08-7 A, g08-8 A, g05-2 A; rules `slow_scale`, `secular_cycle_kinematic`;
  `MMR_SLOW_SCALE_REPORT`, `MMR_SECULAR_CYCLE_KINEMATIC`): the slower libration of the centre is stored at its own
  scale: G2c's accepted runs at W_c (covering or not; episodes.csv scale='slow', `episode_rows(include_slow=True)`
  only: every reader of the main scale gets the default) slower than libration_centre_cycles × the main libration,
  else ≥ 3 interior turns of c(t) of a librating angle. Columns `slow_*`: closed cycles, period (nan below
  LIBRATION_CENTRE_MIN_ESTIMATES), identity on that scale, B1 in its band, nearest secular period (fundamental
  only; among matching g − g_j the one ċ follows best), origin (kinematic / dynamic_candidate / unresolved) and
  cause with a level (identified: period match + (ċ R² ≥ MMR_OWNER_R2_MIN or kin_centre_corr_rate ≥
  MMR_KIN_CORR_MIN); possible: one; unknown); an owner row takes A2's own_x cause first. Description only, but
  K3s: non_resonant/circulation (origin none, not 1:1) + secular offset ≤ MMR_KIN_PERIOD_TOL + slow identity fails
  + centre max monotone pass ≤ 1 + LIBRATION_SLIP_TOLERANCE → kinematic_libration/secular_cycle (`rec_rule` K3s),
  graded as the circulation (`_origin_margins` adds no K1/K1e/B5, no K1e physics). Moves: 37087 ×2 circulation →
  kinematic_libration, medium kept. Traps: without the slip test 285637 2 Myr (4.7 rev passes, author circulation/
  high) took K3s and lost the cap exemption (→ medium); a centre-scale run of a librating angle at its own period is
  that libration again (6489 3J-1, W_c 182 yr). 153 3J-2 (resonant/high) has a kinematic slow scale (g − g5,
  identified): reported, never demoted.
- **G2c guard** (`analyse._held_centre_scale`, `_centre_scale_guard`, `_HeldCentreScale`, `_displaced_columns`;
  `decide.OBJECTION_LEAVES`, `objection_leaf`, `centre_scale_displaced`; rule `centre_scale_displaced`,
  `LIBRATION_CENTRE_SCALE_OBJECTION_GUARD`; the author 2026-11-20 on 709123 2J-1): a G2c analysis whose tree left the
  origin unknown on an objection leaf (5a, 5a*, 5b, 5e, 5f, 5g, 5o; the same set the policy reads as a measured
  objection) is held, not returned; the fine pass decides, and its verdict stays when its origin is dynamic: G2c's
  slow runs (`seen`) become the slow scale, the held reading goes to `geo_cs_displaced_*` and the ledger. Otherwise the
  held analysis is returned unchanged and the G2a cuts the fine pass made after the hold are dropped (`_return_held`).
  A G1q/G1f pass (no W_c) and a coarse origin dynamic/kinematic or a 5n/5x/5u leaf keep G2c's precedence. The A1
  second pass gets the held analysis through `_InducedPass.held` (its `seen` is empty: the slow scale there falls
  back to c(t)). Memory: the held analysis keeps its arrays until the fine pass decides (objection-coarse rows only:
  EH16 ×2, TX9 ×2 on the benchmark). Moves: 709123 resonant/low → resonant/high (P_cyc 458 yr, slow 3.26 kyr g − g5);
  the 22 G2c rows unchanged. Trap: the benchmark record needs the planets the run saved (`extract_existing.py
  --all-planets`): with Jupiter alone the owner search sees no 5S-1 candidate, W is full and the level is certain.
- **near_separatrix, cause fix** (the author 2026-11-20, answer 3: yes, through the cause; design
  `docs/physics/geometry.md` near the separatrix and the separatrix zone). Zone: `zone.external_cutoff_yr`
  (LIBRATION_CENTRE_CYCLES x P_own, `record_period`) passed to `best_members` and `eccentricity_modulation` (both
  default to the old reading without a period): e of a circulation is low-passed there (its oscillation held within
  a cutoff of the edges); the members' offset too, and a planet counts when identified (superseded rules: next
  bullet); a record unresolved at that cutoff gives `Modulation.external_unresolved` (e = its mean: zone [1, 1], flag
  zone_external_unresolved, never zone None: 523899 would drop). That rule is the ZONE's only (`zone.modulations`:
  the zone's modulation and the frames'): `candidate_frames` (and `episode_r0`) get the members' own fit at P_c
  (`best_members` without a period) whenever it passes mmr_force_multi_gain, else the zone's modulation; the zone,
  its flags and the sep_modulation_* columns read the zone's. Pattern B (`geometry.pattern_b`, also the x2 guard's
  `preprocess` call, both with V_E): per turn, at the top + `r_pend(h) - r_min > LIBRATION_STALL_RATE_TOL`
  (`rotating_branch_rate`, V_E's own branch for several harmonics) + `h_top <= h_hi + z sigma_h`
  (`top_passages`, next bullet); G3 reads `counted_fraction` (ledger line, column `geo_stall_counted_fraction`). The x2
  guard compares `stall` only on a record without librating episodes (`decide.librating_episodes` empty, as G3;
  `filter_sensitivity(compare_stall=)`, else not_checked): pattern B is a no-episode reading. Moves: 564160 3N-4
  100 kyr near_separatrix → non_resonant/certain, 145480 1N-4 1 Myr non_resonant → near_separatrix/medium (both
  confirmed by the author 2026-11-20, labels); the 2J-1 pilot (731025, 761750, 832620, 881181) → circulation; 523899 stays (reversing turns). Traps: the variant measured
  first had no edge hold (the own line came back within a cutoff of each edge); applied to the frames too, the
  one-turn rule and the low-pass removed the members' frame in which R0 passed (10 rows: UG22 10E-17 and 5M-9S-4,
  117306 11M-20, 10123, 115978, 433 0.5-yr step, 17886, 48017, 285637), and 17886 36M-61 went medium → low; comparing
  `stall` on episodic rows flipped it on turns that reverse inside a libration (17445 5J-2S-2: x2 0.92, x1 0.58 →
  filter_sensitive, tree level high → medium). The free cosine pendulum above the separatrix is a circulation
  ('Btoptol'; 'Bor' would keep it: open question).
- **near_separatrix, Codex review of 84af9cd** (F1-F5, `tmp/fair-borderline/codex-review-84af9cd/REVIEW.md`): the top
  passage is measured on the turn's samples (`geometry.top_passages`: h at the slowest sample in V_E and the frame of
  the energies; a reversal at the top read at its turning point, V/depth <= 1, column `geo_stall_reversed_fraction`);
  the turn is found and placed on sigma, the frame enters the energy only (a phase converted into a moving-well frame
  is noise: 12218 stall_phase_R 0.99 -> 0.28). Members for the zone when identified (`zone.members_held_out_gain`:
  in-sample gain and the gain on alternate blocks of the offset's cutoff, both >= mmr_force_multi_gain; flag
  zone_members_unresolved when only in sample), not by how far the offset sweeps. Trap: time halves make a multiplet
  of many members extrapolate W over half of beta's circle (31935 9M-16: -1772 by halves, 0.66 by blocks; 17886
  36M-61: -2495 by blocks too, unresolved). e^q: one trend fit inside the edge-free window gives dK/K and Omega^2, the
  oscillation (not e) is held at the edges (`modulation_from_eccentricity(fit_mask=, hold=)`); the resolution check
  reads the effective window max(external, W_c) on every branch, q != 0 only.
- **W28 q-2 b** `full_support_caps`: an own-dynamics resonant/transient/near_separatrix verdict is high only when one of
  `FULL_SUPPORT_MARGINS` (L4 incl. the 1:1 law, R0, F direct) is full, else cap `no_full_physics_support` (≤ medium;
  `MMR_HIGH_NEEDS_FULL_SUPPORT`); skipped when all physics is not_measured (that cap already says so).
- **W23 S2** `TreeView` (`tree_view`, built once after `union_read`: the angle, rule R's response and the regime's
  energy as the tree read them; margins, checks, caps, baseline and the confidence's word read it);
  `StatusDecision.withdrawn` (margin id → `Withdrawal`: the checks the filter guard and R-ALIAS-A made not_measured for
  the tree; `margins_as_tree_read` feeds the level, `withdrawn_checks` the two columns); `librating_episodes`,
  `librating_union`, `near_episode_tp` once per geometry and settings (`Geometry.derived`, emptied by `forget_derived`
  where the runs or their edges change); the 1:1 R0 is a copy from the deciding response
  (`response.with_coorbital_potential`, no in-place mutation).
- **CS12** (`resonance/analysis/mmr/response.py`, W23) `harmonic_law`: when L4 fails or passes thin (never 1:1, never in a null test),
  ȧ = Σ_{k≤N}(A_k sin kψ + B_k cos kψ) + C in the single law's windows; N grows while R² (smaller half median) gains
  ≥ `MMR_FORCE_MULTI_GAIN`, up to `MMR_FORCE_HARMONICS_MAX`; taken only with N ≥ 2 after coherence, shifted null and
  independent halves (`independent_halves_r2`, nan when a direction is unmeasured); lifts L4, never lowers it; K2's
  `force_laws` and the L4 margin read it; columns `rsp_force_harm_*` (2001 ND13 1V-3 → transient).
- **G2c rule (a)** (`resonance/analysis/mmr/analyse.py`, W23) `_decide_at_scale`: the centre-scale rerun takes its turning points at the
  centre-turn prominence p_c that qualified the scale (`LIBRATION_CENTRE_SCALE_TP_AT_CENTRE`; children inherit W_c and
  the raised floor); `_union_guard`/`_rejected_columns`: the G2c analysis the union guard rejected is kept in
  `geo_cs_rej_*`, `geo_union_word_centre_scale` = 1 only when the word was rewritten (2003 TX9: one episode
  2.21–17.49 kyr, uncertain by 5e). Fragile: the reading holds for p_c 8–15° (W_c 1.11 kyr); at 7° or 16° TX9's W_c
  changes and the precheck finds no covering episode (strict xfail; the author 2026-12-01: resonant over the whole
  record, perhaps two episodes, a large-amplitude start and a small-amplitude rest; a fix only if simple: deferred).
- **`far_circulation`**: a non_resonant circulation ≥ `MMR_FAR_FROM_RES_FACTOR` a-scales from a* is not graded on the
  10° step rule: it can reach certain.
- **`short_period_caps`** (`analyse.py`): the cap `short_period_aliased` stays on every record whose step folds short
  periods (dt ≥ min(P)/2, or a harmonic up to `MMR_SHORT_PERIOD_HARMONICS` folded slower than the period floor; one
  predicate `sampling.short_period_trigger`), except a geometric circulation without forced-wave runs
  (`MMR_SHORT_PERIOD_CAP_CIRCULATION` off, author 2026-10-23); the record never lifts it
  (`MMR_SHORT_PERIOD_CAP_RATIO` = 0, W20 round D); the scatter of a against the libration's a swing warns
  (`a_short_period_scatter`) and gates R-ALIAS-A (`decide.short_period_unmeasured`); `smp_fold_free_step_yr` is the
  record's own step that folds nothing (`sampling.fold_free_step`), and when the cap holds the level down
  (`confidence.cap_binds`) the action is `resample` at it (W21 A; no status or confidence changes).
- **Filter guard Q9** (`resonance/analysis/mmr/preprocess.py` `filter_sensitivity`): the ×2 filter guard compares the decisive episode with
  its counterpart at 2 P_c (largest time overlap; none = not reproduced), else the whole interval; it runs before the
  tree: a passed R0 it withdraws is not_measured for the tree (`decide.energy_for_tree`, `flt_withdrawn_before_tree`),
  a failed one stays an objection (W21 Q9). The ×2 check uses the ×1 threshold profile.
- **G2a guard** (`analyse._action_step_guard`): see `../CLAUDE.md`.

## Physics anchors

- The a↔σ identity makes "σ and a share a period" automatic; V_E ≈ V_F is necessary, not sufficient; the period law
  (R0) separates real pendulums (T_obs/T_pend ≈ 1) from kinematic swings (0.61).
- W34 R0 per episode (`zone.episode_r0`, `SEPARATRIX_R0_EPISODES`; Codex + Claude review of 79653): a record-pooled
  R0 not measured is read in each accepted episode with >= 2 disjoint cycles, lift-only; the x2 guard keeps it when it
  compared another episode (`decide.r0_beside_guard`). L4 still needs 2 windows of 3.5 P (a short route was proposed,
  not adopted). A missing half of the L4 windows is no half (`a_response_check`, `lower_half_median`).
- R0 V_F period law (author D10 A, 2026-11-04; measured by Codex on W34a: 0 of 104 passes lost, medians 0.94-1.14):
  corr(V_E, V_F) is blind to a positive factor, so a passing correlation route must also have the median
  T_obs/T_pred(V_F) of the counted windows within `SEPARATRIX_PERIOD_TOL` (`zone.vf_cycle_law`: the energy recomputed
  in V_F from the observed angle and rate, topology-matched; `vf_period_law`, `r0_with_a`; switch
  `SEPARATRIX_VF_PERIOD_LAW`; columns `sep_VF_period_law_med`/`_n`). Not on the 1:1 energy integral
  (`zone.coorbital_law_replaces`), not on R0σ. A failure or not_measured is never read again (only a pass).
- Zone flags follow the surviving reading (`decide.zone_withdrawn`, `surviving_zone_flags`): with Z (else L2) emptied by
  the ×2 guard or filter_too_slow, or no regime energy (G1e), episodes_in_separatrix_zone (flag and cap) and
  libration_in_separatrix_zone go; zone_not_measured stays. Flags only; the W28 v2 level of 2022 YG moved medium → high.
- Below a 45° half-amplitude, L4 and R0 with a are not_measured (sin σ ≈ σ: indistinguishable from the identity).
  R0 with a applies it per window too (W28 B3, g08-1; `zone.window_eligible`: a window counts with a half-swing ≥ 45°
  or a turn) and compares V_E and V_F on the visited arc (`zone._window_correlation`, `SEPARATRIX_VEVF_ARC`); rules
  `r0_windows`/`potential_on_arc` fire when either part changes the check (`zone.r0_with_a`, carried by
  `EnergyAnalysis.rules_fired`, merged via `zone.energy_rules`; none when the 1:1 law replaced R0). Moves: 137295
  1N-2 → resonant/high, 2004 BG41 → resonant/medium; TX9 (σ-only period law) and 82831 unchanged.
- Three-body strength is known only to a coefficient of 1–100; a computed three-body strength does not exist yet
  (2348 4J-2S-1 is medium only for that reason; see `dev/status.md`).
- Kinematic traps: 285637 (−4ϖ beating at the 2ω cycle, B1 6·10⁻⁵: a carries almost nothing; 481085 7E-10M-6 is
  the +9ϖ pair, B1 3.2·10⁻³), 37087 3J+8S-3 (secular cycle, K3s on the slow scale), 101703 41J-14 (driven by
  3J-1), a member with (e_E/e)^7 ≈ 6e-11.
- Alias validation reads the λ part of the angle; ghosts at n_res + 2πm/(kΔt).

## Traps

- Never certify an alias from the turn count the predictive unwrap inserted.
- `min(finite, nan)` passes a one-sided check; one window copied into an empty half is not two halves.
- The saved 1:1 `angle_raw` of the benchmark is λ_planet − λ; signs go through `angle_sign`.
- Do not lift caps by counts or by coefficients learned from benchmark siblings.
- Confirm `settings_hash` before reading a benchmark run.
- Co-orbital retabulation tolerances (e 0.005, i 0.5°) and the coorbital table limits are measured; do not loosen
  them for speed.
- Open bugs (W28 Codex review, not fixed until the author discusses them): `geometry.half_librations` takes a
  half-libration with no neighbour on one side as cut by the record edge without counting σ_f's turns to the window
  edge, so G4h asks 42946 43S-6 for a futile extend (8.1 turns follow; ≥ 1 turn should read as a passage, S1); the
  fixed `MMR_COORBITAL_EDGE_TURN_MIN_DEG` = 20° rejects 2007 VU6's 18.8° edge turn that closes its last cycle (S7, E67).
- Per-row cost: a geometry step that scans the record per revolution is O(N·revs) on high-order angles
  (C14 `edge_stretch` took 100–206 s on 8 rows until it used `searchsorted`); time the slowest mmr2 rows after a change.
