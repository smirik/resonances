# Decisions (index by topic)

An English map of the maintainer's decision log (kept outside git; cited as "DECISIONS <date>") and of the decisions recorded in
the wave reports. Each line: date, the decision, why. "Superseded" marks an entry a later one replaced; the log keeps
both. "(author)" means the author decided; "(measured)" means the decision followed a measurement he accepted.
The exact current behavior is in the code and in `docs/physics/`; the rule IDs are indexed in `docs/libration-analysis.md` and are explained in
`resonances/resonance/analysis/mmr/CLAUDE.md`.

## Status model

- **Oct 13 (author).** `status` ∈ resonant, transient, near_separatrix, non_resonant, uncertain, invalid. `invalid`
  replaces `chaotic`: classification impossible with these parameters (alias, unphysical orbit, undefined phase), the
  cause in `reason`. transient = a resonant object, if only for a while; near_separatrix = not a resonance but
  resembling one, a status of its own.
- **Oct 13 (author).** Separate columns: `angle_status` (geometry only), `confidence` (certain / high / medium / low;
  empty for uncertain/invalid), `checks` per resonance type (pass / fail / not_measured / not_applicable), `reason`,
  `action` (none, spot_check, review, extend, resample). `not_measured` is never `fail`. `slow_circulation` dropped:
  ≥ 1 turn is circulation, < 1 is insufficient_time.
- **Oct 13 (author).** Everything can be recomputed from the saved CSV/JSON without integrating (classification and
  figures). Integer statuses are gone; `status_code` is a comparison column only.
- **Oct 13 (author).** Kinematic libration (the angle bounded by geometry, ϖ̇ or a forced oscillation of a, without
  dynamics) is the same for every type: angle libration, `non_resonant`, `kinematic_libration`; ZLK −2 belongs here.
  A drift with a proven kinematic mechanism → non_resonant; without one → uncertain + extend.
- **Oct 13 (author).** A long libration whose three turning points do not fit the record → uncertain + extend. ZLK
  gate unavailable → uncertain (−9), `gate_unavailable`.
- **Oct 15 (author).** Origin of a libration is its own column `libration_origin` (dynamic, induced, subresonance,
  kinematic, unknown) with `owner` and `origin_detail`. A subresonance member found in a multiplet gets its own
  summary row and figure.
- **Oct 15 evening (author, after an independent review).** Status by observed behavior: accepted libration episodes
  → transient/resonant; near_separatrix only without episodes, with a responding a and energy at the separatrix. The
  separatrix physics is columns and flags and does not change the status (52356 → transient/medium plus a flag).
- **Oct 16 (author).** angle_status describes the whole record: accepted episodes followed by another regime, or a
  capture after circulation, make the angle word episodic; the ending regime goes into `final_regime`. Supersedes
  "82831 angle_status = circulation" of Oct 15.
- **Oct 17 (author).** angle_status `transient` renamed `episodic` (the angle word no longer equals the status word);
  the package no longer reads old files (v1.0); the benchmark tools do (`bench_io.read_summary`).
- **Oct 26 (author, W24 Q3).** Leaf 5u/6 (no force measured, origin unknown) writes `geometric_libration` /
  `geometric_episode` instead of `dynamic_*`; rows with a measured force keep `dynamic_*`. Old files: `dynamic_*`
  with origin unknown is read as `geometric_*` by the benchmark tools only (`bench_io.read_summary`).

## Geometry and episodes

- **Oct 13 (author).** An episode needs ≥ 3 turning points (not 4). "Libration over the whole interval" means the
  episode starts within one libration period of the start and ends within one of the end (not "90 %").
- **Oct 15 (author).** transient and near_separatrix are separated by physics (energy relative to the separatrix,
  regime change), never by a turning-point count. Every convention is a setting with its physical meaning documented.
- **Oct 15 (author).** A visible exit in the last period: libration, ≤ medium, flag `exit_suspected`. An arc > 2π is
  not part of a libration. a's response at amplitude < 45° is not_measured.
- **Oct 16 (W9).** Each regime between jumps of a is measured on its own samples; a capture after a jump (G1l) is
  transient with `final_regime` libration.
- **Oct 17 (author).** A closed cycle is mandatory for an episode (1864 3E-5S-5 is non_resonant). The scales of L4
  and R0 are physical, not tied to P_c.
- **Oct 18 (W18).** Moving center: a run rejected for center motion is tested in ψ = σ − c(t) (c the occupied minimum
  of the averaged potential); L4 in ψ, R0 in the full well. `separatrix_chaos` renamed
  `episodes_in_separatrix_zone` (the model zone does not measure chaos).
- **Oct 19 (author, q5).** A cycle closed only by phase return (2 TP) caps the level at medium (`one_return_cycle`).
- **Oct 20 (W20).** Edge rule E1 (variant a): an exit/entry is observed when the orbit-averaged raw angle runs ≥ 1 turn
  monotonically from the last TP. Regime cuts at a center step or stall (K3 stall cut left to the author, still open).
- **Oct 24 (author, D1).** The union rule extends from 1:1 (G2) to every MMR (G2u): episodes without circulation
  between them cover the record together; gaps ≤ 1 × (P_l + P_r). A G2u union read as episodic is promoted to
  resonant only from a dynamic transient (6u). The gap criterion is superseded Oct 31 (W28 g06-5 A).
- **Oct 24 (author, D14).** G4b: a slow center whose net shift is ≥ 2 turns is circulation.
- **Oct 25 (author).** TX9's episodes were found wrongly; episode-detection tests from the author's history were asked
  for → the episode gate (W23, 79 cases after E16 was removed on Oct 26).
- **Oct 26 (W23).** Rule (a): at the center scale (G2c) turning points are taken at the center-turn prominence p_c that
  qualified the scale. Rules (b) and (c) of the design were not shipped (see [rejected.md](rejected.md)).
- **Oct 27 (W24, author accepted 12:35).** G2a action step: implemented with test 7 (`regime_periods`) after review;
  TX9 fails test 7 and stays one episode, uncertain. The author accepted uncertain.
- **Oct 28 (W25, author approved both; Codex's conservative variant).** Separatrix zone: (1) above the lower saddle of
  its well a cycle's loop encloses several wells and has no single-well J/J_s (nan, topology `merged_wells`, class
  `not_measured`, never "in the zone"; J_loop and T_loop/2π reported); (2) the averaged route compares actions (J/J_s
  of each turning point's loop in the averaged profile) with J_lo, not h with an h_lo mapped through V_E. Measured on
  all 719 MMR examples (frozen trees, settings 59c557f7a08b): no status changes; 45 rows change flags, caps or confidence;
  medium → high for 2015 SO2, 2019 GM1, 2020 SB, 2024 TY11 (20 kyr), 2025 PN7, 439908 (20 kyr) (cap
  `episodes_in_separatrix_zone` gone), high → medium for 82831 13M-24 (both rows: its turning points' J/J_s
  0.106–0.119 ≥ J_lo 0.1 at h 0.105–0.124 below the old edge 0.125). The zone classes are not columns only: L2, Z, caps
  and leaf 5o read them.
- **Oct 28 (W25, Codex final review #3).** The averaged route compared J/J_s(t) (the profile's units at each time) with
  J_lo = J0/<J_s> (the record's mean separatrix action; `numeric_zone`: J/J_s(t0) = J0/√m0). Action at fixed h scales
  as √strength, so at m = 0.25 a local 0.6 is 0.3. The pre-W25 h-route had the same mismatch (local h against h(J_lo)).
  Now each ratio is carried by J_s(t)/<J_s> of the averaged well itself (absolute J_s = √(3k²μn²a) × the profile's,
  <J_s> its time mean on MMR_SEPARATRIX_AVGPOT_TP_MAX even times, the basin of the nearest turning point's swing
  middle); no mean (a failed profile) → the pendulum's classes. Not the zone model's √m: J_lo and the classes would
  then share a model the averaged route exists to replace (2004 TK14: depth ×100). Measured on 719 MMR examples
  against test-benchmark: no status or confidence changes; 23 rows change cycle classes, 4 change flags/thin margins:
  2000 SF8 8M-9 (3 cycles deep → zone, its episode in the well's strong phase, J_s(t)/<J_s> 1.6–3.05: L2 thin),
  2003 UG22 10E-17 and 2004 TK14 31M-34 0.5 yr (zone → deep: flag libration_in_separatrix_zone and thin L2 gone),
  87555 4N-5 (deep → zone: zone_edge_cycle gone); 3233 30M-53 loses the route (a failed profile on the grid). 82831
  13M-24 (both rows, J/<J_s> ≤ 0.47 ≥ J_lo 0.1) and the 1:1 rows (no averaged route) are unchanged.

- **Oct 31 (author, W28 g06-5 A).** Episodes join when σ stays inside the neighbors' libration band through the
  gap (bounded-gap criterion), replacing D1b's 1 × (P_l + P_r); 2001 WK15 and 2002 XA are expected resonant/medium.
  Implemented in A7: every gap sample within `LIBRATION_UNION_BAND_MARGIN_DEG` (10°, a convention) of one of three
  bands — the left neighbor's own c_l ± A_l at its end, the right one's c_r ± A_r at its start (facing full-cycle
  centers, A = half_amp_max), or the band carried linearly from c_l to c_r with ± max(A) (a step of the center).
  Claude's choice, not the WP's low-pass center track: the track follows an excursion slower than its 3-P window (a
  synthetic excursion to π + 200° over 2 P overshoots it by 31°, the bands by more than 100°). The carried band alone split
  the co-orbital 524522 1V-1 (σ swings back into the first band as the second episode starts: 21° beyond the carried
  band, inside the first; author 19.10 wants it joined); the two own bands alone split every step between separated
  bands (q-5 i: steps are annotations) — hence all three; the no-2π tests, the chain span and the edges unchanged;
  `LIBRATION_UNION_GAP_PERIODS` removed (no row needed it: TK14 ×2, TX9 ×2, 88710 9V-16, YG1 100 kyr unchanged).
  Applies to the 1:1 union as well (a glide between two centers joins however long; C7 re-reads the 1:1 boundaries).
- **Oct 31 (author, W28 g03-2 A, g03-8 A).** The MMR exit/entry test reads the local center at that edge, not the
  episode's mean (C9): the edge half-cycle's midpoint, or the moving well's c(t) at the edge turning point in ψ
  (`Episode.edge_centre_rad`, rule `local_centre_entry` when the mean reading differs). Claude's choice over the WP's
  first-full-cycle midpoint, measured: on 2016 JA 1E−1 (horseshoe half-swing about 182°, then tadpole about 282°) the
  full-cycle midpoint still put the first turning point 190° away and kept entry_suspected. Over the 719 MMR rows the
  verdict moves only on 2016 JA (medium → high, expected), 2017 XG62 1M−1 20 kyr and both 27011 4M−7 rows (medium →
  high: entry_suspected gone, the episode's center moves 34–47° from its start) and 2003 UG22 10E−17 (action
  spot_check → resample); 2004 PY27 2E−7 gains entry_suspected (σ runs 333° down to its first turning point, an arc
  0.92 turn: a near-full turn at the record's start), level unchanged. Secular and ZLK edges keep the mean center.
- **Oct 31 (author, W28 g11-4 A).** 2013 VA14 60 kyr: the stall remainder #4 and episode #5 may be two episodes (the
  center moved between them); supersedes the Oct 23 reading "one episode"; the label is unchanged.
- **Oct 31 (author, W28 g03-1 A, g03-9 A, q-5 i).** A 1:1 episode ends only at a separatrix crossing or an owner
  change; well and amplitude changes are marks (2021 XO3 one episode, E07–E09 one episode with a sub-regime),
  superseding the XO3 boundaries of Oct 23/30. For non-1:1 only center steps and stalls become marks, a single
  non-1:1 half-libration between circulations is uncertain, and the VA14, 82831 and TX9 decisions stay.
- **Nov 1 (W28 C16, q-5 i, g03-9, g11-4 A, g11-2 A; Claude's implementation of C15's physical reading).** A K3 center
  step or stall between two ACCEPTED pieces of an angle that is not 1:1 is a mark of one episode (`Episode.marks`
  `centre_step@t0:t1`, the step half-cycle; `stall@t0:t1`, the stall) when the last full cycle before the cut and
  the first after it share a band (m ± A overlap > 0) and a period (ratio ≤ LIBRATION_REGULAR_PERIOD_RATIO): σ stays
  in one libration region, the non-1:1 analogue of C7's same well; no threshold of its own (`cycles_continue`, rule
  `regime_cut_mark`, `LIBRATION_REGIME_CUT_MARKS`). The joined run keeps the band test's shape when it passes; when
  it fails only for its moving center and closes a cycle it is accepted as `regime_change`, L6 not measured (as
  `_accept_in_wells`); any other rejection keeps the cut. An accepted|rejected boundary always stays (385266). Why
  not "every step is a mark": that breaks E17 (VA14 60 kyr, facing bands −4.5° apart) and moves 2002 BG 20 kyr.
  Measured on one-example runs: 9 boundaries in 7 angles join (138537 ×2, 182259, 482824, 719 36J-13, 2002 BG 100 kyr
  ×2, 2004 YG1 100 kyr, 2012 DE61), no status, level or reason moves; 46596 (C15's prototype, a trial pass) is
  unchanged. The single half-libration (q-5 i, second part) was already leaf G4h of C6.
- **Nov 1 (W28 FIX-c16, Claude; F7 found it).** The facing-cycle test alone joined 55390 1J+3S-1 at its 8.3-kyr center
  scale across a "step" of a steady drift (centers 114 → −185° over 75 kyr, half-amplitudes 40–90°; P 16 kyr at a
  secular period, identity failing): G2c then made a non_resonant/high row uncertain + extend 200 kyr. Bound added:
  the turning points of the joined stretch, through the step or the stall, span less than a turn
  (`within_one_turn`; a libration does not take every value; no threshold, 2π is the circle). 55390 returns to
  non_resonant/circulation/high (span 455°); 482824 19N-32 loses its join (572°; back to its two W27 episodes, no
  status move); the other 8 joins span 3.3–159° and stay. Rejected: the facing bound |Δm| ≤ max(A_l, A_r) (the
  orchestrator's first spec). Physics does not require it (a sudden shift of the well keeps the swing through the
  point where σ was, i.e. band overlap, not |Δm| ≤ A), and it does not separate: 55390 is at |Δm|/A = 1.26 while
  the intended joins are at 0.91–1.9 (182259 1.13, 719 1.35, 2002 BG 1.45/1.3, 2012 DE61 1.84, 138537 1.9/1.1), so
  it would have undone 7 of the 9.
- **Oct 31 (author, W28 g11-6 B, g08-5 B).** Rule (b) ("the regular core must pass on its own") deferred with a return
  condition (candidate identity); 2003 TX9 stays uncertain with action extend to ~30 kyr.

## Response, force and strength (MMR)

- **Nov 5 (author: "4–5 librations are enough to test the alternatives", 385458).** Owner search stage 3
  (`owner.fitted_window_settings`): when even the 2-P windows do not fit, the measured trim (the band-pass edge error
  reaches its interior level 0.75 P from an end, `MMR_OWNER_FITTED_EDGE_TRIM` 0.375 fP) and two windows fitted to the
  span, 1.5–2 P each (`MMR_OWNER_FITTED_MIN_CYCLES`, flag `owner_fitted_windows`; ~3.75 P of record). Rejected: the
  0.75-P trim for every row (HW7 150 kyr's owner regimes re-split, cover 1 → 0, non_resonant → transient; 1685 the
  same; TK14 0.5 yr certain → high); a sliding grid from the start (385458's second window missed by 0.3 kyr). v2-w35-fit:
  no status moves, 14 rows high → certain; 137295 against the author's high (listed, asked).
- **Oct 13 (author).** Gallardo's resonance strength is not used for statuses. Confirmed by measurement on Oct 26
  (W24): his normalization is arbitrary for this purpose.
- **Oct 16 (W9).** L4 (force law ȧ = K sin(σ − φ₀)) decided by R² without a φ₀ scatter test; 7343 1M+1J-2 resonant/high.
- **Oct 16 (W9).** Strength F counts only swings inside the well of ⟨R⟩ around the theoretical center.
- **Oct 16 (W10/W11).** Rule R: the response is measured on every librating episode and a witness is chosen; a
  measured L3 failure disqualifies a witness, not_measured does not. The tree and the text read the same response.
- **Oct 17 (W12).** `MMR_RESPONSE_CUTOFF_CYCLES` 0.05 → 0.1 (derivative noise averaged on a physical cycle scale).
- **Oct 17 (author).** The owner search tests a candidate by the multiplet law (coherent coefficients of
  φ_o + j(ϖ − ϖ_P)); L4 contaminated by a forced line of the angle is not_measured and does not lead to dynamic.
- **Oct 17 (author).** The "L4 and R0 not measured" branch splits by physics: support / measured objection / nothing.
- **Oct 20 (W20, author Oct 19).** F6 forced waves; K2 kinematic drift of the slow center; F8 baseline N from the
  deciding scale; subresonance members σ ± 2mω in one invariable frame; `certain` for far circulations.
- **Oct 23 (independent reviews).** A failed O1 = uncertain (a real pendulum capture gives O1 ≈ 0.5); the earlier
  recommendation to the contrary was wrong. Reformulated Oct 31 (W28 g03-4 A).
- **Oct 24 (author, D3–D15).** R-C4 (C4 not_measured when no force law explains ȧ), R-WJ (1:1 on one cycle with a
  failed energy R² ≤ medium), R-L3K/R-FK (L3 n/a and F read differently for kinematic verdicts), R-O1-OWNER,
  R-KDRIFT (K2b), R-ALIAS-A, owner route 'identity', R-DIV (B ≤ n·min(P, P_cyc)/2π), R-F (5u/6 cap
  `strength_scale_only` ≤ medium when the e^q scale passes).
- **Oct 24 (author, D2).** R-IS and R-SP-IS (lift caps for an implausible strength) dropped after he changed the
  2001 PG14 label.
- **Oct 26 (W23).** CS12 multi-harmonic force law: lifts L4, never lowers it; never for 1:1 or a null test.

- **Oct 31 (author, W28 g03-4 A, g08-3 A).** O1 stays a measured check but objects only to a coherent foreign a-wave:
  coherent at P, continuing in phase and not explained by the episode's own force law (one rule for 1:1 and other
  MMRs); the D4 labels of Oct 24 (TG2 100 kyr, VA14 ×2) must not move.
- **Oct 31 (author, W28 g04-0 A, g04-2 A, g04-3 A).** Owner (F7): the owner is credited only with its measured
  regimes, cover is checked in every accepted episode (0.5), the slip gap is not credited, P2 is a guard; with one
  induced and one own episode, the own episodes decide.
- **Nov 1 (W28 FIX-owner-edge, Claude; tfix-bench found it).** F7 at the record edges: the owner's windows lie inside
  the band-pass trim (filter_edge_trim_cutoffs × f P from either end) and stop a step short of its end, so an
  episode there was read as "owner absent" (2001 HW7 without planets: episode 8 at 19.5–19.8 kyr got cover 0, became
  the row's own and made the mixed path: transient/geometric_episode/low instead of induced). Now the cover lies in
  [c, c + u], u = the part outside the hull of the frame's force windows (`owner.measured_span`). Induced when
  c ≥ cover_min, own when c + u < cover_min, else not measured (nan, in neither list of `induced_split`). No new
  setting: nothing is assumed about the edge zone. Covers are rounded to 9 decimals (HW7 episode 0 was
  0.49999999999796 for an exact half). `own_cover` (the decisive episode) keeps c: a nan there would hit
  `decide.owner_in_episode`'s early return and hand the owner the row. A row whose every episode is not measured
  therefore falls back to c (owner refused). Two variants were rejected. (1) Extending the intervals half a window
  past the first and last window centers: the intervals are already the full windows, the unmeasured stretch is the
  trim, and extending into it would credit the owner with time it was never measured on. (2) The hull of the
  candidate's own fitted windows: a window it turns too fast to be fitted in (`resolved_windows`) measures its
  absence. That variant made 1998 UM1, 2001 ND13 and 1862 covers not measured; their verdicts did not change.
  Moves on the benchmark: none (67 owner rows before/after, only the rounding).
- **Oct 31 (author, W28 g05-3 B, g05-4 A).** 285637 3M+7J-6: label medium → high (kinematic libration: K1, B1 < 0.01,
  period equal to the secular one); 481085 7E-10M-6 non_resonant/libration, kinematic. Claude's reading: the term
  (−4ϖ, 9ϖ) goes into `cause_role`/`cause_term` and the figure's owner slot, not the `owner` column.
- **Oct 31 (author, W28 g08-8 A).** 37087 3J+8S-3: reason kinematic_libration (secular cycle); status and level of the
  Oct 23 label stay.
- **Oct 31 (author, W28 q-2 b).** Confidence ceiling: high only when at least one physical support (L4, R0, F, the
  1:1 law) passes with a full margin, else medium. Claude's reading: it replaces the "low" of g03-3 C for 2020 CB.
- **Oct 31 (author, W28 g06-8c A; g06-1 A, g06-2 A).** The subresonance is chosen physically, no scalar score: every
  veto (E′, L, A, B, E) before the choice, one window per episode, the theory's flattest center c_j(t) for two-body
  non-crossing rows (the measured center must follow it, W breaks ties and is the fallback), 'composite' allowed. One
  resonance per (body, commensurability); the member is the row's `resonant_argument`. Claude's reading (A6b,
  Nov 1): 'composite' is not Rouché's failure (it fails on all six accepted rows, whose member the author named) nor
  "the member's center travels more than the half-amplitude" (that flags clean 3J-2/3J-1 rows) nor "the flattest
  moves by half of β's range" (2003 SL215 8J-3); it is "the two flattest theoretical centers tie" (equal weights),
  with the members told apart (range β > MMR_SUBRESONANCE_CENTRE_MOVE_RATIO × half-amplitude) and nothing
  admissible. An episode whose own window cannot decide caps the row (`subresonance_undetermined`) as the old
  single window did (78085 5J-4S-1 keeps medium, the author's s-1 control).

## Co-orbitals (1:1)

- **Oct 16 (W4).** Judged by the averaged direct + indirect force law with the planet's own mass (K/K_th = 1), no owner
  search; W5 added the retrograde 1:1 law.
- **Oct 19 (author, q2).** No `transient_unexplained` cap for 1:1 (a co-orbital capture is a close encounter; the
  pendulum separatrix model does not apply).
- **Oct 20 (W20 CS5).** Quasi-satellite pass G1q: a second pass at the period floor and cutoff taken from the averaged
  potential.
- **Oct 19 (author, q3) → superseded Oct 27.** 2003 TX9 3E+2J-10 labeled resonant/medium (double well, capture into
  the second well after Mars encounters); after CS12 and G2a measured no per-regime physics, the author accepted
  uncertain.
- **Oct 17 (author).** "All Jupiter Trojans uncertain" was a bug; fixed in W16.

- **Oct 31 (author, W28 q-3 A).** The co-orbital check F2 (2026 AC4, g01-6) is replaced by a period floor from the
  resonance's own averaged potential, for all resonances; AC4's outcome follows the measurement.
- **Nov 1 (W28 C3, cards g02-1 A, g01-6 A, g01-8 A, q-3 A; Claude's implementation).** F2 of g01-6 ("a crosses a_P
  at each turn") is not implemented: by the a<->sigma identity it holds for every turn of sigma, so it tests nothing.
  It is replaced by the floor of the resonance's own averaged potential, per run: a 1:1 run whose turns (read on the
  orbit-averaged angle: the filter rounds a planet turn off, YN107 39/319 deg -> 2.0/358.3 deg) all reflect on a top
  has the floor 0.5 x the loop through its turns, if its local law has K/K_th > 0; other runs keep the tadpole floor,
  the QS well G1q's (rule `coorbital_floor_profile`). The fast-residual reference became min(tadpole floor, 0.5 x the
  fastest horseshoe loop turning 3 r_H out), not the WP's T_hs(3 r_H) alone: measured, T_hs(3 r_H) is above the
  tadpole floor on every profile tried (Earth 113 vs 111 yr, Jupiter 235 vs 74), so it would have raised every 1:1
  prominence; the reference is the shortest floor any run can get. The own floor is above the tadpole floor on 53 of
  the 102 reflection runs of the 259 co-orbitals and rejects none of them. Moves (259 co-orbitals, profile floor on vs
  off): 2003 YN107 non_resonant/medium -> transient/episodic/medium (author label); 2026 AC4 non_resonant/high ->
  uncertain/episodic/origin_unknown (the 274-369-yr cycle appears, period 94 yr = 0.90 of its 105-yr loop, K/K_th 1.4;
  the force law is unmeasured under filter_too_slow at P_c 55.5 yr; q-3 A: by measurement, no label); 2023 RX1
  high -> medium (near_episode). The near-episode now needs floor x (1 - CONFIDENCE_THIN_BAND) for every MMR (g01-8
  A): on the 29.10 run this adds 1991 VG and 2020 HO8 20 kyr (high -> medium) and no non-1:1 row. The cutoff is
  unchanged.
- **Nov 1 (W28 C7, cards g03-1 A, g03-9 A, g11-5; Claude's implementation).** A 1:1 episode ends only at a
  separatrix (rule `coorbital_well_cut`, `MMR_COORBITAL_WELL_EPISODES`); changes of well and amplitude are
  `episodes.csv` marks (`well_change@t`, `amplitude_change@t0:t1`, `kick@t`) with the wells sequence (`wells`). Measured
  choices: (1) a run the band test rejects is accepted when every full cycle's swing holds a minimum of the averaged
  potential to within the run's turning-point prominence: the strict test (W2) fails XO3 (transitional cycles 4-8 deg
  off at 11 deg) and the center-range-only test (W0, the WP's "no monotone pass") accepts 2022 BB2, a ripple drifting
  past L5 7-25 deg off at 4 deg, which the author keeps non_resonant (g01-7 A); the center bound is one turn (the
  bound `librating_episodes_with` already applies), not LIBRATION_CIRCULATION_NET_REV = 2 rev of the WP; (2) only
  accepted neighbors join (joining a rejected neighbor extended TY11 20 kyr to 420 yr, 277617 20 kyr, SZ2, PN, BT8,
  AP1: C8's residence, not a measured libration); (3) an amplitude change reuses G2a's amplitude tests on two
  half-cycles each side plus a same-well and an energy-level check, an annotation only; (4) a run of several wells has
  shape regime_change, the floor of the fastest well it holds (`FloorWell.holds`), G1q keeps the outside episodes it
  contains and L5 is not applicable: without them 164207 and 469219 fell to transient/medium. Sweep of the 259
  co-orbitals (scratch impl-C7/sweep1.csv), status/level moves, none with an author label: 2009 BE81 20 kyr
  non_resonant/medium -> transient/episodic/medium (one episode 7.75-16.7 kyr; C8 refines it to two cores, g02-3 A
  low); 2026 SZ2 transient/high -> resonant/libration/medium (the slow first half-cycle the regular-part split cut off is
  part of the episode: 121-897 yr, cap force_law_disagrees); 2015 YA transient high -> medium (cap episodes_in_separatrix_zone);
  2024 JR16 uncertain/drift -> uncertain/libration (review; a tadpole whose amplitude changes). Episodes only: XO3,
  524522, 164207, 469219 one each (status unchanged, E07-E09 and E43 rewritten), 2025 RB7 3 kyr, 524522 20 kyr. No
  non-1:1 row is touched (the model is None there).
- **Nov 1 (W28 C8, cards g03-3 C, g03-8 A, g03-9 A, g02-3 A; Claude's implementation).** A 1:1 episode stores its
  core (the measured TP span; coverage, edges, margins and status read only it), its sub-regimes (the core cut at the
  C7 marks, each with its own 1:1 law when there are two or more) and an inferred residence (rule
  `coorbital_residence`, `MMR_COORBITAL_RESIDENCE`). Measured choices: (1) the residence is bounded only by a leg of the
  3-orbit averaged angle (reversals of 20 deg, the C1 legs) that sweeps `LIBRATION_EDGE_ARC_REV` = 1 turn, or by the
  record's edge; the WP's |a - a_P| <= da_max bound is reported only (`residence_zone_max`): on local profiles the
  accepted core of 2024 TY11 20 kyr starts at a turn of zone 2.2 (its law passes there), so as a bound it would cut the
  residence g03-8 A asks for; (2) the 2-rev `LIBRATION_CIRCULATION_NET_REV` of the WP is replaced by the edge rule's one
  turn (an arc above 2 pi is no piece of libration; consistent with exit_observed and C7's joins); (3) the G1q visit
  is not reused: it is the quasi-satellite well only. Sweep of the 259 co-orbitals with the switch on and off
  (scratch impl-C8/sweep.csv): no verdict field and no episode differs; 128 rows get a residence, 74 reach the record's
  end. 2020 CB: core 443-601, residence 443-1000 (edge: 601 is no exit); TY11 20 kyr: residence 0-8.69 kyr; JA: core
  128-537 (horseshoe 128-339, tadpole L4 339-537), residence 0-1000 (inferred); 2009 BE81 20 kyr: one episode
  7.75-16.7 kyr, residence = core (legs of 1.7 and 1.3 turns on both sides), sub-regime laws (force/energy) tadpole L5
  pass/pass, horseshoe pass/fail (energy R² 0.02), tadpole L4 pass/pass, compound pass/pass: the author's low (g02-3
  A, given for an unverified continuation) is not reproduced by a physical criterion; medium stays, the label is in
  KNOWN_DISAGREEMENTS for F9. The 1:1 orbit type now reads the sub-regimes' wells (summary `geo_orbit_type_sequence`;
  more than 4 shortened in the header): text only, e.g. JA 'compound: horseshoe → tadpole L4', AA29 'compound: horseshoe →
  compound → horseshoe', 522684 'horseshoe' → 'tadpole L4'. Cost: +0.04-0.2 s CPU on most records, +1.2 s on 524522
  20 kyr (15 sub-regime laws).
- **Oct 31 (author, W28 q-4 A, g02-5 B, g02-6 B).** One default rule for a single co-orbital leg (clean leg + local
  1:1 force + energy + conservative turns → transient; one mismatch → uncertain/episodic; cut by the edge →
  uncertain + extend; encounters → non_resonant/medium with a near-episode); where it disagrees with an earlier
  per-object answer, the row is shown in the final review folder.
- **Nov 1 (W28 C6, cards g01-1/4/5/8, g02-4..g02-7, q-4 A, q-5 i; Claude's implementation).** Leaf G4c: a 1:1
  circulation without an episode is judged on the legs of its 3-orbit averaged angle outside every accepted run
  (C1's measurement and thresholds: W2 = leg +- 0.25 L at max(2 P_orb, 0.1 x 2 L), out/in band ln 1.4, zone 1.1).
  Choices: (1) the default is q-4 A literally, a failed 1:1 law is one discrepancy (uncertain); C1's force gate is
  `MMR_COORBITAL_LEG_FORCE_GATE` (off; it moves 138175, 2015 WZ12, 2019 JX1, 2020 CL1, 2021 VH2, 2022 TD); (2) the
  strongest outcome of the legs decides (C1's rule 6), not the longest leg of the WP text; (3) a leg overlapping an
  accepted run is never read (C1's rule 7, extended to an accepted run below the floor: 2022 AP1 stays non_resonant,
  where C1 read uncertain); (4) the scattering outcome keeps the circulation leaf and adds the near-episode cap; (5) the
  structural near-episode adds 1:1 over_the_top 2-TP runs whose half-swings cross at most one of 0 and pi (g01-8 A).
  Leaf G4h (q-5 i): a 2-TP half-swing of another MMR between passages becomes uncertain only with its own one-harmonic
  law (C15's test, R^2 >= MMR_FORCE_R2_FAIL per half, restoring): of C15's 19 candidate records only 42946 43S-6
  moves (non_resonant/high -> uncertain/insufficient_time, extend); without the law 18 slow circulation turns would
  move. Moves on the 259 co-orbitals (scratch impl-C6, base.csv -> new2.csv): to transient OE5, XP16, YU11 (medium,
  cap one_coorbital_leg); to uncertain/one_coorbital_leg 138175, VU6, RZ53, WZ12, YQ1, KS, SS2, XH2, VF, VH2, BB2,
  BY39, RA, TD, AV2, DU7, FP4, GL, SC; to uncertain/extend TG24, JX1, CL1, YF4; high -> medium (near-episode) RQ2
  20 kyr, KS3, 613440 20 kyr (scattering legs) and HM4 (structural over_the_top run). Unchanged: VG, HO8 20 kyr,
  RX1, FN3, 255071 (already medium, near-episode), EZ84 and every negative control (JE1, QS7, GP2, JL1, XC352), CA138,
  XW2, WJ, AP1, 85770, XE133 20 kyr, 872436 20 kyr. Against the author's per-object answers (the rule decides, F9
  shows them on the W28 review page, d06/d07; 17 of 36 differ): the g01-5 rows read
  uncertain where he expected non_resonant/medium (the same legs as his g02-5/g02-7 uncertain rows), FN3 and 255071
  stay non_resonant (scattering), AV2 uncertain (energy fails, entry kick), XP16 transient, WZ12 uncertain (its law
  fails). Cost: +18 % CPU over the 259 records (330 -> 389 s), mostly the local laws of clean legs.

## Sampling and aliasing

- **Oct 13 (author).** An alias whose expected rate from mean a is unambiguously far from the resonance →
  non_resonant, `alias`; otherwise invalid/alias + resample. The finder warns before integrating.
- **Oct 15 (author).** `OUTPUT_STEP=auto` is an option; the dry-run always warns.
- **Oct 17 (W15).** The alias gate reads the λ part of the angle, not the full angle across low-e perihelion flips.
- **Oct 20 (W20 round D).** `short_period_aliased` stays on every record whose step folds short periods; the record
  never lifts it (`MMR_SHORT_PERIOD_CAP_RATIO` = 0). Measured on 47 fine re-integrations: folded lines are negligible
  in σ and matter through a.
- **Oct 23 (author, Q1d).** No cap on a geometric circulation without forced-wave runs. The cap is made actionable:
  `smp_fold_free_step_yr` and action `resample`.
- **Oct 24 (author, D11).** R-ALIAS-A: on a folding step with F direct passing and a's short-period scatter above
  `MMR_SHORT_PERIOD_A_RATIO`, a failed L4/L3 is not_measured.
- **Nov 27 (approved by the author as a task; the default frame is Claude's choice, Codex astra consulted, not yet
  the author's answer).** `ELEMENTS_FRAME=jacobi` (default): every saved element and angle about the centre of mass
  of the Sun and the massive bodies with a smaller heliocentric a at the start of the run (fixed; a co-orbital takes
  its planet's primary, `ELEMENTS_COORBITAL_HILL_FACTOR` = 3 Hill radii; the Moon with the Earth), mu = G x that
  mass; planets alike. Why: one principle that is heliocentric inside (main belt, Trojans, NEAs: differences ≤ 4e-5
  in e) and barycentric outside (Gladman & Volk 2021 §2); a full barycentre raises the fast e-vector of inner bodies
  1.8–32x (a 1.7–74x), so "barycentric for everything" is rejected. Codex (independently, before seeing the design):
  a qualified C (heliocentric inside, barycentric with mu = G M_tot for TNOs) with a fixed interior hierarchy (D) for
  intermediate regions and outer-planet co-orbitals, the co-orbital host excluded, membership fixed for the run. It
  agrees with the rule on every measured class; it differs in asking for planets "clearly interior" (the rule uses a
  smaller a plus the co-orbital zone) and in calling wide crossers (Centaurs) unresolved, where it would compare
  frames: measured on 2060, 10199, 54598, 5145, 8405 (5 kyr), Jacobi = barycentric to ~1 %, 1.1–4.4x quieter than
  heliocentric in e). Measured on one 20-kyr trajectory read in both frames: the fast e-vector of TNOs drops
  17–31x (548504 0.0047 → 0.00028), the fast a 11–71x. 548504 4N-7 200 kyr:
  invalid/undefined_phase → non_resonant/circulation/medium (re-integrated). The 93 N/U benchmark examples converted
  offline to the frame (exact per row; checked against the direct re-integration of 548504 to 2e-4 au in a, 4e-6 in
  e: Mercury's reflex, not saved in that run, 1.5e-4 au) and reclassified with frozen code against the same records as saved: 9 rows change, 2 statuses against the
  author's labels (145480 1N-4 1 Myr near_separatrix → non_resonant/high: pattern B's counted share 0.9 → 0.7;
  385458 9N-17 uncertain → resonant/low), `filter_sensitive` leaves 5 rows; 34 inner rows (main belt two- and three-body, NEAs, Earth/Mars/Jupiter
  co-orbitals with saved planets) converted the same way: no verdict changes. Counted episodes differ on 3 N/U
  records (182223, 385458, 66652), and two episode cases written for the heliocentric records would fail on the
  Jacobi ones (E30 385266: no 55–100 kyr forced-wave run; E76 523683: episodic/origin_unknown, not baseline_needed). The benchmark keeps its heliocentric
  records and labels (no KNOWN_DISAGREEMENTS change); a restore never converts. Open: B6a's orbit bound in the Jacobi
  frame, the analysis' a <-> n with GM_sun (ε/3 for a TNO).

## Confidence

- **Oct 13 (author).** certain = never needs a manual check; high = all checks pass, at least one thin, ≥ 97–98 %;
  medium ≥ 90 % (spot check); low = no promise.
- **Oct 15 (author).** high allows any number of thin margins and no failure; nothing physical measured → ≤ medium.
- **Oct 15 → superseded Oct 16.** "certain/high need ≥ 100 labels per cell": dropped; the level comes from margins and
  caps and `certain` is shown; calibration cells are reported only (`cell_*`, `resonances/data/confidence_cells.json`).
- **Oct 19 (author, q1).** Every cap down to medium or low names the other reading and what decides it
  (`verdict_text.CAP_ALTERNATIVES`).
- **Nov 30 (round 9, step 6; the author's answer 6 yes, done by Claude).** The level of a row of separate episodes
  (transient) reads its best-proven counted episode, not the one the status tree names (`policy.best_episode`: the most
  complete cycles, then the most cycles between its own turning points, then the earlier; N and the core from that
  one episode). The cause on 64613 8J-3 (FAIR run 3, both rows): rule G1c (the record ends in a circulation) hands the
  last librating episode to `status_basis` as the decisive one, so N and the core were the 2-TP return-closed episode at
  44.6-45.4 kyr (N 1, low), beside a 51-TP capture at 3.3-23.8 kyr whose force law (R^2 0.85) is the witness rule R
  already read for F; `decide.decisive_episode` (most turning points) was not on that path. It replaces the transient
  branch of `_counted_cycles` and of `_finish_long` (the decisive episode, else the longest); a libration keeps its
  decisive episode, a union its sum; M, S, V and F stay the tree's (they were already the witness's or the record's);
  the decisive episode itself is unchanged (member choice, rule R, the end reading, the extend clause). No new setting.
  N never falls (the decisive episode is one of the candidates); the core may (797204 ZLK 500 kyr: N 5.5 -> 5.62, core
  5.5 -> 5.0, still certain). Benchmark against v2-w38-r9base (run v2-w38-r9s6): no status moves; levels 1863 7J-2
  low -> high (6.5 cycles at 2.2-6.6 kyr, R^2 0.93, then one cycle after one 2x2pi slip), 413228 9J-4 and 566324 9J-4
  low -> high (2 and 2.5 cycles; their F is the direct strength only, no episode has a force-law window), 2025 BL 1:1 low -> medium; N or core on 10 more MMR rows without a level change. 1863's author label
  transient/low (2026-11-28, the blanket acceptance of the Jacobi verdicts) now disagrees: the gate fails on that row;
  committed locally (not pushed) as its own patch, the label waits for the author.

## Secular and ZLK

- **August (measured).** The free-omega gate decides the ZLK status; e–i coherence is a flag. −2 (measured kinematic)
  and −9 (no verdict) are never merged. Calibrated at 500 kyr.
- **Oct 12.** Secular angles from the planets' mode longitudes and the invariable plane, reduced by default.
- **Oct 13.** The secular study uses the 21 literature resonances; no broad order-≤4 scans for status (the finder
  still scans the 75 catalog formulas by divisor).
- **Oct 16 (W4).** Secular/ZLK moved to analysis v2; the secular cutoff includes the angle's longest forced wave;
  secular e/i response and e–i coherence are diagnostics only. The secular status is decided in
  `analysis.secular.decide.decide_status` (no hook after the analysis).
- **Oct 17 (author).** 162474 over 1.5 Myr is an ordinary transient (island 270° → 90°); no `island_switch` flag.
- **Oct 27 (author, W24 Q5).** The secular/ZLK author verdicts are gated in `make test-benchmark` (14/14); 189865 and
  477492 lose the "invalid" expectation (it came only from SABA failing on planet-crossers).
- **Oct 28 (author, W25 items 7, 8).** An uncertain secular/ZLK verdict names its next check (`analysis/secular/
  extend.py`, MMR's `next_check` with N by cause: baseline 1.5 P + 2 P_c; gate short_window FREE_GATE_MIN_CYCLES
  P_cyc; planetary_residual 1.25 × 1296000/d_min, review beyond 100 Myr); undefined_phase, unavailable and
  unusable_series now ask for review instead of extend (no length cures them). No status changes. The dry-run has
  advisory secular/ZLK rows (baseline 500 kyr / 9.4 kyr, the ZLK gate's 3 quadrupole times). Panel (f) draws the
  analysis' own response fit (it refitted at the fine P_c while printing the decisive scale's R²).
- **Oct 28 (author, W25 items 3, 4, 5, 10 and the ZLK double-scale studies).** ZLK ρ_max is local: max over the
  record of rollmed(|z_free|, W)/rollmed(|z_forced|, W), W = max(beat window, `ZLK_RHO_WINDOW_CYCLES` P_cyc); the old
  median ratio stays a column (`zlk_gate_rho_global`). Co-orbital guard, variant (a): only for planets whose modes are
  not fitted (Mercury to Mars), outcome unavailable (`coorbital_unfitted_forcing`), never not_applicable; Trojans
  covered. c1, c2, h_quad in the invariable plane. e–i coupling at the decisive period for every ZLK row
  (`zlk_ei_coupling`: zlk / forced_beat / none / not_measured; `confirmed_ei` = zlk). Attribution of a kinematic
  libration (`zlk_forcing_*`), the center's slow line (`zlk_centre_*`, 591986: g6−g5), and a scale guard: a
  center-scale libration at a forced beat with ρ_max < 1 never decides. n_cycles is T/P_cyc of the osculating ω (the
  figure said "free ω"). No status changed on the benchmark. Pending (author): a node-lock flag (Ω − ϖ5, ≥ 3 Myr).
- W26 (author, 2026-10-29: "state the presumed cause of an induced ZLK libration; overlay g5/g6 in one more panel only
  for such rows"): the cause sentence (`verdict_text.zlk_cause`, measured columns only), panel (a′) (ω_f, arg z_forced
  − Ω, ϖ_j − Ω; drawn only for an attributed row or a forced-beat center, others keep seven panels), the flag
  `zlk_node_lock` (approved 2026-10-28; resolved only with a full cycle of Ω − ϖ_j, `ZLK_NODE_LOCK_MIN_CYCLES`),
  the center origin `forced_direction`, and the attribution of an episodic row inside its episodes (scope
  `episodes`, 624). Columns only: no status changes.

- **Oct 31 (author, W28 g09-6 B).** An episodic ZLK row of a co-orbital with unfitted modes
  (`coorbital_unfitted_forcing`) → uncertain −9 (2020 PP1, 10563 500 kyr); supersedes Claude's W25 note "2020 PP1
  stays transient".
- **Oct 31 (author, W28 q-1 E).** An episodic ZLK row without a gate verdict is transient only when the e–i class at
  the decisive period is zlk, else uncertain −9: for these rows e–i becomes a status condition (supersedes "e–i
  changes no status"; rows with a gate verdict keep it). Per-episode classes are rechecked with Codex first (D9).
- **Oct 31 (author, W28 g09-4 B).** 2306 g−g6+s−s6: angle insufficient_time instead of drift when the center turned
  back; the uncertain label stays.
- **Nov 7 (W36 F1, author's items 1-2).** The edge rule E1 applies to secular and ZLK angles on σ_f itself (no orbit to
  average, the episode's mean center): ≥ `LIBRATION_EDGE_ARC_REV` turns monotone after the last TP (before the first)
  is an observed exit (entry), the edge is not covered, the angle is episodic, `final_regime` circulation, no center
  scale behind it. Overrides the Oct 15 "visible exit → libration ≤ medium" for arcs ≥ 1 turn (below a turn it still
  holds). 2012 AX10, 33325 2s−s4−s6: resonant → transient.
- **Nov 7 (W36 F2, author's items 4, 9).** Secular and ZLK turning points: each run of provisional turning points (at
  the type's floor) takes the prominence measured on its own samples, as the MMR does (`preprocess.run_prominence`,
  `geometry.local_thresholds`), capped at the record's: a circulation elsewhere must not set the threshold of a quiet
  libration (19289 76.8° → 31.7°, 278067 83.0° → 23.3°: one episode each, 5.1/6.1 Myr to the end). The cap because a
  run's fast part keeps the libration's own swing where interleaved waves hide its period from the image (2020 PP1
  ZLK 101° vs 52°). Settings `SECULAR_TP_LOCAL_PROMINENCE`, `ZLK_TP_LOCAL_PROMINENCE` (on).
- **Nov 7 (W36 F2 guard, Claude; regression found on pairs wave 1).** The local prominence may add libration, never
  remove it: every librating episode of the record's reading must lie inside one librating episode of the local
  reading, else the stretches it overlaps keep the record's prominence (repeated until none is lost;
  `secular.analyse.measure_fine`). 455327 g−s−g5+s6 (ias15): the run's 13.8° (record 39.0°) took a 32° wiggle of the
  drifting approach, the run became 9.14–12.47 Myr centre_moves and the crescent episode 10.23–12.47 Myr was lost
  (non_resonant); with the guard transient again. No setting (a guarantee, not a threshold). Benchmark: no row changes;
  example `secular__455327__g-s-g5+s6` (c0808, not an author label), case C61 (tier C, Codex).
- **Nov 7 (W36 F3, author's item 5: 42946).** A secular/ZLK run rejected only for its moving centre is accepted as
  `modulated` (stationarity not measured) when it closes a cycle, its TPs span < a turn, its cycle centre turns back
  at least once (instead of `LIBRATION_CENTRE_RETURNS_MODULATED` = 3: a secular libration makes few cycles in a record)
  and one of its cycles swings over every centre (`geometry.accept_turning_centre`; `SECULAR_TURNING_CENTRE`,
  `ZLK_TURNING_CENTRE`, on). Without the last condition 363, 2306 (4–6° waves at P ≈ 210 kyr on a centre travelling
  42–45°) and 518 went uncertain → transient/certain, against the author's 363 label. 42946: the run 1.3–14.6 Myr is the
  early episode; transient stays, confidence high → certain (N 2.0 → 8.8 cycles of the decisive episode).
- **Nov 7 (W36 F4, author's items 6, 7, 8, 10).** A secular episode that is a wave on a slower motion of the angle is no
  episode (`secular.decide.slow_waves`, `Geometry.slow_wave_ids`, reason `slow_wave`; `SECULAR_SLOW_WAVES`): on a slow
  swing (σ_f between the centre turns around it < a turn) when A_max ≤ 0.5 × R/2 (`SECULAR_SLOW_SWING_RIPPLE_RATIO`, the
  MMR W34 ratio); inside a circulation when the slow track beside it moves ≥ A_max in as long as the episode and keeps
  ≥ 0.5 of that rate inside (`SECULAR_STALL_RATE_RATIO`: a capture stops the circulation, a stall slows it). The slow
  scale gets the MMR second scale, the centre's own turns (`SECULAR_CENTRE_TURNS_SCALE`). 101703 → resonant/medium +
  extend, 348018 → non_resonant, 56700 → uncertain + extend; 142694, 165548 unchanged (see benchmark/DECISIONS.md).
  Secular only: on ZLK the swing ratio also caught 591986 (4 Myr) and 162474 (1.5 Myr) librations.
- **Nov 7 (W36 F4a, Codex review P1).** The slow-swing ripple must be carried by the swing: the slow track S (as
  `stall_reading`) moves inside the episode at >= 1/16 of its fastest rate beside it (`SECULAR_SLOW_SWING_CARRY_RATIO`,
  a convention: half of the 1/8 that a parabolic turn centred on the episode gives). Codex's two stationary
  librations joined by a monotone transition (0.013-0.037) stay episodes; the waves the rule is for read 0.12-0.57
  (101703 0.16/0.12, 518 0.12-0.22, 56700 0.51). No benchmark verdict changed. Thin for a very slow transition (a
  10-Myr variant: up to 0.078 at the centre scale). Also `SECULAR_STALL_ARM_MIN_FRACTION` (0.25, was hard-coded) and
  the secular figure accepts an explicit MMR layout (`long_period_layout(base=...)`).
- **Nov 7 (W36 F5, Claude's finding: 143662 s+g5−g8−s3).** The policy turns a secular/ZLK insufficient_time angle into
  non_resonant when σ_f's travel to the end is ≥ 1 turn (`_insufficient`); 143662 got high from 1.09 turns while the
  figure's only decisive text said "Not yet". The travel is a range (the swing 2A in it), so within
  `CONFIDENCE_THIN_BAND` of one turn the level is at most medium (`policy._travel_thin`, input `end_travel`), like a
  thin veto; the status stays (principle 5: a record that ends in circulation is decided now). The figure prints the
  policy's step P (`Is the record long enough?`, MMR's question) with the travel; step 0 keeps "Not yet" and says the
  policy decides at P. No benchmark row changes (no secular/ZLK row is decided this way there).
- **Nov 7 (W36, the author's items 2 and 4: periods and a stronger filter).** No per-body libration period is predicted
  and the angle is not filtered harder everywhere: P₀ = 2π/sqrt(|KA|) needs the torsion K and the resonant coefficient
  A, which one body's proper elements do not give and the package does not measure; no general lower bound on the
  period exists (the ν6 librators repeat at the free/forced beat, 0.24–0.57 Myr). Slower scales are tried only where
  the record shows a slow motion (center scale, center-turns scale, F4's slow waves). The references (Codex,
  page-checked): `benchmark/DECISIONS.md` 2026-11-07 W36; the summary in `docs/physics/secular-zlk.md`.

## Figures

- **Nov 27 (author's FAIR-study points 1, 3, 5b, 7b; implemented by Claude, not yet reviewed by him).** REFERENCE
  PERIODS of every MMR row start with the expected libration period: `T₀ theory, own well` (the strength's
  `str_P_lib_theory_*`, at the episode's snapshots) and `T₀ theory, deepest` (new display columns
  `str_P_deep_theory_*`, `strength.deepest_well_period`: the global minimum of ⟨D⟩ at snapshots of the record's window,
  no observed swing read, so circulating rows have it; double precision, one attempt at the base L and the Hill guard of F, ≤ 0.14 s CPU a row on 1864 51M-50, 2013 AS27, GQ107; nothing decides on it). `own well` reads `nearest well` when F found no swing in it.
  Key facts say `observed period P`; Evidence `own period` reads `small-swing T₀ … from the observed cycles against
  T₀ theory …` with the cycles' P and the band allowed on T₀ (T₀ theory ÷ or × √10). When no snapshot's swing lies in
  the well (`centre_outside_well`, F fails), a first row `✗ in the well` names the failed criterion and the period and
  strength rows are – (not read), unless the ratio is implausible (rule 5s reads it: 385266 keeps its ✗); with some
  snapshots in the well, the strength row prints the ratio F read. An `undefined_phase` Why says why in measured words
  (near-circular orbit, ϖ lost, the λ part read cleanly), and a*, mean a − a*, σ̇ print `(not used)` there.
  Then (author on 7b: the text row alone is not enough) F's well test is drawn under Evidence A when some snapshot is
  outside the well: one panel per snapshot, ⟨D⟩(σ), the observed half-cycle as a bar, ● minimum, ▲ top, ✓/✗ with
  `crosses the top` / `misses the minimum by X°` (`plotting/well_snapshots.py`, drawn only when its count equals F's).
- **Nov 5 (author).** The right column has one place per block on every figure: header → Checks in the left half,
  Evidence at the top of the right half, then Caveats, Numbers, footer (`verdict_column_draw.SECOND_SUBCOLUMN`); Numbers
  groups in one order for every family; the time axis labeled under (b) too. 'a-scales' everywhere ('a-ranges' gone);
  ratio bands at the Numbers' rounding. American English in every printed text and in the docs; identifiers and CSV
  columns keep their names (`snake_words` turns them into American words). The independent text review (124
  findings) was applied file by file: failed checks are named by what was measured, the Why states each ruled-out
  alternative with its number.
- **Oct 15 (author).** One combined figure per row (layout V1, "everything on one screen"); every decision number on
  the right, also in the CSV.
- **Oct 16–17 (author).** σ̇ axis symlog σ̇/2ω₀ with the zero line highlighted; the plaque reads
  `STATUS · angle_status · CONFIDENCE`, "ends: …" last.
- **Oct 17 (author).** 33128 6N-7 kept as the example where FAIR fails.
- **Oct 23 (author).** a_res on top of panel (d); angle labels in [0°, 360°); header `episodes about X° (not this
  resonance)` for induced/kinematic rows.
- **Oct 24–25 (author).** a_res style B (width 1.3, alpha 0.8, halo); a* alpha 0.8 (`AXIS_LEVEL_ALPHA`).
- **Oct 27 (author, W24 Q6/Q8).** `PLOTS=combined` by default; output layout `confidence/status` by default; a command
  to regenerate the documentation figures is required.

- **Oct 31 (author, W28 g10-1b A, g10-1a A).** PLOT and SAVE default to `review` (queue in the CSV, count in the
  log), replacing nonzero; doubtful non_resonant rows keep a physical status. Implemented (E1): `review` = nonzero ∪
  `verdict.needs_review` (level medium/low, or action spot_check/review, or origin unknown); the level decides on its
  own, so a medium row whose action became `resample` stays in it (measured: by the action alone the benchmark gives
  539 rows, 1036 9J-2S-3 missing; by the level 540, the card's count). Columns `review_required`, `review_reasons`;
  save, release and plot share `DataManager._selection_inputs`; the counts are logged after the run, not before the
  figures (a body is analyzed and drawn before the next one).
- **Oct 31 (author, W28 right column: g10-2 A, g10-3 C, g10-4/4b A, g10-5 B, g10-6 B, g10-7 C, g10-8 A, g03-5 A).**
  The explanation is slotted bullets (verdict, σ, decisive, objection, cause, scale, change, orbit), the same for
  secular/ZLK; every rule and check prints `short name [id]` (ids of docs/libration-analysis.md, `RULE_NAMES`); the
  steps are questions with a "Why"; LIMIT ▼ rows come first (a failed cap margin is never ✗) and the arithmetic is two
  lines; a framed block 'Numbers behind this verdict' (DECISIVE, LIMIT, CONFLICT, UNMEASURED) sits over the table;
  the radial overlap with all eight planets' bands is one line; pendulum numbers are labeled in words with their
  source (observed / from observed cycles / theory); the cause line has three kinds (a driver whose regimes cover the
  episode, a candidate, none). Implemented by E2–E4, E6, E8–E11.
- **Oct 31 (author, W28 g03-6 A, g03-7 A, g02-9 A, g04-6 A, g08-8 A).** (l) draws each episode over its fill interval
  of (a); no empty (m) slot, a warning line says why FAIR is missing; an accepted run the status does not count is a
  gray strip `#id < floor` (episodes.csv `eligible`); the header names the other resonance by its role (owner,
  driver, neighbor); a secular cause is drawn as a line (pϖ on (j), slow intervals on (i)).
- **Oct 31 (author, W28 C13: g03-1 A, g03-3 C, g03-8 A, g03-9 A).** One 1:1 episode in parts: sub-regime brackets
  named by their well, a hatched `inferred` residence beyond the measured core (never on (l)), ▼ `kick` on (d), header
  `orbit: A → B`. Detail: resonances/plotting/CLAUDE.md, The author's figure decisions.
- **Nov 1 (E16).** Docs figures regenerated once after the code freeze; gallery 2306 renamed `secular-z1-unfinished-swing`
  (D6 makes it uncertain / insufficient_time), the TX9 caption follows its action extend (B9). The W28 rules have their
  doc ids (`rules.RuleInfo.doc_id`), new rows 2j, 5x, K3s, Pc, extend, ZF, FE, SZ.G, SZ.ei on the rule index.
- **Nov 4 (author, the right column redesign: go A, D1 A … D10 A; page `tmp/verdict_column_spec/review/page.html`,
  answers `answers.json`).** The visual part of the Claude Desktop spec adopted after a check; its science mostly not
  (wrong definitions and renames: `spec_review.json`). The column is ten blocks in one order for every family
  (`plotting/verdict_column.py`; reader's guide docs/reading-figures.md#the-right-column). D1 A: a number is printed
  wherever it is needed, no `↑` pointers (the CS11 pointer rule of Oct 31 is superseded: Why holds 2–3 numbers, the
  thresholds live in Checks). D2 B: the W28 tree's verdict only in the footer, always, as `W28 tree: status/level`,
  no agrees/differs (a red line would fire on 35–55 % of figures, by his own decisions). D3 B: rule ids as small gray
  tags on check rows; W-codes, column stems and flag names only in the footer. D4 A: the spec's status palette
  everywhere (`style.STATUS_COLOURS`; transient had contrast 2.85). D5 A: the `glance at (…)` chip names panels from
  one map input → panels (`verdict_vocab.GLANCE_PANELS`), to be reviewed by the author once. D6 A: the forced-wave
  veto keeps reason kinematic_libration; the text reads `origin_detail` (no new Reason for 4 rows). D7 A: the
  secular e-response stays out of Caveats until Q11 (it fails on 15 of 25 resonant secular rows, 13 combination
  angles). D8 B, with his note to simply make the figure taller: the figure grows downward first
  (`COLUMN_MAX_GROWTH_IN`), then Numbers groups and ✓ sub-checks are trimmed; Evidence is compacted, never dropped.
  D9 A: the package's terms with plain glosses (owner, kinematic, witness/leg/run/episode kept); only 'overruled by X'
  and 'not certain because …' adopted. D10 A: R0 with a also checks the period law in V_F
  (`SEPARATRIX_VF_PERIOD_LAW`, `SEPARATRIX_PERIOD_TOL` 0.2; Codex measured 0 pass→fail, 0 status or level changes,
  `tmp/r0-scale-2026-11-04/answer.md`).
- 2026-11-07 (the author, paper review item 17): a paper variant of the verdict figure goes into the package, plot
  option `combined.figure='panels'` (MMR and secular/ZLK): no title/header, legend or right column, no empty slot
  (an (l) without an accepted episode and an undrawn FAIR are left out, the rest lettered on from (k)), the margin
  labels right of the panels kept (the caption explains them), the page cropped (12.45 × 12.8 in). Default `full`.
- 2026-11-07 (W36, the author's items 1 and 4): the bottom row of the secular/ZLK figure is four squares: (i) the
  osculating portrait, (j) σ_f against its rate, (k) the filtered Charlier portrait (σ_f and e, or e and i for an
  Ω-only angle, low-passed at the decisive cutoff; R = sqrt(2(1 − sqrt(1 − e²))), Carruba, Aljbaae & Winter 2016
  Fig. 3B), (l) the same per accepted episode in the colours of (a). The legend moved to a band under the row; the
  paper figure drops empty squares and re-letters from (i). Both are for reading only: nothing in them feeds a status.
- 2026-11-16 (the author's go, pre-merge cleanup): panel (a) and (l) lost their drawing without the minimal policy
  (every accepted run filled, rejected runs as a grey strip with the reason letter T/F/C/O, '#id < floor'). Every
  analysis the package draws ends with the policy (`policy_marks` raises otherwise); 217 benchmark figures (one MMR
  example per kind of verdict and every secular/ZLK example) were pixel-identical before and after.

## Benchmark and process

- **Oct 13 (author).** A label belongs to its exact record (integrator, span, step, epoch); labels from other runs are
  hints only.
- **Oct 15 (author).** All configuration in `SimulationConfig`/`AnalysisSettings` (no separate parameter objects, no
  legacy code, readable names); benchmark code in the main repository; tests written by a context-free subagent.
- **Oct 15 (author).** Examples may be added freely, with honest label sources; reruns under 10 min need no approval,
  runs of an hour or more wait for the final stage.
- **Oct 16.** Agreement is measured against all author verdicts, not only the recent labels.
- **Oct 24 (author).** No new iteration until every disagreement is discussed; an iteration starts on his explicit go.
- **Oct 24 (author, D13).** R-AV: an old `author_verdict` in `candidates.csv` is not compared where a newer author
  label exists for the same record.
- **Oct 27 (author, W24 Q4).** Clones: interface B (orbit solution object + ensemble), 100 clones by default, weak
  NEAs start at the fit epoch (`.eq0`), non-gravitational parameters only flagged, the finder takes the cloud's
  candidates.
- **Oct 27 (author, W24 Q3).** MPC source: query by elements as for AstDyS; a separate module that can become its own
  package; a body at another epoch is integrated to the run date by default.
- **Oct 28 (author + main session, W25).** Clones: a run with clones resumes as a whole (one checkpoint
  `clones_state/`, cleared with simulation_state.json only after ordinary part and clones succeed: the old early clear
  re-ran every ordinary batch after a stop in the clones); the identity covers what was run, the starts are kept and
  compared bit for bit, a mismatch refuses. Q1: a finished one-simulation ordinary part is skipped (verdicts from
  summary.csv, coverage checked), never moved into another grouping. Q2: `ensemble-<parent>-results.npz` kept. Q3:
  restore reclassifies the nominal only and rewrites clones.csv's nominal columns; clones keep stored verdicts. No
  triage (docs/clones.md "Limits"). MPC: `MPC_LOOKUP=file_then_api` (default `file`) takes a missing identifier's
  nominal from get-orb without a covariance; names are documented by the MPC API, so no name mapping was added.
- **Oct 29 (Claude, W26 known gaps; not yet seen by the author).** Restore with recompute also rewrites the nominal's
  summary.csv rows (and mmr_numbers/episodes/candidates) in the run's folder, from the same verdict as clones.csv's
  nominal columns (`clone_store._rewrite_nominal_rows`): one writer of the verdict (`Simulation._finalise_verdict`),
  two projections that cannot disagree on disk. Clones are still not reclassified (Q3 kept): with `SAVE` other than
  `all` the saved clone series are a status-selected subset, so a recompute of those alone would bias the shares.
- **Oct 31 (author, W28 s-1 A, s-2 A, s-4 A; log entry by Claude, F5).** Card labels use
  `author:2026-10-31 (W28 <card>)` (the date of the answers: Claude's reading of s-2 A); the 30.10 blanket "certain
  resonant/transient: all correct" gives `author:2026-10-30` labels (Claude's reading); the s-2 rows that the later
  group answers supersede are listed in the log; the final review folder is discussed + changed + same_rule
  (`benchmark/tools/sort_figures.py --review`).
- **Nov 1 (Claude, W28 close; `benchmark/DECISIONS.md` 2026-11-01, second entry).** The card answers are implemented
  and measured: 49 status moves against `v2-w26-final` (co-orbital 34, mostly C6's single-leg rule; mmr2 9; secular 1,
  5026 by D5; ZLK 5 to −9 by D4/D10), 29 level-only moves, 7 L1 records; `KNOWN_DISAGREEMENTS.csv` goes from empty to
  32 rows (all W28, each on the review page); only E67 stays `known_fail`. Four post-F7 fixes changed no author
  decision (C14 speed, C16 union bound, owner edge cover, figure text). Open for the author: decisions d01–d16 and
  Codex's 9 serious findings (S1 42946 G4h edge and S7 VU6 edge-turn threshold are real bugs, not fixed before he
  discusses them).
- **Nov 2 (author; log entry by Claude, `benchmark/DECISIONS.md` 2026-11-02).** W29: the minimal physical policy
  replaces the W28 tree as the default (`CLASSIFIER_POLICY=minimal`; `v2` kept for comparison, pinned in the tests).
  Status from the geometry of σ_f; physics only vetoes, on a measured contradiction; the level from N cycles, the
  amplitude margin, the veto and stability, with no caps; everything else is a flag; extend only for an unfinished
  libration at the end, a deciding period too long for the record, or (Q5) a veto that needs a longer record within
  `MMR_NEXT_CHECK_SPAN_FACTOR` × T (else review); ZLK without a gate verdict keeps the geometry's status at ≤ medium
  with `gate_unavailable`. Why: the author found the tree over-complicated and his own labels noisy (09:57); the
  principles were agreed at 10:17. His answers to the results page: all defaults, plus Q18 (an alias circulation is
  certain on C5 and C2 full) and Q5 (clause C of extend; the action shown as a tag next to the plaque). The W28 review
  page answers became 70 label rows (`author:2026-11-02 (W28 review page…)`) and episode cases E100–E105; where a label
  and an accepted-by-default rule differ, `KNOWN_DISAGREEMENTS.csv` names the rule and the question (category
  `minimal_policy`, 100 rows).
- **Nov 14 (author; log entry by Claude, `benchmark/DECISIONS.md` 2026-11-14, last entry).** Three co-orbital fixes after
  his labels of four Earth co-orbital clones, one commit each: (1) rule `coorbital_well_core` (Codex's variant, not the
  designer's E1/E2 range test): a 1:1 run some of whose cycles miss the well keeps its well-holding cores, the first and
  last continued until sigma crosses the planet or L3 (g03-1), the core giving the cycle count; (2) the fallback floor
  of a run with a non-reflecting turn (amin07h + Codex's force-law witness); (3) `_mmr_t_last` reads the last turning
  point of any run, clipped to the window end. The secular/ZLK `apply_long_period` analogue is left for him.

- **Nov 16 (pre-merge review, Codex).** (1) `fcntl` is optional (`run_lock.HAS_FLOCK`): without it (Windows) the
  folder and table locks do nothing, as in 0.5.x, and the package imports again (main had no `fcntl`). (2) The 0.5.x
  keywords `integrator_corrector`/`integrator_safe_mode` (renamed `integration_*`) and `libration_period_critical`/
  `periodogram_critical` (old classifier) raise `TypeError` in `SimulationConfig` instead of being ignored (an ignored
  corrector ran with 17); `SimulationSerializer.restore` drops them from an old simulation.json (the benchmark's runs
  hold the last two). (3) Docs and skill: under the minimal policy `short_period_aliased` is a flag; the level drops
  and `action=resample` comes only where R-ALIAS-A withdrew a check (`rsp_short_period_unmeasured`).
- **Nov 20 (author; log entry by Claude, `benchmark/DECISIONS.md` 2026-11-20, second entry).** 709123 2J-1+0-1
  (2012 UO134) is resonant/high (answer 4: yes, fix it now): the G2c guard. A coarser reading of the angle may
  replace the fine one only when it is at least as well established as the resonance's own libration: a fine origin
  dynamic against a center-scale reading left unknown on an objection leaf (5a, 5a*, 5b, 5e, 5f, 5g, 5o; one set
  `mmr.decide.OBJECTION_LEAVES`, read by the policy too) keeps the fine verdict; the coarse reading goes to the slow
  scale and `geo_cs_displaced_*` (rule `centre_scale_displaced`, `LIBRATION_CENTRE_SCALE_OBJECTION_GUARD`). The
  mirror of the return condition of rejected rule (b): a measured support is not lost at another scale either. 709123:
  resonant/low (P 3.26 kyr, leaf 5g at W_c 1374 yr) → resonant/high (P_cyc 458 yr, slow scale 3.26 kyr at g − g5);
  the 22 G2c rows of the benchmark byte-identical. Rejected variants: [rejected.md](rejected.md).
- **Nov 20 (author; log entry by Claude, `benchmark/DECISIONS.md` 2026-11-20, third entry).** near_separatrix
  pattern B is fixed through its cause (answer 3: yes, through the cause; Codex's ε = 0.10 energy gap declined). The zone's
  strength modulation comes only from motion slower than `LIBRATION_CENTRE_CYCLES` × P_own (members only when their
  slow offset turns once; a record shorter than twice that: standing separatrix [1, 1], `zone_external_unresolved`);
  a revolution counts for pattern B only below its own rotating branch by `LIBRATION_STALL_RATE_TOL` with its top
  passage within reach. The rule is the zone's only: the frames of V_E keep the members' own fit (applied to them it
  cost R0 on 10 rows, UG22 10E-17 a moving center among them), and the ×2 guard compares pattern B only where G3 can
  read it, a record without librating episodes (compared on 17445 5J-2S-2 it flipped on turns reversing inside a
  libration). Moves: 564160 3N-4 100 kyr → non_resonant, 145480 1N-4 1 Myr → near_separatrix/medium; 523899 stays.
  Open: Btoptol vs Bor, 564160 at 50 kyr, 145480 (the last two answered below, fifth entry).
- **Nov 20 (Claude, after Codex's review of 84af9cd; `benchmark/DECISIONS.md` 2026-11-20, fourth entry).** Five
  defects of the near_separatrix fix, each fixed in its own physics, no new setting. F1/F2: the top passage is read on
  the turn's samples (`geometry.top_passages`): h at the slowest sample from the observed speed and V_E at the measured
  phase, in the frame of the energies; a turn that backs up at the top is read at its turning point, h = V/depth ≤ 1
  (a turning point at the top is a moment on or below the separatrix: it counts; `geo_stall_reversed_fraction`). The
  turn is found and placed on σ; the frame enters the energy only. F3: the members modulate the zone when their fit
  carries out of sample, on alternate blocks of the offset's cutoff (`zone.members_held_out_gain`, gain ≥
  `MMR_FORCE_MULTI_GAIN` both ways); in sample only → e^q with flag `zone_members_unresolved`. Measured before
  choosing: time halves −1772 on 31935 9M-16 (7 members, 1.08 turns), −1.14 on 65366, against 0.66/0.80 by blocks;
  17886 36M-61 (26 members on one turn) −2495 by blocks: unresolved. F4: one trend fit inside the edge-free window
  gives dK/K and Ω²; the oscillation, not e, is held at the edges. F5: the resolution is checked on the effective
  window max(external, W_c) on every branch (q ≠ 0): a librator on a record shorter than 6 P_cyc gets the standing
  separatrix and the flag; its cycles are classed against [1, 1] ± zσ_h (a flagged fallback). Full MMR benchmark:
  the same two moves as 84af9cd and nothing else (no level, R0 or cap change); 523899 stays near_separatrix (turning
  points 1.000), 709123 resonant/high, the 2J-1 pilot circulation. Rejected variants: [rejected.md](rejected.md).
- **Nov 20 (author's answers 17:03; log entry by Claude, `benchmark/DECISIONS.md` 2026-11-20, fifth entry).**
  Answers 1-4 accepted (1: 564160 agreed as a circulation). (1) 564160 3N-4 is a circulation:
  his 2026-10-17 acceptance of near_separatrix at 50 kyr is withdrawn; labels non_resonant/circulation on the 100 kyr
  and 300 kyr records (no level); the W18 test now asserts the circulation (8 of 10 turns slowest at the top, 3 of 10
  counted), the slow edge-case expectation is non_resonant. (2) 145480 1N-4 1 Myr is near_separatrix, pattern B
  (label, no level); second gallery example `near-separatrix-slowing`. (4) The standing separatrix [1, 1] ± zσ_h with
  `zone_external_unresolved` for a record shorter than its resolution window is an accepted convention. (3) Btoptol
  vs Bor: open, checked against the literature and Codex. No rule changed.
- **Nov 20 (Claude and Codex, the author's question 3: check the literature and Codex, reach an
  agreement; `benchmark/DECISIONS.md` 2026-11-20, sixth entry).** Btoptol stays: a regular rotation exactly on its
  rotating branch is a circulation even when its top passages lie within the energy noise of a standing separatrix.
  The literature defines the near-separatrix domain by behaviour (chaotic layer, regime switching: Murray & Dermott
  p. 448, Wisdom 1983 p. 68, Shevchenko 2020 p. 16), not by energy proximity; σ_h sits on its 0.02 floor in every
  row concerned, so "within noise" is a fixed gap of 0.04, a count-like convention. The literal OR (Bor) moves 3 rows
  (15807 4N-7, 523588 5N-9, 145480 100 kyr), all through the branch clause alone, out of reach; the narrower form
  (A ∧ ((D ∧ R) ∨ h_top ≤ 1 + zσ_h)) moves none. Code unchanged; one paragraph of `docs/physics/geometry.md`. Open
  for the author: a column-only overlap diagnostic (`separatrix_energy_overlap_fraction`), no status or level.
- **Nov 21 (author; log entry by Claude, `benchmark/DECISIONS.md` 2026-11-21).** 709123 2J-1 on the 20-kyr FAIR
  stage-1 record is resonant/high/libration ("one episode over the whole record; the split into two is wrong"), added
  as c0819 (`mmr2__709123__2J-1+0-1__stage1-20kyr`); v1.1.0 reads transient/high from a false break at 15.8-16.7 kyr,
  listed as a test-first known disagreement until the episode-detector fix. Requested (not done): when two librations
  are found, report the others and what drives them, as for induced libration. 523616 5M-4 (not in the benchmark):
  the author reads one episode 0-8.5 kyr plus one at 9-10.5 kyr; the package took the 155-yr forced wave as the
  cycles. The column diagnostic `separatrix_energy_overlap_fraction`: not needed for now (author).
- **Nov 21 (Claude, the author's go "fix the code, check with Codex and a subagent", `benchmark/DECISIONS.md`
  2026-11-21, last entry).** Three detector fixes, each a generalisation of an existing rule: G2u's edge reached by a
  bounded continuation (A7 at the record's edge, at most one cycle at the episode's slowest pace: 709123 2J-1 20 kyr
  resonant; 2003 TG2's 12.6-P stall stays out); the unfinished arc of an uncertain row as a candidate span `arc`
  (523683 2U-9 50 kyr); rule G1w `MMR_FORCED_WAVE_SCALE`, a forced-wave veto re-read at the theory's shortest
  libration T0_th/sqrt(x)/2 (523616 5M-4 transient/high). Only 709123 20 kyr changes status on the benchmark.
- **Nov 27 (Claude, the FAIR stage-2 verdicts the author doubted; Codex astra independent, not yet the author's
  answer).** The 8J-3 multiplet of 244504 and 642537 (libration ~45x faster than varpi - varpi_J) librates over the
  whole 50 kyr in the package's own moving well (c_th from direct averaging reproduces PILOT's fitted beta = 1.75; the
  leading coefficients give beta = -f1/(5 f0) = 1.74). Two generalisations, no threshold: G2u's chain span read in
  psi when it goes round in sigma (rule `union_span_in_well`: 2A plus the centre's travel is no turn; 244504
  transient -> resonant), and rule C never takes a record-covering catalogue reading away (`catalogue_covers`;
  642537 transient -> resonant, the member row stays transient). Benchmark: no row moves (neither fires there).
  Open, proposals only: rule q's edges in the same frame (511724 8J-3 -> transient), F's centre_outside_well as a
  veto (500732), a psi-frame episode detector with a member-resolution setting (279600, 527970).
- **Nov 27, second round (the author's answers relayed by the coordinator; `benchmark/DECISIONS.md` 2026-11-27).**
  P1: a run joined by rule q has no band in sigma (`_classify_run(frame_joined=)`, not the 1:1 joins in wells:
  439908's compound swing keeps its band, E106): 511724 8J-3 resonant/low -> transient/low. P2: no swing of the
  decisive episode in the theory's well (direct F fails with n_consistent 0, every half-swing < pi) keeps the tree's
  uncertain, flag `outside_well` (Codex: uncertain, not non_resonant, while an untested stretch or a non-adiabatic
  well remains): 500732 and three unlabelled benchmark rows (482824 19N-32, 523672 13N-16, 87555 4N-5) transient/low ->
  uncertain. The stall diagnostic `stl_*` (`mmr.stall`, `MMR_STALL_SMOOTHING_REV`) and its Why. P3 (episodes in the
  moving well) stopped at the design: Codex's review forks it (branch continuation with saddles, TPs read in psi,
  epsilon_c = |c_ddot|/omega0^2 and epsilon_w gates, member overlap by widths S_pq, lift-only layer); eight examples
  c0823-c0830 added (five author labels, three Claude + Codex readings), episode cases E127-E134.
- **Nov 27, third round (Claude; the author's agreed changes of 2026-11-27, relayed by the coordinator;
  `benchmark/DECISIONS.md` 2026-11-27, third entry).** (1) Node terms: notation (positional λ+ϖ+Ω or markers p/n),
  the angle and its elements from the invariable plane, nodal keys positional; a nodal winner of a two-body scan is
  accepted (`MMR_SUBRESONANCE_NODAL_ACCEPT`; test E reads the planar multiplet and rejects planar members only;
  three-body nodal winners stay candidates: 2003 UG22 8M-4S-7 went resonant/certain against the author's
  non_resonant). 462672 8J-3 resonant via 8J-3-1+0+0-4 — but only with P3's lifted episodes as scan windows (without
  them test A is not measured and the scan is undetermined). `7J-2S-3+0+0-1+0-1-1` sums to −1: refused, reported.
  (2) P3 (`analysis/residence.py`, rule G2w, Codex's design): continued minimum with saddle mergers, outer barrier =
  global maximum, psi's own TPs, eps_c/eps_w ≤ 0.1, member overlap S ≥ 1, period law and a swing per cycle; cycle
  classes holds / contradicted (beyond sqrt(x)) / weak (untested, A ≥ 45°, valid well) / small / not measured.
  **Lift and reject only, catalogue rows only**: a first version made the residences the episode source and moved ~70
  benchmark checks of stationary records (AS27 split at small untested cycles); a member row reading the composite well
  handed 642537 the member's reading through rule C. Lift = the pieces of a holding span outside every accepted run of
  sigma (150539's 0.4–14.4 kyr); reject = an accepted run a valid crossing passes, the well valid over it, no holding
  span over it (652664; 33128's crossings over a half-invalid track no longer reject). G4w (no episode): terminal
  capture -> extend; barrier never crossed (valid well, nothing merged) -> insufficient_time; a weak-only residence ->
  few_cycles (a loop not measured is no evidence: 29M+50 went uncertain). (3) Fix 2 (`LIBRATION_WHOLE_RUN_PSI`) is
  built but OFF: on the benchmark it joins the slow edge cycles the author counts apart (31935 E77/E78, GQ107 E01,
  TK14 E51/E52, 2002 XA high -> certain). (7) mu of the element frame in a <-> n (`context.PRIMARY_MASS_RATIO`), a
  no-op on heliocentric records. 755047 10J-3 stays uncertain (both loops fail eps: 0.20/0.15, 0.11/0.11). Codex's
  review of the implementation (round3/codex/ANSWERS.md): accepts 755047 uncertain and small holding cycles as
  low-confidence lifts; asks to establish applicability before calling a cycle contradicted and to drop the 45° floor
  (both would move 476403/598244 against the author: open question), to scope lifts/rejections locally (done for
  lifts) and to verify branch/barrier identity before rejecting (open). Rejection needs a net revolution relative to
  the valid well inside the run (`_passes_over`: 33128's out-and-back excursion, A 171 deg, keeps its episode). Final
  heliocentric gate: 16017 angle_status `unreviewed` in KNOWN_DISAGREEMENTS; E40 (182223: fine psi cycles lifted, G2c
  not reached), E78 (31935 +2+5: slow cycles 5.2-31.4 kyr lifted, the same move that makes 150539 resonant) and E131
  `known_fail`, questions to the author; unlabelled 482824 uncertain -> non_resonant/high; 527970 (Claude + Codex
  reading) transient -> non_resonant; five per-record benchmark tests of other mechanisms run with P3 off. Measured at
  eps 0.15: 755047 -> transient/low (on sigma's 6-deg episode, not the psi loop), 500732 -> non_resonant/high.
- **Round 3b, P3 never degrades a sigma episode (2026-11-27, the author's review of round 3: "all got worse";
  `benchmark/DECISIONS.md` fourth entry of the day).** Rejection (`residence._passes_over`) now needs the moving-well
  model over the whole run (`_adiabatic_over`: valid at every node, eps_c/eps_w <= `MMR_WELL_ADIABATIC_EPS` in every
  one-period window) and one-way cells of sigma_f relative to the barrier at sigma's TPs: 755047 (eps up to 3.2),
  16017, 500732, 719 and 120348 keep their sigma runs; 482824 (crossings both ways: a swing about the theory's top)
  is uncertain again; 652664 and 527970 stay rejected. A lift needs `MMR_WELL_LIFT_SIGMA_TURNS` = 2 sigma TPs inside
  the piece (511724 17-22 kyr had none: E131 passes; 709123, 180096, 462672 lose tiny lifts). P3 runs on the main
  pass only (not at the G2c centre scale, not in inner passes) and a main pass whose librating episodes are all lifts
  still runs G2c (`analyse._lifted_only`): 182223's 25.8-64 kyr G2c reading is back (E40 passes). 16017: the author
  accepts episodic or circulation (label `episodic|circulation`; the gates read `a|b` as alternatives). 527970
  non_resonant/medium is now his label. Vs HEAD only 279600 (medium -> low) and 527970 move on the benchmark; gate
  630 passed. Open: 31935 E78 (known_fail) — its lift 5.2-31.4 kyr (8 sigma turns, psi P/T 0.91-1.04, eps <= 0.057)
  is the same move that gives 106765/332543 their agreed transient/low; by sigma closure 31935 is the cleaner case and
  Codex (blind) finds no visual rule separating them: the author decides. Fix 2 stays off (Codex: split first, lift in
  the gaps, keeps the slow/fast boundary). 2003 UG22 three-body nodal winner: not accepted, a question.
  279600's medium -> low comes from R0 (the energy check becomes measurable with the lifted second episode and fails),
  not from the lift's cycles: open whether a lift may lower a sigma-decided level. The per-record tests of 482824,
  16017 and 182223 run with P3 on again; only the 31935 member-selection tests keep it off (E78).
- **Round 3c (2026-11-27 night; the author's answers to round 3b, decided with Codex and an independent subagent;
  `benchmark/DECISIONS.md` round 3c).** 31935 E78: the author accepts the lifted 5.2-31.4 kyr episode; Codex (blind)
  finds no physical reason against (the sloping baseline is the stable point moving): E78 rewritten to two episodes,
  no known_fail left. 755047 label -> uncertain. 2003 UG22 8M-4S-7 -> resonant/certain: three-body nodal winners are
  accepted (`subresonances`: the two-body restriction dropped). A lift may not lower a level: Codex said it may, the
  independent subagent said not (the R0 failure appears only with the lifted cycle: X R^2 0.96 / law 1.15, Y 0.78 /
  1.24, so it counts against the lift); split, no two-sentence argument for lowering survived, so the energy reads a
  lifted episode's cycles as diagnostic (`zone._run_of_turning_points`): 279600 back to medium. Vs round 3b only
  279600 and UG22 (+ its member row) move.
- **Nov 28 (the author: Jacobi everywhere, no heliocentric records; done by Claude).** `benchmark/data/examples` holds
  the 866 Jacobi records, the heliocentric ones are kept aside (`examples-helio-2026-11-27`). The four
  fixture-free-omega ZLK examples left the benchmark (their suffixed records stay; E57 removed, E56 covers it). The
  author relabelled the 118 records that left their old trajectory (`author_label_decisions_2026-11-28.csv`); the
  frame changes on the same trajectory (138537, 385266, 523683) are `frame_change` rows, not relabelled, and the
  per-record tests whose claim they removed are strict xfails; tests pinned to numbers were re-pinned, tests on
  records with another trajectory repointed or dropped (benchmark/DECISIONS.md 2026-11-28).
- **Nov 29 (round 7, after a /simplify pass and an ad hoc audit; the author's answers 1-4, then Claude and Codex
  decided the rest; `DECISIONS 2026-11-29`).** The disabled fix 2 (`LIBRATION_WHOLE_RUN_PSI`) removed
  (`dev/rejected.md`). `MMR_WELL_LIFT_SIGMA_TURNS` stays a definition, not a capture threshold: a psi loop in an
  acting adiabatic well is a capture even when sigma is monotone, but then no episode of that angle is visible (the
  `res_*` columns keep it). F6g reads every planetary inequality whose wave in the planets' own longitudes is at least
  `MMR_PLANET_INEQUALITY_MIN_ARCSEC` = 30″ (a convention in the empty gap 4.5-137″: the great inequality, 2808″, and
  Uranus-Neptune 1:2, 301″); reading all five commensurabilities moved 2003 TG2, 16126 and broke E46 through period
  coincidences. Codex objected that a wave in the planets' longitudes is not the force on the body; the figure now
  says "an unconfirmed ripple at the period of ..."; the body's predicted response as the criterion is open. G5w and
  the P2 arc baseline are computed by the tree (`MMRAnalysis.slow_swing_arc_baseline`), the policy only reads them.
  The tail cut of a two-body angle with P3 needs sigma_f to cross the moving well's outer barrier between the core
  and the tail and to stay beyond it (no crossing, no cut); where the well cannot be read, the ratio rule and the
  geometric segmentation stay (1865). No benchmark row changed.
- **Nov 29 (round 8; the author: option A, with Codex).** Panel (b) labels another subresonance's or owner's angle at
  its right edge, as (j) does. A sigma run that P3 rejects as `barrier_crossed` stays a candidate
  (`geometry.short_runs`): drawn faint, counting nothing, capping the level as a near episode (medium), still
  `accepted=False` (755731 11J-5: psi advances 1.9 turns over the run, eps ~ 0.07: a forced passage, not a capture;
  the well objects but does not erase what sigma shows). Every short run is judged on its own
  (`mmr.decide.near_episode_runs`: period not below the floor less the thin band, centre less than one turn) and
  each that passes is a candidate; the cap reads the longest (755731: candidates 1;2;3). No new threshold. Benchmark
  against v2-w38-r7: 652664 1M-3 non_resonant high -> medium, 527970 9J-4 candidates 0 -> 0;1, both agreeing with
  the author; secular/ZLK unchanged.
- **Nov 30 (P3 lifts, after Codex's review of two failing slow tests; done by Claude).** The synthetic w18 record
  (a centre running against the well's, the saved elements giving the reversed well) and the w9 catalogue row (the
  librating member plus varpi_J - varpi, circulating) both had episodes lifted from residences that held most of their
  cycles while psi's centre ran 230-265 deg across the cell. A lift is now a libration of psi about that well: psi's
  full-cycle centres over the run of psi that holds the piece (cut by untested cycles only) pass the centre test a run
  of sigma must pass not to be `centre_moves` (`geometry.centre_holds`: bands overlap, or modulated with
  LIBRATION_CENTRE_RETURNS_MODULATED / LIBRATION_MODULATED_RANGE_MAX_RAD; no new setting). The run, not the piece: w9's
  2-3-cycle pieces pass the band test alone, as a short window of a rejected sigma run would. A holding span is no
  longer bridged across a contradicted cycle. The terminal capture needs its first half-swing to go through the well's
  minimum (w9's 60-deg swing about the barrier after its 15th crossing was read as a capture). Column
  `res_centre_moved`. Benchmark against v2-w38-r8: 435092 1M-2+0+1 resonant/high -> uncertain/insufficient_time
  on the first version (its psi centre swings about +-75 deg at the ~36-kyr e-cycle: two returns in 50 kyr where
  the count needs three; bands miss by 9 deg; measuring from the double well's middle only moves that to 6 deg). The
  author chose (2026-11-30): in a residence never left (no crossing at either side) a centre that turns back at least
  once is a modulation, not a drift, and passes; a centre drifting one way inside the cell stays refused (synthetic
  test). Rejected: exempting a never-left residence from the centre test altogether (lifts the one-way drift); the
  secular turning-centre rule in psi (435092 misses its swing cover by 2-4 deg). 435092 is back to resonant/high;
  315180 11J-5 loses `zone_edge_cycle` (its lift starts after the contradicted cycle).
- **Nov 30 (round 9, step 1; the author's answers 5a and 1b, done by Claude with Codex).** (5a) A comparison that can
  only add a doubt is read with the thin band and stands on the row's ledger: `Ledger.compare_setting_within_band`
  holds a thin miss of a convention and writes both readings (the hand-written forms `near_episode_floor`,
  `_eligible_floor`, `turn_reflects_within_band`, `_travel_thin` are the same reading). Rule end_arc_extend reads its
  two conventions so (733736 1M-3+0+2, FAIR run 3: 13.9 kyr after 7.0-kyr revolutions, 1.993 against 2, had missed
  on a scratch ledger). The minimal policy had turned the cap `record_ends_unresolved` into a flag that nothing read
  (729890 9J-4 held it and stayed high without an action); it now reads the cap as the stretch it names: the end arc a
  candidate span 'arc' (non_resonant at most medium) and extend clause A5 (A1/A2/A5 = C14's leg/half/slowdown) —
  this replaces the dead cap, no new threshold. The other scratch ledgers feed statuses or triggers (F6/B6b/F6g
  predicates, kinematic routes, subresonance triggers and screens, the QS trigger), not caps: unchanged. 733736
  integrated to 100 kyr: the 50-kyr end arc is a reversal of the slow circulation; transient/low (one 1.5-cycle
  episode at 85.7-95.1 kyr, the energy objection, F with no snapshot in the well), extend to 200 kyr. (1b) Codex
  (independent) confirms: members can read bounded at once only when their difference Delta is bounded or slow over
  the window; then it is one composite-well libration seen in several frames (246843 9J-4, 486159 3J-1: periods
  from the projected first harmonic 515-661 / 795-997 yr against 530-683 / 781-977 observed); 462672's Delta winds
  6.9 turns during the member's libration. `status` stays the commensurability's; additive measured columns
  `argument_status`/`_confidence`/`_reason` are the row's own angle (`analyse._argument_reading`: on a rule-C row the
  angle analysed again with the member scan off; 462672 8J-3+0-5 transient/high). The figure's plaque is that own
  reading, the line under it `multiplet …: STATUS · librates best: …`; the Why/Key facts no longer call a rule-C
  row's uncounted stretches a libration. Codex: "librates best" names the best-confined angle, not a proven cause.
- **Dec 1 (round-9 audit, done by Claude with Codex; no behaviour change).** Correction of the entry above: the older
  hand-written thin bands (`near_episode_floor`, `_eligible_floor`, `turn_reflects_within_band`, `_travel_thin`) are
  not the same reading as `compare_setting_within_band` (other scope, bounds or ledger entries;
  `resonance/analysis/CLAUDE.md`) and stay as they are. What the audit found and left for a decision:
  `dev/status.md`, "Open after the round-9 audit".
- **Dec 1 (round 9, step 4a; the author's answer 4a "read short bounded stretches in the frame of the computed well",
  design `step4a-design` reviewed by Codex; done by Claude).** P3's cycle is now one revolution of psi about the moving
  well's bottom: four quarter-turns alternating a crossing of psi = 0 (read in the residence's cell) and a turning
  point of psi. Type A from a turning point (three TPs on alternating sides) replaces `closure_ratios` inside P3; type
  B from a crossing (two TPs bracketed by bottom crossings) is the phase return taken at the section psi = 0. Every
  window of five events is a witness, overlapping witnesses count once in the episode convention ((n_TP - 1) / 2 of a
  block, at least 1); a revolution is read only where every node of the well over it is valid. The frozen well's time
  is taken leg by leg (`WellLegs` replaces `LoopTheory`: each quarter-turn at its own turning point's energy, A 1:2:1,
  B 1:1; the a swing from the mean bottom speed; Codex rejected an equal-weight mean of loops). The validity of the
  computed track over one revolution is its physical tests (valid nodes, eps, member overlap, period and a swing),
  never `well_track_valid`, which is degenerate on one cycle centre. A lone revolution's span is its own (not
  stretched to the barrier crossings). On a 2-TP run over which the well is valid and adiabatic, sigma's phase return
  gives way to the type-B revolution (`_well_reads`); it stays for 1:1, three-body and member rows, G2c and inner
  passes, regimes before the last jump. F's snapshot test reads an episode accepted in psi in that frame (`well_frame`:
  psi's own half-cycle shifted by c(t), the descent seeded at c(t)). G4h is kept. No setting added or removed. FAIR
  run 3 against df51846 (`reclass_r9s6_base` -> `reclass_r9s4a`): 189880 9J-4 and 402762 9J-4 non_resonant/high ->
  transient/low (type-B revolutions, P/Pth 1.04-1.10), 466855 11J-5 -> transient/low (A, leg-wise P/Pth 1.14; 1.22
  with the old loop), 711914 7J-2, 744844 1M-2, 92178 11J-5 uncertain -> transient/low (new holding revolutions on
  rows the prototype did not scan), 341219 9J-4 reason geometric -> dynamic (F passes in psi), 91021 11J-4
  insufficient_time -> circulation (its weak cycles were swings on one side of the bottom, no revolution: the G4w
  unresolved residence went), actions only on 137798, 625570 (a new end lift: extend) and 315180 (its end swings of
  -26..-5 deg about a centre 15 deg off c(t) are no revolution: no end lift, no extend). 462672 8J-3 resonant/certain
  -> transient/high and its nodal member row gone: one type-A revolution (8.26-12.58 kyr) is 0.796 of the frozen
  well's leg-wise time (0.802 with the old loop) against SEPARATRIX_PERIOD_TOL 0.2, so the lift starts at 9.27 instead
  of 8.26 kyr and the subresonance scan of that window no longer accepts the nodal member (the trap noted under P3);
  the angle's own reading (`argument_status` transient/high) is unchanged. 413228, 601540 get their extra loops
  (lifted episodes) without a verdict change; 46598 stays transient/low (F now passes in psi, V's force-law objection
  holds the level). Deferred: the barrier break in `split_runs` with the deletion of rule q, and Option W-F (dev/status.md).
  Benchmark against v2-w38-r9s6 (df51846; secular/ZLK unchanged): 15874 5N-23 non_resonant/high -> transient/low (one
  type-B revolution 63.9-84.1 kyr, P/Pth 0.94, a 1.29, eps 0.0002: against the author's label, the design's open
  question; Codex: a period and a peak-to-peak a can match a forced oscillation), 527970 9J-4 non_resonant/medium ->
  transient/low (a type-B revolution 21.3-24.5 kyr, P/Pth 1.16, a 0.95, eps 0.012; its `barrier_crossed` run at
  3.5-6.4 kyr stays rejected: against the author's label), 27011 4M-7 transient -> resonant (type-B revolutions after sigma's last episode inside
  a residence never left: an end lift 91.1-96.6 kyr, so the union covers the record: against the author's transient),
  462672 8J-3 (as on run 3); 598244 11J-5 circulation -> insufficient_time (an unresolved non-adiabatic residence
  8.5-20.0 kyr: the tree says uncertain/insufficient_time, the policy keeps non_resonant/high), actions of 315180
  and 65366. No new `barrier_crossed` rejection (benchmark and run 3); the controls 37908 and 323879 are unchanged.
  `union_gap_in_well` now fires on no row: 315180's gap 6.05-10.09 kyr is a lifted revolution of psi (its per-record
  test asserts the rule and fails; its verdict is unchanged). The phase-return episodes of 1997 GK3 (x2) and 34706
  7J-2 are now type-B lifts of the same period (318.6/317.6 against 318.6/320.1 yr; 1691 against 1692 yr); 6489 is
  untouched. Cost: P3's `member_overlap` per witness doubles with the B windows: 4177 and 1362 2J-1 take 12-14 -> 21-23 s
  CPU (open).
- **Dec 1 (the author's answers to the round-9 summary).** Steps 1 and 6 accepted; step 4a merged with every verdict
  it moved: labels (`author_label_decisions_2026-12-01.csv`) 1863 7J-2 transient/high, 15874 5N-23 and 527970 9J-4
  transient/low, 27011 4M-7 resonant, 462672 8J-3 transient (the leading member's figure; a phase-resolved restoring
  test of 15874's revolution was asked for as a look, not as a condition). Test 315180: the gap is read in the well or
  covered by a lifted revolution. 2a postponed. The audit's open items go in one step with the benchmark. 733736 is
  not extended. Figure: the action chip stays beside the level on up to two lines (a number keeps its unit), and goes
  under the plaque only when two lines do not fit (733736's 'extend to 100 kyr' had dropped under it).
- **Dec 1 (round-9 audit applied, the author's "in one step"; Codex reviewed the diff).** The never-left lift needs
  a residence that is the whole record and the modulated range bound (`MMR_WELL_RECORD_CENTRE_RETURNS`, 1, a
  convention): 435092 keeps its lift, 385533 7N-12 300 kyr loses one (centre range 203 deg at 52-deg half-swings;
  verdict unchanged, from G2c). A terminal capture's first half-swing changes sign within one visit of its cell.
  `MMR_COORBITAL_TURN_ZONE_MAX` is a convention (four 1:1 rows get a thin G4c margin, nothing else moves). A5 reads
  the arc's own travel. `best_episode` ranks by the level N and core allow. The own-angle plaque only where the own
  reading ran. Benchmark against v2-w38-r9s4a: no status, level, reason, action or episode change.
- **Dec 1 (the author on the strict xfails).** The four Jacobi-frame xfails re-pinned to the Jacobi reading (138537,
  385533, 182223; 145480's edge rule on a synthetic record). 37087 3J+8S-3: kinematic_libration at the secular cycle
  accepted (K3s; the slow libration check fails, a does not follow the slow swing). W16: the independent tests read
  the outcome (episode, verdict), not the jump locator's jumps (the locator joins reversals 250 yr apart; the verdicts
  are right). 2003 TX9: resonant over the whole record (or two episodes), the p_c fragility deferred unless simple
  (dev/status.md).
- **Dec 15 (the author on 56232 2(g-g6)+(s-s6) at 40 Myr).** The two libration-like stretches of the wrapped angle
  (16.5-22.4 and 32.3-37.6 Myr) are half-swings of a circulating angle near the separatrix of 7343's libration (each
  followed by ~2.9 turns the other way; Codex and a Claude analyst agree): non_resonant/high, benchmark example c0852
  and episode case E135 (no accepted episode). Cost: 1 s of the 6-s secular/ZLK reclassification.
- **Dec 24 (the author 2026-12-17 on 269363 2J-1, FAIR stage 1, 20 kyr: a circulation that pauses, non-resonant; open).** The
  package reads uncertain/baseline_needed: sigma goes round 49 times with five short pauses, each one type-B revolution
  of psi of ~306 yr; four are contradicted or miss the period law, the fifth (11.8-12.6 kyr) is weak (eps_w 0.14 >
  MMR_WELL_ADIABATIC_EPS), so G4w reads its residence as untested (few_cycles) and the end witness (0.88 rev after the
  last pause) keeps the row uncertain. Three criteria for "a loop passed through is a pause" were tried and none was
  kept (Codex's review): one untested revolution alone (a one-cycle capture at the well's own period becomes
  circulation); plus a miss of the frozen period law (a frozen law read on the cycles the model calls not frozen; an
  integrated time-dependent pendulum's captured loop passes it); plus a loop faster than any libration of the wells it
  passes (the Sturm comparison bound 2 pi / sqrt(max V'/psi): on the real 2J-1 profile V'/psi exceeds V''(c) by up to
  5x, and the loop is only 13 % faster, inside the grid's error). The record is benchmark example c0853 with the
  author's label; the disagreement is listed (`KNOWN_DISAGREEMENTS.csv`, open_question) and episode case E136 is
  `known_fail` until the author decides (dev/status.md).
- **Dec 24, later (the author's answer on 269363 2J-1: a lone loop is a pause; and on the secular e-response).**
  - *The pause* (`residence.is_pause`, `MMR_WELL_PAUSE_REVOLUTIONS` = 1, a convention). A residence the angle passes
    through (crossed at both sides the same way), with no holding cycle and untested cycles of at most one counted
    revolution, is a pause of the circulation, not a stay G4w reads as few_cycles. A one-cycle capture the well cannot
    test reads the same and goes with it; that is the author's choice over Codex's objection above. The
    phase-resolved restoring test was measured first and does not separate the two: over every cycle of the 334
    two-body benchmark rows, the share of psi_dot's swing that the mean-motion part (a) carries is 0.93 or more on 99 %
    of holding cycles, but about 0.2 on 269363's five loops, which the perihelion term turns (varpi fast at e 0.06).
    17346 2J-1's episodes (the author's transient/high, e 0.04, four or five loops each) are turned by varpi the same
    way (a share 0.11-0.16). So varpi-turned loops can be a resonance; what sets 269363 apart is one loop per pause.
    Moves: 269363 uncertain/baseline_needed -> non_resonant/circulation/medium (extend), the author's label; 598244
    11J-5's tree word (insufficient_time -> circulation), status unchanged. E136 passes; the known disagreement is
    cleared.
  - *The secular e-response* (`check_secular_e_response`, a column). It is read at its own cutoff,
    `SECULAR_RESPONSE_CUTOFF_FACTOR` (3) x P_c, at most the decisive libration period /
    `SECULAR_RESPONSE_LIBRATION_CUTOFFS` (1.5) (column `rsp_cutoff_yr`). At P_c, the forced waves the filter lets through
    (gain 1/17 at P_c/2) fill e_dot, because the derivative multiplies each wave by its frequency: 7343 2(g-g6)+(s-s6),
    R^2 0.03 at P_c and 0.97 at 3 P_c. On the secular benchmark it now passes 25 of 26 resonant rows (was 9), 6 of 11
    transient (was 4), 4 of 11 non-resonant (was 0) and 1 of 17 uncertain (was 0). A window shorter than
    `SECULAR_RESPONSE_MIN_WINDOW_CUTOFFS` (1) response cutoff is not measured (Codex: 9068 s-2s3+s4 and 313701
    g-g4+s4-s6, windows of 0.1 and 0.4 cutoffs, fitted R^2 0.99-1.00 on nothing): not_measured 5 -> 7. The
    non-resonant rows that pass are circulations near the resonance: the column says whether the term drives e, not
    whether sigma librates (Lagrange's equation holds on both sides of the separatrix); a kinematic libration (e on a
    circle of constant radius) fails at any cutoff. It changes no status, level or episode. The panel (g) and the
    footer say so; it stays out of Caveats.
