"""Residences of an angle in the theory's moving well (P3, v1.1.0 2026-11-27; MMR two-body only).

The well of a two-body angle (the directly averaged <D>(sigma), `mmr.centre_track`) moves when the slow elements
change; its stable point c(t) is a local minimum followed continuously along the record (`RecordWell`), and the
orbit can leave it only over the outer barrier b(t): the global maximum of <D> (c +- pi for one harmonic; the outer
top of a double well, never an inner top that a horseshoe-like swing passes). In psi = sigma - c(t):

- a crossing is a pass of sigma_f through b(t) + 2 pi m where the well is valid; a crossing where it is not (no
  minimum, a quadrature that does not converge, a close approach) says nothing about an escape: it is merged into the
  residence and counted (`WellResidences.merged_yr`);
- a residence is the stretch between two crossings, or a crossing and the window's edge;
- a cycle is one revolution of (psi, psi_dot) about the well's bottom (round 9 step 4a, 2026-12-01; the author's
  4a, Codex's review): four consecutive quarter-turns inside one residence, alternating a crossing of the bottom
  (psi = 0, read inside the residence's cell, `WellEvent`) and a turning point of psi itself (not the TPs of sigma: at
  a TP of sigma psi_dot = -c_dot) on the side the crossing went to. Type A runs from a turning point to the second
  next (three TPs of alternating sides: each half-swing goes through the bottom; this replaced the closure of
  `geometry.closure_ratios`, which in psi, whose centre is known, is the same question asked of the cycle's own
  midpoint), type B from a crossing to the second next in the same direction (two TPs of opposite sides: the phase
  return taken at the section psi = 0, which needs no level grid or tolerance; 189880 9J-4's events between two
  barrier crossings). Every revolution between the ordered events is a witness; overlapping witnesses count once
  (`counted_revolutions`, between turning points as every episode counts). A revolution is read only where every
  node of the well over it is valid (no merged crossing, no change of cell). It holds when the moving-well model
  applies and the a answers: the well changes slowly over it (eps_c = |c''| / w0^2 and eps_w = |w0'| / w0^2 at most
  MMR_WELL_ADIABATIC_EPS, Codex's convention:
  ~0.1 rad of inertial displacement and ~10 % change of frequency per inverse frequency), the two strongest planar
  members overlap (S_pq = (w_p + w_q) / |a_p - a_q| at least MMR_WELL_MEMBER_OVERLAP_MIN, Morbidelli 2002 ch. 9: below
  it one member's island stands alone and the composite well is not the orbit's), its period is the frozen well's
  within SEPARATRIX_PERIOD_TOL (the period law of R0) and its a swing the well's within MMR_STRENGTH_CHECK_RATIO^(1/2).
  The frozen well's time is leg by leg (`WellLegs`): each quarter-turn is the leg between the bottom and its own
  turning point at that turning point's energy, in the well's real profile (A weights its three turning points
  1:2:1, B its two 1:1); the a swing is 2 x the mean bottom speed of the four legs / |c|. The validity of the
  computed track over one revolution is these physical tests, not the statistics of fitted cycle centres
  (`geometry.well_track_valid` needs two centres and is degenerate on one cycle);
- a cycle whose frozen loop is off by more than that factor in period or a swing is contradicted (no slow change of
  the well explains it: rejected.md keeps T_obs < T0 alone from being an argument, this is the strength check's own
  bound); a cycle the model cannot test (eps above the convention, the members resolved, a loop not measured) is
  weak: it says nothing either way;
- an episode is a span of a residence holding at least one cycle that holds (`WellResidence.spans`): from its first
  holding cycle to its last, out to the residence's bounds where no untested or contradicted cycle lies between (such
  a stretch is not bridged: Codex P3, 511724 keeps two cores; 2026-11-30 for a contradicted one) and the span holds
  more than one revolution (a lone revolution shows no libration beyond itself: it is bounded by its own events,
  Codex 4a); its turning points
  are those of sigma inside it (or of psi when sigma has too few), its frame psi; it is lifted only when psi's centre
  passes, over the run of psi that holds it (cut by untested cycles only), the centre test of a run of sigma
  (`psi_centre_holds`: bands overlap or a modulated centre), or, in a residence never left (no crossing at either side),
  when psi's centre turns back at least once (a modulation, not a drift: 435092 1M-2+0+1), else it is no libration
  about that well (`WellResidences.centre_moved`);
- a residence with weak cycles only is unresolved (`WellResidences.unresolved`): the decision reads it as a stretch
  the model could not test, never as circulation (500732 0-17 kyr, 755047); but not a pause (`is_pause`, 2026-12-24,
  the author's 269363 2J-1): a residence passed through, crossed at both sides the same way, with no holding cycle
  and untested cycles of one revolution at most is a loop of a circulation, not a stay (a one-cycle capture the
  well cannot test goes with it, the author's choice).

The geometry (`geometry._measure` through `apply`) lifts and rejects only (Codex P3; the first version replaced the
runs of sigma and moved some 70 benchmark checks of stationary records): a holding span where no accepted run of
sigma is becomes an episode, and an accepted run that a valid crossing passes, with no holding span over it, is
rejected (`RejectReason.BARRIER_CROSSED`): a swing that goes over the outer barrier of the well is no libration in it.
One closed cycle is a candidate libration, not a proof of
trapping: the level reads the episode's cycles as for any episode.

Pure: the model of the well is the caller's (`RecordWellModel`); no Body/Simulation imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import List, Optional, Protocol, Sequence, Tuple

import numpy as np

from resonances.resonance.analysis import geometry as geo
from resonances.resonance.analysis.settings import AnalysisSettings
from resonances.resonance.analysis.verdict import CheckValue

NAN = float('nan')
TWO_PI = 2 * np.pi

# why a closed cycle of psi does not hold (`WellCycle.failed`; '' = it holds)
CYCLE_ADIABATIC = 'adiabatic'
CYCLE_OVERLAP = 'members_resolved'
CYCLE_PERIOD = 'period'
CYCLE_NOT_MEASURED = 'not_measured'
CYCLE_CONTRADICTED = 'contradicted'
CYCLE_SMALL = 'small_swing'  # untestable and below MMR_A_RESPONSE_MIN_AMP_DEG: no evidence either way, not weak
# the model exists but cannot test the cycle (the well changes too fast, or one member stands alone): weak evidence that
# the angle stays in the well; a loop not measured (no well, a quadrature that does not converge) is no evidence at all
WEAK = (CYCLE_ADIABATIC, CYCLE_OVERLAP)
UNTESTED = WEAK + (CYCLE_NOT_MEASURED, CYCLE_SMALL)
# a span of holding cycles is not bridged across these: the untested ones and a cycle that contradicts holding
# (2026-11-30: bridging it let w18's and w9's spans run over cycles no slow change of the well explains)
BREAKS = UNTESTED + (CYCLE_CONTRADICTED,)


@dataclass(frozen=True)
class RecordWell:
    """The moving well along the record on its nodes: the tracked minimum c(t) (unwrapped on sigma's branch), the outer
    barrier b(t) in (c, c + 2 pi), the small-oscillation frequency w0(t) = sqrt(V''(c)) [rad/yr], whether the well is
    valid at the node, the number of minima of the profile (2: a double well)."""

    t_yr: np.ndarray
    centre_rad: np.ndarray
    barrier_rad: np.ndarray
    omega0: np.ndarray
    valid: np.ndarray
    minima: np.ndarray

    def centre_at(self, t_yr) -> np.ndarray:
        return np.interp(np.asarray(t_yr, dtype=float), self.t_yr, self.centre_rad)

    def barrier_at(self, t_yr) -> np.ndarray:
        return np.interp(np.asarray(t_yr, dtype=float), self.t_yr, self.barrier_rad)

    def valid_at(self, t_yr) -> np.ndarray:
        """The validity of the node nearest each time (a node's well holds over its element window)."""
        index = np.clip(np.searchsorted(self.t_yr, np.asarray(t_yr, dtype=float)), 1, len(self.t_yr) - 1)
        nearest = np.where(np.abs(self.t_yr[index - 1] - t_yr) <= np.abs(self.t_yr[index] - t_yr), index - 1, index)
        return self.valid[nearest]

    def moving_well(self) -> geo.MovingWell:
        return geo.MovingWell(geo.WELL_OK, self.t_yr, self.centre_rad)


@dataclass(frozen=True)
class WellLegs:
    """The frozen well at a revolution's middle time (`RecordWellModel.legs`), per start (a turning point of psi moved
    onto the well, at rest): the period of its loop [yr], the leg from it down to the loop's bottom [yr] (a quarter of
    the period in a symmetric well) and |sigma_dot| at that bottom [rad/yr] (nan: not measured); the overlap S of the
    two strongest planar members over the revolution (nan: not measured). Replaced `LoopTheory` (the mean period of
    the loops through a cycle's first two turning points and the largest rate) in round 9 step 4a."""

    loop_yr: Tuple[float, ...] = ()
    leg_yr: Tuple[float, ...] = ()
    bottom_rate: Tuple[float, ...] = ()
    overlap: float = NAN

    @classmethod
    def blank(cls, count: int, overlap: float = NAN) -> 'WellLegs':
        nan = (NAN,) * count
        return cls(nan, nan, nan, overlap)


class RecordWellModel(Protocol):
    """The caller's moving well (MMR: `mmr.centre_track.WellAlongRecord`)."""

    def record_track(self, t0_yr: float, t1_yr: float, t_yr: np.ndarray, angle_f: np.ndarray) -> Optional[RecordWell]:
        """The moving well over [t0, t1]; None when there is none."""

    def legs(self, t0_yr: float, t1_yr: float, starts_rad: Sequence[float]) -> WellLegs:
        """The frozen well's legs through `starts_rad` at the middle of [t0, t1]."""


QUARTERS = 4  # quarter-turns of one revolution about the well's bottom (a revolution spans QUARTERS + 1 events)
KIND_A = 'A'  # from a turning point of psi to the second next (three TPs on alternating sides)
KIND_B = 'B'  # from a crossing of the bottom to the second next in the same direction (two TPs)


@dataclass(frozen=True)
class WellEvent:
    """A mark of a quarter-turn of psi about the well's bottom inside one residence: a turning point of psi (`turn`)
    on the side `side` (+1 above the bottom, -1 below; its psi inside the residence's cell), or a crossing of the bottom
    psi = 0 into the side `side`."""

    t_yr: float
    turn: bool
    side: int
    psi_rad: float = 0.0


@dataclass(frozen=True)
class WellCycle:
    """A revolution of psi about the well's bottom (events first_event .. first_event + QUARTERS of its residence,
    `kind` A or B) and its tests (module docstring)."""

    t0_yr: float
    t1_yr: float
    half_amp_rad: float
    period_yr: float
    theory_period_yr: float
    period_ratio: float  # observed / the frozen loop's
    a_ratio: float  # observed peak-to-peak a / the loop's
    eps_c: float
    eps_w: float
    overlap: float
    failed: str  # '' when it holds, else CYCLE_*
    first_event: int = -1  # the index of its first event among the residence's events (`WellResidence.events`)
    kind: str = KIND_A

    @property
    def holds(self) -> bool:
        return not self.failed

    @property
    def weak(self) -> bool:
        """The model cannot test it, its swing large enough to tell (an unresolved residence reads these)."""
        return self.failed in WEAK

    @property
    def untested(self) -> bool:
        """The model did not test it (weak, small or not measured)."""
        return self.failed in UNTESTED


def is_pause(cycles: Sequence[WellCycle], passed_through: bool, settings: AnalysisSettings) -> bool:
    """A residence the angle passes through (`WellResidence.passed_through`) is a pause of its circulation, not a
    stay the well cannot test, when no cycle holds and its untested cycles make at most MMR_WELL_PAUSE_REVOLUTIONS
    counted revolutions (`counted_revolutions`; 1: one loop on the way round; 0: off). A one-cycle capture the well cannot test reads the same and
    goes with it (the author's choice, 2026-12-24: one loop is no stay; the best it could give is a transient of one
    cycle). 269363 2J-1 FAIR stage 1, 20 kyr: five 306-yr loops between 49 crossings, turned by the perihelion term
    (varpi fast at e 0.06), four contradicted or off the period law, the fifth weak at eps_w 0.14."""
    return (
        passed_through
        and any(cycle.untested for cycle in cycles)
        and not any(cycle.holds for cycle in cycles)
        and counted_revolutions([cycle for cycle in cycles if cycle.untested]) <= settings.mmr_well_pause_revolutions
    )


def counted_revolutions(cycles: Sequence[WellCycle]) -> float:
    """The cycles `cycles` certify, overlapping witnesses counted once, in the convention of every episode
    ((n_TP - 1) / 2 between turning points; a 2-TP cycle closed by its return counts 1, `policy.episode_cycles`): blocks
    of revolutions that share an event, each (its turning points - 1) / 2 and at least 1 (three alternating turning
    points: 1, a type-A with the type-B revolutions on either side still 1, a lone type B 1, five turning points 2); two
    blocks that only follow each other (no shared event) stay apart. Events alternate a turning point and a crossing, so
    a block's turning points follow from its first event's kind and its length."""
    blocks: List[List] = []
    for cycle in sorted(cycles, key=lambda c: c.first_event):
        first, last = cycle.first_event, cycle.first_event + QUARTERS
        if blocks and first <= blocks[-1][1]:
            blocks[-1][1] = max(blocks[-1][1], last)
        else:
            blocks.append([first, last, cycle.kind == KIND_A])
    turns = [(last - first) // 2 + 1 if from_turn else (last - first + 1) // 2 for first, last, from_turn in blocks]
    return float(sum(max(1.0, (n - 1) / 2) for n in turns))


def held_spans(cycles: Sequence[WellCycle], t0_yr: float, t1_yr: float, cuts: Tuple[str, ...] = BREAKS) -> Tuple[Tuple[float, float], ...]:
    """The spans of a residence [t0, t1] that hold (module docstring): clusters of holding cycles not separated by a
    cycle whose class is in `cuts` (default BREAKS: untested or contradicted), from the first holding
    cycle's start to the last one's end, out to t0 (t1) when no such cycle starts before (after) them in the residence
    and the cluster holds more than one revolution (`counted_revolutions`): a lone revolution is the evidence of itself
    only, so its span is its own (Codex 4a: nothing shows its shoulders up to the barrier crossings belong to a
    libration). A cycle that only misses the period law (CYCLE_PERIOD) does not cut. With `cuts=UNTESTED`: the runs of
    psi whose centre `psi_centre_holds` tests."""
    ordered = sorted(cycles, key=lambda cycle: cycle.t0_yr)
    clusters: List[List[WellCycle]] = []
    current: List[WellCycle] = []
    weak_before: List[bool] = []
    seen_weak = False
    for cycle in ordered:
        if cycle.failed in cuts:
            if current:
                clusters.append(current)
                current = []
            seen_weak = True
        elif cycle.holds:
            if not current:
                weak_before.append(seen_weak)
            current.append(cycle)
    if current:
        clusters.append(current)
    spans = []
    for k, cluster in enumerate(clusters):
        weak_after = any(cycle.failed in cuts and cycle.t0_yr > cluster[-1].t0_yr for cycle in ordered)
        lone = counted_revolutions(cluster) <= 1
        start = cluster[0].t0_yr if weak_before[k] or lone else t0_yr
        end = max(cycle.t1_yr for cycle in cluster) if weak_after or lone else t1_yr
        spans.append((float(start), float(end)))
    return tuple(spans)


@dataclass(frozen=True)
class WellResidence:
    """A stretch of sigma_f between two crossings of the outer barrier (or a crossing and the window's edge)."""

    t0_yr: float
    t1_yr: float
    start_crossed: bool  # bounded by a crossing (False: the window's start)
    end_crossed: bool
    tp_times_yr: np.ndarray  # the TPs of psi inside it
    tp_psi_rad: np.ndarray  # psi = sigma_f - c(t) there (unwrapped with sigma_f: the centre tests read it)
    cycles: Tuple[WellCycle, ...] = ()
    events: Tuple[WellEvent, ...] = ()  # its quarter-turn marks in time order (`_events`); the revolutions index them
    merged: int = 0  # crossings inside it where the well was not valid
    well_valid: bool = True  # the well is valid at every node inside it (no gap where P3 can say nothing)
    passed_through: bool = False  # crossed at both sides the same way: one net revolution relative to the well
    pause: bool = False  # a loop of a circulation, not a stay (`is_pause`)

    @property
    def holds(self) -> bool:
        return any(cycle.holds for cycle in self.cycles)

    @property
    def never_left(self) -> bool:
        """No valid crossing at either side (it runs from the window's start to its end). Weaker than
        `WellResidences.never_crossed`: a crossing where the well was not valid is merged, not a side."""
        return not self.start_crossed and not self.end_crossed

    @property
    def whole_record(self) -> bool:
        """The record never leaves this residence: no crossing at either side, none merged in it, the well valid
        throughout (per residence, what `WellResidences.never_crossed` says of the record)."""
        return self.never_left and not self.merged and self.well_valid

    @property
    def unresolved(self) -> bool:
        """Weak cycles only, the well valid throughout and no crossing merged in it: a stretch where the well exists
        and holds the angle but cannot test its cycles. Not a pause of a circulation (`is_pause`)."""
        weak = any(cycle.weak for cycle in self.cycles)
        return self.well_valid and not self.merged and not self.holds and weak and not self.pause

    @property
    def spans(self) -> Tuple[Tuple[float, float], ...]:
        return held_spans(self.cycles, self.t0_yr, self.t1_yr)


@dataclass
class WellResidences:
    """`residences`: the record's residences in the moving well, its valid crossings and the merged ones [yr]."""

    status: str
    residences: Tuple[WellResidence, ...] = ()
    crossings_yr: Tuple[float, ...] = ()
    merged_yr: Tuple[float, ...] = ()
    track: Optional[RecordWell] = None
    replaced: int = 0  # rejected runs of sigma the lifted spans took the place of (`apply`)
    lifted: int = 0  # spans read in as episodes where no accepted run of sigma was (`apply`)
    rejected: int = 0  # accepted runs of sigma rejected for a crossing (`apply`)
    centre_moved: int = 0  # holding spans not lifted: psi's centre moves over them (`apply`, `psi_centre_holds`)

    @property
    def held(self) -> List[WellResidence]:
        return [residence for residence in self.residences if residence.holds]

    @property
    def covering(self) -> bool:
        """One residence with no crossing at either side holds a cycle: the barrier is never crossed."""
        return any(r.holds and r.never_left for r in self.residences)

    @property
    def never_crossed(self) -> bool:
        """The well is valid over the whole window, no crossing is merged and the outer barrier is never crossed (one
        residence): a circulation through a stretch without a well is not 'never crossed'."""
        return (
            self.status == 'ok'
            and len(self.residences) == 1
            and not self.crossings_yr
            and not self.merged_yr
            and self.residences[0].well_valid
        )

    @property
    def unresolved(self) -> List[WellResidence]:
        return [residence for residence in self.residences if residence.unresolved]

    def last(self) -> Optional[WellResidence]:
        return self.residences[-1] if self.residences else None

    def to_columns(self) -> dict:
        cycles = [cycle for residence in self.residences for cycle in residence.cycles]
        held = self.held
        return {
            'res_status': self.status,
            'res_n': len(self.residences),
            'res_n_held': len(held),
            'res_n_crossings': len(self.crossings_yr),
            'res_n_merged': len(self.merged_yr),
            'res_n_cycles': len(cycles),
            'res_n_cycles_held': sum(1 for cycle in cycles if cycle.holds),
            'res_n_rev_b': sum(1 for cycle in cycles if cycle.holds and cycle.kind == KIND_B),
            'res_failed': ';'.join(sorted({cycle.failed for cycle in cycles if cycle.failed})),
            'res_held_spans_kyr': ';'.join(f'{a / 1e3:.2f}-{b / 1e3:.2f}' for r in held for a, b in r.spans),
            'res_unresolved_kyr': ';'.join(f'{r.t0_yr / 1e3:.2f}-{r.t1_yr / 1e3:.2f}' for r in self.unresolved),
            'res_covering': bool(self.covering),
            'res_replaced': self.replaced,
            'res_lifted': self.lifted,
            'res_rejected': self.rejected,
            'res_centre_moved': self.centre_moved,
        }


def measure(
    model: Optional[RecordWellModel],
    t_yr: np.ndarray,
    angle_f: np.ndarray,
    slow_f: np.ndarray,
    identity_coefficient: float,
    prominence_rad: float,
    window: Tuple[float, float],
    settings: AnalysisSettings,
) -> Optional[WellResidences]:
    """The residences of sigma_f in the moving well over `window` (module docstring); None without a model."""
    if model is None:
        return None
    t, sigma = np.asarray(t_yr, dtype=float), np.asarray(angle_f, dtype=float)
    track = model.record_track(window[0], window[1], t, sigma)
    if track is None or len(track.t_yr) < 2:
        return WellResidences('no_track')
    inside = geo.window_mask(t, window) & np.isfinite(sigma) & (t >= track.t_yr[0]) & (t <= track.t_yr[-1])
    if np.count_nonzero(inside) < 3:
        return WellResidences('no_track', track=track)
    tw, sw = t[inside], sigma[inside]
    cells = np.floor((sw - track.barrier_at(tw)) / TWO_PI)
    steps = np.flatnonzero(np.diff(cells))
    crossing_times = (tw[steps] + tw[steps + 1]) / 2
    valid = track.valid_at(crossing_times) if len(steps) else np.zeros(0, dtype=bool)
    crossings = tuple(float(x) for x, ok in zip(crossing_times, valid) if ok)
    ways = np.sign(np.diff(cells)[steps])[valid] if len(steps) else np.zeros(0)  # the direction of each valid crossing
    merged = tuple(float(x) for x, ok in zip(crossing_times, valid) if not ok)
    psi = np.where(np.isfinite(sigma), sigma - track.centre_at(t), 0.0)
    tp = geo.find_turning_points(t, psi, prominence_rad, (float(tw[0]), float(tw[-1])))
    tp_t, tp_psi = np.asarray(tp.times_yr, dtype=float), np.asarray(tp.values_rad, dtype=float)
    tp_cell = _in_cell(track, tp_t, tp_psi + track.centre_at(tp_t))
    # psi inside its cell on the samples and its crossings of the bottom (a change of cell is no crossing of it)
    psi_w = sw - track.centre_at(tw) - TWO_PI * (cells + 1)
    side = np.where(psi_w > 0, 1, -1)
    flips = np.flatnonzero((side[:-1] != side[1:]) & (cells[:-1] == cells[1:]))
    bottom_t = tw[flips] + psi_w[flips] * (tw[flips + 1] - tw[flips]) / (psi_w[flips] - psi_w[flips + 1])
    edges = [float(tw[0])] + list(crossings) + [float(tw[-1])]
    merged_sorted = np.sort(np.asarray(merged, dtype=float))
    invalid_nodes = track.t_yr[~track.valid]
    step = _node_step(track)
    residences = []
    for k in range(len(edges) - 1):  # searchsorted throughout: a circulating record has tens of thousands of residences
        lo, hi = edges[k], edges[k + 1]
        first, last = int(np.searchsorted(tp_t, lo, 'right')), int(np.searchsorted(tp_t, hi, 'left'))
        times, values = tp_t[first:last], tp_psi[first:last]
        events: Tuple[WellEvent, ...] = ()
        cycles: Tuple[WellCycle, ...] = ()
        if len(times) >= 2:
            begin, end = int(np.searchsorted(tw, lo, 'left')), int(np.searchsorted(tw, hi, 'right')) - 1
            near = slice(int(np.searchsorted(bottom_t, lo, 'right')), int(np.searchsorted(bottom_t, hi, 'left')))
            events = _events(lo, hi, times, tp_cell[first:last], bottom_t[near], int(side[begin]), int(side[end]))
            cycles = tuple(_revolutions(model, track, t, slow_f, identity_coefficient, events, settings))
        n_merged = int(np.searchsorted(merged_sorted, hi, 'left') - np.searchsorted(merged_sorted, lo, 'right'))
        n_invalid = int(np.searchsorted(invalid_nodes, hi + step, 'right') - np.searchsorted(invalid_nodes, lo - step, 'left'))
        through = bool(0 < k < len(edges) - 2 and ways[k - 1] == ways[k])
        residences.append(
            WellResidence(
                t0_yr=lo,
                t1_yr=hi,
                start_crossed=k > 0,
                end_crossed=k < len(edges) - 2,
                tp_times_yr=times,
                tp_psi_rad=values,
                cycles=cycles,
                events=events,
                merged=n_merged,
                well_valid=n_invalid == 0,
                passed_through=through,
                pause=is_pause(cycles, through, settings),
            )
        )
    return WellResidences('ok', tuple(residences), crossings, merged, track)


def _in_cell(track: RecordWell, t_yr, sigma) -> np.ndarray:
    """psi of sigma read inside its cell, between the two images of the outer barrier, the well's minimum at 0:
    ((sigma - b) mod 2 pi) - 2 pi + (b - c) (a value of the unwrapped psi can be off by 2 pi k)."""
    barrier = track.barrier_at(t_yr)
    return np.mod(np.asarray(sigma, dtype=float) - barrier, TWO_PI) - TWO_PI + (barrier - track.centre_at(t_yr))


def _events(lo: float, hi: float, times, values, bottom_t, side_start: int, side_end: int) -> Tuple[WellEvent, ...]:
    """The quarter-turn marks of one residence [lo, hi] in time order: its turning points of psi (`times`, `values`
    in the cell) and, between two marks on opposite sides of the bottom (a turning point, or the residence's first and
    last sample, sides `side_start`, `side_end`), one crossing of the bottom into the later side: the middle of the
    crossings `bottom_t` there (an odd number when the cell does not change; psi dithering about the bottom without a
    turning point crosses it three times). None between marks on one side (a dip through the bottom without a turn on
    the other side is no quarter-turn); none where the crossings there are even (a change of cell between them)."""
    marks = [(lo, side_start, False, 0.0)]
    marks += [(float(x), 1 if v > 0 else -1 if v < 0 else 0, True, float(v)) for x, v in zip(times, values)]
    marks.append((hi, side_end, False, 0.0))
    events: List[WellEvent] = []
    for k in range(len(marks) - 1):
        (t_a, side_a, turn_a, psi_a), (t_b, side_b, _, _) = marks[k], marks[k + 1]
        if turn_a:
            events.append(WellEvent(t_a, True, side_a, psi_a))
        if side_a == side_b or not side_a or not side_b:
            continue
        between = bottom_t[(bottom_t > t_a) & (bottom_t < t_b)]
        if len(between) % 2:
            events.append(WellEvent(float(between[len(between) // 2]), False, side_b))
    return tuple(events)


def _revolutions(
    model, track: RecordWell, t, slow_f, identity_coefficient, events: Sequence[WellEvent], settings: AnalysisSettings
) -> List[WellCycle]:
    """Every revolution among the `events` of one residence (module docstring), tested: the windows of QUARTERS + 1
    consecutive events that alternate a turning point and a crossing (two turning points in a row, or a turning point
    with no side, end the run)."""
    out = []
    run_start = 0
    for k in range(1, len(events) + 1):
        if k < len(events) and events[k].turn != events[k - 1].turn and events[k].side and events[k - 1].side:
            continue
        for first in range(run_start, k - QUARTERS):
            out.append(_revolution(model, track, t, slow_f, identity_coefficient, events, first, settings))
        run_start = k
    return out


def _revolution(model, track: RecordWell, t, slow_f, identity_coefficient, events, first: int, settings: AnalysisSettings) -> WellCycle:
    """The revolution of `events[first : first + QUARTERS + 1]` and its tests (module docstring): observed period from
    its first to its last event, a swing peak to peak of `slow_f` over it; the frozen well's time is the sum of its
    four legs, each the leg of the turning point that ends or starts the quarter-turn (`WellLegs`), the predicted a
    swing 2 x the mean bottom speed of those legs / |c|. Not measured where a node of the well over it is not valid."""
    window = events[first : first + QUARTERS + 1]
    t0, t1 = float(window[0].t_yr), float(window[-1].t_yr)
    turns = [event for event in window if event.turn]
    values = np.array([event.psi_rad for event in turns])
    legs_of = [turns.index(window[j] if window[j].turn else window[j + 1]) for j in range(QUARTERS)]
    amp = float(np.mean(np.abs(np.diff(values))) / 2)
    step = _node_step(track)
    nodes = (track.t_yr >= t0 - step) & (track.t_yr <= t1 + step)
    readable = np.count_nonzero(nodes) >= 3 and bool(np.all(track.valid[nodes]))
    eps_c, eps_w = _eps(track, nodes) if readable else (NAN, NAN)
    centre = float(track.centre_at((t0 + t1) / 2))
    legs = model.legs(t0, t1, [centre + float(value) for value in values])
    theory = float(sum(legs.leg_yr[i] for i in legs_of)) if len(legs.leg_yr) == len(turns) else NAN
    rate = float(np.mean([legs.bottom_rate[i] for i in legs_of])) if len(legs.bottom_rate) == len(turns) else NAN
    span = (t >= t0) & (t <= t1)
    observed_da = float(np.ptp(np.asarray(slow_f, dtype=float)[span])) if np.any(span) else NAN
    predicted_da = 2 * rate / abs(identity_coefficient) if identity_coefficient else NAN
    with np.errstate(divide='ignore', invalid='ignore'):
        period_ratio = float((t1 - t0) / theory)
        a_ratio = float(observed_da / predicted_da)
    tested = (period_ratio, a_ratio) if readable else (NAN, NAN)
    return WellCycle(
        t0,
        t1,
        amp,
        t1 - t0,
        theory,
        period_ratio,
        a_ratio,
        float(eps_c),
        float(eps_w),
        legs.overlap,
        _failure(*tested, eps_c, eps_w, legs.overlap, amp, settings),
        first,
        KIND_A if window[0].turn else KIND_B,
    )


def _eps(track: RecordWell, nodes: np.ndarray) -> Tuple[float, float]:
    """The adiabatic parameters of the well over the nodes `nodes` (at least 3): eps_c = |c''| / w0^2 from a quadratic
    fit of the centre, eps_w = |w0'| / w0^2 from a linear fit of w0, with the mean w0 there; (nan, nan) when w0 <= 0."""
    w0 = float(np.mean(track.omega0[nodes]))
    if not w0 > 0:
        return NAN, NAN
    eps_c = abs(2 * np.polyfit(track.t_yr[nodes], track.centre_rad[nodes], 2)[0]) / w0**2
    eps_w = abs(np.polyfit(track.t_yr[nodes], track.omega0[nodes], 1)[0]) / w0**2
    return eps_c, eps_w


def _node_step(track: RecordWell) -> float:
    return float(np.median(np.diff(track.t_yr))) if len(track.t_yr) >= 2 else 0.0


def _failure(
    period_ratio: float, a_ratio: float, eps_c: float, eps_w: float, overlap: float, half_amp_rad: float, settings: AnalysisSettings
) -> str:
    """'' when the cycle holds, else its class (module docstring): contradicted (period or a swing off by more than
    MMR_STRENGTH_CHECK_RATIO^(1/2): no slow change of the well explains it); not measured, not adiabatic, members
    resolved (weak: the model cannot test it), but CYCLE_SMALL instead when its half-amplitude is below
    MMR_A_RESPONSE_MIN_AMP_DEG (there sin psi ~ psi and the a swing tells a libration from the identity's motion no
    better than 10 %: an untested small swing is no evidence, 598244's 15-deg wiggles on a stall); or the period law
    missed within that bound (CYCLE_PERIOD: measured, not weak)."""
    small = not half_amp_rad >= np.radians(settings.mmr_a_response_min_amp_deg)
    if not (np.isfinite(period_ratio) and np.isfinite(a_ratio)):
        return CYCLE_SMALL if small else CYCLE_NOT_MEASURED
    root = float(np.sqrt(settings.mmr_strength_check_ratio))
    if not (1 / root <= period_ratio <= root and 1 / root <= a_ratio <= root):
        return CYCLE_CONTRADICTED
    untested = ''
    if not (np.isfinite(eps_c) and np.isfinite(eps_w)):
        untested = CYCLE_NOT_MEASURED
    elif eps_c > settings.mmr_well_adiabatic_eps or eps_w > settings.mmr_well_adiabatic_eps:
        untested = CYCLE_ADIABATIC
    elif np.isfinite(overlap) and overlap < settings.mmr_well_member_overlap_min:
        untested = CYCLE_OVERLAP
    if untested:
        return CYCLE_SMALL if small else untested
    if abs(period_ratio - 1) > settings.separatrix_period_tol:
        return CYCLE_PERIOD
    return ''


def certified_cycles(episode: geo.Episode) -> float:
    """N of an episode of a residence (`residence_episode`): the revolutions of psi that hold inside its span, counted
    once (`counted_revolutions`: three alternating turning points make one, a lone type-B revolution one)."""
    return counted_revolutions(_held_in(episode.well_residence, episode.well_span))


def _held_in(residence: WellResidence, span: Tuple[float, float]) -> List[WellCycle]:
    lo, hi = span if span else (-np.inf, np.inf)
    return [cycle for cycle in residence.cycles if cycle.holds and lo <= cycle.t0_yr and cycle.t1_yr <= hi]


def residence_episode(
    residence: WellResidence,
    span: Tuple[float, float],
    track: RecordWell,
    t_yr: np.ndarray,
    angle_f: np.ndarray,
    episode_id: int,
    record: Tuple[float, float],
    window: Tuple[float, float],
    prominence_rad: float,
    settings: AnalysisSettings,
    sigma_tp: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> geo.Episode:
    """The accepted episode of a residence that holds a cycle, in the frame psi with the record's well: its turning
    points are those of sigma inside it when they are at least libration_min_turning_points and reach within half a
    period of psi of the span's first and last turning point of psi (the checks after the
    geometry read turning points of sigma: R0 starts each with the kinetic energy c_dot^2 / 2 of a TP of sigma), else
    those of psi (a libration of psi without turning points of sigma: 462672 8J-3 0-15 kyr), the values sigma_f there."""
    lo, hi = span
    own_psi = (residence.tp_times_yr >= lo) & (residence.tp_times_yr <= hi)
    times = np.asarray(residence.tp_times_yr, dtype=float)[own_psi]
    if sigma_tp is not None and len(times) >= 2:
        own = (sigma_tp[0] >= lo) & (sigma_tp[0] <= hi)
        sigma_times = np.asarray(sigma_tp[0], dtype=float)[own]
        half = float(np.median(np.diff(times)))  # psi's half-period: sigma's TPs must reach as far as psi's do
        if (
            len(sigma_times) >= settings.libration_min_turning_points
            and sigma_times[0] <= times[0] + half
            and sigma_times[-1] >= times[-1] - half
        ):
            times = sigma_times
    values = np.interp(times, t_yr, angle_f)
    psi = values - track.centre_at(times)
    held = _held_in(residence, span)
    # a lone type-B revolution has two turning points and no TP-to-TP period: its own, crossing to crossing
    periods = times[2:] - times[:-2] if len(times) >= 3 else np.array([cycle.period_yr for cycle in held])
    amps = geo.half_amplitude_values(psi)
    _, psi_mids, psi_amps = geo.cycle_centres(times, psi)
    _, mids, _ = geo.cycle_centres(times, values)
    period = float(np.median(periods)) if len(periods) else NAN
    estimates = max(0, (len(times) - 1) // 2)
    closure = geo.closure_ratios(psi)
    with np.errstate(invalid='ignore', divide='ignore'):
        start_gap = (times[0] - record[0]) / period if period > 0 else NAN
        end_gap = (record[1] - times[-1]) / period if period > 0 else NAN
        hidden_start = (window[0] - record[0]) / period if period > 0 else NAN
        hidden_end = (record[1] - window[1]) / period if period > 0 else NAN
        shift = float(mids[-1] - mids[0]) if len(mids) else NAN
        mean_amp = float(np.mean(amps)) if len(amps) else NAN
    return geo.Episode(
        episode_id=episode_id,
        tp_times_yr=times,
        tp_values_rad=values,
        accepted=True,
        shape=geo.EpisodeShape.MOVING_CENTRE,
        reject_reason=geo.RejectReason.NONE,
        period_med_yr=period,
        period_min_yr=float(periods.min()) if len(periods) else NAN,
        period_max_yr=float(periods.max()) if len(periods) else NAN,
        half_amp_min_rad=float(amps.min()) if len(amps) else NAN,
        half_amp_med_rad=float(np.median(amps)) if len(amps) else NAN,
        half_amp_max_rad=float(amps.max()) if len(amps) else NAN,
        centre_mod_2pi_rad=float(np.mean(geo.midpoint_values(values)) % TWO_PI) if len(values) >= 2 else NAN,
        centre_shift_rad=shift,
        centre_shift_over_amp=abs(shift) / mean_amp if mean_amp > 0 else NAN,
        bands_overlap=False,
        centre_returns=0,
        coverage_start_gap_p=float(start_gap),
        coverage_end_gap_p=float(end_gap),
        window_start_gap_yr=float(times[0] - window[0]),
        window_end_gap_yr=float(window[1] - times[-1]),
        tp_step_max_yr=float(np.max(np.diff(times))) if len(times) >= 2 else NAN,
        window_start_hidden_p=float(hidden_start),
        window_end_hidden_p=float(hidden_end),
        centre_estimates=estimates,
        centre_stationarity=str(CheckValue.PASS if estimates >= settings.libration_centre_min_estimates else CheckValue.NOT_MEASURED),
        closed_cycles=max(1, int(counted_revolutions(held))) if held else 0,
        closure_ratio_min=float(np.min(closure)) if len(closure) else NAN,
        tp_prominence_rad=float(prominence_rad),
        tp_base_prominence_rad=float(prominence_rad),
        frame=geo.FRAME_PSI,
        margin_sigma_rad=NAN,
        margin_psi_rad=geo.band_margin(psi_mids, psi_amps),
        half_swing_margin_rad=geo.half_swing_margin(values),
        well=track.moving_well(),
        well_status=geo.WELL_OK,
        well_residence=residence,
        well_span=(float(lo), float(hi)),
    )


def _subtract(span: Tuple[float, float], covers: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """The pieces of `span` outside every interval of `covers`."""
    pieces = [span]
    for lo, hi in sorted(covers):
        nxt = []
        for a, b in pieces:
            if hi <= a or b <= lo:
                nxt.append((a, b))
                continue
            if a < lo:
                nxt.append((a, lo))
            if hi < b:
                nxt.append((hi, b))
        pieces = nxt
    return pieces


def _adiabatic_over(track: RecordWell, start: float, end: float, period: float, settings: AnalysisSettings) -> bool:
    """The well is valid at every node of [start, end] and eps_c, eps_w stay at most MMR_WELL_ADIABATIC_EPS in every
    window of one period of the run (half-window steps; the fits of `_cycles`): the moving-well model applies over the
    whole run, so its barrier can say something about it (755047's well, eps up to 3.2, cannot)."""
    step = _node_step(track)
    nodes = (track.t_yr >= start - step) & (track.t_yr <= end + step)
    if np.count_nonzero(nodes) < 3 or not np.all(track.valid[nodes]):
        return False
    width = max(float(period), 3 * step) if np.isfinite(period) else max(end - start, 3 * step)
    for lo in np.arange(start, max(start, end - width) + width / 4, width / 2):
        window = (track.t_yr >= lo - step) & (track.t_yr <= lo + width + step)
        if np.count_nonzero(window) < 3:
            continue
        if not float(np.mean(track.omega0[window])) > 0:
            return False
        eps_c, eps_w = _eps(track, window)
        if eps_c > settings.mmr_well_adiabatic_eps or eps_w > settings.mmr_well_adiabatic_eps:
            return False
    return True


@dataclass(frozen=True)
class EdgeBarrier:
    """The moving well as the run steps of the geometry read it (`geometry._find_episodes`): its outer barrier for the
    edge-step cut (rule edge_step_cut, `geometry._cut_edge_step`; Codex 2026-11-29) and its reach for the phase return
    (`reads`); the residences of the record (`measure`) and sigma_f."""

    found: WellResidences
    t_yr: np.ndarray
    angle_f: np.ndarray

    def reads(self, t0_yr: float, t1_yr: float, settings: AnalysisSettings) -> bool:
        """The moving-well model applies over the half-swing [t0, t1] of a two-TP run (`_adiabatic_over` at its
        period 2 (t1 - t0)): such a run's closure is then a type-B revolution of psi about the well's bottom, read by
        `measure` (round 9 step 4a, the author's 4a: the phase return in the frame of the well, at the section psi = 0),
        and sigma's own phase return (`geometry.phase_return`, a section of sigma) is not sought there. Elsewhere (no
        record well: co-orbital, three-body and member rows, the centre scale and inner passes; a track not valid or
        not adiabatic over the run) the phase return stays."""
        track = self.found.track
        lo, hi = min(t0_yr, t1_yr), max(t0_yr, t1_yr)
        return track is not None and _adiabatic_over(track, lo, hi, 2 * (hi - lo), settings)

    def passage(
        self, inner_yr: float, outer_yr: float, tail_yr: Sequence[float], period_yr: float, settings: AnalysisSettings
    ) -> Optional[bool]:
        """Does sigma_f leave the well over the outer barrier between the core's boundary turning point (`inner_yr`) and
        the tail's first (`outer_yr`), and keep away from it over the tail (its turning points `tail_yr`, from the
        junction on)? None when this cannot be read: the well not valid or not adiabatic over the junction
        (`_adiabatic_over`), a node of the tail not valid, or a tail of one turning point (nothing after the passage to
        show where sigma_f goes); False without a valid crossing between the two turning points, or when sigma_f, read
        on every sample from the tail's first turning point to its last, is ever in the core's cell relative to the
        barrier or comes back towards it (a passage over the barrier and back is no escape, as in `_passes_over`);
        True when it stays beyond, further cells outward included. The barrier is the global maximum chosen at each
        node (`centre_track.record_track`): a switch between two peaks of similar height is not checked here."""
        track = self.found.track
        lo, hi = min(inner_yr, outer_yr), max(inner_yr, outer_yr)
        tail = np.asarray(tail_yr, dtype=float)
        if track is None or len(tail) < 2 or not _adiabatic_over(track, lo, hi, period_yr, settings):
            return None
        if not np.all(track.valid_at(tail)):
            return None
        if not any(lo < x < hi for x in self.found.crossings_yr):
            return False
        t = self.t_yr
        start, end = min(tail[0], tail[-1]), max(tail[0], tail[-1])
        inside = (t >= start) & (t <= end)
        times = np.concatenate([[inner_yr], t[inside] if outer_yr > inner_yr else t[inside][::-1]])
        cells = np.floor((np.interp(times, t, self.angle_f) - track.barrier_at(times)) / TWO_PI)
        if len(cells) < 2 or not np.all(np.isfinite(cells)):
            return False
        away = (cells[1:] - cells[0]) * np.sign(cells[1] - cells[0])
        return bool(cells[1] != cells[0] and np.all(away >= 1) and np.all(np.diff(away) >= 0))


def _passes_over(
    run: geo.Episode, track: RecordWell, t_yr: np.ndarray, angle_f: np.ndarray, found: WellResidences, settings: AnalysisSettings
) -> bool:
    """sigma_f goes over the outer barrier of the moving well inside the run, clearly: the well applies over the run
    (`_adiabatic_over`) and every crossing inside it goes the same way, at least one net revolution relative to the
    well. A passage over the barrier and back (33128 6N-7: A 171 deg) or a swing about the barrier itself, crossings
    both ways (482824 19N-32: the libration is about the theory's top, so that well is not its well), proves no escape;
    652664 1M-3 goes 2 cells over in one swing, 527970 9J-4 two cells in one direction."""
    start, end = float(run.tp_times_yr[0]), float(run.tp_times_yr[-1])
    if not any(start < x < end for x in found.crossings_yr):
        return False
    period = 2 * float(np.median(np.diff(run.tp_times_yr))) if run.n_tp >= 2 else NAN
    if not _adiabatic_over(track, start, end, period, settings):
        return False
    # the cell of sigma_f at each turning point: the net change of every half-swing (jitter at the barrier inside one
    # half-swing cancels), all of one sign
    times = np.asarray(run.tp_times_yr, dtype=float)
    cells = np.floor((np.interp(times, t_yr, angle_f) - track.barrier_at(times)) / TWO_PI)
    steps = np.diff(cells)
    steps = steps[steps != 0]
    return bool(len(steps) and (np.all(steps > 0) or np.all(steps < 0)))


def psi_centre_holds(residence: WellResidence, piece: Tuple[float, float], prominence_rad: float, settings: AnalysisSettings) -> bool:
    """A lifted piece is part of a libration in psi = sigma - c(t) of its well: psi's full-cycle centres over the run of
    psi that holds the piece (its turning points in the span of `held_spans(..., cuts=UNTESTED)` around it: a
    contradicted or period-missing cycle belongs to the run, only a stretch the model could not test ends it, as a jump
    ends a run of sigma) pass the centre test a run of sigma must pass not to be rejected `centre_moves`
    (`geometry.centre_holds`: the bands overlap, or the centre is modulated; libration_centre_returns_modulated,
    libration_modulated_range_max_rad at the centre prominence of `prominence_rad`), here in the frame of the well.
    The run, not the piece: a few cycles cut out of a run whose centre moves cannot show that motion (the synthetic
    catalogue angle of w9 drifts 35 deg a cycle at a 60-deg half-swing), as no window of a rejected run of sigma is an
    episode by its own bands. A centre that runs against the well's, or past a well that stands still, fails. In a
    residence that is the whole record (`WellResidence.whole_record`) a centre that turns back at least
    mmr_well_record_centre_returns times (one) within
    libration_modulated_range_max_rad passes too (author 2026-11-30; the reading of SECULAR_TURNING_CENTRE): the angle
    stays in the well over the whole record and its centre is modulated, not drifting, while a slow modulation shows
    few returns in a record (435092 1M-2+0+1: about +-75 deg at the ~36-kyr e-cycle, two returns in 50 kyr); one that
    only drifts stays refused."""
    lo, hi = piece
    runs = [run for run in held_spans(residence.cycles, residence.t0_yr, residence.t1_yr, UNTESTED) if run[0] <= lo and hi <= run[1]]
    start, end = runs[0] if runs else piece
    times = np.asarray(residence.tp_times_yr, dtype=float)
    own = (times >= start) & (times <= end)
    _, mids, amps = geo.cycle_centres(times[own], np.asarray(residence.tp_psi_rad, dtype=float)[own])
    prominence = geo.centre_prominence(prominence_rad, settings)
    if geo.centre_holds(mids, amps, prominence, settings):
        return True
    return residence.whole_record and geo.centre_modulated(mids, prominence, settings, returns=settings.mmr_well_record_centre_returns)


def _lifted(spans, accepted: Sequence[Tuple[float, float]]) -> List[Tuple[WellResidence, Tuple[float, float]]]:
    """(residence, piece) of the holding spans outside every accepted run of sigma that hold a cycle of their own."""
    lifted = []
    for r, span in spans:
        for piece in _subtract(span, accepted):
            if any(cycle.holds and piece[0] <= cycle.t0_yr and cycle.t1_yr <= piece[1] for cycle in r.cycles):
                lifted.append((r, piece))
    return lifted


def apply(
    found: Optional[WellResidences],
    runs: Sequence[geo.Episode],
    t_yr: np.ndarray,
    angle_f: np.ndarray,
    record: Tuple[float, float],
    window: Tuple[float, float],
    prominence_rad: float,
    settings: AnalysisSettings,
    first_id: int,
    tp: Optional[geo.TurningPoints] = None,
) -> List[geo.Episode]:
    """The runs with the residences read in, lift and reject only (Codex P3: the fixed-frame reading stays where it has
    an episode). Lift, locally: the pieces of a holding span (`WellResidence.spans`) outside every accepted run of sigma
    that still hold a cycle of their own become episodes (332543, 106765, 279600's first residence; 150539's
    0.4-14.4 kyr beside sigma's 14.4-49.9 kyr episode); a rejected run of sigma inside such a piece gives way to it.
    Reject: an accepted run that no holding span overlaps and inside which sigma_f completes a net revolution relative to
    the valid well (`_passes_over`) gets BARRIER_CROSSED (652664; a passage over the barrier and back is no escape: 33128).
    A piece is lifted only when it is a libration in psi of that well (`psi_centre_holds`): holding cycles alone do not
    show that the observed centre follows c(t) (2026-11-30: a centre running against the well's, the synthetic w18
    record, and a catalogue angle circulating with the apsides, w9, held most of their cycles).
    Every other run stays. Renumbered in time order from `first_id`. `found` gets the counts."""
    if found is None or found.track is None or not found.residences:
        return list(runs)
    track = found.track
    spans = [(r, span) for r in found.held for span in r.spans]

    def bounds(run) -> Tuple[float, float]:
        return float(run.tp_times_yr[0]), float(run.tp_times_yr[-1])

    def overlaps(run, span) -> bool:
        return bool(len(run.tp_times_yr)) and span[0] < bounds(run)[1] and bounds(run)[0] < span[1]

    lifted = _lifted(spans, [bounds(run) for run in runs if run.accepted and len(run.tp_times_yr)])
    if tp is not None:  # sigma itself turns inside the piece: a half-swing between two of its turning points
        tp_t = np.asarray(tp.times_yr, dtype=float)
        lifted = [(r, p) for r, p in lifted if np.count_nonzero((tp_t > p[0]) & (tp_t < p[1])) >= settings.mmr_well_lift_sigma_turns]
    sigma_tp = (np.asarray(tp.times_yr, dtype=float), np.asarray(tp.values_rad, dtype=float)) if tp is not None else None
    candidates = [
        ((r, piece), residence_episode(r, piece, track, t_yr, angle_f, 0, record, window, prominence_rad, settings, sigma_tp))
        for r, piece in lifted
        if np.count_nonzero((r.tp_times_yr >= piece[0]) & (r.tp_times_yr <= piece[1])) >= 2
    ]
    passing = [(lift, episode) for lift, episode in candidates if psi_centre_holds(*lift, prominence_rad, settings)]
    lifted = [lift for lift, _ in passing]
    episodes = [episode for _, episode in passing]
    kept, replaced, rejected = [], 0, 0
    for run in runs:
        if not len(run.tp_times_yr):
            kept.append(run)
            continue
        start, end = bounds(run)
        if not run.accepted and any(piece[0] <= start and end <= piece[1] for _, piece in lifted):
            replaced += 1
            continue
        if run.accepted and _passes_over(run, track, t_yr, angle_f, found, settings) and not any(overlaps(run, span) for _, span in spans):
            kept.append(replace(run, accepted=False, shape=geo.EpisodeShape.NONE, reject_reason=geo.RejectReason.BARRIER_CROSSED, frame=''))
            rejected += 1
            continue
        kept.append(run)
    found.replaced, found.rejected, found.lifted = replaced, rejected, len(episodes)
    found.centre_moved = len(candidates) - len(passing)
    ordered = sorted(kept + episodes, key=lambda run: float(run.tp_times_yr[0]) if len(run.tp_times_yr) else -np.inf)
    return [replace(run, episode_id=first_id + i) for i, run in enumerate(ordered)]


@dataclass(frozen=True)
class TerminalCapture:
    """The last residence of a record that ends in it (fix 5): bounded by a crossing at its start, reaching the
    window's end, at least half of the frozen loop's period long, its first half-swing through the well's minimum, with
    the a answering on its half-swing."""

    t0_yr: float
    t1_yr: float
    half_period_yr: float
    a_ratio: float
    columns: dict = field(default_factory=dict)


def _swings_through_bottom(track: RecordWell, t_yr, angle_f, t0_yr: float, t1_yr: float) -> bool:
    """sigma_f on its samples in (t0, t1] passes the well's minimum of the cell it turns in: psi = sigma - c(t) -
    2 pi (k + 1), k = floor((sigma - b) / 2 pi) the image of the cell between two images of the outer barrier, changes
    sign within one visit of the turning point's cell (a libration swings through its minimum:
    `geometry.bands_hold_bottom`). A sign flip where sigma steps from one cell to the next is a swing about the barrier,
    not through the minimum; a sample at psi = 0 is skipped, so a crossing through it counts and a touch does not."""
    t, sigma = np.asarray(t_yr, dtype=float), np.asarray(angle_f, dtype=float)
    own = (t > t0_yr) & (t <= t1_yr) & np.isfinite(sigma)
    if np.count_nonzero(own) < 2:
        return False
    barrier = track.barrier_at(t[own])
    cell = np.floor((sigma[own] - barrier) / TWO_PI)
    psi = sigma[own] - track.centre_at(t[own]) - TWO_PI * (cell + 1)
    inside = cell == cell[-1]
    visit = np.cumsum(~inside)  # samples of one visit share the count of outside samples before them
    signs, visits = np.sign(psi[inside]), visit[inside]
    kept = signs != 0
    signs, visits = signs[kept], visits[kept]
    return bool(np.any((signs[1:] != signs[:-1]) & (visits[1:] == visits[:-1])))


def terminal_capture(
    found: Optional[WellResidences],
    model: Optional[RecordWellModel],
    t_yr,
    angle_f,
    slow_f,
    identity_coefficient: float,
    settings: AnalysisSettings,
) -> Optional[TerminalCapture]:
    """The terminal capture of `found` (`TerminalCapture`), None when there is none: the last residence starts at a
    valid crossing, ends at the window's edge, holds no full cycle that holds (that would be an episode), its psi swing
    from the crossing to its first turning point goes through the well's minimum (`_swings_through_bottom`: a swing
    that turns back on the barrier's side is a swing about the barrier, the circulation's next passage, not a capture;
    2026-11-30, the synthetic w9 catalogue angle's 60-deg swing after its 15th crossing), and its psi swing from the
    crossing to its last turning point (or to the edge) is a half-swing whose length is at least half the frozen loop's
    period at its middle and whose a swing is the loop's within MMR_STRENGTH_CHECK_RATIO^(1/2)."""
    last = found.last() if found is not None else None
    if last is None or model is None or found.track is None or not last.start_crossed or last.end_crossed or last.holds:
        return None
    if not last.well_valid or last.merged:  # a residence over a gap of the well proves no capture
        return None
    track = found.track
    t0, t1 = last.t0_yr, last.t1_yr
    if len(last.tp_times_yr):
        turn = float(last.tp_times_yr[0])
        start = [float(track.centre_at((t0 + turn) / 2) + last.tp_psi_rad[0])]
    else:
        return None
    if not _swings_through_bottom(track, t_yr, angle_f, t0, turn):
        return None
    legs = model.legs(t0, t1, start)
    period, rate = float(legs.loop_yr[0]), float(legs.bottom_rate[0])
    if not (np.isfinite(period) and np.isfinite(rate)) or not identity_coefficient:
        return None
    if t1 - t0 < period / 2:
        return None
    span = (np.asarray(t_yr) >= t0) & (np.asarray(t_yr) <= t1)
    if not np.any(span):
        return None
    observed = float(np.ptp(np.asarray(slow_f, dtype=float)[span]))
    predicted = rate / abs(identity_coefficient)  # a half-swing goes from one side of the loop to the bottom and on
    ratio = observed / predicted if predicted > 0 else NAN
    root = float(np.sqrt(settings.mmr_strength_check_ratio))
    if not (np.isfinite(ratio) and 1 / root <= ratio <= root):
        return None
    return TerminalCapture(t0, t1, period / 2, ratio, {'res_terminal_t0_kyr': t0 / 1e3, 'res_terminal_a_ratio': ratio})
