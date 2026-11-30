"""P3 (v1.1.0 2026-11-27, `analysis.residence`): residences of sigma_f in the theory's moving well, and item 7 (the
frame's mu in a <-> n).

The model of the well is analytic here: a cosine pendulum psi_ddot = -w0^2 sin psi about a centre moving at a constant
rate (`CosineWell`). Its loop period is the pendulum's 4 K(sin(A/2)) / w0 (complete elliptic integral of the first kind,
`scipy.special.ellipk` with m = sin^2(A/2)) and the largest |sigma_dot| on a loop of half-amplitude A is
2 w0 sin(A/2) (energy conservation); both are written out here, independently of `averaged_potential`."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ellipk

from resonances.data import const
from resonances.data.frames import primary_mass_ratio
from resonances.resonance.analysis import residence as res
from resonances.resonance.analysis.mmr import context as context_module
from resonances.resonance.analysis.settings import settings_from_config

S = settings_from_config()
W0 = 2 * math.pi / 2000.0  # a 2-kyr small-oscillation period [rad/yr]
RATE = math.radians(10.0) / 1000.0  # the well's centre moves 10 deg/kyr
C_IDENTITY = -1.0  # sigma_dot = c (a - a*), c in rad/yr per au (the scale of a is arbitrary here)


def pendulum_period(amplitude_rad: float) -> float:
    return 4 * ellipk(math.sin(amplitude_rad / 2) ** 2) / W0


class CosineWell:
    """A frozen cosine well about c(t) = RATE t: the barrier at c + pi, valid everywhere."""

    def __init__(self, t_yr, overlap=math.nan):
        self.nodes = np.arange(float(t_yr[0]), float(t_yr[-1]) + 125.0, 125.0)
        self.overlap = overlap

    def record_track(self, t0, t1, t_yr, angle_f):
        nodes = self.nodes
        centre = RATE * nodes
        n = len(nodes)
        return res.RecordWell(nodes, centre, centre + math.pi, np.full(n, W0), np.ones(n, dtype=bool), np.ones(n, dtype=int))

    def loop(self, t0, t1, starts):
        middle = (t0 + t1) / 2
        amplitude = max(abs(float(s) - RATE * middle) for s in starts)
        return res.LoopTheory(pendulum_period(amplitude), 2 * W0 * math.sin(amplitude / 2), self.overlap)


def libration(amplitude_deg: float, t_yr: np.ndarray):
    """sigma = c(t) + psi(t) of a pendulum of half-amplitude A (psi = A cos(2 pi t / T(A)) is its first harmonic:
    the turning points and the period are the pendulum's), and a from the identity, a - a* = sigma_dot / c."""
    amplitude = math.radians(amplitude_deg)
    period = pendulum_period(amplitude)
    psi = amplitude * np.cos(2 * math.pi * t_yr / period)
    sigma = RATE * t_yr + psi
    # the a swing of the pendulum: peak-to-peak 2 x 2 w0 sin(A/2) / |c|, in phase with sigma_dot - c_dot
    a = -(2 * W0 * math.sin(amplitude / 2) / abs(C_IDENTITY)) * np.sin(2 * math.pi * t_yr / period)
    return sigma, a


T = np.arange(0.0, 20000.0, 5.0)
WINDOW = (0.0, float(T[-1]))


def measured(sigma, a, model=None, settings=S):
    model = model if model is not None else CosineWell(T)
    return res.measure(model, T, sigma, a, C_IDENTITY, math.radians(5.0), WINDOW, settings)


def test_a_libration_in_the_moving_well_is_one_residence_whose_cycles_hold():
    sigma, a = libration(90.0, T)
    found = measured(sigma, a)
    assert found.status == 'ok' and not found.crossings_yr and len(found.residences) == 1
    residence = found.residences[0]
    assert residence.cycles and all(cycle.holds for cycle in residence.cycles)
    cycle = residence.cycles[0]
    assert cycle.period_ratio == pytest.approx(1.0, abs=0.02) and cycle.a_ratio == pytest.approx(1.0, abs=0.05)
    assert cycle.eps_c == pytest.approx(0.0, abs=1e-6) and cycle.eps_w == pytest.approx(0.0, abs=1e-6)  # steady well
    assert found.covering and found.never_crossed and residence.spans == ((WINDOW[0], WINDOW[1]),)
    assert residence.spans == ((residence.t0_yr, residence.t1_yr),)


def test_a_circulation_crosses_the_barrier_and_holds_no_residence():
    sigma = RATE * T + 2 * math.pi * T / 1500.0  # psi runs a turn every 1.5 kyr
    found = measured(sigma, np.zeros_like(T))
    assert len(found.crossings_yr) == pytest.approx(len(T) * 5.0 / 1500.0, abs=2)
    assert not found.held and not found.unresolved and not found.never_crossed


def test_a_fast_wiggle_is_contradicted_and_a_resolved_multiplet_is_untested():
    # a psi swing at a tenth of the pendulum's period: no slow change of the well explains it (beyond sqrt(10))
    amplitude = math.radians(90.0)
    psi = amplitude * np.cos(2 * math.pi * T / (pendulum_period(amplitude) / 10))
    found = measured(RATE * T + psi, np.zeros_like(T))
    assert found.residences[0].cycles and all(c.failed == res.CYCLE_CONTRADICTED for c in found.residences[0].cycles)
    # the same libration, but the two strongest members resolved (S < 1): the composite well cannot test it
    sigma, a = libration(90.0, T)
    resolved = measured(sigma, a, CosineWell(T, overlap=0.5))
    assert all(c.failed == res.CYCLE_OVERLAP and c.weak for c in resolved.residences[0].cycles)
    assert resolved.unresolved and not resolved.held
    # below 45 deg such a cycle is no evidence either way (`CYCLE_SMALL`): no unresolved residence
    sigma, a = libration(20.0, T)
    small = measured(sigma, a, CosineWell(T, overlap=0.5))
    assert all(c.failed == res.CYCLE_SMALL and c.untested and not c.weak for c in small.residences[0].cycles)
    assert not small.unresolved


def cycle(t0, t1, failed):
    return res.WellCycle(t0, t1, 1.0, t1 - t0, t1 - t0, 1.0, 1.0, 0.0, 0.0, math.nan, failed)


def test_held_spans_are_not_bridged_across_an_untested_cycle():
    holds, weak, period = '', res.CYCLE_ADIABATIC, res.CYCLE_PERIOD
    # holds - holds: one span out to the residence's bounds
    assert res.held_spans([cycle(1, 3, holds), cycle(2, 4, holds)], 0, 10) == ((0.0, 10.0),)
    # a cycle that only misses the period law does not cut (measured, not untested)
    assert res.held_spans([cycle(1, 3, holds), cycle(4, 6, period), cycle(7, 9, holds)], 0, 10) == ((0.0, 10.0),)
    # weak between two holding stretches: two spans, each to its own side's bound, cut at the holding cycles
    spans = res.held_spans([cycle(1, 3, holds), cycle(4, 6, weak), cycle(7, 9, holds)], 0, 10)
    assert spans == ((0.0, 3.0), (7.0, 10.0))
    assert res.held_spans([cycle(1, 3, weak)], 0, 10) == ()


def test_certified_cycles_count_the_holding_loops_of_psi():
    residence = res.WellResidence(
        0.0,
        10.0,
        False,
        False,
        np.arange(1.0, 9.0),
        np.zeros(8),
        (replace(cycle(1, 3, ''), first_tp=0), replace(cycle(2, 4, ''), first_tp=1), replace(cycle(6, 8, ''), first_tp=5)),
    )
    sigma, a = libration(90.0, T)
    found = measured(sigma, a)
    episode = res.residence_episode(found.residences[0], WINDOW, found.track, T, sigma, 0, WINDOW, WINDOW, 0.1, S)
    episode = replace(episode, well_residence=residence, well_span=(0.0, 10.0))
    # TPs 0-3 (two overlapping cycles: 1.5 cycles) and TPs 5-7 (one cycle)
    assert res.certified_cycles(episode) == pytest.approx(2.5)


def test_the_span_is_lifted_where_sigma_has_no_episode_and_sigma_episodes_stay():
    from resonances.resonance.analysis import geometry as g

    sigma, a = libration(90.0, T)
    found = measured(sigma, a)
    tp = g.find_turning_points(T, sigma, math.radians(5.0), WINDOW)
    run = g._classify_run(0, tp, np.arange(len(tp)), WINDOW, S)
    # an accepted run of sigma keeps its place (lift only: Codex P3)
    kept = res.apply(found, [run], T, sigma, WINDOW, WINDOW, math.radians(5.0), S, 0, tp)
    assert len(kept) == 1 and kept[0].well_residence is None and found.lifted == 0
    # a rejected one gives way to the span, which covers the record in the frame psi
    rejected = replace(run, accepted=False, reject_reason=g.RejectReason.CENTRE_MOVES)
    runs = res.apply(found, [rejected], T, sigma, WINDOW, WINDOW, math.radians(5.0), S, 0, tp)
    assert len(runs) == 1 and runs[0].accepted and runs[0].frame == g.FRAME_PSI and runs[0].well_residence is not None
    assert found.replaced == 1 and found.lifted == 1 and all(g.covers_edges(runs[0], S))


def test_an_accepted_sigma_run_that_crosses_the_barrier_is_rejected():
    from resonances.resonance.analysis import geometry as g

    sigma = RATE * T + 2 * math.pi * T / 1500.0
    found = measured(sigma, np.zeros_like(T))
    # a 'run' of two turning points over the record (what a stall of sigma read as a swing would be), accepted
    ends = np.array([10, len(T) - 10])
    tp = g.TurningPoints(ends, T[ends], sigma[ends], np.array([1, -1]), 0.1)
    run = replace(g._classify_run(0, tp, np.arange(2), WINDOW, S), accepted=True)
    out = res.apply(found, [run], T, sigma, WINDOW, WINDOW, math.radians(5.0), S, 0, None)
    assert not out[0].accepted and out[0].reject_reason == g.RejectReason.BARRIER_CROSSED and found.rejected == 1


# --- item 7: the frame's mu -------------------------------------------------------------------------------------


def test_primary_mass_ratio_counts_the_planets_inside_the_orbit():
    planets = {name: const.PLANETS_AXIS[name] for name in const.SOLAR_SYSTEM}
    m = const.PLANETS_MASS
    assert primary_mass_ratio('heliocentric', 44.0, planets, m, 3.0) == 1.0
    inner = m['Mercury'] + m['Venus'] + m['Earth'] + m['Mars']
    assert primary_mass_ratio('jacobi', 2.8, planets, m, 3.0) == pytest.approx(1 + inner, rel=1e-15)
    # a Jupiter Trojan shares Jupiter's orbit: Jupiter is not interior (its co-orbital zone, 3 Hill radii)
    assert primary_mass_ratio('jacobi', 5.21, planets, m, 3.0) == pytest.approx(1 + inner, rel=1e-15)
    every = sum(m[name] for name in const.SOLAR_SYSTEM)
    assert primary_mass_ratio('jacobi', 44.0, planets, m, 3.0) == pytest.approx(1 + every, rel=1e-15)


def test_mean_motion_uses_the_frame_mu_inside_a_record_and_is_unchanged_outside():
    a = 44.0
    assert context_module.mean_motion(a) == 2 * math.pi * a**-1.5  # heliocentric: bit for bit
    ratio = 1.0013415
    token = context_module.PRIMARY_MASS_RATIO.set(ratio)
    try:
        n = float(context_module.mean_motion(a))
        assert n == pytest.approx(math.sqrt(4 * math.pi**2 * ratio / a**3), rel=1e-14)
        assert float(context_module.axis_from_mean_motion(n)) == pytest.approx(a, rel=1e-14)
        # the same n with G M_sun alone would put the body 0.02 au farther in at 44 au (the frame report's estimate)
        assert (4 * math.pi**2 / n**2) ** (1 / 3) == pytest.approx(a * ratio ** (-1 / 3), rel=1e-14)
        assert a - (4 * math.pi**2 / n**2) ** (1 / 3) == pytest.approx(0.0197, abs=5e-4)
    finally:
        context_module.PRIMARY_MASS_RATIO.reset(token)
    assert context_module.mean_motion(a) == 2 * math.pi * a**-1.5


# --- G4w, the terminal capture (the decision side) -----------------------------------------------------------------


def g4w(found, capture=None):
    from resonances.resonance.analysis.ledger import Ledger
    from resonances.resonance.analysis.mmr import decide
    from tests.resonances.analysis import builders

    geometry = builders.make_geometry(well_residences=found, terminal_capture=capture)
    return decide._g4w(geometry, Ledger.from_settings(S))


def test_g4w_reads_a_never_crossed_well_as_unfinished_and_says_nothing_without_a_valid_well():
    from resonances.resonance.analysis.mmr import decide
    from resonances.resonance.analysis.verdict import AngleStatus

    # a libration in the well with no closed cycle of psi read (no TP prominence): one residence, nothing crossed
    sigma, a = libration(90.0, T)
    found = res.measure(CosineWell(T), T, sigma, a, C_IDENTITY, math.radians(500.0), WINDOW, S)
    assert found.never_crossed and not found.held
    decision = g4w(found)
    assert decision.angle_status == AngleStatus.INSUFFICIENT_TIME and decision.rule == decide.RULE_G4W
    # the same record where the well is not valid somewhere: P3 says nothing, sigma's reading stands
    track = found.track
    invalid = replace(found, residences=(replace(found.residences[0], well_valid=False),))
    assert not invalid.never_crossed and g4w(invalid) is None
    assert g4w(res.WellResidences('no_track')) is None
    del track


def test_g4w_reads_a_residence_the_well_cannot_test_as_few_cycles():
    from resonances.resonance.analysis.verdict import AngleStatus, AngleSubtype

    sigma, a = libration(90.0, T)
    resolved = measured(sigma, a, CosineWell(T, overlap=0.5))  # weak cycles only: members resolved
    crossed = replace(resolved, crossings_yr=(T[-1] + 1.0,))  # not 'never crossed', the residence unresolved
    decision = g4w(crossed)
    assert decision.angle_status == AngleStatus.INSUFFICIENT_TIME and decision.subtype == AngleSubtype.FEW_CYCLES


def test_a_record_ending_in_a_residence_is_a_terminal_capture():
    # circulation that passes the barrier (psi = -pi) and enters the well at t_c, then 0.6 of a pendulum swing of 150 deg
    # (its turning point +A at t_c + P/2) to the end of the record
    amplitude = math.radians(150.0)
    period = pendulum_period(amplitude)
    t_c = T[-1] - 0.6 * period
    inside = -amplitude * np.cos(2 * math.pi * (T - t_c) / period)
    psi = np.where(T < t_c, -amplitude - 2 * math.pi * (t_c - T) / 1500.0, inside)
    sigma = RATE * T + psi
    a = np.gradient(psi, T) / C_IDENTITY  # a - a* = psi_dot / c: the a of the half-swing answers as the pendulum's
    found = measured(sigma, a)
    capture = res.terminal_capture(found, CosineWell(T), T, sigma, a, C_IDENTITY, S)
    assert found.crossings_yr and capture is not None
    assert capture.t1_yr == pytest.approx(T[-1]) and capture.a_ratio == pytest.approx(1.0, abs=0.35)
    decision = g4w(found, capture)
    assert decision is not None and str(decision.subtype) == 'arc'


def test_a_passage_over_the_barrier_and_back_keeps_the_run():
    from resonances.resonance.analysis import geometry as g

    # psi swings to 190 deg once (over the barrier at 180 deg) and comes back: a grazing of the separatrix, net 0 cells
    psi = math.radians(170.0) * np.cos(2 * math.pi * T / 4000.0)
    bump = (T > 9000) & (T < 11000)
    psi = np.where(bump, psi * (190.0 / 170.0), psi)
    sigma = RATE * T + psi
    found = measured(sigma, np.zeros_like(T))
    assert found.crossings_yr  # it does cross the barrier
    ends = np.array([10, len(T) - 10])
    tp = g.TurningPoints(ends, T[ends], sigma[ends], np.array([1, -1]), 0.1)
    run = replace(g._classify_run(0, tp, np.arange(2), WINDOW, S), accepted=True)
    out = res.apply(found, [run], T, sigma, WINDOW, WINDOW, math.radians(5.0), S, 0, None)
    assert out[0].accepted and found.rejected == 0


def test_certified_cycles_do_not_join_blocks_that_only_touch():
    sigma, a = libration(90.0, T)
    found = measured(sigma, a)
    episode = res.residence_episode(found.residences[0], WINDOW, found.track, T, sigma, 0, WINDOW, WINDOW, 0.1, S)
    cycles = (replace(cycle(1, 3, ''), first_tp=0), replace(cycle(4, 6, ''), first_tp=3))  # TPs 0-2 and 3-5
    residence = res.WellResidence(0.0, 10.0, False, False, np.arange(1.0, 9.0), np.zeros(8), cycles)
    episode = replace(episode, well_residence=residence, well_span=(0.0, 10.0))
    assert res.certified_cycles(episode) == pytest.approx(2.0)  # two loops, the half-swing 2-3 is no cycle


# --- round 3b: P3 never degrades a sigma episode -------------------------------------------------------------------


class AcceleratingWell(CosineWell):
    """The cosine well with a centre that accelerates: c = RATE t + K t^2 / 2, eps_c = K / w0^2 = 0.2 > 0.1 (the
    moving-well model does not apply: 755047's well, eps up to 3)."""

    K = 0.2 * W0**2

    def record_track(self, t0, t1, t_yr, angle_f):
        nodes = self.nodes
        centre = RATE * nodes + 0.5 * self.K * nodes**2
        n = len(nodes)
        return res.RecordWell(nodes, centre, centre + math.pi, np.full(n, W0), np.ones(n, dtype=bool), np.ones(n, dtype=int))


def accepted_run(sigma):
    from resonances.resonance.analysis import geometry as g

    ends = np.array([10, len(T) - 10])
    tp = g.TurningPoints(ends, T[ends], sigma[ends], np.array([1, -1]), 0.1)
    return replace(g._classify_run(0, tp, np.arange(2), WINDOW, S), accepted=True)


def test_a_crossing_where_the_well_is_not_adiabatic_rejects_nothing():
    sigma = RATE * T + 2 * math.pi * T / 1500.0  # the circulation the cosine well rejects (test above)
    model = AcceleratingWell(T)
    found = measured(sigma, np.zeros_like(T), model)
    assert found.crossings_yr
    track = model.record_track(0, 0, T, sigma)
    # eps_c of the track, independently: |c''| / w0^2 = K / w0^2
    assert abs(np.polyfit(track.t_yr, track.centre_rad, 2)[0] * 2) / W0**2 == pytest.approx(0.2, rel=1e-6)
    out = res.apply(found, [accepted_run(sigma)], T, sigma, WINDOW, WINDOW, math.radians(5.0), S, 0, None)
    assert out[0].accepted and found.rejected == 0


def test_a_swing_about_the_barrier_crosses_both_ways_and_rejects_nothing():
    from resonances.resonance.analysis import geometry as g

    # sigma librates about the top of the theory's well (482824 19N-32): psi = pi + 40 deg cos(2 pi t / 1500)
    sigma = RATE * T + math.pi + math.radians(40.0) * np.cos(2 * math.pi * T / 1500.0)
    found = measured(sigma, np.zeros_like(T))
    assert len(found.crossings_yr) > 10  # every half-swing crosses the barrier
    tp = g.find_turning_points(T, sigma, math.radians(5.0), WINDOW)
    run = replace(g._classify_run(0, tp, np.arange(len(tp)), WINDOW, S), accepted=True)
    out = res.apply(found, [run], T, sigma, WINDOW, WINDOW, math.radians(5.0), S, 0, tp)
    assert out[0].accepted and found.rejected == 0


def test_a_psi_loop_without_sigma_turns_is_not_lifted():
    from resonances.resonance.analysis import geometry as g

    sigma, a = libration(90.0, T)
    found = measured(sigma, a)
    tp = g.find_turning_points(T, sigma, math.radians(5.0), WINDOW)
    rejected = replace(g._classify_run(0, tp, np.arange(len(tp)), WINDOW, S), accepted=False, reject_reason=g.RejectReason.CENTRE_MOVES)
    # sigma turning once inside the span (511724 8J-3 17-22 kyr: a psi loop over a monotonic sigma) lifts nothing
    middle = np.array([len(T) // 2])
    one_turn = g.TurningPoints(middle, T[middle], sigma[middle], np.array([1]), 0.1)
    assert S.mmr_well_lift_sigma_turns == 2
    out = res.apply(found, [rejected], T, sigma, WINDOW, WINDOW, math.radians(5.0), S, 0, one_turn)
    assert found.lifted == 0 and not any(run.accepted for run in out)
    # with sigma's own turning points (about 17 half-swings in 20 kyr) the span is lifted
    out = res.apply(found, [rejected], T, sigma, WINDOW, WINDOW, math.radians(5.0), S, 0, tp)
    assert found.lifted == 1 and out[0].accepted and len(tp.times_yr) >= 2


# --- 2026-11-30: a lift is a libration of psi about the well; no bridge over a contradicted cycle ------------------


class ShapeOnlyWell(CosineWell):
    """The cosine well about c(t) = RATE t whose frozen loop is launched at the cycle's own half-swing, wherever the
    cycle's centre lies: every pendulum cycle holds (period law and a swing), so the cycle tests alone cannot tell where
    the centre is (the synthetic w18 record held 36 of 46 cycles with its centre running against the well)."""

    def loop(self, t0, t1, starts):
        amplitude = abs(float(starts[0]) - float(starts[1])) / 2
        return res.LoopTheory(pendulum_period(amplitude), 2 * W0 * math.sin(amplitude / 2), self.overlap)


def drifting_libration(t_yr, offset_rad):
    """sigma = c(t) + offset(t) + a 50-deg pendulum swing, and the pendulum's a (as `libration`)."""
    amplitude = math.radians(50.0)
    period = pendulum_period(amplitude)
    phase = 2 * math.pi * t_yr / period
    sigma = RATE * t_yr + offset_rad + amplitude * np.cos(phase)
    return sigma, -(2 * W0 * math.sin(amplitude / 2) / abs(C_IDENTITY)) * np.sin(phase)


def lift_once(t_yr, sigma, a):
    from resonances.resonance.analysis import geometry as g

    window = (0.0, float(t_yr[-1]))
    found = res.measure(ShapeOnlyWell(t_yr), t_yr, sigma, a, C_IDENTITY, math.radians(5.0), window, S)
    tp = g.find_turning_points(t_yr, sigma, math.radians(5.0), window)
    rejected = replace(g._classify_run(0, tp, np.arange(len(tp)), window, S), accepted=False, reject_reason=g.RejectReason.CENTRE_MOVES)
    out = res.apply(found, [rejected], t_yr, sigma, window, window, math.radians(5.0), S, 0, tp)
    return found, out


def test_a_residence_whose_centre_runs_against_the_well_is_not_lifted():
    t = np.arange(0.0, 9000.0, 5.0)
    # the observed centre c(t) + 100 deg - 2 RATE t runs backwards at the well's rate: psi's centre +100 -> -80 deg
    # over 9 kyr (4.3 swings of 50 deg), inside the cell (|psi| < 150 deg < 180): one residence, no crossing
    against, a = drifting_libration(t, math.radians(100.0) - 2 * RATE * t)
    found, out = lift_once(t, against, a)
    assert not found.crossings_yr and len(found.residences) == 1
    residence = found.residences[0]
    assert residence.cycles and all(cycle.holds for cycle in residence.cycles) and residence.spans  # what P3 lifted
    # psi's first and last full-cycle bands, independently: two bands of half-width 50 deg share no point when their
    # centres (v_i + 2 v_i+1 + v_i+2) / 4 differ by more than 100 deg (here about 20 deg/kyr over ~7 kyr)
    psi = residence.tp_psi_rad
    first, last = (psi[0] + 2 * psi[1] + psi[2]) / 4, (psi[-3] + 2 * psi[-2] + psi[-1]) / 4
    assert first - last > math.radians(100.0)
    assert found.lifted == 0 and found.centre_moved == 1 and found.replaced == 0
    assert len(out) == 1 and not out[0].accepted and out[0].reject_reason == 'centre_moves'
    # the same swing with its centre on the well's: lifted, in psi
    following, a = drifting_libration(t, 0.0 * t)
    found, out = lift_once(t, following, a)
    assert found.lifted == 1 and found.centre_moved == 0 and found.replaced == 1
    assert len(out) == 1 and out[0].accepted and out[0].frame == 'psi'


def test_a_contradicted_cycle_cuts_the_span_but_not_the_run_of_psi():
    holds, contradicted = '', res.CYCLE_CONTRADICTED
    cycles = [cycle(1, 3, holds), cycle(4, 6, contradicted), cycle(7, 9, holds)]
    assert res.held_spans(cycles, 0, 10) == ((0.0, 3.0), (7.0, 10.0))
    # the run of psi whose centre `psi_centre_holds` reads is cut by untested cycles only
    assert res.held_spans(cycles, 0, 10, res.UNTESTED) == ((0.0, 10.0),)


def test_a_swing_that_turns_back_before_the_minimum_is_no_terminal_capture():
    track = CosineWell(T).record_track(0, 0, T, None)
    t = np.arange(10000.0, 11000.0, 5.0)
    centre = RATE * t
    # entered over the barrier at psi = -180 deg: a capture swings on through the minimum (psi = 0) ...
    through = centre - math.pi + math.radians(200.0) * np.sin(math.pi * (t - t[0]) / (t[-1] - t[0]) / 2)
    assert res._swings_through_bottom(track, t, through, float(t[0]) - 1, float(t[-1]))
    # ... a swing about the barrier turns back 60 deg inside the cell (the w9 catalogue angle after its last crossing)
    back = centre - math.pi + math.radians(60.0) * np.sin(math.pi * (t - t[0]) / (t[-1] - t[0]))
    assert not res._swings_through_bottom(track, t, back, float(t[0]) - 1, float(t[-1]))


def test_a_returning_centre_in_a_well_never_left_is_lifted():
    """The barrier is never crossed and psi's centre turns back once (-71 -> +100 -> -71 deg over 18 kyr, a slow
    modulation whose 24-kyr period shows one return, as the ~36-kyr e-cycle in 50 kyr of 435092 1M-2+0+1): bands of
    half-width 50 deg at centres over 100 deg apart share no point and one return is no modulated centre, yet the angle stays in the
    well the whole record and its centre does not drift, so the span is lifted; the drift of
    `test_a_residence_whose_centre_runs_against_the_well_is_not_lifted` never turns back and stays rejected."""
    t = np.arange(0.0, 18000.0, 5.0)
    returning, a = drifting_libration(t, math.radians(100.0) * np.cos(2 * math.pi * (t - 9000.0) / 24000.0))
    found, out = lift_once(t, returning, a)
    assert not found.crossings_yr and len(found.residences) == 1
    psi = found.residences[0].tp_psi_rad
    # independently: the full-cycle centres (v_i + 2 v_i+1 + v_i+2) / 4 rise and fall back by more than the 100 deg two
    # bands of half-width 50 deg can bridge
    centres = (psi[:-2] + 2 * psi[1:-1] + psi[2:]) / 4
    assert centres.max() - centres[0] > math.radians(100.0) and centres.max() - centres[-1] > math.radians(100.0)
    assert found.lifted == 1 and found.centre_moved == 0
    assert any(episode.accepted and episode.frame == 'psi' for episode in out)
