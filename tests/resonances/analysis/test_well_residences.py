"""P3 (v1.1.0 2026-11-27, `analysis.residence`): residences of sigma_f in the theory's moving well, and item 7 (the
frame's mu in a <-> n).

The model of the well is analytic here: a cosine pendulum psi_ddot = -w0^2 sin psi about a centre moving at a constant
rate (`CosineWell`). Its loop period is the pendulum's 4 K(sin(A/2)) / w0 (complete elliptic integral of the first kind,
`scipy.special.ellipk` with m = sin^2(A/2)), a leg from a turning point at A down to the bottom is a quarter of it,
K(sin^2(A/2)) / w0 (the well is symmetric), and the largest |sigma_dot| on a loop of half-amplitude A is 2 w0 sin(A/2)
(energy conservation); all are written out here, independently of `averaged_potential`."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ellipk

from resonances.data import const
from resonances.data.frames import primary_mass_ratio
from resonances.resonance.analysis import geometry as g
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

    def legs(self, t0, t1, starts):
        middle = (t0 + t1) / 2
        amplitudes = [abs(math.remainder(float(s) - RATE * middle, 2 * math.pi)) for s in starts]
        return pendulum_legs(amplitudes, self.overlap)


def pendulum_legs(amplitudes, overlap=math.nan):
    """`residence.WellLegs` of the cosine pendulum: per turning point its loop, the leg to the bottom (a quarter of
    the loop) and the bottom speed."""
    loops = tuple(pendulum_period(a) for a in amplitudes)
    return res.WellLegs(loops, tuple(p / 4 for p in loops), tuple(2 * W0 * math.sin(a / 2) for a in amplitudes), overlap)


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


def cycle(t0, t1, failed, first_event=None):
    """A revolution over [t0, t1] (events from 4 t0 by default: revolutions that start a time unit apart share an event,
    as consecutive type-A revolutions share a turning point)."""
    first = 4 * int(t0) if first_event is None else first_event
    return res.WellCycle(t0, t1, 1.0, t1 - t0, t1 - t0, 1.0, 1.0, 0.0, 0.0, math.nan, failed, first)


def test_held_spans_are_not_bridged_across_an_untested_cycle():
    holds, weak, period = '', res.CYCLE_ADIABATIC, res.CYCLE_PERIOD
    # holds - holds (two revolutions sharing an event: 2 counted): one span out to the residence's bounds
    assert res.held_spans([cycle(1, 3, holds), cycle(2, 4, holds)], 0, 10) == ((0.0, 10.0),)
    # a cycle that only misses the period law does not cut (measured, not untested)
    assert res.held_spans([cycle(1, 3, holds), cycle(4, 6, period), cycle(7, 9, holds)], 0, 10) == ((0.0, 10.0),)
    # weak between two holding revolutions: two spans, each cut at the weak cycle; each is a lone revolution, so it
    # is its own span, not stretched to the residence's bound (round 9 step 4a)
    spans = res.held_spans([cycle(1, 3, holds), cycle(4, 6, weak), cycle(7, 9, holds)], 0, 10)
    assert spans == ((1.0, 3.0), (7.0, 9.0))
    # two holding revolutions on each side reach their side's bound
    two = [cycle(1, 2, holds), cycle(2, 3, holds), cycle(4, 6, weak), cycle(7, 8, holds), cycle(8, 9, holds)]
    assert res.held_spans(two, 0, 10) == ((0.0, 3.0), (7.0, 10.0))
    assert res.held_spans([cycle(1, 3, weak)], 0, 10) == ()


def test_certified_cycles_count_the_holding_loops_of_psi():
    residence = res.WellResidence(
        0.0,
        10.0,
        False,
        False,
        np.arange(1.0, 9.0),
        np.zeros(8),
        (cycle(1, 3, '', 0), cycle(2, 4, '', 2), cycle(6, 8, '', 10)),
    )
    sigma, a = libration(90.0, T)
    found = measured(sigma, a)
    episode = res.residence_episode(found.residences[0], WINDOW, found.track, T, sigma, 0, WINDOW, WINDOW, 0.1, S)
    episode = replace(episode, well_residence=residence, well_span=(0.0, 10.0))
    # events 0-6 (two witnesses half a revolution apart: 1.5 revolutions) and events 10-14 (one revolution)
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


def test_overlapping_revolutions_count_once_between_turning_points():
    # X T X T X T X: the type-A revolution (events 1-5) and the type-B ones on either side (0-4, 2-6) are one cycle,
    # (3 TPs - 1) / 2, as a sigma episode of three turning points; a lone type B (two TPs) counts 1, as a 2-TP cycle
    # closed by its return; T X T X T X T X T (five turning points) counts 2
    b = res.KIND_B
    flanked = [replace(cycle(0, 1, '', 0), kind=b), cycle(0, 1, '', 1), replace(cycle(0, 1, '', 2), kind=b)]
    assert res.counted_revolutions(flanked) == pytest.approx(1.0)
    assert res.counted_revolutions([replace(cycle(0, 1, '', 0), kind=b)]) == pytest.approx(1.0)
    assert res.counted_revolutions([replace(cycle(0, 1, '', k), kind=res.KIND_A if k % 2 == 0 else b) for k in range(5)]) == pytest.approx(
        2.0
    )


def test_certified_cycles_do_not_join_blocks_that_only_touch():
    sigma, a = libration(90.0, T)
    found = measured(sigma, a)
    episode = res.residence_episode(found.residences[0], WINDOW, found.track, T, sigma, 0, WINDOW, WINDOW, 0.1, S)
    cycles = (cycle(1, 3, '', 0), cycle(4, 6, '', 5))  # events 0-4 and 5-9
    residence = res.WellResidence(0.0, 10.0, False, False, np.arange(1.0, 9.0), np.zeros(8), cycles)
    episode = replace(episode, well_residence=residence, well_span=(0.0, 10.0))
    assert res.certified_cycles(episode) == pytest.approx(2.0)  # two revolutions, the quarter-turn 4-5 is no cycle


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

    def legs(self, t0, t1, starts):
        amplitude = (max(float(s) for s in starts) - min(float(s) for s in starts)) / 2
        return pendulum_legs([amplitude] * len(starts), self.overlap)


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


def test_a_centre_returning_once_passes_only_in_a_residence_that_is_the_whole_record():
    """The never-left clause of `psi_centre_holds` (round-9 audit): one return of the centre suffices only where the
    record itself bounds the count, a residence with no crossing at either side, none merged and the well valid
    throughout (`WellResidence.whole_record`), and only within libration_modulated_range_max_rad (pi), as any
    modulated centre."""
    prominence = math.radians(10.0)
    once = np.radians([0.0, 60.0, 120.0, 60.0, 0.0])  # one turn, range 120 deg
    wide = np.radians([0.0, 100.0, 200.0, 100.0, 0.0])  # one turn, range 200 deg > 180
    assert g.turn_count(once, prominence) == 1 and not g.centre_modulated(once, prominence, S)  # needs 3 returns
    assert g.centre_modulated(once, prominence, S, returns=1)
    assert not g.centre_modulated(wide, prominence, S, returns=1)
    base = dict(t0_yr=0.0, t1_yr=1.0, start_crossed=False, end_crossed=False, tp_times_yr=np.zeros(0), tp_psi_rad=np.zeros(0))
    assert res.WellResidence(**base).whole_record
    assert not res.WellResidence(**base, merged=1).whole_record  # a crossing where the well was not valid
    assert not res.WellResidence(**base, well_valid=False).whole_record
    assert not res.WellResidence(**{**base, 'end_crossed': True}).whole_record


def test_a_contradicted_cycle_cuts_the_span_but_not_the_run_of_psi():
    holds, contradicted = '', res.CYCLE_CONTRADICTED
    cycles = [cycle(1, 3, holds), cycle(4, 6, contradicted), cycle(7, 9, holds)]
    assert res.held_spans(cycles, 0, 10) == ((1.0, 3.0), (7.0, 9.0))  # lone revolutions: their own spans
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
    # ... and so does one that jitters back over the barrier just after the crossing (8 deg into the cell behind,
    # where psi reads +172 deg against -180 + a few deg ahead): the sign flips between two cells, not through the
    # minimum of the cell it turns in (round-9 audit)
    jitter = back - math.radians(8.0) * np.exp(-(((t - t[0]) / 30.0) ** 2))
    assert jitter[0] < centre[0] - math.pi  # independently: the first samples sit behind the barrier
    assert not res._swings_through_bottom(track, t, jitter, float(t[0]) - 1, float(t[-1]))
    # a sample exactly at the bottom (psi = 0) between two of opposite sign is a crossing; one that only touches it
    # and turns back is none (Codex's review: both neighbouring products are zero there)
    i = int(np.argmax(through - centre > 0))  # the first sample past the bottom
    exact = through.copy()
    exact[i] = centre[i]
    assert exact[i - 1] - centre[i - 1] < 0 < exact[i + 1] - centre[i + 1]
    assert res._swings_through_bottom(track, t, exact, float(t[0]) - 1, float(t[-1]))
    touch = np.minimum(through, centre)  # rises to the bottom and stays on it: never past it
    assert not res._swings_through_bottom(track, t, touch, float(t[0]) - 1, float(t[-1]))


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


# --- round 9 step 4a: revolutions about the moving well's bottom (types A and B), legs, the phase return, F in psi ---


def quarter_time(amplitude_rad: float) -> float:
    """The cosine pendulum's time from a turning point at A down to the bottom: K(sin^2(A/2)) / w0, a quarter of
    `pendulum_period` (the well is symmetric)."""
    return ellipk(math.sin(amplitude_rad / 2) ** 2) / W0


def test_a_leg_of_the_profile_is_the_time_from_the_turning_point_down_to_the_bottom():
    from scipy.integrate import solve_ivp
    from scipy.optimize import minimize_scalar

    from resonances.resonance.analysis.mmr.averaged_potential import leg_in_profile

    # the cosine pendulum: a leg is K(sin^2(A/2)) / w0, the bottom speed 2 w0 sin(A/2) (energy conservation)
    grid = np.linspace(-3 * math.pi, 3 * math.pi, 769)
    for amplitude in (math.radians(60.0), math.radians(150.0)):
        period, leg, rate = leg_in_profile(grid, W0**2 * (1 - np.cos(grid)), amplitude)
        assert period == pytest.approx(pendulum_period(amplitude), rel=1e-5)
        assert leg == pytest.approx(quarter_time(amplitude), rel=1e-5) and rate == pytest.approx(2 * W0 * math.sin(amplitude / 2), rel=1e-5)

    # an asymmetric well V = w0^2 (1 - cos x + 0.3 sin 2x): the leg from each side, against an integration of
    # x'' = -V'(x) from rest to the bottom (solve_ivp, an event at the minimum)
    def potential(x):
        return W0**2 * (1 - np.cos(x) + 0.3 * np.sin(2 * x))

    bottom = minimize_scalar(potential, bounds=(-1.5, 1.5), method='bounded', options={'xatol': 1e-12}).x
    for start in (bottom + 1.2, bottom - 1.0):
        _, leg, rate = leg_in_profile(grid, potential(grid), start)

        def force(_, y):
            return [y[1], -(W0**2) * (math.sin(y[0]) + 0.6 * math.cos(2 * y[0]))]

        def at_bottom(_, y):
            return y[0] - bottom

        at_bottom.terminal = True
        flight = solve_ivp(force, (0, 1e5), [start, 0.0], events=at_bottom, rtol=1e-11, atol=1e-13)
        assert leg == pytest.approx(float(flight.t_events[0][0]), rel=1e-4)
        assert rate == pytest.approx(abs(float(flight.y_events[0][0][1])), rel=1e-4)
    # the two legs at one energy make half its loop
    period, upper_leg, _ = leg_in_profile(grid, potential(grid), bottom + 1.2)
    _, lower, _ = averaging_orbit(grid, potential(grid), bottom + 1.2)
    _, lower_leg, _ = leg_in_profile(grid, potential(grid), lower)
    assert upper_leg + lower_leg == pytest.approx(period / 2, rel=1e-4)


def averaging_orbit(grid, values, start):
    from resonances.resonance.analysis.mmr.averaged_potential import orbit_in_profile

    return orbit_in_profile(grid, values, start)


def one_revolution(t_yr, amplitude_deg, t1, centre=None, speed=1.0):
    """A circulation of psi upwards that enters the well over its barrier, makes ONE revolution about the bottom (a
    pendulum-period sine from the bottom crossing at t1 to the next upward one) and leaves over the barrier on the
    other side: two turning points of psi, bracketed by three crossings of the bottom (type B, 189880 9J-4's events);
    sigma = c(t) + psi with the well's track `centre` (CosineWell's by default), a from the identity a - a* =
    psi_dot / c. `speed` > 1 runs the loop that many times faster than the well's own loop."""
    amplitude = math.radians(amplitude_deg)
    period = pendulum_period(amplitude) / speed
    rate = amplitude * 2 * math.pi / period  # the sine's rate at its crossings: the circulation joins it smoothly
    psi = np.where(
        t_yr < t1,
        rate * (t_yr - t1),
        np.where(t_yr > t1 + period, rate * (t_yr - t1 - period), amplitude * np.sin(2 * math.pi * (t_yr - t1) / period)),
    )
    sigma = (RATE * t_yr if centre is None else centre(t_yr)) + psi
    return sigma, np.gradient(psi, t_yr) / C_IDENTITY, period


def test_one_revolution_between_two_barrier_crossings_is_a_type_b_cycle_and_is_lifted_alone():
    from resonances.resonance.analysis import geometry as g

    t1 = 8000.0
    sigma, a, period = one_revolution(T, 120.0, t1)
    found = measured(sigma, a)
    (residence,) = [r for r in found.residences if r.cycles]
    assert residence.start_crossed and residence.end_crossed
    # the events: bottom up, turn above, bottom down, turn below, bottom up
    assert [(e.turn, e.side) for e in residence.events] == [(False, 1), (True, 1), (False, -1), (True, -1), (False, 1)]
    (cycle,) = residence.cycles
    assert cycle.kind == res.KIND_B and cycle.holds
    assert (cycle.t0_yr, cycle.t1_yr) == (pytest.approx(t1, abs=6.0), pytest.approx(t1 + period, abs=6.0))
    # the frozen well's time: four legs of a 120-deg pendulum, each K(sin^2 60 deg) / w0
    assert cycle.theory_period_yr == pytest.approx(4 * quarter_time(math.radians(120.0)), rel=1e-4)  # TPs on a 5-yr grid
    assert cycle.period_ratio == pytest.approx(1.0, abs=0.01)
    # the a swing: a sine's 2 A (2 pi / P) / |c| against the pendulum's 2 x 2 w0 sin(A / 2) / |c|
    expected = (math.radians(120.0) * 2 * math.pi / period) / (2 * W0 * math.sin(math.radians(60.0)))
    assert cycle.a_ratio == pytest.approx(expected, rel=0.02)
    assert found.to_columns()['res_n_rev_b'] == 1
    # a lone revolution is its own span, not stretched to the barrier crossings
    assert residence.spans == ((cycle.t0_yr, cycle.t1_yr),)
    tp = g.find_turning_points(T, sigma, math.radians(5.0), WINDOW)
    runs = res.apply(found, [], T, sigma, WINDOW, WINDOW, math.radians(5.0), S, 0, tp)
    (episode,) = runs
    assert episode.accepted and episode.frame == g.FRAME_PSI and episode.n_tp == 2
    assert episode.period_med_yr == pytest.approx(period, abs=12.0)  # crossing to crossing, not nan
    assert res.certified_cycles(episode) == pytest.approx(1.0)


def leg_wise_libration(amplitudes_deg, t_yr):
    """psi from a turning point at -A0 through the bottom to +A1, back through the bottom to -A2 (each quarter-turn a
    quarter sine lasting the pendulum's leg of its own turning point), starting and ending a quarter-leg off the turns
    without reaching the bottom: three turning points, two crossings, one type-A revolution of period
    q(A0) + 2 q(A1) + q(A2)."""
    a0, a1, a2 = (math.radians(x) for x in amplitudes_deg)
    q0, q1, q2 = quarter_time(a0), quarter_time(a1), quarter_time(a2)
    start = 0.5 * q0
    marks = np.cumsum([start, q0, q1, q1, q2])  # TP0, bottom, TP1, bottom, TP2
    s = t_yr
    psi = np.select(
        [s < marks[0], s < marks[1], s < marks[2], s < marks[3], s < marks[4]],
        [
            -a0 * np.cos(np.pi / 2 * (marks[0] - s) / q0),
            -a0 * np.cos(np.pi / 2 * (s - marks[0]) / q0),
            a1 * np.sin(np.pi / 2 * (s - marks[1]) / q1),
            a1 * np.cos(np.pi / 2 * (s - marks[2]) / q1),
            -a2 * np.sin(np.pi / 2 * (s - marks[3]) / q2),
        ],
        -a2 * np.cos(np.pi / 2 * (s - marks[4]) / q2),
    )
    return psi, marks, (q0, q1, q2)


def test_a_type_a_revolution_is_timed_leg_by_leg():
    amplitudes = (145.0, 147.0, 165.0)  # 466855 11J-5's turning points of psi, -145, +147, -165 deg
    psi, marks, (q0, q1, q2) = leg_wise_libration(amplitudes, T)
    keep = T < marks[4] + 0.5 * q2  # the record ends on the way back from the last turn, before the bottom
    t, psi = T[keep], psi[keep]
    sigma = RATE * t + psi
    window = (0.0, float(t[-1]))
    found = res.measure(CosineWell(t), t, sigma, np.gradient(psi, t) / C_IDENTITY, C_IDENTITY, math.radians(5.0), window, S)
    (residence,) = found.residences
    assert [(e.turn, e.side) for e in residence.events] == [(True, -1), (False, 1), (True, 1), (False, -1), (True, -1)]
    (cycle,) = residence.cycles
    assert cycle.kind == res.KIND_A and cycle.holds
    # weights 1:2:1 on the three turning points' legs, independently from K(sin^2(A/2)) / w0
    assert cycle.theory_period_yr == pytest.approx(q0 + 2 * q1 + q2, rel=1e-4)
    assert cycle.period_ratio == pytest.approx(1.0, abs=0.01)
    # the loop through the first two turning points alone (P3 before 4a) would be 2 q0 + 2 q1: 7.6 % short
    assert (q0 + 2 * q1 + q2) / (2 * q0 + 2 * q1) > 1.07


def test_a_slow_circulation_and_a_back_step_through_the_bottom_make_no_revolution_that_holds():
    from resonances.resonance.analysis import geometry as g

    # psi rotates downwards just above the separatrix (E = 2 w0^2 (1 + 1e-6)): at the top its speed falls to
    # 2 w0 sqrt(1e-6) = 6.3e-6 rad/yr, below the well's own rate 1.7e-4 rad/yr, so sigma = c + psi turns back there
    # (a slow circulation near a*) while psi never does: turning points of sigma without turning points of psi
    grid = np.linspace(0.0, -6 * math.pi, 300001)
    speed = np.sqrt(2 * (2 * W0**2 * (1 + 1e-6) - W0**2 * (1 - np.cos(grid))))
    times = np.concatenate([[0.0], np.cumsum(np.diff(-grid) / ((speed[1:] + speed[:-1]) / 2))])
    t = np.arange(0.0, float(times[-1]), 5.0)
    psi = np.interp(t, times, grid)
    sigma = RATE * t + psi
    window = (0.0, float(t[-1]))
    found = res.measure(CosineWell(t), t, sigma, np.gradient(psi, t) / C_IDENTITY, C_IDENTITY, math.radians(5.0), window, S)
    tp = g.find_turning_points(t, sigma, math.radians(1.0), window)
    assert len(tp) >= 2 and len(found.crossings_yr) >= 2  # sigma turns, psi crosses the barrier every rotation
    assert not any(r.cycles for r in found.residences) and not found.held
    assert res.apply(found, [], t, sigma, window, window, math.radians(5.0), S, 0, tp) == []
    # a circulation upwards (a turn in 1.5 kyr) that steps back as it passes the bottom, psi = rate (t - t0) -
    # 30 deg (tanh((t - t0) / 20 yr) / 2): it turns at about +7 and -7 deg, 44 yr apart, bracketed by three crossings
    # of the bottom, a type-B window, but ~90 yr against the 2-kyr loop of a 7-deg swing in this well: contradicted,
    # never a revolution that holds (1864 3E-5S-5's back-step of a circulation)
    rate = 2 * math.pi / 1500.0
    psi = rate * (T - 9000.0) - math.radians(30.0) * np.tanh((T - 9000.0) / 20.0) / 2
    found = measured(RATE * T + psi, np.gradient(psi, T) / C_IDENTITY)
    stepped = [c for r in found.residences for c in r.cycles]
    assert stepped and all(c.kind == res.KIND_B for c in stepped)
    assert not any(c.holds for c in stepped) and all(c.failed == res.CYCLE_CONTRADICTED for c in stepped)


class StillCosineWell(CosineWell):
    """A cosine well whose centre `centre(t)` and validity at the nodes are given."""

    def __init__(self, t_yr, centre, valid=None):
        super().__init__(t_yr)
        self.centre = centre
        self.valid = np.ones(len(self.nodes), dtype=bool) if valid is None else valid(self.nodes)

    def record_track(self, t0, t1, t_yr, angle_f):
        nodes = self.nodes
        centre = self.centre(nodes)
        n = len(nodes)
        return res.RecordWell(nodes, centre, centre + math.pi, np.full(n, W0), self.valid.copy(), np.ones(n, dtype=int))

    def legs(self, t0, t1, starts):
        middle = (t0 + t1) / 2
        amplitudes = [abs(math.remainder(float(s) - float(self.centre(np.array([middle]))[0]), 2 * math.pi)) for s in starts]
        return pendulum_legs(amplitudes, self.overlap)


def test_a_revolution_in_a_well_that_is_not_adiabatic_or_not_valid_is_not_read():
    from resonances.resonance.analysis import geometry as g

    t1 = 8000.0
    # the centre accelerates: eps_c = K / w0^2 = 0.2 > MMR_WELL_ADIABATIC_EPS (0.1); sigma follows that well
    k = 0.2 * W0**2

    def accelerating(times):
        return RATE * times + 0.5 * k * (times - t1) ** 2

    sigma, a, _ = one_revolution(T, 120.0, t1, accelerating)
    found = measured(sigma, a, StillCosineWell(T, accelerating))
    (cycle,) = [c for r in found.residences for c in r.cycles]
    assert cycle.kind == res.KIND_B and cycle.failed == res.CYCLE_ADIABATIC and cycle.eps_c == pytest.approx(0.2, rel=0.01)
    tp = g.find_turning_points(T, sigma, math.radians(5.0), WINDOW)
    assert res.apply(found, [], T, sigma, WINDOW, WINDOW, math.radians(5.0), S, 0, tp) == []
    # the steady well, but one node inside the revolution invalid (no minimum there): the revolution is not measured
    sigma, a, _ = one_revolution(T, 120.0, t1)
    found = measured(sigma, a, StillCosineWell(T, lambda x: RATE * x, lambda nodes: np.abs(nodes - (t1 + 600.0)) > 70.0))
    (cycle,) = [c for r in found.residences for c in r.cycles]
    assert cycle.failed == res.CYCLE_NOT_MEASURED and not cycle.holds


def test_a_two_tp_run_the_moving_well_reads_is_closed_by_its_revolution_not_by_the_phase_return():
    from resonances.resonance.analysis.filtering import edge_window, lowpass
    from resonances.resonance.analysis import geometry as g

    # one revolution of a 120-deg pendulum in a cosine well that stands still (`one_revolution`), sigma filtered as
    # the MMR geometry reads it, with the phase return on (`return_closure`)
    still = StillCosineWell(T, lambda times: 0.0 * times)
    sigma, a, period = one_revolution(T, 120.0, 8000.0, still.centre)
    cutoff = 100.0

    def angle(record_well):
        sigma_f = lowpass(T, sigma, cutoff, 2)
        return g.FilteredAngle(
            t_yr=T,
            angle_raw=sigma,
            angle_f=sigma_f,
            rate_f=np.gradient(sigma_f, T),
            angle_f_half=lowpass(T, sigma, cutoff / 2, 2),
            angle_f_double=lowpass(T, sigma, 2 * cutoff, 2),
            slow_f=lowpass(T, a, cutoff, 2),
            identity_coefficient=C_IDENTITY,
            cutoff_yr=cutoff,
            step_yr=5.0,
            window=edge_window(T, cutoff),
            return_closure=True,
            record_well=record_well,
        )

    # without the moving well (a co-orbital, three-body or member row) sigma's own phase return closes the run
    plain = g.measure_geometry(angle(None), math.radians(5.0), S)
    (returned,) = [run for run in plain.runs if run.accepted]
    assert returned.closed_by_return and returned.well_residence is None
    # with it the run is the well's: no phase return; the type-B revolution is lifted in its place, one cycle
    read = g.measure_geometry(angle(still), math.radians(5.0), S)
    (episode,) = [run for run in read.runs if run.accepted]
    assert not episode.closed_by_return and episode.well_residence is not None and episode.frame == g.FRAME_PSI
    assert episode.period_med_yr == pytest.approx(period, rel=0.03)
    assert res.certified_cycles(episode) == pytest.approx(1.0)
    # in the moving cosine well (10 deg/kyr) sigma does not come back to its state (its rate at the down-crossing is
    # not minus that at the up-crossing: 189880 9J-4), so its phase return closes nothing; the revolution still holds
    sigma, a, period = one_revolution(T, 120.0, 8000.0)
    plain = g.measure_geometry(angle(None), math.radians(5.0), S)
    assert not any(run.accepted for run in plain.runs)
    read = g.measure_geometry(angle(CosineWell(T)), math.radians(5.0), S)
    (episode,) = [run for run in read.runs if run.accepted]
    assert episode.well_residence is not None and res.certified_cycles(episode) == pytest.approx(1.0)


def test_f_reads_the_swing_of_psi_about_the_well_for_an_episode_accepted_in_psi():
    from resonances.resonance.analysis import geometry as g
    from resonances.resonance.analysis.mmr import strength as st
    from tests.resonances.analysis.builders import make_episode

    # psi = 20 deg + 60 deg cos(2 pi t / 2 kyr) about a well whose centre runs at 0.9 of psi's top speed: sigma =
    # c + psi turns (c_dot + psi_dot changes sign) only on short half-cycles about c + 20 deg, 26 deg wide: none holds
    # the well's centre, while psi swings through it from -40 to +80 deg
    t = np.arange(0.0, 12000.0, 2.0)
    amplitude, omega, offset = math.radians(60.0), 2 * math.pi / 2000.0, math.radians(20.0)
    c_rate = 0.9 * amplitude * omega
    psi = offset + amplitude * np.cos(omega * t)
    sigma = c_rate * t + psi
    tp = g.find_turning_points(t, sigma, math.radians(1.0), (0.0, float(t[-1])))
    well = g.MovingWell(g.WELL_OK, t[::50], c_rate * t[::50])
    episode = make_episode(
        tp_times_yr=np.asarray(tp.times_yr),
        tp_values_rad=np.asarray(tp.values_rad),
        frame=g.FRAME_PSI,
        well=well,
        tp_prominence_rad=math.radians(1.0),
        tp_step_max_yr=float(np.max(np.diff(tp.times_yr))),
    )
    frame = st.well_frame(episode, t, sigma)
    assert frame is not None and np.allclose(np.abs(frame.psi_rad - offset), amplitude, atol=1e-4)  # psi's own turns
    snapshots = (2500.0, 4500.0, 6500.0)  # the middles of sigma's short half-cycles
    for snapshot in snapshots:
        centre = c_rate * snapshot
        assert st.observed_centre(episode, snapshot, frame) == pytest.approx(math.fmod(centre, 2 * math.pi), abs=1e-9)
        lo, hi = st.observed_swing(episode, snapshot, frame)
        assert lo < centre < hi and hi - lo == pytest.approx(2 * amplitude, abs=1e-3)  # psi's swing about c(t)
    # sigma's own half-cycles: none of the three contains the well's centre at its snapshot
    swings = [st.observed_swing(episode, x) for x in snapshots]
    assert all(not lo <= c_rate * x <= hi for (lo, hi), x in zip(swings, snapshots))
    # an episode accepted in sigma keeps sigma's reading
    assert st.well_frame(replace(episode, frame=g.FRAME_SIGMA), t, sigma) is None


def test_a_loop_the_angle_passes_through_is_a_pause_of_the_circulation_not_an_unresolved_residence():
    """`residence.is_pause` (2026-12-24, the author's 269363 2J-1, FAIR stage 1): a residence entered and left over the
    barrier the same way, no cycle holding, whose untested cycles make at most MMR_WELL_PAUSE_REVOLUTIONS (1) revolution,
    is a loop of a circulation; G4w does not read it as a stretch the well cannot test. A loop at the well's own period
    (a one-cycle capture the well cannot test, Codex's objection) goes with it: the author's choice. A reflection (in
    and out on one side), two untested revolutions, a residence from the window's start (500732 11J-5 0-17 kyr) and
    the setting at 0 stay unresolved."""
    from resonances.resonance.analysis.verdict import AngleStatus, AngleSubtype

    t1 = 8000.0
    k = 0.2 * W0**2  # eps_c = 0.2 > MMR_WELL_ADIABATIC_EPS: the revolution is weak (`CYCLE_ADIABATIC`)

    def accelerating(times):
        return RATE * times + 0.5 * k * (times - t1) ** 2

    # twice as fast as the frozen 120-deg loop: period ratio 1/2, off the law (|1/2 - 1| > SEPARATRIX_PERIOD_TOL 0.2),
    # inside the contradiction bound 1/sqrt(10); the a swing 2 x 0.88 (a sine's against the pendulum's) inside sqrt(10)
    sigma, a, _ = one_revolution(T, 120.0, t1, accelerating, speed=2.0)
    found = measured(sigma, a, StillCosineWell(T, accelerating))
    (residence,) = [r for r in found.residences if r.cycles]
    (loop,) = residence.cycles
    assert loop.failed == res.CYCLE_ADIABATIC and loop.period_ratio == pytest.approx(0.5, abs=0.02)
    # psi runs upwards before and after the loop: every crossing goes the same way, so every interior residence is
    # passed through, and the first and last (bounded by the window) are not
    assert residence.start_crossed and residence.end_crossed and residence.passed_through
    assert all(r.passed_through for r in found.residences[1:-1])
    assert not found.residences[0].passed_through and not found.residences[-1].passed_through
    assert residence.pause and not residence.unresolved and not found.unresolved
    assert g4w(found) is None  # G4 reads the circulation

    # the same loop at the well's own period (ratio 1), a one-cycle capture the well cannot test: one loop is no stay
    sigma, a, _ = one_revolution(T, 120.0, t1, accelerating)
    found = measured(sigma, a, StillCosineWell(T, accelerating))
    (residence,) = [r for r in found.residences if r.cycles]
    assert residence.passed_through and residence.cycles[0].period_ratio == pytest.approx(1.0, abs=0.01)
    assert residence.pause and not residence.unresolved and g4w(found) is None
    # with the rule off (MMR_WELL_PAUSE_REVOLUTIONS = 0) the loop is a stretch the well cannot test again
    off = replace(S, mmr_well_pause_revolutions=0.0)
    (residence,) = [r for r in measured(sigma, a, StillCosineWell(T, accelerating), settings=off).residences if r.cycles]
    assert not residence.pause and residence.unresolved
    decision = g4w(res.WellResidences('ok', (residence,), crossings_yr=(residence.t0_yr, residence.t1_yr)))
    assert decision.angle_status == AngleStatus.INSUFFICIENT_TIME and decision.subtype == AngleSubtype.FEW_CYCLES

    def fast(t0, t1, failed, first_event=None):
        return replace(cycle(t0, t1, failed, first_event), period_ratio=0.5)

    weak = res.CYCLE_ADIABATIC
    lone = (fast(1, 3, weak),)
    two = (fast(1, 3, weak), fast(2, 4, weak))  # sharing an event: five turning points, two counted revolutions
    apart = (fast(1, 3, weak), fast(5, 7, res.CYCLE_SMALL))  # a weak loop, then a small one: two revolutions
    assert res.counted_revolutions(lone) == 1 and res.counted_revolutions(two) == res.counted_revolutions(apart) == 2
    assert res.is_pause(lone, True, S)
    assert not res.is_pause(lone, False, S)  # entered and left on one side: the well turned the angle back
    assert not res.is_pause(two, True, S) and not res.is_pause(apart, True, S)  # more than a loop on the way round
    assert res.is_pause((cycle(1, 3, weak),), True, S)  # the well's own period too (the author's choice)
    # a lone small loop is a pause as well (Codex F5); it never made a residence unresolved (no weak cycle)
    assert res.is_pause((fast(1, 3, res.CYCLE_SMALL),), True, S)
    assert not res.is_pause(lone + (fast(5, 7, ''),), True, S)  # a holding cycle: no pause
    base = dict(t0_yr=0.0, t1_yr=10.0, start_crossed=True, end_crossed=True, tp_times_yr=np.zeros(0), tp_psi_rad=np.zeros(0))
    longer = res.WellResidence(**base, cycles=two, passed_through=True, pause=res.is_pause(two, True, S))
    assert longer.unresolved
    decision = g4w(res.WellResidences('ok', (longer,), crossings_yr=(0.0, 10.0)))
    assert decision.angle_status == AngleStatus.INSUFFICIENT_TIME and decision.subtype == AngleSubtype.FEW_CYCLES


def test_passed_through_pairs_each_residence_with_the_directions_of_its_own_valid_crossings():
    """psi climbs over the barrier twice, falls back over it twice and climbs once more; the first crossing is where
    the well is not valid (merged). The valid crossings go +, -, -, +: only the residence between the two falls is
    passed through; the one between a climb and a fall (a reflection), the one between a fall and a climb and the two
    bounded by the window are not (Codex review 2026-12-24: the directions must pair with the valid crossings only)."""
    top = 4 * math.pi + 0.5  # psi from 0 up over pi and 3 pi, down over 3 pi and pi to -0.5, up over pi again
    psi = np.interp(T, [0.0, 6000.0, 12000.0, float(T[-1])], [0.0, top, -0.5, 2 * math.pi])
    first = 6000.0 * math.pi / top  # the first crossing of the barrier at pi

    def invalid_near_first(nodes):
        return np.abs(nodes - first) > 300.0

    found = measured(psi, np.gradient(psi, T) / C_IDENTITY, StillCosineWell(T, lambda times: 0.0 * times, invalid_near_first))
    assert len(found.merged_yr) == 1 and found.merged_yr[0] == pytest.approx(first, abs=10.0)
    assert len(found.crossings_yr) == 4
    assert [r.passed_through for r in found.residences] == [False, False, True, False, False]
