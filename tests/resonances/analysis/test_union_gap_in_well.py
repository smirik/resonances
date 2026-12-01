"""A gap of a G2u union read in the moving well (`geometry.gap_in_well`, rule union_gap_in_well).

A libration of half-amplitude A about a centre c(t) that steps by R inside a gap (the centre of a multiplet moving
fast while the swing is wide: 315180 11J-5, 6.05-10.09 kyr, 422 deg in sigma, 256 deg in psi) has turning points
sigma = c(t_i) +- A: across the gap their range in sigma is about 2A + R, a turn when 2A + R >= 360 deg, although sigma
never passes the top of the well; in psi = sigma - c(t) it is exactly 2A. With A = 60 deg and R = 300 deg: 420 deg in
sigma, 120 deg in psi. The expectations below are that algebra, not the code's output.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from resonances.resonance.analysis import geometry as g
from resonances.resonance.analysis import residence as res
from resonances.resonance.analysis.settings import settings_from_config
from tests.resonances.analysis.builders import make_episode, make_geometry, make_turning_points

S = settings_from_config()
SPAN_YR = 30_000.0
PERIOD_YR = 1_000.0
A = math.radians(60.0)
R = math.radians(300.0)
STEP = (10_000.0, 14_000.0)  # the centre moves only here: the gap between the two episodes
NODES = np.arange(0.0, SPAN_YR + 1.0, 250.0)


def centre(t):
    return R * np.clip((np.asarray(t, dtype=float) - STEP[0]) / (STEP[1] - STEP[0]), 0.0, 1.0)


def record():
    """(TP times, TP values, sample times, sigma) of the libration about `centre`; TPs where sigma_dot = 0."""
    t = np.arange(0.0, SPAN_YR + 1.0, 5.0)
    sigma = centre(t) + A * np.cos(2 * np.pi * t / PERIOD_YR)
    rate = np.diff(sigma)
    turns = np.flatnonzero(np.sign(rate[1:]) != np.sign(rate[:-1])) + 1
    return t[turns], sigma[turns], t, sigma


def residences(crossings=(), valid=None):
    track = res.RecordWell(
        t_yr=NODES,
        centre_rad=centre(NODES),
        barrier_rad=centre(NODES) + np.pi,
        omega0=np.full(len(NODES), 2 * np.pi / PERIOD_YR),
        valid=np.ones(len(NODES), dtype=bool) if valid is None else valid,
        minima=np.ones(len(NODES), dtype=int),
    )
    return res.WellResidences('ok', (), tuple(crossings), (), track)


def episode(tp_t, tp_v, lo, hi):
    inside = (tp_t >= lo) & (tp_t <= hi)
    times, values = tp_t[inside], tp_v[inside]
    return make_episode(
        tp_times_yr=times,
        tp_values_rad=values,
        period_med_yr=PERIOD_YR,
        half_amp_max_rad=A,
    )


def geometry_of(found):
    tp_t, tp_v, t, sigma = record()
    geo = make_geometry(window=(0.0, SPAN_YR), turning_points=make_turning_points(tp_t, tp_v))
    geo.averaged_raw, geo.averaged_raw_t_yr, geo.angle_f, geo.angle_f_t_yr = sigma, t, sigma, t
    geo.well_model = lambda times, values: g.MovingWell(g.WELL_OK, NODES, centre(NODES))
    geo.well_residences = found
    left, right = episode(tp_t, tp_v, 0.0, STEP[0]), episode(tp_t, tp_v, STEP[1], SPAN_YR)
    return geo, left, right


def test_the_gap_goes_round_in_sigma_but_not_in_psi():
    geo, left, right = geometry_of(residences())
    # in sigma the gap reaches a turn (2A + R = 420 deg): the band test of `covering_union` refuses it
    assert g.break_range(geo, left, right) > 2 * math.pi
    lo, hi = left.tp_times_yr[-1], right.tp_times_yr[0]
    tp_range, raw_range = g.span_ranges_in_well(geo, lo, hi)
    assert math.isclose(tp_range, 2 * A, rel_tol=1e-2) and math.isclose(raw_range, 2 * A, rel_tol=1e-2)
    assert g.gap_in_well(geo, left, right)


def test_a_crossing_of_the_barrier_or_an_invalid_well_in_the_gap_keeps_it_open():
    _, left, right = geometry_of(None)
    assert not g.gap_in_well(geometry_of(residences(crossings=(12_000.0,)))[0], left, right)
    valid = np.ones(len(NODES), dtype=bool)
    valid[NODES == 12_000.0] = False
    assert not g.gap_in_well(geometry_of(residences(valid=valid))[0], left, right)
    assert not g.gap_in_well(geometry_of(None)[0], left, right)  # no residences: nothing read in the well
    # a crossing outside the gap says nothing about it
    assert g.gap_in_well(geometry_of(residences(crossings=(20_000.0,)))[0], left, right)


def test_the_union_joins_through_the_gap_only_with_the_rule_on():
    geo, left, right = geometry_of(residences())
    union = g.covering_union(geo, [left, right], S)
    assert len(union.episodes) == 2
    assert g.rules.Rule.UNION_GAP_IN_WELL in geo.rules_fired
    geo, left, right = geometry_of(residences())
    assert g.covering_union(geo, [left, right], replace(S, libration_union_gap_in_well=False)).episodes == ()


@pytest.mark.benchmark
def test_315180_is_one_libration_over_the_record():
    """315180 11J-5 over 50 kyr (Jacobi record; the author 2026-11-27: one libration, resonant): sigma never crosses the
    outer barrier of the moving well (one residence over the window); the gap 6.05-10.09 kyr goes round in sigma (422
    deg), not in psi (256 deg), so the five episodes are one union: resonant/libration. The gap is read in the well
    (`union_gap_in_well`) or, since round 9 step 4a, covered by a lifted revolution of psi (the author 2026-12-01:
    either reading keeps the one libration)."""
    from resonances.resonance.analysis.mmr import io
    from resonances.resonance.analysis.mmr.analyse import analyse_mmr

    analysis = analyse_mmr(io.load_series('mmr2__315180__11J-5+0-6'), S)
    v = analysis.verdict
    assert (str(v.status), str(v.angle_status)) == ('resonant', 'libration')
    assert analysis.geometry.well_residences.never_crossed
    lo, hi = 6.05e3, 10.09e3
    lifted = [
        e
        for e in analysis.geometry.episodes
        if e.well_residence is not None and float(e.tp_times_yr[0]) < hi and float(e.tp_times_yr[-1]) > lo
    ]
    assert g.rules.Rule.UNION_GAP_IN_WELL in analysis.geometry.rules_fired or lifted


def test_a_well_that_does_not_follow_the_centre_keeps_the_gap_open():
    """The same record with the theory's well standing still (c = 0): psi = sigma goes round in the gap (2A + R = 420
    deg) and the cycle centres do not follow that track, so nothing is read in the well, although no crossing is
    recorded."""
    geo, left, right = geometry_of(residences())
    geo.well_model = lambda times, values: g.MovingWell(g.WELL_OK, NODES, np.zeros(len(NODES)))
    lo, hi = left.tp_times_yr[-1], right.tp_times_yr[0]
    ranges = g.span_ranges_in_well(geo, lo, hi)
    assert ranges is None or max(ranges) >= 2 * math.pi
    assert not g.gap_in_well(geo, left, right)
