"""Three FAIR stage-2 rules of 2026-11-27 (docs/physics/status-tree.md, docs/physics/geometry.md):

- P1: a run that holds a half-swing over the top in sigma (only a rule-q join makes one) has no band in sigma;
- P2: `policy.swings_outside_well`, no counted swing in the theory's well keeps the tree's uncertain;
- the stall of a circulating angle (`mmr.stall`): what cancels sigma's rate and how much of it a answers.

Expectations come from the algebra stated in each test, not from the code's output.
"""

import math

import numpy as np

from resonances.resonance.analysis import geometry as g
from resonances.resonance.analysis import policy
from resonances.resonance.analysis.mmr import models
from resonances.resonance.analysis.mmr import stall
from resonances.resonance.analysis.settings import settings_from_config
from resonances.resonance.analysis.verdict import CheckValue, Status
from tests.resonances.analysis.builders import make, make_episode, make_geometry, make_mmr_analysis, make_turning_points, make_verdict

S = settings_from_config()
RECORD = (0.0, 50_000.0)


def _classified(values, joined=True):
    times = 10_000.0 + 4_000.0 * np.arange(len(values))
    tp = make_turning_points(times, values)
    return g._classify_run(0, tp, np.arange(len(values)), RECORD, S, RECORD, frame_joined=joined)


def test_a_half_swing_over_the_top_leaves_no_band_in_sigma():
    # 511724 8J-3's joined run: 5.0 -> -5.5 rad is a half-swing of 5.25 rad > pi (sigma passed 1.7 turns between the
    # turning points); its band +-5.25 rad overlaps every other band whatever sigma does
    joined = [5.0, -5.5, -4.0, -7.0, -5.6]
    assert abs(joined[1] - joined[0]) / 2 > math.pi
    episode = _classified(joined)
    assert not episode.bands_overlap
    assert not episode.accepted and episode.reject_reason == g.RejectReason.CENTRE_MOVES
    # the same cycles without the swing over the top: half-swings 0.9-1.0 rad about 1, their bands overlap
    episode = _classified([0.0, 2.0, 0.2, 1.8, 0.1])
    assert episode.bands_overlap and episode.accepted
    # a run no rule-q join made (the 1:1 joins in wells: a horseshoe's swing about a compound well) keeps its bands
    assert _classified(joined, joined=False).bands_overlap


SWING_44_DEG = math.radians(44.0)


def _outside(n_consistent=0, half_amp=SWING_44_DEG, method='direct_averaging', check=CheckValue.FAIL, evaluations=3):
    strength = make(models.Strength, method=method, check=check, n_evaluations=evaluations, n_consistent=n_consistent)
    geometry = make_geometry(runs=[make_episode(4, episode_id=2, half_amp_max_rad=half_amp)])
    analysis = make_mmr_analysis(make_verdict(Status.UNCERTAIN), geometry, '5o', strength=strength, decisive_episode_id=2)
    return policy.swings_outside_well(analysis)


def test_swings_outside_the_well():
    # 500732 11J-5: 0 of 3 evaluations hold the stable centre, swings of +-19-44 deg: outside the well
    assert _outside()
    assert not _outside(n_consistent=1)  # one swing in the well: an ordinary strength comparison
    assert not _outside(half_amp=math.radians(324.0))  # a half-swing over the top contains every centre: no test
    assert not _outside(method='eq_scale')  # the three-body scale is no computed well
    assert not _outside(check=CheckValue.PASS)
    assert not _outside(evaluations=0)


def _record(lambda_rate, varpi_rate):
    """sigma = int(lambda part) + p varpi (p = -6, as 11J-5+0-6), a = a0 + lambda part / c (c = 2.84 rad/yr/au)."""
    t = np.arange(0.0, 50_000.0 + 1.0, 2.0)
    lam_part = lambda_rate(t)
    p = -6
    varpi = np.cumsum(varpi_rate(t) / p) * 2.0
    sigma = np.cumsum(lam_part) * 2.0 + p * varpi
    return t, sigma, varpi, 3.0746 + lam_part / 2.84, p


DEG_KYR = math.radians(1.0) / 1000.0  # deg/kyr -> rad/yr
STALL = (15_000.0, 25_000.0)


def _wave(t):
    """+-20 deg/kyr over 5 kyr inside the stall, 0 outside (smooth enough for the low-pass)."""
    inside = (t > STALL[0]) & (t < STALL[1])
    return np.where(inside, 20.0 * np.sin(2 * np.pi * (t - STALL[0]) / 5_000.0), 0.0) * DEG_KYR


def _varpi_rate(t, wave):
    inside = (t > STALL[0]) & (t < STALL[1])
    return np.where(inside, -60.0 * DEG_KYR, -160.0 * DEG_KYR) + wave


def test_a_kinematic_stall_a_answers_nothing():
    # the mean-motion part stays at 60 deg/kyr; the perihelion term cancels it in the stall and wobbles by +-20: sigma
    # stalls (0 +- 20 deg/kyr against ~-60 deg/kyr outside) while a stays put, so a answers 0 of the change
    t, sigma, varpi, a, p = _record(lambda t: np.full(len(t), 60.0 * DEG_KYR), lambda t: _varpi_rate(t, _wave(t)))
    cols = stall.stall_columns(t, sigma, varpi, a, p, RECORD, S)
    assert cols['stl_t0_yr'] < STALL[0] + 2_000 and cols['stl_t1_yr'] > STALL[1] - 2_000
    assert abs(cols['stl_a_answer']) < 0.1
    assert cols['stl_a_range_au'] < 1e-6


def test_a_stall_a_holds_answers_all():
    # a captured stall: the perihelion term runs at -60 deg/kyr with the same +-20 wobble inside; a brings the
    # mean-motion part from 160 down to 60 deg/kyr and then follows the wobble (60 - wave), so sigma stays still and a
    # answers all of the perihelion term's change (cov(lambda, p varpi_dot) = -var(p varpi_dot))
    def lam(t):
        inside = (t > STALL[0]) & (t < STALL[1])
        return np.where(inside, 60.0 * DEG_KYR, 160.0 * DEG_KYR) - _wave(t)

    t, sigma, varpi, a, p = _record(lam, lambda t: -60.0 * DEG_KYR + _wave(t))
    cols = stall.stall_columns(t, sigma, varpi, a, p, RECORD, S)
    assert abs(cols['stl_a_answer'] - 1.0) < 0.1
    assert cols['stl_a_range_au'] > 0  # a moves with sigma's mean-motion part


def test_no_stall_without_circulation():
    t = np.arange(0.0, 50_000.0 + 1.0, 2.0)
    sigma = 0.5 * np.sin(2 * np.pi * t / 3_000.0)  # a libration: no revolution, no stall columns
    assert stall.stall_columns(t, sigma, np.zeros(len(t)), np.full(len(t), 3.0), -6, RECORD, S) == {}
