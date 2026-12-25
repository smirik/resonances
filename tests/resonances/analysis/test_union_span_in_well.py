"""The span of a G2u union read in the moving well (`geometry.span_ranges_in_well`, rule union_span_in_well).

A libration of half-amplitude A about a centre c(t) that moves by R (a multiplet whose members merge: the centre
follows varpi - varpi_J, docs/physics/geometry.md) has turning points sigma = c(t_i) +- A: their range in sigma is
about 2A + R, which reaches a turn when A = 109 deg and R = 229 deg (244504 8J-3 50 kyr: 416 deg), although nothing
goes round; in psi = sigma - c(t) it is exactly 2A. The expectations below are that algebra, not the code's output.
"""

import math

import numpy as np

from resonances.resonance.analysis import geometry as g
from tests.resonances.analysis.builders import make_geometry, make_turning_points

SPAN_YR = 50_000.0
PERIOD_YR = 1_000.0
A = math.radians(109.0)
R = math.radians(229.0)


def centre(t):
    """A centre swinging by R over the record, not symmetric in time (the reversed track is a null of the test):
    up from 0 to R at 2/3 of the record, back to R / 2 at its end."""
    return R * (1 - np.cos(1.5 * np.pi * np.asarray(t, dtype=float) / SPAN_YR)) / 2


def libration(centre_of):
    """(TP times, TP values, sample times, sigma) of a libration of half-amplitude A about `centre_of(t)`."""
    tp_t = np.arange(PERIOD_YR / 2, SPAN_YR, PERIOD_YR / 2)
    tp_v = centre_of(tp_t) + np.where(np.arange(len(tp_t)) % 2 == 0, A, -A)
    t = np.arange(0.0, SPAN_YR + 1.0, 5.0)
    sigma = centre_of(t) + A * np.cos(2 * np.pi * (t - PERIOD_YR / 2) / PERIOD_YR)
    return tp_t, tp_v, t, sigma


def well_model(track):
    nodes = np.arange(0.0, SPAN_YR + 1.0, 250.0)

    def model(times, values):
        return g.MovingWell(g.WELL_OK, nodes, track(nodes))

    return model


def geometry_of(tp_t, tp_v, t, sigma, model):
    geo = make_geometry(window=(0.0, SPAN_YR), turning_points=make_turning_points(tp_t, tp_v))
    geo.averaged_raw, geo.averaged_raw_t_yr, geo.well_model = sigma, t, model
    return geo


def test_a_libration_in_a_moving_well_goes_round_in_sigma_but_not_in_psi():
    tp_t, tp_v, t, sigma = libration(centre)
    geo = geometry_of(tp_t, tp_v, t, sigma, well_model(centre))
    # in sigma the chain's span reaches a turn (2A + R up to the sampling of the TPs): the old reading refused it
    assert g.tp_range_in(geo, 0.0, SPAN_YR) > 2 * math.pi
    assert g.raw_range_in(geo, 0.0, SPAN_YR) > 2 * math.pi
    tp_range, raw_range = g.span_ranges_in_well(geo, 0.0, SPAN_YR)
    assert math.isclose(tp_range, 2 * A, rel_tol=1e-3)  # psi at the TPs: +-A exactly (c linear between 250-yr nodes)
    assert math.isclose(raw_range, 2 * A, rel_tol=1e-3)
    assert tp_range < 2 * math.pi


def test_a_centre_that_goes_round_still_goes_round_in_psi_of_a_fixed_well():
    # 138537's case: a ripple of small episodes on a centre that circulates, the well itself standing still
    def circulating(t):
        return 3 * 2 * np.pi * np.asarray(t, dtype=float) / SPAN_YR  # three turns over the record

    tp_t, tp_v, t, sigma = libration(circulating)
    fixed = well_model(lambda nodes: np.zeros(len(nodes)))
    # the centres do not follow a standing well better than a fixed centre: no psi reading at all
    assert g.span_ranges_in_well(geometry_of(tp_t, tp_v, t, sigma, fixed), 0.0, SPAN_YR) is None


def test_no_model_or_a_track_the_centres_do_not_follow_gives_no_psi_reading():
    tp_t, tp_v, t, sigma = libration(centre)
    assert g.span_ranges_in_well(geometry_of(tp_t, tp_v, t, sigma, None), 0.0, SPAN_YR) is None
    reversed_track = well_model(lambda nodes: centre(SPAN_YR - np.asarray(nodes)) * -1.0)
    assert g.span_ranges_in_well(geometry_of(tp_t, tp_v, t, sigma, reversed_track), 0.0, SPAN_YR) is None
