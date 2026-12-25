"""A short tail that leaves the core's band cut off a run whose centre moves (`geometry._cut_edge_step`, rule
edge_step_cut, LIBRATION_EDGE_STEP_CUT; the author 2026-11-28 on 1865 5E+4M-8: "marking the episodes is geometry,
physics judges them after").

1865 5E+4M-8 over 20 kyr (Jacobi record, benchmark): the run at 18.15-19.54 kyr, its nine turning points read off the
analysis (unwrapped sigma_f, deg). The first six swing about -4030 deg (half-swings 17-32 deg); the half-cycle
18.94 -> 19.27 kyr swings 197 deg (half-swing 98 deg) to the last three, about -4190 deg: the run's centre moves only
there. An independent reading of the record (Codex, 2026-11-28): a libration candidate at 17.95-18.94 kyr, three
cycles of 305-360 yr, half-swings 16-31 deg."""

from dataclasses import replace

import numpy as np

from resonances.resonance.analysis import geometry as g
from resonances.resonance.analysis.settings import settings_from_config
from tests.resonances.analysis.test_geometry_slow_edges import turning_points

S = settings_from_config()
RECORD = (0.0, 19999.9)
WINDOW = (17984.4, 19924.9)
TIMES = [18149.0, 18314.0, 18490.0, 18640.0, 18775.0, 18935.0, 19265.0, 19370.0, 19540.0]
VALUES = [-4040.1, -4006.3, -4054.2, -4000.4, -4064.1, -4010.5, -4206.9, -4155.3, -4222.6]


def test_the_1865_run_is_rejected_whole_and_its_centre_moves_only_at_the_tail():
    tp = turning_points(TIMES, VALUES)
    whole = g._classify_run(0, tp, np.arange(9), RECORD, S, WINDOW, None)
    assert not whole.accepted and whole.reject_reason == g.RejectReason.CENTRE_MOVES
    halves = np.abs(np.diff(VALUES)) / 2
    assert halves.argmax() == 5 and round(halves[5], 1) == 98.2 and halves[:5].max() < 32.0


def test_the_tail_out_of_the_core_is_cut_off():
    tp = turning_points(TIMES, VALUES)
    pieces = g._cut_edge_step(tp, np.arange(9), RECORD, WINDOW, S)
    assert [list(piece) for piece in pieces] == [[0, 1, 2, 3, 4, 5], [6, 7, 8]]
    core = g._classify_run(0, tp, pieces[0], RECORD, S, WINDOW, None)
    assert core.accepted and core.n_tp == 6 and np.degrees(core.half_amp_max_rad) < 32.0
    episodes = g._edge_step_pieces(0, tp, np.arange(9), RECORD, WINDOW, S, None, fired := set())
    assert [(e.accepted, e.reject_reason) for e in episodes] == [(True, g.RejectReason.NONE), (False, g.RejectReason.EDGE)]
    assert fired == {g.rules.Rule.EDGE_STEP_CUT}


def test_a_uniform_drift_has_no_tail_to_cut():
    """s_j = j b + (-1)^j A with b = 20 deg, A = 25 deg over 9 TPs: the band test fails (6 b > 2 A), but no half-cycle
    swings wider than the others, so nothing leaves a core: no cut ("arbitrary cuts are not allowed")."""
    values = [20.0 * j + (25.0 if j % 2 else -25.0) for j in range(9)]
    tp = turning_points(TIMES, values)
    assert not g._classify_run(0, tp, np.arange(9), RECORD, S, WINDOW, None).accepted
    assert g._cut_edge_step(tp, np.arange(9), RECORD, WINDOW, S) is None


def test_a_tail_long_enough_for_a_centre_is_a_regime_not_an_edge():
    """Five TPs after the step measure a centre of their own: that is `split_at_regime_changes`' centre step, not an
    edge, so this cut leaves it alone."""
    values = VALUES[:6] + [-4206.9, -4155.3, -4222.6, -4160.0, -4215.0]
    times = TIMES + [19700.0, 19860.0]
    tp = turning_points(times, values)
    assert g._cut_edge_step(tp, np.arange(11), (0.0, 20500.0), (0.0, 20500.0), S) is None


def test_the_setting_off_cuts_nothing():
    tp = turning_points(TIMES, VALUES)
    assert g._cut_edge_step(tp, np.arange(9), RECORD, WINDOW, replace(S, libration_edge_step_cut=False)) is None


# --- two-body angles: the tail read in the theory's moving well (P3's outer barrier; Codex 2026-11-29) ---------------
# A well standing at C0 = -3990 deg (barrier at C0 + 180 deg, i.e. -4170 deg one turn down): the core's TPs lie above
# that barrier, the tail's below it when TAIL_OUT; with the 1865 tail itself (-4155 deg) sigma passes back over it.
C0 = np.radians(-3990.0)
TAIL_OUT = VALUES[:6] + [-4206.9, -4195.3, -4222.6]
NODES = np.arange(17900.0, 20000.0, 50.0)


def _barrier(values, crossings=(19100.0,), valid=True):
    from resonances.resonance.analysis import residence as res

    t = np.arange(17900.0, 20000.0, 1.0)
    angle_f = np.radians(np.interp(t, TIMES, values))
    track = res.RecordWell(
        t_yr=NODES,
        centre_rad=np.full(len(NODES), C0),
        barrier_rad=np.full(len(NODES), C0 + np.pi),
        omega0=np.full(len(NODES), 2 * np.pi / 330.0),
        valid=np.full(len(NODES), valid),
        minima=np.ones(len(NODES), dtype=int),
    )
    return res.EdgeBarrier(res.WellResidences('ok', (), tuple(crossings), (), track), t, angle_f)


def test_a_two_body_tail_beyond_the_barrier_is_cut_off_and_one_that_comes_back_is_not():
    tp = turning_points(TIMES, TAIL_OUT)
    pieces = g._cut_edge_step(tp, np.arange(9), RECORD, WINDOW, S, None, _barrier(TAIL_OUT))
    assert [list(piece) for piece in pieces] == [[0, 1, 2, 3, 4, 5], [6, 7, 8]]
    # no crossing at the junction: the same libration with a modulated amplitude, whatever the swing ratio (3.1 here)
    assert g._cut_edge_step(tp, np.arange(9), RECORD, WINDOW, S, None, _barrier(TAIL_OUT, crossings=())) is None
    # the 1865 tail goes back over the barrier at its second TP (-4155 deg): an excursion, no escape
    tp = turning_points(TIMES, VALUES)
    assert g._cut_edge_step(tp, np.arange(9), RECORD, WINDOW, S, None, _barrier(VALUES)) is None


def test_where_the_well_cannot_be_read_the_ratio_convention_cuts():
    tp = turning_points(TIMES, VALUES)
    pieces = g._cut_edge_step(tp, np.arange(9), RECORD, WINDOW, S, None, _barrier(VALUES, valid=False))
    assert [list(piece) for piece in pieces] == [[0, 1, 2, 3, 4, 5], [6, 7, 8]]


def test_a_tail_that_goes_further_out_is_an_escape_and_a_one_point_tail_cannot_be_read():
    """Codex (2026-11-29): the tail may go on outward (more cells away from the core's), and one turning point after
    the passage shows nothing of where sigma goes (P3 cannot read it: the ratio convention)."""
    further = VALUES[:6] + [-4206.9, -4580.0, -4600.0]  # the last two one more turn out: cells -2, -3, -3
    tp = turning_points(TIMES, further)
    pieces = g._cut_edge_step(tp, np.arange(9), RECORD, WINDOW, S, None, _barrier(further))
    assert [list(piece) for piece in pieces] == [[0, 1, 2, 3, 4, 5], [6, 7, 8]]
    barrier = _barrier(TAIL_OUT)
    assert barrier.passage(TIMES[5], TIMES[6], TIMES[6:7], 330.0, S) is None
    assert barrier.passage(TIMES[5], TIMES[6], TIMES[6:], 330.0, S) is True
