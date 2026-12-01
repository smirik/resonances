"""Comparisons that can only add a doubt are read with the thin band (the author's round-9 answer 5a, FAIR run 3).

`Ledger.compare_setting_within_band` holds a convention's comparison that misses by less than CONFIDENCE_THIN_BAND
(0.1) of its threshold, and puts both readings on the ledger. Worked out by hand: with the slowdown factor 2, a ratio
1.99 misses by 0.005 < 0.1 (holds, as 733736 1M-3+0+2's 13 944 / 6 997 = 1.993 does), 1.75 misses by 0.125 (fails);
the band moves a '>' threshold 2 to 1.8 and a '<' threshold 2 to 2.2; a threshold that is no convention is read as it
is. The rule end_arc_extend reads its two conventions so, and the minimal policy reads its cap as the stretch it names:
a non_resonant circulation whose record ends in that arc is at most medium (a candidate span 'arc') and extends
(clause A5) to round_up(2 x T)."""

import numpy as np
import pytest

from resonances.resonance.analysis import geometry as g
from resonances.resonance.analysis import policy
from resonances.resonance.analysis.confidence import Cap
from resonances.resonance.analysis.ledger import Ledger, Margin, Op
from resonances.resonance.analysis.mmr import decide, models
from resonances.resonance.analysis.mmr.decide import StatusDecision
from resonances.resonance.analysis.settings import AnalysisSettings
from resonances.resonance.analysis.verdict import Action, AngleStatus, Confidence, Flag, LibrationOrigin, Reason, Status
from tests.resonances.analysis.builders import make, make_episode, make_geometry, make_mmr_analysis, make_verdict

SETTINGS = AnalysisSettings()
SPAN, FLOOR = 750.0, 100.0


@pytest.mark.parametrize(
    'value, op, expected, extra',
    [
        (2.10, Op.GT, True, None),  # holds outright
        (1.99, Op.GT, True, 1.8),  # misses by 0.5 %: holds within the band, threshold 2 x 0.9
        (1.81, Op.GT, True, 1.8),
        (1.75, Op.GT, False, None),  # misses by 12.5 % > 10 %
        (2.05, Op.LT, True, 2.2),  # '<' moves the other way: 2 x 1.1
        (2.30, Op.LT, False, None),
        (float('nan'), Op.GT, False, None),  # not measured: no doubt read from nothing
    ],
)
def test_a_thin_miss_of_a_convention_holds(value, op, expected, extra):
    ledger = Ledger.from_settings(SETTINGS)
    assert ledger.compare_setting_within_band('slowdown', value, op, SETTINGS, 'mmr_end_arc_slowdown_factor') is expected
    entries = list(ledger)
    assert entries[0].threshold == 2.0 and entries[0].setting == 'mmr_end_arc_slowdown_factor'
    if extra is None:
        assert len(entries) == 1
    else:
        assert entries[0].result is False and entries[0].margin == Margin.THIN
        assert entries[1].name == 'slowdown (within the thin band)' and entries[1].threshold == pytest.approx(extra)
        assert entries[1].result is True and ledger.thin_margins() == ['U:slowdown']


def test_a_threshold_that_is_no_convention_is_read_as_it_is():
    """libration_min_turning_points is no convention: 2.95 against 3 is a plain miss, one entry, full margin."""
    ledger = Ledger.from_settings(SETTINGS)
    assert not ledger.compare_setting_within_band('tp', 2.95, Op.GE, SETTINGS, 'libration_min_turning_points')
    assert [e.margin for e in ledger] == [Margin.FULL]


def end_slowdown(duration, last_rev=50.0):
    return g.EdgeStretch(g.LEG_EDGE_END, g.EDGE_SLOWDOWN, 5.25, SPAN - duration, duration, last_rev, range_rad=3.5, travel_rad=3.5)


def geometry_with(stretch, **fields):
    return make_geometry(
        window=(0.0, SPAN), edge_stretches=(stretch,), period_floor_yr=FLOOR, period_floor_setting='mmr_libration_period_min_yr', **fields
    )


def edges(geometry, ledger):
    decision = StatusDecision(Status.NON_RESONANT, Reason.CIRCULATION, LibrationOrigin.NONE, '', '')
    return decide.record_edges(geometry, decision, AngleStatus.CIRCULATION, '', float('nan'), SPAN, SETTINGS, ledger)


def test_an_end_slowdown_just_short_of_the_factor_still_caps_the_circulation():
    """99.5 yr after 50-yr revolutions: 1.99 x (factor 2), and 2 x 99.5 / 100 = 1.99 floors (>= 1): final_regime arc
    from 650.5 yr, the cap and the forward flag; the comparisons with the thin-band line are on the row's ledger.
    87.5 yr (1.75 x) stays a circulation."""
    ledger = Ledger.from_settings(SETTINGS)
    found = edges(geometry_with(end_slowdown(99.5)), ledger)
    assert (found.final_regime, found.caps, found.direction) == ('arc', (str(Cap.RECORD_ENDS_UNRESOLVED),), decide.EXTEND_FORWARD)
    assert found.final_regime_start_yr == pytest.approx(650.5)
    names = [e.name for e in ledger if e.name.startswith(decide.RULE_END_ARC)]
    assert names[-1] == 'end arc end slowdown: length / the longest revolution (within the thin band)'
    assert edges(geometry_with(end_slowdown(87.5)), Ledger.from_settings(SETTINGS)).caps == ()


def test_the_floor_convention_is_read_with_the_band_too():
    """A 47-yr slowdown after 20-yr revolutions (2.35 x): 2 x 47 / 100 = 0.94 floors, a thin miss of 1: it holds; 42 yr
    (0.84 floors) does not."""
    assert edges(geometry_with(end_slowdown(47.0, 20.0)), Ledger.from_settings(SETTINGS)).direction == decide.EXTEND_FORWARD
    assert edges(geometry_with(end_slowdown(42.0, 20.0)), Ledger.from_settings(SETTINGS)).direction == ''


END_CAP = (str(Cap.RECORD_ENDS_UNRESOLVED),)


def circulation_with_end_arc(start_yr=650.5, caps=END_CAP, runs=()):
    """The tree's non_resonant circulation (leaf C) whose record ends in an arc from `start_yr`: sigma_f makes 13
    revolutions to 650.5 yr, then creeps 200 deg to the end; no turning point anywhere."""
    t = np.linspace(0.0, SPAN, 1501)
    sigma = np.where(
        t <= start_yr, 2 * np.pi * t / 50.0, 2 * np.pi * start_yr / 50.0 + np.radians(200.0) * (t - start_yr) / (SPAN - start_yr)
    )
    geometry = make_geometry(window=(0.0, SPAN), runs=tuple(runs))
    verdict = make_verdict(
        Status.NON_RESONANT,
        AngleStatus.CIRCULATION,
        reason=Reason.CIRCULATION,
        confidence=Confidence.HIGH,
        final_regime='arc',
        final_regime_start_yr=start_yr,
        caps=list(caps),
        flags=[str(Flag.EXTEND_TIME)],
        extend_to_years=2000.0,
        extend_direction=decide.EXTEND_FORWARD,
    )
    prep = make(models.Preprocessed, t_yr=t, angle_f=sigma, window=(0.0, SPAN))
    return make_mmr_analysis(verdict, geometry, 'C', span_yr=SPAN, prep=prep)


def test_the_policy_reads_the_end_arc_as_a_candidate_that_extends():
    analysis = policy.apply_mmr(circulation_with_end_arc(), SETTINGS)
    v = analysis.verdict
    assert (v.status, v.confidence, v.action) == (Status.NON_RESONANT, Confidence.MEDIUM, Action.EXTEND)
    assert v.pol_extend_clause == policy.CLAUSE_ARC and v.extend_to_years == 2000.0  # round_up(2 x 750 yr)
    assert v.candidate_episode_ids == policy.ARC_ID and analysis.policy.candidate_spans_yr == ((650.5, SPAN),)
    # A5 reads the arc's own end: from its start (650.5 yr) sigma creeps 200 deg to the end, 200/360 rev < 1
    assert (v.pol_t_last_tp_yr, v.pol_end_travel_rev) == (pytest.approx(650.5), pytest.approx(200.0 / 360.0))
    # both readings on the ledger: without the arc the witness is the window's start (no turning point), 15+ rev
    ends = {e.name: e for e in v.decision_path if 'travel' in e.name}
    assert ends[policy.ARC_TRAVEL_ENTRY].result is True
    assert ends['policy:end travel after the last turning point < 1 rev'].result is False
    assert str(Cap.RECORD_ENDS_UNRESOLVED) in v.flags and 'candidate:drawn:medium' in v.pol_level_inputs


def test_a5_measures_the_whole_arc_even_after_a_later_turning_point():
    """Codex's review of the audit: a turning point inside the arc (a rejected 2-TP run at 690-700 yr) must not cut
    the arc A5 reads: the travel is sigma_f's over the arc from its start (650.5 yr), 200/360 rev by construction,
    not from the later turn (by hand, 50 of the 99.5 yr after 650.5 left: 200 x 50 / 99.5 = 100.5 deg)."""
    late = make_episode(2, episode_id=0, accepted=False, tp_times_yr=np.array([690.0, 700.0]))
    v = policy.apply_mmr(circulation_with_end_arc(runs=(late,)), SETTINGS).verdict
    assert v.pol_extend_clause == policy.CLAUSE_ARC
    assert (v.pol_t_last_tp_yr, v.pol_end_travel_rev) == (pytest.approx(650.5), pytest.approx(200.0 / 360.0))


def test_without_the_cap_the_circulation_keeps_its_level():
    v = policy.apply_mmr(circulation_with_end_arc(caps=()), SETTINGS).verdict
    assert v.status == Status.NON_RESONANT and v.confidence in (Confidence.HIGH, Confidence.CERTAIN)
    assert v.action == Action.NONE and v.candidate_episode_ids == ''
