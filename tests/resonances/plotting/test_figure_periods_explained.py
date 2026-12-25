"""The combined MMR figure's periods and strength checks in words (the author's FAIR-study points of 2026-11-27):

1. every row prints its expected libration period, T₀ theory, in REFERENCE PERIODS (own well at the episode, deepest
   well over the record: `strength.deepest_well_period`), circulating rows included;
5b. the observed cycle period P (key facts) and the small-swing T₀ from those cycles (Evidence) are named as two
   measurements of the same cycles, and the check that reads only the snapshots in the well says so;
7b. when no snapshot's swing lies in the theory's well (F fails, `centre_outside_well`), Evidence says that is the
   failed criterion and prints the period and strength numbers, with the band they would need, as not read;
3. an undefined phase (`sampling`: ϖ lost on a near-circular orbit) is explained in plain words.

Built on the 2:1 kinematic synthetic of test_mmr_combined (its strength: 0 of 12 snapshots in the well, by the
mean-orbit phase scan) and on its rows with the columns a case needs.
"""

import math
from dataclasses import replace

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')

from resonances.plotting import verdict_column as vc  # noqa: E402
from resonances.plotting import verdict_column_mmr as vm  # noqa: E402
from resonances.plotting import verdict_column_why as why  # noqa: E402
from resonances.plotting import verdict_text as vt  # noqa: E402
from resonances.plotting.mmr_combined import figure_rows  # noqa: E402
from resonances.resonance.analysis.settings import AnalysisSettings  # noqa: E402
from tests.resonances.plotting.test_mmr_combined import _synthetic  # noqa: E402

S = AnalysisSettings()


def _rows(analysis=None):
    analysis = analysis or _synthetic()[0]
    summary, numbers_row, episodes, constants = figure_rows(analysis)
    return analysis, {**numbers_row, **summary}, episodes, constants


def _evidence_rows(column) -> dict:
    block = next(block for block in column.evidence if block.title.startswith('Evidence: is this'))
    return {row.label: row for row in block.rows}


def test_reference_periods_lead_with_the_expected_libration_period():
    analysis, row, episodes, constants = _rows()
    column = vm.mmr_column(analysis, S, row, episodes, constants)
    assert vc.problems(column) == []
    group = next(group for group in column.numbers.groups if group.title == 'REFERENCE PERIODS')
    rows = dict(group.rows[:2])
    strength = analysis.strength
    # the columns in yr, as `years` prints them: 442.02 -> '442', 618.59 -> '619', 566.95 -> '567'
    # no snapshot's swing is in the well (F fails): the well F read is the nearest one, not the body's own
    assert rows['T₀ theory, nearest well'] == '442–619 yr  #0'
    assert rows['T₀ theory, deepest'] == '442–567 yr'
    assert round(strength.deep_period_min_yr) == 442 and round(strength.deep_period_max_yr) == 567
    assert group.rows[2] == ('', 'small-swing periods; a swing of half-amplitude A takes T₀·F(A)')
    assert group.rows[3][0] == 'synodic with Jup'  # then the periods of panel.period_lines


def test_a_circulating_row_gets_only_the_deepest_well_or_why_it_is_missing():
    analysis, row, _, _ = _rows()
    facts = vt.MMRFacts(analysis, S, {**row, 'str_P_lib_theory_min_kyr': float('nan')}, [])
    labels = [label for label, _ in vt.theory_period_lines(facts)]
    assert labels == ['T₀ theory, deepest', '']
    missing = {**row, 'str_P_lib_theory_min_kyr': float('nan'), 'str_P_deep_theory_min_kyr': float('nan')}
    missing['str_deep_reason'] = 'needs_extended_precision'
    lines = vt.theory_period_lines(vt.MMRFacts(analysis, S, missing, []))
    assert lines[0] == ('T₀ theory, deepest', 'not computed: its well needs extended precision')
    three_body = replace(analysis, strength=replace(analysis.strength, three_body=True))
    assert vt.theory_period_lines(vt.MMRFacts(three_body, S, row, [])) == [('T₀ theory', 'none  three-body: no computed theory')]


def test_no_snapshot_in_the_well_is_the_failed_criterion_and_the_numbers_are_not_read():
    """7b: the synthetic's F fails with 0 of 12 snapshots in the well while its ratio 1.35–2.65 lies inside 0.1–10."""
    analysis, row, episodes, constants = _rows()
    assert analysis.strength.not_measured_reason == 'centre_outside_well' and analysis.strength.n_consistent == 0
    column = vm.mmr_column(analysis, S, row, episodes, constants)
    assert vc.problems(column) == []
    rows = _evidence_rows(column)
    assert list(rows)[:3] == ['in the well', 'own period', 'strength']
    assert rows['in the well'].icon == vc.FAIL
    assert vc.plain(rows['in the well'].value).startswith(
        'σ’s swing librates in the theory’s well at 0 of 12 snapshots; F needs at least 1'
    )
    # the numbers that would pass are printed with the band, not as a cross
    assert rows['own period'].icon == vc.QUIET and rows['strength'].icon == vc.QUIET
    period = vc.plain(rows['own period'].value)
    # allowed T0 = T0_th / √10 – T0_th × √10: 442.02 / 3.1623 = 139.8, 618.59 × 3.1623 = 1956 yr (a thin space groups)
    assert 'allowed T₀ 140–1\u2009956 yr' in period and 'not read' in period
    assert 'small-swing T₀ 380 yr from the observed cycles' in period
    strength = vc.plain(rows['strength'].value)
    assert '1.35–2.65 lies inside the band 0.1–10' in strength and 'not read' in strength


def test_a_partial_well_names_the_snapshots_the_check_reads():
    """5b (279600 7J-3: 1 of 3 in the well): the ratio printed as read is the consistent snapshots' one, the range over
    all snapshots in parentheses; T₀ names the observed period of its cycles, the key facts call P observed."""
    analysis, row, episodes, constants = _rows()
    strength = replace(analysis.strength, n_consistent=4, not_measured_reason='')
    analysis = replace(analysis, strength=strength)
    row = {**row, 'str_ratio_min': 1.3539, 'str_ratio_max': 1.3539, 'ep_episode_id': 0, 'ep_period_med_yr': 640.0}
    facts = vt.MMRFacts(analysis, S, row, episodes)
    rows = {r.key: r for r in vt._direct_rows(facts)}
    assert 'well' not in rows
    period = rows['period'].text
    assert period.startswith('small-swing T0 380 yr from the observed cycles against T0_th 442–619 yr')
    assert '(episode #0: observed P 640 yr reduced to a small swing)' in period
    assert 'the check reads only the 4 of 12 snapshots whose swing lies in the well' in period
    assert 'allowed' not in period  # the all-snapshot band is not the one the check reads
    text = rows['strength'].text
    assert '= 1.35 lies inside the band 0.1–10' in text and 'on the 4 of 12 snapshots in the well; over all 12: 1.35–2.65' in text
    assert vm._libration_fact(row).startswith('observed period P 640 yr')


def test_an_undefined_phase_is_explained_as_the_orbit():
    """3 (548504 4N-7+0+3, 200 kyr): the numbers of its row, the sentence built from them."""
    analysis, row, episodes, _ = _rows()
    row = {
        **row,
        'ctx_p': 3,
        'ctx_e_med': 0.0052630685965689185,
        'ctx_e_min': 2.466621900013402e-05,
        'smp_varpi_undefined_fraction': 0.998349158070616,
        'smp_unwrap_resid_full_p99_deg': 175.23477634378443,
        'smp_unwrap_resid_p99_deg': 3.369173235173918,
        'smp_revs_lambda_predictive': -53.17012698885356,
    }
    m = why._Mmr(vt.MMRFacts(analysis, S, row, episodes), row)
    text = ' '.join(why._t_undefined_phase(m))
    assert text.startswith('σ holds 3ϖ, and ϖ, the direction of the perihelion, is not defined here')
    assert '(median e 0.00526, down to 2.5e-05)' in text
    assert f'more than {vt.fmt(S.mmr_jitter_max_rad)} of its length' in text
    assert 'σ steps by 175° between outputs' in text
    assert 'It is no fault of the integration or the output step' in text and 'turns 53.2 times' in text
    assert f'faster than {vt.fmt(S.mmr_jitter_band_yr)} yr' in text
    # without the measured share the old sentence stays
    plain = {**row, 'smp_varpi_undefined_fraction': math.nan}
    assert why._t_undefined_phase(why._Mmr(vt.MMRFacts(analysis, S, plain, episodes), plain)) == why._t_unusable(m)


def test_an_implausible_ratio_outside_the_well_keeps_its_cross():
    """Rule 5s reads the ratio over every snapshot even when none is in the well (`strength.implausible`, 385266
    16N-27: ratio >= 1000): then the period and strength rows are read and stay ✗."""
    analysis, row, episodes, constants = _rows()
    analysis = replace(analysis, strength=replace(analysis.strength, implausible=True))
    row = {**row, 'str_ratio_all_min': 2.0e3, 'str_ratio_all_max': 5.0e3}
    rows = {r.key: r for r in vt._direct_rows(vt.MMRFacts(analysis, S, row, episodes))}
    assert rows['well'].icon == rows['period'].icon == rows['strength'].icon == '✗'
    assert 'not read' not in rows['strength'].text and '≥ 1 000 × is implausible' in rows['strength'].text


# --------------------------------------------------------------------------------------------- 7b drawn: F's well test


def _shot(lo, hi, minimum, top, time_yr=20e3):
    """A snapshot on the unwrapped σ axis [deg]; holds/crosses read as `averaged_potential.swing_in_well` reads them."""
    from resonances.plotting.well_snapshots import WellSnapshot

    sigma = np.arange(min(lo, minimum - 180) - 12, max(hi, minimum + 180) + 12, 2.0)
    depth = (1 - np.cos(np.radians(sigma - minimum))) / 2
    tops = tuple(t for t in (top - 360, top, top + 360) if sigma[0] <= t <= sigma[-1])
    return WellSnapshot(time_yr, tuple(sigma), tuple(depth), minimum, tops, lo, hi, lo <= minimum <= hi, lo < top < hi)


@pytest.mark.parametrize(
    'lo, hi, minimum, top, verdict',
    [
        (190.0, 334.0, 263.0, 85.0, 'in the well'),  # 279600 at 22.1 kyr
        (190.0, 549.0, 358.0, 540.0, 'crosses the top'),  # 279600 at 20.4 kyr
        (-346.035, -212.921, -212.909, -35.0, 'misses the minimum by 0.012°'),  # 511724 at 31.6 kyr
        (-30.0, 10.0, 50.0, 230.0, 'misses the minimum by 40°'),
    ],
)
def test_a_snapshot_reads_the_well_test_as_swing_in_well_does(lo, hi, minimum, top, verdict):
    from resonances.resonance.analysis.mmr import averaged_potential as averaging

    shot = _shot(lo, hi, minimum, top)
    assert shot.in_well == averaging.swing_in_well(*np.radians([minimum, top, lo, hi]))
    assert shot.verdict() == verdict


def test_the_well_diagram_is_drawn_under_its_evidence_and_written_in_the_text():
    import matplotlib.pyplot as plt

    from resonances.plotting import verdict_column_draw as draw
    from resonances.plotting.well_snapshots import WellDiagram

    diagram = WellDiagram((_shot(-346.0, 302.0, 54.0, -125.0), _shot(-346.035, -212.921, -212.909, -35.0, 31.6e3)), 0)
    analysis, row, episodes, constants = _rows()
    column = vm.mmr_column(analysis, S, row, episodes, constants)
    evidence = tuple(replace(b, diagram=diagram) if b.title.startswith('Evidence: is this') else b for b in column.evidence)
    column = replace(column, evidence=evidence)
    assert vc.problems(column) == []
    text = vc.column_text(column)
    assert 'well test of F: 0 of 2 snapshots in the well' in text
    assert '✗ t 31.6 kyr: swing 133° wide from 14°, minimum 147°, top 325°: misses the minimum by 0.012°' in text
    fig = plt.figure(figsize=(12, 9), dpi=72)
    m = draw.Measure(72)
    units = draw._evidence(m, column, 5.55, draw.Fit())
    insets = [item for unit in units for item in unit.items if isinstance(item, draw.Inset)]
    assert len(insets) == 2 and all(abs(i.w - insets[0].w) < 1e-9 for i in insets)
    ax = fig.add_axes((0.1, 0.1, 0.3, 0.2))
    insets[1].draw(ax)
    assert ax.get_title().splitlines() == ['✗ t 31.6 kyr', 'misses the minimum by 0.012°']
    assert all(label.get_text().endswith('°') and 0 <= float(label.get_text()[:-1]) < 360 for label in ax.get_xticklabels())
    plt.close(fig)


def test_no_diagram_without_a_saved_planet_or_when_every_snapshot_is_in_the_well():
    """The synthetic's planet phase is scanned (4 evaluations a snapshot): text only. A row whose snapshots all lie in
    the well has nothing to explain."""
    from resonances.plotting.well_snapshots import well_diagram

    analysis, series = _synthetic()
    assert analysis.strength.planet_elements == 'mean_orbit_phase_scan' and well_diagram(analysis, series, S) is None
    full = replace(analysis, strength=replace(analysis.strength, planet_elements='saved', n_consistent=12))
    assert well_diagram(full, series, S) is None


@pytest.mark.benchmark
def test_385266_draws_three_snapshots_with_f_s_count():
    """385266 16N-27 (the planet saved): the rebuilt well test agrees with F's count and names, per snapshot, the
    minimum outside the observed swing. Heliocentric record (2026-11-27 run): 0 of 3, misses 13°, 65°, 43°; Jacobi record
    (2026-11-28, same trajectory): 1 of 3 (the first snapshot holds the minimum), misses 9° and 8°."""
    from resonances.plotting.well_snapshots import well_diagram
    from resonances.resonance.analysis.mmr import io
    from resonances.resonance.analysis.mmr.analyse import analyse_mmr

    series = io.load_series('mmr2__385266__16N-27+0+11')
    analysis = analyse_mmr(series, S)
    diagram = well_diagram(analysis, series, S)
    assert diagram is not None and diagram.n_consistent == analysis.strength.n_consistent == 1
    assert len(diagram.snapshots) == analysis.strength.n_evaluations == 3
    assert [shot.holds_minimum for shot in diagram.snapshots] == [True, False, False]
    assert not any(shot.crosses_top for shot in diagram.snapshots)
    assert [round(shot.miss_deg) for shot in diagram.snapshots[1:]] == [9, 8]
