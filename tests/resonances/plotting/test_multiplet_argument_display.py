"""Round 9 (the author's 1b): a row of a multiplet shows its own angle's reading and says the multiplet's status.

`Verdict.argument_status/_confidence/_reason` is the row's own angle as the tree reads it: the row's status except on
a catalogue row whose status a member gave (rule C, `borrowed_from_member`). The figure's plaque is that own reading,
the line under it the multiplet's ('multiplet 8J-3: RESONANT certain · librates best: 8J-3-1+0+0-4'); the Why does
not call σ's uncounted stretches a libration. Built on the 2:1 kinematic synthetic of test_verdict_text_roles (a real
analysis), with the verdict fields of 462672 8J-3+0-5 (FAIR run 3: resonant/certain through 8J-3-1+0+0-4, its own
angle transient/high) and of the mirror 180122 9J-4-1-4 (transient, multiplet resonant through 9J-4+0-5)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from resonances.plotting import verdict_column as vc
from resonances.plotting import verdict_column_mmr as vcm
from resonances.resonance.analysis.mmr.models import ResonanceSpec
from resonances.resonance.analysis.verdict import (
    AngleStatus,
    LibrationOrigin,
    Reason,
    ResonanceType,
    Status,
    Verdict,
    borrowed_from_member,
)
from tests.resonances.plotting.test_verdict_text_roles import S, _kinematic


def borrowed_verdict(base: Verdict, **fields) -> Verdict:
    values = dict(
        status=Status.RESONANT,
        confidence='certain',
        angle_status=AngleStatus.EPISODIC,
        reason=Reason.SUBRESONANCE_LIBRATES,
        libration_origin=LibrationOrigin.SUBRESONANCE,
        resonant_argument='8J-3-1+0+0-4',
        commensurability='8J-3',
        multiplet_status=Status.RESONANT,
        argument_status='transient',
        argument_confidence='high',
        argument_reason='dynamic_episode',
        cause_role='',
        cause_term='',
        owner='',
    )
    values.update(fields)
    return replace(base, **values)


@pytest.mark.parametrize(
    'fields, expected',
    [
        ({}, True),
        ({'resonant_argument': 'composite'}, False),  # its own libration about the composite center
        ({'reason': Reason.DYNAMIC_EPISODE}, False),
        ({'libration_origin': LibrationOrigin.DYNAMIC}, False),
        ({'resonant_argument': ''}, False),  # the fallback of a member without a verdict names none
    ],
)
def test_borrowed_from_member(fields, expected):
    verdict = Verdict(ResonanceType.MMR, Status.RESONANT, AngleStatus.EPISODIC)
    assert borrowed_from_member(borrowed_verdict(verdict, **fields)) is expected


def test_the_argument_columns_round_trip_and_an_older_summary_reads_empty():
    verdict = borrowed_verdict(Verdict(ResonanceType.MMR, Status.RESONANT, AngleStatus.EPISODIC))
    row = verdict.to_flat_dict()
    assert (row['argument_status'], row['argument_confidence'], row['argument_reason']) == ('transient', 'high', 'dynamic_episode')
    back = Verdict.from_flat_dict(row)
    assert (back.argument_status, back.argument_confidence, back.argument_reason) == ('transient', 'high', 'dynamic_episode')
    older = {k: v for k, v in row.items() if not k.startswith('argument_')}
    assert Verdict.from_flat_dict(older).argument_status == ''


def test_an_own_analysis_reads_its_own_status_as_the_argument():
    """A row without rule C (the synthetic: non_resonant/kinematic_libration): the argument columns are its own."""
    analysis, row = _kinematic()
    v = analysis.verdict
    assert (v.argument_status, v.argument_confidence, v.argument_reason) == (str(v.status), str(v.confidence), str(v.reason))
    assert row['argument_status'] == str(v.status)


def column_of(verdict, parent='', member=True):
    """The column of `verdict` on the synthetic; a catalogue row (no `parent`) carries its member's row (`derived`, the
    case where rule C's own reading ran) unless `member` is False."""
    analysis, row = _kinematic()
    analysis = replace(analysis, resonance=ResonanceSpec.from_key('8J-3+0-5' if not parent else '9J-4-1-4'), verdict=verdict)
    if parent:
        analysis = replace(analysis, parent=parent)
    elif member:
        analysis = replace(analysis, derived=(replace(analysis, resonance=ResonanceSpec.from_key('8J-3-1+0+0-4'), derived=()),))
    summary = {**row, **verdict.to_flat_dict(), 'parent': parent}
    return vcm.mmr_column(analysis, S, summary, analysis.episode_rows())


def test_a_rule_c_row_shows_its_own_angle_and_the_multiplet():
    analysis, _ = _kinematic()
    column = column_of(borrowed_verdict(analysis.verdict))
    header = column.header
    assert (header.status, header.level) == ('transient', 'high') and column.confidence.level == 'high'
    assert vc.plain(header.multiplet) == 'multiplet 8J-3: RESONANT certain · librates best: 8J-3-1+0+0-4'
    assert header.multiplet_status == 'resonant'
    assert column.subtitle.title.startswith('8J-3+0-5 on its own: transient')
    why = ' '.join(vc.plain(s) for s in column.why.sentences)
    assert 'none of them counted' in why and 'read alone it is transient (high, dynamic episode)' in why
    assert 'The multiplet’s level, certain, is that of 8J-3-1+0+0-4.' in why
    assert vc.problems(column) == []
    assert vc.column_text(column).splitlines()[0].startswith('[TRANSIENT]')


def test_the_mirror_member_keeps_its_own_status_and_names_the_multiplet():
    analysis, _ = _kinematic()
    member = replace(
        analysis.verdict,
        status=Status.TRANSIENT,
        confidence='high',
        reason=Reason.DYNAMIC_EPISODE,
        libration_origin=LibrationOrigin.DYNAMIC,
        commensurability='9J-4',
        multiplet_status=Status.RESONANT,
        argument_status='transient',
        argument_confidence='high',
        argument_reason='dynamic_episode',
        cause_role='',
        cause_term='',
        owner='',
    )
    column = column_of(member, parent='9J-4+0-5')
    assert (column.header.status, column.header.level) == ('transient', 'high')
    assert vc.plain(column.header.multiplet) == 'multiplet 9J-4: RESONANT · librates best: 9J-4+0-5'
    assert vc.problems(column) == []


def test_a_row_outside_a_multiplet_has_no_multiplet_line():
    analysis, _ = _kinematic()
    assert column_of(analysis.verdict).header.multiplet == ''


def test_without_its_member_row_the_plaque_keeps_the_row_status():
    """A rule-C row whose member row is absent (rule '1', no derived row): `argument_*` only copy the row's status, no
    own reading ran (`own_reading_ran`), so the plaque shows the row's status and nothing says 'on its own' or 'read
    alone' (round-9 audit, item 7)."""
    analysis, _ = _kinematic()
    column = column_of(borrowed_verdict(analysis.verdict), member=False)
    assert (column.header.status, column.header.level) == ('resonant', 'certain')
    assert 'on its own' not in column.subtitle.title
    assert 'read alone' not in ' '.join(vc.plain(s) for s in column.why.sentences)
    assert vc.problems(column) == []
