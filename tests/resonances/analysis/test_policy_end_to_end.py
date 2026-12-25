"""W29 minimal policy end to end: `analyse_mmr` on synthetic records and one path through `Simulation` -> summary.csv ->
`status_selected` -> `SimulationSerializer.restore(recompute_librations=True)`.

The records are exact pendulums near 2J-1 with a answering through the identity sigma_dot = c (a - a*), 1-yr step:
12 cycles of 1000 yr over 12 kyr is a libration of 12 complete cycles (certain: N >= 10, every veto clean); the same
pendulum for 6 kyr followed by a circulation of 700 yr per turn is one episode of 5.5 complete cycles (transient, high:
N >= 3) whose record ends in circulation (no extend)."""

import numpy as np
import pytest
import pandas as pd

from resonances.resonance.analysis.mmr.analyse import analyse_mmr
from resonances.resonance.analysis.mmr.models import MMRSeries, Regime, ResonanceSpec
from resonances.resonance.analysis.settings import AnalysisSettings
from resonances.resonance.analysis.verdict import Action, Confidence, Status
from resonances.simulation import SimulationSerializer
from resonances.simulation.config import status_selected
from tests.resonances.simulation.test_restore_and_resume import CIRC, LIB, _saved_run

pytestmark = pytest.mark.usefixtures('epoch_solar_cache')  # the catalogue longitudes of 2020-01-01: tests/conftest.py

MINIMAL = AnalysisSettings()
N = 12001
T = np.arange(N, dtype=float)
W = 2 * np.pi / 1000.0


def series(sigma, sigma_dot) -> MMRSeries:
    n_jupiter = np.radians(30.3496)  # rad / Gaussian yr
    a_star = (np.pi / n_jupiter) ** (2 / 3)  # n = 2 n_J
    c = 3 * np.pi * a_star**-2.5
    zero = np.zeros(N)
    return MMRSeries(
        T,
        a_star + sigma_dot / c,
        np.full(N, 0.1),
        zero,
        zero,
        zero,
        zero,
        sigma % (2 * np.pi),
        ResonanceSpec.from_key('2J-1'),
        Regime(1.0, T[-1], N),
    )


def test_a_pendulum_of_twelve_cycles_is_certain():
    analysis = analyse_mmr(series(np.cos(W * T), -W * np.sin(W * T)), MINIMAL, scan_owner=False, scan_subresonances=False)
    v = analysis.verdict
    assert (v.policy, v.status, v.confidence, v.action) == ('minimal', Status.RESONANT, Confidence.CERTAIN, Action.NONE)
    assert v.n_cycles >= 10 and v.n_counted_episodes == 1
    assert analysis.policy is not None and analysis.policy.counted_episode_ids == frozenset(analysis.policy.counted_episode_ids)
    assert sum(bool(row['counted']) for row in analysis.episode_rows()) == v.n_counted_episodes


def test_a_pendulum_then_circulation_is_one_counted_episode():
    sigma = np.where(T < 6000, np.cos(W * T), 1.0 + 2 * np.pi * (T - 6000) / 700.0)
    rate = np.where(T < 6000, -W * np.sin(W * T), 2 * np.pi / 700.0)
    v = analyse_mmr(series(sigma, rate), MINIMAL, scan_owner=False, scan_subresonances=False).verdict
    assert (v.status, v.n_counted_episodes) == (Status.TRANSIENT, 1)
    assert 5.0 <= v.n_cycles < 6.0 and v.confidence == Confidence.HIGH  # 5.5 complete cycles
    assert v.pol_end_travel_rev >= 1 and v.action != Action.EXTEND


def test_a_transient_takes_its_level_from_its_best_episode_not_its_last():
    """Round 9, the author's 6 yes: the same pendulum for 6 kyr, a circulation of 700 yr per turn, a second capture of
    1.5 cycles (8.1-9.6 kyr) and a circulation to the end. G1c names the last capture (4 turning points, 1.5 cycles:
    medium before) as the deciding episode; the level reads the first, 11 turning points 0.5-5.5 kyr = 5 cycles plus
    its covered start (0.5 P): N 5.5 and 5 own cycles, high (M and S thin: certain needs them full)."""
    t1, t2, t3, turn = 6000.0, 8100.0, 9600.0, 2 * np.pi / 700.0
    at2 = 1.0 + turn * (t2 - t1)
    at3 = at2 - 1.0 + np.cos(W * (t3 - t2))
    stages = [T < t1, T < t2, T < t3]
    sigma = np.select(stages, [np.cos(W * T), 1.0 + turn * (T - t1), at2 - 1.0 + np.cos(W * (T - t2))], at3 + turn * (T - t3))
    rate = np.select(stages, [-W * np.sin(W * T), np.full(N, turn), -W * np.sin(W * (T - t2))], turn)
    analysis = analyse_mmr(series(sigma, rate), MINIMAL, scan_owner=False, scan_subresonances=False)
    v = analysis.verdict
    counted = [row for row in analysis.episode_rows() if row['counted']]
    assert (v.status, len(counted)) == (Status.TRANSIENT, 2)
    last = max(counted, key=lambda row: row['t_start_yr'])
    assert analysis.decisive_episode_id == last['episode_id'] and last['n_tp'] == 4  # G1c: the last capture decides
    assert v.n_cycles == pytest.approx(5.5) and v.pol_core_cycles == 5.0
    assert v.confidence == Confidence.HIGH and v.confidence_basis.startswith('N=5.5(episode)')


def test_the_policy_survives_the_simulation_path(tmp_path):
    sim = _saved_run(tmp_path)
    librator = next(body for body in sim.bodies if body.name == 'librator')
    verdict = librator.librations[LIB]
    assert verdict.policy == 'minimal' and librator.statuses[LIB] == str(verdict.status) == 'resonant'
    summary = pd.read_csv(tmp_path / 'summary.csv', dtype=str, keep_default_na=False)
    assert set(summary['policy']) == {'minimal'} and 'confidence_basis' in summary.columns
    # SAVE=nonzero saves the librator's resonant row, not the circulation; the review mode reads the policy's level
    assert status_selected(sim.config.save, str(verdict.status), str(verdict.libration_origin))
    circ = librator.librations[CIRC]
    assert not status_selected(sim.config.save, str(circ.status), str(circ.libration_origin))
    # review also takes a non_resonant row whose level is medium or low (the policy's level, not a cap)
    review = status_selected('review', str(circ.status), str(circ.libration_origin), str(circ.action), str(circ.confidence))
    assert review == (circ.confidence in (Confidence.MEDIUM, Confidence.LOW))
    restored = SimulationSerializer.restore(str(tmp_path / 'simulation.json'), recompute_librations=True)
    again = next(body for body in restored.bodies if body.name == 'librator')
    assert again.librations[LIB].policy == 'minimal'
    assert (again.statuses[LIB], again.librations[LIB].confidence) == (librator.statuses[LIB], verdict.confidence)
    assert again.librations[CIRC].status == Status.NON_RESONANT
