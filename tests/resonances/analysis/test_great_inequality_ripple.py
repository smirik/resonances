"""F6g (v1.1.0, 2026-11-28; the author on 1036 3M-8J-4: non_resonant): an accepted episode below
MMR_A_RESPONSE_MIN_AMP_DEG at the period of the Jupiter-Saturn great inequality whose identity does not pass is a forced
ripple of the inequality, no episode of the angle (`decide.planet_inequality_waves`, rule `planet_inequality_ripple`).

The period is computed here independently of the package from the planets' sidereal periods (NASA planetary fact
sheet: Jupiter 4332.589 d, Saturn 10759.22 d) and Saturn's perihelion rate taken as the g6 mode (28.22"/yr):
2 pi / |2 n_J - 5 n_S + 3 g6| = 940 yr, within 1 % of the 934 yr the Jacobi record of 1036 measures. The
geometry is built (`builders`), imitating 1036: one accepted run of 3 TPs at 5.01-5.95 kyr, P 935 yr, half-amplitude
5.6 deg, on a circulating centre (so the ripple-on-arc rule B6b does not apply)."""

import math
from dataclasses import replace

import pytest

from resonances.resonance.analysis.mmr import decide
from resonances.resonance.analysis.verdict import CheckValue
from tests.resonances.analysis.builders import make, make_centre, make_episode, make_geometry, make_turning_points
from resonances.resonance.analysis.mmr.models import EpisodeResponse
from tests.resonances.analysis.test_w20_regime_cuts import S

DAYS_PER_YEAR = 365.25
N_J_DEG_YR = 360.0 / (4332.589 / DAYS_PER_YEAR)
N_S_DEG_YR = 360.0 / (10759.22 / DAYS_PER_YEAR)
G6_DEG_YR = 28.22 / 3600.0
PERIOD_GI_YR = 360.0 / abs(2 * N_J_DEG_YR - 5 * N_S_DEG_YR + 3 * G6_DEG_YR)
# Venus-Earth 8:13 (same fact sheet: Venus 224.701 d, Earth 365.256 d): 2 pi / |8 n_V - 13 n_E| = 240 yr
PERIOD_VE_YR = 360.0 / abs(8 * 360.0 / (224.701 / DAYS_PER_YEAR) - 13 * 360.0 / (365.256 / DAYS_PER_YEAR))
# Uranus-Neptune 1:2 (Uranus 30685.4 d, Neptune 60189 d): 2 pi / |n_U - 2 n_N| = 4280 yr
PERIOD_UN_YR = 360.0 / abs(360.0 / (30685.4 / DAYS_PER_YEAR) - 2 * 360.0 / (60189.0 / DAYS_PER_YEAR))


def gi_geometry(period_yr=935.0, half_amp_deg=5.6, coorbital=False, covering=False):
    tps = [5010.0, 5480.0, 5946.0]
    gaps = dict(coverage_start_gap_p=0.0, coverage_end_gap_p=0.0) if covering else {}
    run = make_episode(episode_id=0, tp_times_yr=tps, half_amp_max_rad=math.radians(half_amp_deg), period_med_yr=period_yr, **gaps)
    centre = make_centre(turns=make_turning_points(()), range_rad=100.0, window_yr=2000.0, max_pass_rad=100.0)
    geometry = make_geometry(
        window=(75.0, 19925.0), runs=[run], centre=centre, coorbital=coorbital, turning_points=make_turning_points(tps)
    )
    return geometry, run


def response_of(run, identity, slope=0.39, corr=0.60):
    return make(
        EpisodeResponse,
        episode_id=run.episode_id,
        n_tp=run.n_tp,
        period_yr=run.period_med_yr,
        identity=identity,
        identity_slope_ratio=slope,
        identity_corr=corr,
    )


def test_the_independent_period_of_the_great_inequality():
    assert PERIOD_GI_YR == pytest.approx(940.0, abs=5.0)
    assert abs(935.0 / PERIOD_GI_YR - 1) <= S.mmr_kin_period_tol


@pytest.mark.parametrize('identity', [CheckValue.NOT_MEASURED, CheckValue.FAIL])
def test_an_unconfirmed_ripple_at_the_great_inequality_is_set_aside(identity):
    geometry, run = gi_geometry()
    (wave,) = decide.forced_wave_episodes([response_of(run, identity)], S, geometry, {'great_inequality': PERIOD_GI_YR})
    assert (wave.episode_id, wave.inequality, wave.route, wave.ripple) == (0, 'great_inequality', 'great_inequality', False)
    geometry.forced_waves = (wave,)
    assert geometry.episodes == [] and decide.forced_wave_columns(geometry)['geo_forced_wave_route'] == 'great_inequality'


@pytest.mark.parametrize(
    'kwargs, response, why',
    [
        ({}, dict(identity=CheckValue.PASS, slope=1.02, corr=0.97), 'a passing identity keeps a real libration at that period'),
        (dict(period_yr=1100.0), {}, '1100 yr is 18 % off the inequality: outside MMR_KIN_PERIOD_TOL'),
        (dict(half_amp_deg=50.0), {}, 'at 45 deg and above L4 and R0 can be measured'),
        (dict(covering=True), {}, 'an episode covering the record is the angle itself'),
        (dict(coorbital=True), {}, '1:1: its own law decides'),
    ],
)
def test_what_is_never_a_ripple_of_the_great_inequality(kwargs, response, why):
    geometry, run = gi_geometry(**kwargs)
    args = dict(identity=CheckValue.NOT_MEASURED) | response
    assert decide.planet_inequality_waves(geometry, [response_of(run, **args)], {'great_inequality': PERIOD_GI_YR}, S) == (), why


def test_without_the_period_or_with_the_setting_off_nothing_is_set_aside():
    geometry, run = gi_geometry()
    responses = [response_of(run, CheckValue.NOT_MEASURED)]
    assert decide.planet_inequality_waves(geometry, responses, {'great_inequality': float('nan')}, S) == ()
    assert (
        decide.planet_inequality_waves(
            geometry, responses, {'great_inequality': PERIOD_GI_YR}, replace(S, mmr_planet_inequality_ripple=False)
        )
        == ()
    )
    assert decide.forced_wave_episodes(responses, S, geometry) == ()  # no period given: F6 alone


def test_a_strong_inequality_is_read_whatever_the_angle_and_a_weak_one_never():
    """2026-11-29: F6g reads every inequality strong enough to force a wave (its planets' longitude wave >=
    MMR_PLANET_INEQUALITY_MIN_ARCSEC): a 4250-yr ripple is Uranus-Neptune 1:2's (4280 yr here; 301" in Uranus'
    longitude), whatever planets the angle holds; a 241-yr ripple at Venus-Earth 8:13 (240 yr, 1.5") is no forced wave:
    so weak a term matches a ripple's period only by chance."""
    assert PERIOD_VE_YR == pytest.approx(240.0, abs=3.0) and PERIOD_UN_YR == pytest.approx(4280.0, abs=30.0)
    periods = {'great_inequality': PERIOD_GI_YR, 'venus_earth_8_13': PERIOD_VE_YR, 'uranus_neptune_1_2': PERIOD_UN_YR}
    geometry, run = gi_geometry(period_yr=4250.0)
    (wave,) = decide.planet_inequality_waves(geometry, [response_of(run, CheckValue.NOT_MEASURED)], periods, S)
    assert (wave.inequality, wave.route) == ('uranus_neptune_1_2', 'uranus_neptune_1_2')
    for period in (241.0, 500.0):  # Venus-Earth (too weak); between the terms, near none
        geometry, run = gi_geometry(period_yr=period)
        assert decide.planet_inequality_waves(geometry, [response_of(run, CheckValue.NOT_MEASURED)], periods, S) == ()
    geometry, run = gi_geometry(period_yr=241.0)
    weak_read = replace(S, mmr_planet_inequality_min_arcsec=1.0)  # the gate off: the same ripple is Venus-Earth's
    (wave,) = decide.planet_inequality_waves(geometry, [response_of(run, CheckValue.NOT_MEASURED)], periods, weak_read)
    assert wave.inequality == 'venus_earth_8_13'
