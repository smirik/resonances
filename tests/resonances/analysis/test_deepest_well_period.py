"""`strength.deepest_well_period`: the expected small-swing libration period of a row in the deepest well of the directly
averaged potential, read without an observed swing (the verdict figure's REFERENCE PERIODS line, the author
2026-11-27). Display only: no decision reads it.

Oracle: the interior 2:1 with Jupiter on a circular coplanar orbit at small e has <D>(sigma) = D0 + (f27 e / a_J)
cos sigma, f27 = (1/2)(-4 b - alpha db/dalpha), b = b_{1/2}^{(2)}(alpha) (Murray & Dermott 1999, Table 8.5; |f27| =
1.19049 at alpha = 0.6300), so <D>'' at the minimum is |f27| e / a_J, mu_th = mu_J a |f27| e / a_J and
T0 = 2 pi / (|k| n sqrt(3 mu_th)) with k = -1; f27 < 0 puts the minimum of <D> at sigma = 0.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from resonances.data import const
from resonances.resonance.analysis.mmr import context as ctx
from resonances.resonance.analysis.mmr import strength as st
from resonances.resonance.analysis.mmr.models import MMRSeries, PlanetSeries, Regime, ResonanceSpec
from resonances.resonance.analysis.settings import AnalysisSettings

S = AnalysisSettings()
A_JUPITER = 5.2026
F27_TABLE = 1.19049  # |f27| at alpha = 0.6300, Murray & Dermott 1999, Table 8.5
E_BODY = 0.001  # the e^2 harmonics change the curvature by ~1% here (5% at e = 0.005)
N_JUPITER = const.PLANET_N_DEG_PER_GAUSS_YR['Jupiter'] * math.pi / 180


def _laplace(j: int, alpha: float) -> float:
    """b_{1/2}^{(j)}(alpha) = (1/pi) int_0^{2 pi} cos(j psi) / sqrt(1 - 2 alpha cos psi + alpha^2) dpsi."""
    value, _ = quad(lambda psi: np.cos(j * psi) / np.sqrt(1 - 2 * alpha * np.cos(psi) + alpha**2), 0, 2 * np.pi, epsabs=1e-14, epsrel=1e-13)
    return value / np.pi


def _f27(alpha: float) -> float:
    step = 1e-4
    derivative = (_laplace(2, alpha + step) - _laplace(2, alpha - step)) / (2 * step)
    return 0.5 * (-4 * _laplace(2, alpha) - alpha * derivative)


def test_f27_reproduces_the_table_value():
    assert abs(abs(_f27(2 ** (-2 / 3))) - F27_TABLE) < 1e-5  # the table is at the exact 2:1, alpha = 0.62996


def _series(key: str = '2J-1+0-1', offset_au: float = 0.02, span_yr: float = 2000.0) -> MMRSeries:
    """A body near the interior 2:1 that circulates (a 0.02 au inside the exact commensurability: sigma turns every
    ~70 yr), e = 0.001, coplanar with a circular Jupiter."""
    t = np.arange(0.0, span_yr + 0.5, 1.0)
    ones = np.ones_like(t)
    a0 = A_JUPITER * 2 ** (-2 / 3) - offset_au
    longitude = float(ctx.mean_motion(a0)) * t
    varpi = 0.3 * ones
    jupiter = PlanetSeries('Jupiter', t, A_JUPITER * ones, 0 * ones, 0 * ones, 0 * ones, 0 * ones, np.mod(N_JUPITER * t, 2 * math.pi))
    sigma = 2 * N_JUPITER * t - longitude - varpi
    return MMRSeries(
        t, a0 * ones, E_BODY * ones, 0 * ones, 0 * ones, varpi, varpi, np.mod(sigma, 2 * math.pi),
        ResonanceSpec.from_key(key), Regime(1.0, span_yr, len(t)), {'Jupiter': jupiter}, np.mod(longitude, 2 * math.pi),
        name='synthetic',
    )  # fmt: skip


def test_deepest_well_of_the_interior_two_to_one_matches_f27():
    series = _series()
    context = ctx.build_context(series, S)
    deep = st.deepest_well_period(series, context, 0.0, 2000.0, 75.0, S)
    a = float(series.a[0])
    mu_th = context.planet_mass['Jupiter'] * a * abs(_f27(a / A_JUPITER)) * E_BODY / A_JUPITER
    expected = 2 * math.pi / (context.mean_motion_rad_yr * math.sqrt(3 * mu_th))
    assert deep.reason == '' and deep.n_evaluations == S.mmr_strength_snapshots
    # the elements do not change, so every snapshot gives the same period
    assert deep.period_min_yr == pytest.approx(deep.period_max_yr, rel=1e-9)
    assert deep.period_min_yr == pytest.approx(expected, rel=0.01)
    assert 3.5e3 < expected < 4.5e3  # by hand: mu_th ~ 9.5e-4 x 3.26 x 2.3e-4 ~ 7e-7, n ~ 1.06 rad/yr -> ~4 kyr
    # f27 < 0: the deepest well is at sigma = 0
    assert min(deep.centre_deg, 360 - deep.centre_deg) < 2.0


def test_a_circulating_record_has_no_theory_period_but_has_the_deepest_well():
    """The swing-reading path (`theory_period` on `record_swings`, the G1f floor) finds no swing in a well when sigma
    circulates; the deepest well needs none."""
    series = _series()
    context = ctx.build_context(series, S)
    sigma = np.unwrap(np.asarray(series.angle_wrapped, float))
    swings = st.record_swings(series.t_yr, sigma, 0.0, 2000.0, S.mmr_strength_snapshots)
    assert not math.isfinite(st.theory_period(series, context, swings, 75.0, S).period_min_yr)
    assert math.isfinite(st.deepest_well_period(series, context, 0.0, 2000.0, 75.0, S).period_min_yr)


def test_the_strength_columns_carry_it():
    """The CSV columns of a Strength (`strength_columns`): kyr, the centre and the reason."""
    strength = replace(
        st.Strength(
            mu_scale=1e-6, mu_scale_no_eq=1e-3, eq_legal=True, mu_eff_required=float('nan'), ratio=float('nan'),
            omega0_theory_rad_yr=float('nan'), period_theory_yr=float('nan'), implausible=False,
            check=st.CheckValue.NOT_MEASURED, method=st.METHOD_DIRECT,
        ),
        deep_period_min_yr=4590.0, deep_period_max_yr=9690.0, deep_centre_deg=286.0, deep_reason='',
    )  # fmt: skip
    columns = strength.to_columns()
    assert columns['str_P_deep_theory_min_kyr'] == pytest.approx(4.59)
    assert columns['str_P_deep_theory_max_kyr'] == pytest.approx(9.69)
    assert columns['str_deep_centre_deg'] == 286.0 and columns['str_deep_reason'] == ''


@pytest.mark.parametrize('key', ['1J-1+0+0', '5J-2S-2+0+0-1'])
def test_no_period_for_a_coorbital_or_a_three_body_angle(key):
    spec = ResonanceSpec.from_key(key)
    series = replace(_series(), resonance=spec)
    deep = st.deepest_well_period(series, None, 0.0, 2000.0, 75.0, S)
    assert deep.reason == 'not_two_body' and not math.isfinite(deep.period_min_yr)


def test_a_well_double_precision_cannot_resolve_is_reported_not_computed():
    """Any curvature below mmr_strength_double_floor x |D0| would go to the extended-precision harmonic (~1 s a
    snapshot): the display column reports it instead."""
    series = _series()
    context = ctx.build_context(series, S)
    deep = st.deepest_well_period(series, context, 0.0, 2000.0, 75.0, replace(S, mmr_strength_double_floor=1.0))
    assert deep.reason == st.REASON_NEEDS_EXTENDED_PRECISION and not math.isfinite(deep.period_min_yr)


def test_a_close_approach_at_the_centre_is_reported_as_direct_theory_does():
    """The averaged problem does not hold within mmr_strength_min_distance_hill Hill radii of the planet (as in
    `direct_theory`): with the limit raised beyond any distance, no period is printed."""
    series = _series()
    context = ctx.build_context(series, S)
    deep = st.deepest_well_period(series, context, 0.0, 2000.0, 75.0, replace(S, mmr_strength_min_distance_hill=1e9))
    assert deep.reason == st.REASON_CLOSE_APPROACH and not math.isfinite(deep.period_min_yr)
