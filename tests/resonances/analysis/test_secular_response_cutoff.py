"""The secular e-response at its own cutoff (`secular.response.response_cutoff_yr`, the author 2026-12-24).

The fit e_dot = A sin(sigma) + B cos(sigma) + C reads e and sigma low-passed at one cutoff. At the angle's own P_c the
second-order filter keeps a forced wave at P_c/2 at 1/(1 + 2^4) = 1/17 of its amplitude, and the derivative multiplies
it by P_lib / P_wave against the resonant term: in e_dot the wave is then as large as the term (7343 2(g-g6)+(s-s6):
R^2 0.03). At 3 P_c the gain is 1/(1 + 6^4) ~ 1/1300 and the term is back. A kinematic libration (e constant but for
the forced wave) passes at neither cutoff.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from resonances.resonance.analysis.filtering import edge_window, lowpass
from resonances.resonance.analysis.secular.response import fit_response, response_cutoff_yr
from resonances.resonance.analysis.settings import AnalysisSettings

S = AnalysisSettings()
T = np.arange(0.0, 20e6 + 1.0, 2000.0)  # 20 Myr at 2 kyr
P_LIB = 5.0e6  # the libration (7343's is 5.12 Myr)
P_WAVE = 300.0e3  # the forced g - g6 wave
P_C = 2 * P_WAVE  # the angle's cutoff: twice its longest forced wave


def angle_at(sigma, cutoff):
    """What `fit_response` reads of a FilteredAngle: the raw angle, sigma_f at the angle's cutoff and its window."""
    sigma_f = lowpass(T, sigma, cutoff, S.filter_order, grid_rtol=S.filter_grid_rtol)
    return SimpleNamespace(
        t_yr=T, angle_raw=sigma, angle_f=sigma_f, cutoff_yr=cutoff, window=edge_window(T, S.filter_edge_trim_cutoffs * cutoff)
    )


def libration_with_forced_wave(driven: bool):
    """sigma librating at P_LIB (1 rad) with a 0.1-rad forced wave; e = 0.1 + its forced wave (2e-3 at 300 kyr, twice
    the resonant term's e amplitude, so its rate is 2 x 17 x the term's) + (when `driven`) the integral of K sin(sigma),
    K giving an e amplitude of 1e-3: Lagrange's e_dot of the resonant term."""
    sigma = 1.0 * np.sin(2 * math.pi * T / P_LIB) + 0.1 * np.sin(2 * math.pi * T / P_WAVE)
    e = 0.1 + 2e-3 * np.cos(2 * math.pi * T / P_WAVE)
    if driven:
        k = 1e-3 * 2 * math.pi / P_LIB  # e amplitude ~ K P_LIB / (2 pi)
        rate = k * np.sin(sigma)
        e = e + np.concatenate([[0.0], np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(T))])
    return sigma, e


def test_the_cutoff_is_three_p_c_at_most_the_libration_over_one_and_a_half_never_below_p_c():
    """Hand values with P_c = 600 kyr: no libration 1.8 Myr; P 5 Myr: min(1.8, 3.33) = 1.8 Myr; P 2 Myr: min(1.8,
    1.333) = 1.333 Myr; P 0.8 Myr: 0.533 Myr, raised to P_c 0.6 Myr."""
    angle = SimpleNamespace(cutoff_yr=P_C)
    assert response_cutoff_yr(angle, float('nan'), S) == pytest.approx(1.8e6)
    assert response_cutoff_yr(angle, 5.0e6, S) == pytest.approx(1.8e6)
    assert response_cutoff_yr(angle, 2.0e6, S) == pytest.approx(2.0e6 / 1.5)
    assert response_cutoff_yr(angle, 0.8e6, S) == pytest.approx(P_C)


def test_a_forced_wave_fills_e_dot_at_p_c_and_the_response_cutoff_recovers_the_resonant_term():
    sigma, e = libration_with_forced_wave(driven=True)
    angle = angle_at(sigma, P_C)
    at_p_c = fit_response(T, e, angle, S)  # the angle's own cutoff: the old reading
    cutoff = response_cutoff_yr(angle, P_LIB, S)
    own = fit_response(T, e, angle, S, cutoff)
    assert at_p_c.r2 < 0.25  # the wave's rate after the filter, 2 x 17/17 of the term's, fills e_dot
    assert own.r2 > 0.9 and abs(own.phase_deg) < 10  # a pure sin(sigma) back: phase 0
    # the window is the response cutoff's own: wider trims than the angle's
    inside = T[own.mask]
    assert inside[0] >= S.filter_edge_trim_cutoffs * cutoff and inside[-1] <= T[-1] - S.filter_edge_trim_cutoffs * cutoff


def test_a_kinematic_libration_does_not_pass_at_the_response_cutoff():
    """The same angle, e moving only with its forced wave (a circle of constant radius but for it): nothing to fit."""
    sigma, e = libration_with_forced_wave(driven=False)
    angle = angle_at(sigma, P_C)
    own = fit_response(T, e, angle, S, response_cutoff_yr(angle, P_LIB, S))
    assert own.r2 < 0.1


def test_a_libration_shorter_than_three_cutoffs_is_read_at_its_period_over_one_and_a_half():
    """P_lib = 2.4 P_c (80218 g-g6's ratio): the cutoff 1.6 P_c keeps the term (gain 0.84 at P/1.5), where 3 P_c
    would cut it (gain 1/(1 + 1.25^4) = 0.29): the fit at the capped cutoff passes and recovers the sine's phase."""
    p_lib = 2.4 * P_C
    sigma = 1.0 * np.sin(2 * math.pi * T / p_lib) + 0.1 * np.sin(2 * math.pi * T / P_WAVE)
    k = 1e-3 * 2 * math.pi / p_lib
    rate = k * np.sin(sigma)
    e = 0.1 + 1e-3 * np.cos(2 * math.pi * T / P_WAVE) + np.concatenate([[0.0], np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(T))])
    angle = angle_at(sigma, P_C)
    cutoff = response_cutoff_yr(angle, p_lib, S)
    assert cutoff == pytest.approx(p_lib / 1.5)
    fit = fit_response(T, e, angle, S, cutoff)
    assert fit.r2 > 0.9 and abs(fit.phase_deg) < 15


def test_the_fit_is_sigma_refiltered_from_the_raw_angle_at_the_response_cutoff_on_its_own_window():
    """An independent reference: sigma and e low-passed at the cutoff from their raw series, the design matrix
    [sin, cos, 1] solved on the window trimmed by FILTER_EDGE_TRIM_CUTOFFS x cutoff (2.5 here, not the default): the
    package's mask, model and R^2 equal it (Codex review 2026-12-24: sigma_f reused, the raw angle unfiltered, a second
    filter on sigma_f or another trim must all fail this)."""
    from dataclasses import replace

    from resonances.resonance.analysis.filtering import r2 as filtering_r2
    from resonances.resonance.analysis.filtering import time_derivative, window_mask

    settings = replace(S, filter_edge_trim_cutoffs=2.5)
    sigma, e = libration_with_forced_wave(driven=True)
    angle = angle_at(sigma, P_C)
    cutoff = response_cutoff_yr(angle, P_LIB, settings)
    fit = fit_response(T, e, angle, settings, cutoff)
    sigma_ref = lowpass(T, sigma, cutoff, settings.filter_order, grid_rtol=settings.filter_grid_rtol)
    rate_ref = time_derivative(T, lowpass(T, e, cutoff, settings.filter_order, grid_rtol=settings.filter_grid_rtol))
    mask_ref = window_mask(T, (T[0] + 2.5 * cutoff, T[-1] - 2.5 * cutoff))
    design = np.column_stack([np.sin(sigma_ref), np.cos(sigma_ref), np.ones_like(sigma_ref)])
    coef, *_ = np.linalg.lstsq(design[mask_ref], rate_ref[mask_ref], rcond=None)
    model_ref = design @ coef
    assert np.array_equal(fit.mask, mask_ref)
    np.testing.assert_allclose(fit.model[mask_ref], model_ref[mask_ref], rtol=1e-9, atol=1e-15)
    assert fit.r2 == pytest.approx(filtering_r2(rate_ref[mask_ref], rate_ref[mask_ref] - model_ref[mask_ref]), rel=1e-9)


def test_a_window_shorter_than_one_response_cutoff_is_not_measured():
    """Codex's control: a 620-kyr record, P_c 100 kyr, no libration, e only a 50-kyr wave: the 300-kyr response cutoff
    leaves a 20-kyr window, where any slow sine fits (R^2 0.9995 before the guard). Less than
    SECULAR_RESPONSE_MIN_WINDOW_CUTOFFS (1) cutoff of window: no fit."""
    t = np.arange(0.0, 620e3 + 1.0, 500.0)
    sigma = np.sin(2 * math.pi * t / 1e6)
    e = 0.1 + 0.002 * np.cos(2 * math.pi * t / 50e3)
    sigma_f = lowpass(t, sigma, 100e3, S.filter_order, grid_rtol=S.filter_grid_rtol)
    angle = SimpleNamespace(t_yr=t, angle_raw=sigma, angle_f=sigma_f, cutoff_yr=100e3, window=edge_window(t, 100e3))
    cutoff = response_cutoff_yr(angle, float('nan'), S)
    assert cutoff == pytest.approx(300e3)
    assert fit_response(t, e, angle, S, cutoff) is None
    assert fit_response(t, e, angle, S) is not None  # at P_c the 420-kyr window is 4.2 cutoffs: measured


@pytest.mark.parametrize(
    'name', ['secular_response_cutoff_factor', 'secular_response_libration_cutoffs', 'secular_response_min_window_cutoffs']
)
def test_the_response_settings_must_be_positive(name):
    """Codex review 2026-12-24: a zero divisor aborted the secular analysis on a finite libration period."""
    with pytest.raises(ValueError, match=name):
        AnalysisSettings(**{name: 0.0})


def test_panel_g_redraws_the_analysis_fit_on_the_window_the_analysis_kept():
    """Codex review 2026-12-24 (F1): the figure rebuilt the window from default settings; with a nondefault trim the
    analysis had no window left while the panel fitted one. `_response_fit` reads `Response.window_yr`."""
    from resonances.plotting.secular_plots import _response_fit
    from resonances.resonance.analysis.secular.models import Response

    sigma, e = libration_with_forced_wave(driven=True)
    angle = angle_at(sigma, P_C)
    cutoff = response_cutoff_yr(angle, P_LIB, S)
    series = SimpleNamespace(e=e)
    frame = SimpleNamespace(t_yr=T, settings=None)
    kept = Response(variables=('e',), cutoff_yr=cutoff, window_yr=(6e6, 14e6))
    fit = _response_fit(SimpleNamespace(angle=angle, series=series, response=kept, filter_order=S.filter_order), frame, 'e')
    assert T[fit.mask][0] >= 6e6 and T[fit.mask][-1] <= 14e6
    empty = Response(variables=('e',), cutoff_yr=cutoff, window_yr=(14e6, 6e6))  # an analysis that had no window
    assert _response_fit(SimpleNamespace(angle=angle, series=series, response=empty, filter_order=S.filter_order), frame, 'e') is None
