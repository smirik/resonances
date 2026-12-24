"""The response of e and i to a secular angle (the column `check_secular_e_response`; DECISIONS: "Secular: the
response of e (or i) to sigma, e_dot ~ sin sigma, against a circle of constant radius (kinematics)").

A term R = K e^|p| sin^|q|(i/2) cos(sigma) of the averaged disturbing function, sigma = p varpi + q Omega + (planets),
drives e_dot ~ p sin(sigma) and d sin(i/2)/dt ~ q sin(sigma) (Lagrange's planetary equations, Murray & Dermott 1999,
§6.8, p. 251). The fit x_dot = A sin(sigma_f) + B cos(sigma_f) + C on the analysis window, with x and sigma at the same
cutoff, measures it: R^2, the amplitude sqrt(A^2 + B^2) per kyr and the phase atan2(-B, A) (0 for a pure sin sigma).
The variables are those the angle contains: e for a body g-term, sin(i/2) for a body s-term.

The cutoff is the response's own (`response_cutoff_yr`): SECULAR_RESPONSE_CUTOFF_FACTOR x the angle's P_c, at most the
decisive libration period / SECULAR_RESPONSE_LIBRATION_CUTOFFS. At P_c itself the forced waves the angle's filter lets
through (down to P_c/2, at 1/17 of their amplitude for the second-order filter) fill x_dot, since the derivative
multiplies each wave by its frequency: 7343 2(g-g6)+(s-s6), R^2 0.03 at P_c, 0.97 at 3 P_c (the author 2026-12-24).

What it tells: whether this term drives e (or i), not whether sigma librates. Lagrange's equation holds on both sides
of the separatrix, so a circulation near the resonance passes too (56232 2(g-g6)+(s-s6)); a kinematic libration (the
e vector on a circle of constant radius) does not. A column only: it changes no status and no confidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from resonances.resonance.analysis.filtering import edge_window, lowpass_or_none, time_derivative, window_mask
from resonances.resonance.analysis.filtering import r2 as filtering_r2
from resonances.resonance.analysis.secular.models import LongPeriodSeries, Response
from resonances.resonance.analysis.settings import AnalysisSettings
from resonances.resonance.analysis.verdict import CheckValue

NAN = float('nan')
PER_KYR = 1e3
MIN_SAMPLES = 8  # the three-parameter fit needs more points than parameters, with room for the residual


def response_cutoff_yr(angle, period_yr: float, settings: AnalysisSettings) -> float:
    """The response's cutoff [yr]: SECULAR_RESPONSE_CUTOFF_FACTOR x the angle's cutoff, at most the libration period
    `period_yr` / SECULAR_RESPONSE_LIBRATION_CUTOFFS (nan: no libration, the factor alone), never below the angle's."""
    cutoff = settings.secular_response_cutoff_factor * angle.cutoff_yr
    if np.isfinite(period_yr) and period_yr > 0:
        cutoff = min(cutoff, period_yr / settings.secular_response_libration_cutoffs)
    return float(max(cutoff, angle.cutoff_yr))


@dataclass
class ResponseFit:
    """One fit x_dot = A sin(sigma_f) + B cos(sigma_f) + C: x_dot (x filtered at the angle's cutoff) on the whole record,
    the fitted model, the samples fitted (`mask`) and the numbers of `Response`. Panel (f) of the secular figure draws
    these arrays, so its curve and its printed R^2 are one fit."""

    rate: np.ndarray  # per yr
    model: np.ndarray  # A sin + B cos + C on every sample
    mask: np.ndarray
    r2: float
    amplitude_per_kyr: float
    phase_deg: float


def response_window(t: np.ndarray, angle, cutoff_yr: float, settings: AnalysisSettings) -> Tuple[float, float]:
    """The window the response is fitted on [yr]: the angle's own at its cutoff, else trimmed by
    FILTER_EDGE_TRIM_CUTOFFS x `cutoff_yr` (`Response.window_yr` keeps it, so the figure redraws the same fit)."""
    if not np.isfinite(cutoff_yr) or cutoff_yr == angle.cutoff_yr:
        return tuple(angle.window)
    return edge_window(np.asarray(t, dtype=float), settings.filter_edge_trim_cutoffs * cutoff_yr)


def fit_response(
    t: np.ndarray, x: np.ndarray, angle, settings: AnalysisSettings, cutoff_yr: float = NAN, window: Optional[Tuple[float, float]] = None
) -> Optional[ResponseFit]:
    """The fit of x_dot on the angle `angle` (a `FilteredAngle`) and x, both low-passed at `cutoff_yr` (nan: the
    angle's own cutoff and sigma_f, sigma refiltered from the raw angle otherwise) on `window` (None:
    `response_window`); None when a series cannot be filtered, the window spans less than
    SECULAR_RESPONSE_MIN_WINDOW_CUTOFFS x the cutoff or holds too few finite samples."""
    t = np.asarray(t, dtype=float)
    window = response_window(t, angle, cutoff_yr, settings) if window is None else window
    if np.isfinite(cutoff_yr) and cutoff_yr != angle.cutoff_yr:
        sigma = lowpass_or_none(t, np.asarray(angle.angle_raw, dtype=float), cutoff_yr, settings)
    else:
        cutoff_yr, sigma = angle.cutoff_yr, np.asarray(angle.angle_f, dtype=float)
    if not window[1] - window[0] >= settings.secular_response_min_window_cutoffs * cutoff_yr:
        return None  # less than one independent value of the low-passed series: any slow sine fits it
    x_f = lowpass_or_none(t, np.asarray(x, dtype=float), cutoff_yr, settings)
    if x_f is None or sigma is None:
        return None
    mask = window_mask(t, window) & np.isfinite(sigma)
    rate = time_derivative(t, x_f)
    if mask.sum() < MIN_SAMPLES or not np.all(np.isfinite(rate[mask])):
        return None
    design = np.column_stack([np.sin(sigma), np.cos(sigma), np.ones_like(sigma)])
    coef, *_ = np.linalg.lstsq(design[mask], rate[mask], rcond=None)
    model = design @ coef
    r2 = filtering_r2(rate[mask], rate[mask] - model[mask])
    amplitude = float(np.hypot(coef[0], coef[1]) * PER_KYR)
    phase = float(np.degrees(np.arctan2(-coef[1], coef[0])))
    return ResponseFit(rate, model, mask, r2, amplitude, phase)


def _fit(t: np.ndarray, x: np.ndarray, angle, settings, cutoff_yr: float, window) -> Tuple[float, float, float]:
    """(R^2, amplitude per kyr, phase deg) of `fit_response`; nan when it cannot be fitted."""
    fit = fit_response(t, x, angle, settings, cutoff_yr, window)
    return (fit.r2, fit.amplitude_per_kyr, fit.phase_deg) if fit is not None else (NAN, NAN, NAN)


def analyse_response(series: LongPeriodSeries, angle, settings: AnalysisSettings, period_yr: float = NAN) -> Response:
    """The response of e and sin(i/2) to the secular angle `angle` (a `FilteredAngle`) at the response's cutoff
    (`response_cutoff_yr`, `period_yr` the decisive libration period, nan without one)."""
    variables = tuple(
        name for name, mode in (('e', 'g'), ('i', 's')) if any(term.index is None and term.mode == mode for term in series.terms)
    )
    response = Response(variables=variables)
    if angle is None or not variables:
        response.check = str(CheckValue.NOT_MEASURED)
        return response
    t = np.asarray(angle.t_yr, dtype=float)
    cutoff = response.cutoff_yr = response_cutoff_yr(angle, period_yr, settings)
    window = response.window_yr = response_window(t, angle, cutoff, settings)
    if 'e' in variables:
        response.r2_e, response.amplitude_e_per_kyr, response.phase_e_deg = _fit(
            t, response_series(series, 'e'), angle, settings, cutoff, window
        )
    if 'i' in variables:
        response.r2_i, response.amplitude_i_per_kyr, response.phase_i_deg = _fit(
            t, response_series(series, 'i'), angle, settings, cutoff, window
        )
    values = [response.r2_e if name == 'e' else response.r2_i for name in variables]
    if not all(np.isfinite(value) for value in values):
        response.check = str(CheckValue.NOT_MEASURED)
    else:
        response.check = str(CheckValue.PASS if min(values) >= settings.secular_response_r2_min else CheckValue.FAIL)
    return response


def response_series(series: LongPeriodSeries, variable: str) -> np.ndarray:
    """The element whose rate answers the angle: e ('e') or sin(i/2) ('i')."""
    if variable == 'e':
        return np.asarray(series.e, dtype=float)
    return np.sin(np.asarray(series.inc, dtype=float) / 2)
