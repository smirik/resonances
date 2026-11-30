"""The longest stall of a circulating MMR angle and what holds it (columns `stl_*`; a diagnostic, no decision reads it).

A circulating sigma can stop for a while and look like an episode on the figure (476403 11J-5, 50 kyr: flat over
16-25 kyr between two fast turns). By the identity sigma_dot = (sum of the mean-motion terms, which follow a) +
p varpi_dot (+ the planets' slow terms), sigma stalls when one of two things happens:

- a resonance holds it: a moves so that the mean-motion part follows -p varpi_dot (the response of a libration);
- the perihelion term happens to cancel a mean-motion part that stays put (a kinematic stall: varpi turns fast near
  an e minimum, slowly between them; a does not move).

The stall is the longest stretch where sigma, low-passed at MMR_STALL_SMOOTHING_REV x its own mean revolution period,
turns more slowly than its mean circulation rate. Inside it the columns give the range of each part of the rate and of
a (low-passed alike): `stl_lambda_rate_lo/hi_deg_kyr` (sigma_dot - p varpi_dot), `stl_varpi_rate_lo/hi_deg_kyr`
(p varpi_dot), `stl_a_range_au`, and the share of the perihelion term's change that a's part answers,
`stl_a_answer` = -cov(lambda part, p varpi_dot) / var(p varpi_dot) (1: a compensates it, as in a libration; 0: a stays
put and the stall is the perihelion term's). Only for a row whose angle circulates (at least one revolution) and whose
stall lasts at least the half turn of its mean circulation (half the mean revolution period): the figure's Why reads
them (`plotting.verdict_column_why`)."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

from resonances.resonance.analysis import filtering
from resonances.resonance.analysis.settings import AnalysisSettings

TWO_PI = 2 * math.pi
DEG_KYR = math.degrees(1.0) * 1000.0  # rad/yr -> deg/kyr


def _longest_run(mask: np.ndarray):
    """(start, stop) indices of the longest run of True in `mask`; None without one."""
    if not np.any(mask):
        return None
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts, stops = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    k = int(np.argmax(stops - starts))
    return int(starts[k]), int(stops[k])


def stall_columns(t_yr, sigma_rad, varpi_rad, a_au, p: int, window, settings: AnalysisSettings) -> Dict[str, float]:
    """`stl_*` of the longest stall of a circulating sigma (module docstring); {} when sigma does not circulate, the
    series cannot be filtered or the stall is shorter than half a mean revolution."""
    t = np.asarray(t_yr, dtype=float)
    inside = (t >= window[0]) & (t <= window[1])
    sigma = np.asarray(sigma_rad, dtype=float)
    if np.count_nonzero(inside) < 4 or not np.all(np.isfinite(sigma[inside])):
        return {}
    t_in = t[inside]
    span = float(t_in[-1] - t_in[0])
    net = float(sigma[inside][-1] - sigma[inside][0])
    if not (span > 0 and abs(net) >= TWO_PI):
        return {}
    mean_rate = net / span
    rev_period = TWO_PI / abs(mean_rate)
    cutoff = settings.mmr_stall_smoothing_rev * rev_period
    varpi = filtering.unwrapped(varpi_rad)
    smooth = [filtering.lowpass_or_none(t, x, cutoff, settings) for x in (sigma, p * varpi, np.asarray(a_au, dtype=float))]
    if any(x is None for x in smooth):
        return {}
    sigma_s, slow_s, a_s = smooth
    rate = filtering.time_derivative(t, sigma_s)
    slow_rate = filtering.time_derivative(t, slow_s)
    run = _longest_run(inside & (np.abs(rate) < abs(mean_rate)))
    if run is None:
        return {}
    part = slice(*run)
    t0, t1 = float(t[part][0]), float(t[part][-1])
    if t1 - t0 < rev_period / 2:  # shorter than the half turn of the mean circulation: no stall worth a word
        return {}
    lam = rate[part] - slow_rate[part]
    var = slow_rate[part]
    spread = float(np.var(var))
    answer = float(-np.cov(lam, var, bias=True)[0, 1] / spread) if spread > 0 else float('nan')
    return {
        'stl_t0_yr': t0,
        'stl_t1_yr': t1,
        'stl_rev_period_yr': rev_period,
        'stl_mean_rate_deg_kyr': mean_rate * DEG_KYR,
        'stl_rate_median_deg_kyr': float(np.median(rate[part])) * DEG_KYR,
        'stl_lambda_rate_lo_deg_kyr': float(np.min(lam)) * DEG_KYR,
        'stl_lambda_rate_hi_deg_kyr': float(np.max(lam)) * DEG_KYR,
        'stl_varpi_rate_lo_deg_kyr': float(np.min(var)) * DEG_KYR,
        'stl_varpi_rate_hi_deg_kyr': float(np.max(var)) * DEG_KYR,
        'stl_a_range_au': float(np.ptp(a_s[part])),
        'stl_a_answer': answer,
    }
