import numpy as np
import pytest

from scipy import signal

from resonances.resonance.analysis.filtering import band_pass, butterworth_gain, edge_window, lowpass, time_derivative, window_mask


def test_gain_analytic_values_order_two():
    # 1 / (1 + (P_c/P)^4): 1/(1 + 1/16) = 16/17, 1/2, 1/(1 + 1.5^4) = 1/6.0625
    assert butterworth_gain(200.0, 100.0, 2) == pytest.approx(16 / 17)
    assert butterworth_gain(100.0, 100.0, 2) == pytest.approx(0.5)
    assert butterworth_gain(100.0 / 1.5, 100.0, 2) == pytest.approx(1 / 6.0625)
    gains = butterworth_gain(np.array([1000.0, 100.0]), 100.0, 2)
    assert gains == pytest.approx([1 / (1 + 1e-4), 0.5])


@pytest.mark.parametrize('ratio', [10.0, 2.0, 1.0, 1 / 1.5])
def test_lowpass_amplitude_matches_gain(ratio):
    t = np.arange(0, 40000, 1.0)
    cutoff = 100.0
    period = ratio * cutoff
    y = lowpass(t, np.sin(2 * np.pi * t / period), cutoff, 2)
    middle = (t > 5000) & (t < 35000)
    assert np.max(np.abs(y[middle])) == pytest.approx(butterworth_gain(period, cutoff, 2), rel=1e-2)


def test_lowpass_keeps_the_trend_exactly():
    t = np.arange(0, 5000, 0.5)
    line = 3.0 + 0.01 * t
    y = lowpass(t, line + 0.2 * np.sin(2 * np.pi * t / 7.0), 100.0, 2)
    inside = window_mask(t, edge_window(t, 100.0))  # filtfilt edges spread over ~P_c
    assert np.max(np.abs(y - line)[inside]) < 1e-3


def test_lowpass_rejects_bad_grids_and_cutoffs():
    t = np.arange(0, 100, 1.0)
    with pytest.raises(ValueError):
        lowpass(t, np.sin(t), 1.9, 2)
    with pytest.raises(ValueError):
        lowpass(t, np.sin(t), np.nan, 2)
    t_bad = t.copy()
    t_bad[50] += 0.4
    with pytest.raises(ValueError):
        lowpass(t_bad, np.sin(t_bad), 20.0, 2)


def _package_grid():
    # the package's own output grid: linspace over tmax in code units, / 2 pi to years (100 kyr, 6283 outputs)
    return np.linspace(0.0, 100000 * 2 * np.pi, 6283) / (2 * np.pi)


def test_lowpass_at_two_steps_is_the_identity():
    # a band edge P/f at the Nyquist period lands a rounding error below two median steps; the Butterworth's
    # limit there is the identity (a sampled series holds no period shorter than two steps)
    t = _package_grid()
    step = float(np.median(np.diff(t)))
    period = float(t[1518] - t[1514])  # four steps, rounded below
    assert period / 2.0 < 2 * step
    x = np.sin(2 * np.pi * t / 63.7) + 0.3 * np.sin(2 * np.pi * t / 1000.0) + 1e-3 * t
    y = lowpass(t, x, period / 2.0, 2)
    assert np.array_equal(y, x) and y is not x
    assert np.array_equal(lowpass(t, x, 2 * step, 2), x)
    # rounding only: a few ULPs below two steps is two steps; 1e-6 below, or 2.5e-4 below (a median period of the
    # failed 100-body run of 2026-12-10, 31.829 against 31.837 yr, caught by its caller), still raises
    assert np.array_equal(lowpass(t, x, float(np.nextafter(2 * step, 0.0)), 2), x)
    for below in (1e-6, 2.5e-4):
        with pytest.raises(ValueError):
            lowpass(t, x, 2 * step * (1 - below), 2)
    # just above two steps the filter is scipy's own, unchanged, and already within 1e-6 of the identity
    cutoff = 2 * step * (1 + 1e-9)
    sos = signal.butter(2, 1.0 / cutoff, btype='low', fs=1.0 / step, output='sos')
    slope, intercept = np.polyfit(t - t[0], x, 1)
    trend = intercept + slope * (t - t[0])
    direct = signal.sosfiltfilt(sos, x - trend, padlen=3 * (2 * len(sos) + 1)) + trend
    assert np.array_equal(lowpass(t, x, cutoff, 2), direct)
    assert np.max(np.abs(direct - x)) < 1e-5


def test_band_pass_with_its_upper_edge_at_nyquist():
    # P = 4 steps, f = 2: [P/2, 2P] starts at the Nyquist period, so the band is x - lowpass(2P); a wave at P stays
    # (gain at P of the 2P low-pass: 1/(1 + 2^4) by the analog law), a 1000-yr wave and the trend go
    t = _package_grid()
    period = float(t[1518] - t[1514])
    wave = np.sin(2 * np.pi * t / period)
    x = wave + 0.5 * np.sin(2 * np.pi * t / 1000.0) + 1e-3 * t
    band = band_pass(t, x, period, 2.0, 2)
    assert np.array_equal(band, x - lowpass(t, x, 2 * period, 2))
    middle = (t > 5000) & (t < 95000)
    assert np.max(np.abs(band[middle] - wave[middle])) < 0.15


def test_derivative_and_windows():
    t = np.arange(0, 100, 0.01)
    assert time_derivative(t, np.sin(t))[100:-100] == pytest.approx(np.cos(t)[100:-100], abs=1e-4)
    assert edge_window(t, 10.0) == pytest.approx((10.0, t[-1] - 10.0))
    assert all(np.isnan(edge_window(t, 60.0)))
    mask = window_mask(t, (10.0, 20.0))
    assert t[mask].min() >= 10.0 and t[mask].max() <= 20.0 and mask.sum() == 1001
    assert not window_mask(t, (np.nan, np.nan)).any()
