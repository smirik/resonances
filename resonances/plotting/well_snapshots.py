"""The well test of the strength check F, drawn (the author 2026-11-27 on 511724 8J-3: it must be
shown clearly).

F reads the theory at `mmr_strength_snapshots` snapshots of the decisive episode (`strength.direct_theory`), and an
evaluation counts only when the observed half-cycle nearest the snapshot librates in the theory's well: the swing holds
the well's minimum (the minimum of the directly averaged <D>(σ) whose basin holds the measured centre) and does not
cross the global maximum of <D> (`averaged_potential.swing_in_well`). With no such snapshot F fails, whatever the
ratio. This module rebuilds, for the figure only, what F saw at each evaluation: the profile <D>(σ), the minimum, the
top and the observed swing; the result is drawn as small panels under Evidence A (`verdict_column_draw`).

It reuses the strength module's own steps (`_evaluations`, `observed_swing`, `observed_centre`, `centre_curvature`,
`swing_in_well`) with the analysis' own episode, element window (the cutoff P_c) and settings, and is kept only when
its count of evaluations in the well equals F's (`Strength.n_consistent`): the panels never show a reading F did not
make. Nothing here feeds a status.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from resonances.plotting.style import COLUMN_ICON_COLOURS
from resonances.resonance.analysis.mmr import averaged_potential as averaging
from resonances.resonance.analysis.mmr import strength as strength_module

TWO_PI = 2 * np.pi
PROFILE_POINTS = 180  # samples of <D>(σ) per turn for the drawing (2°: the well's shape, not its curvature)
DRAW_MARGIN_DEG = 12.0  # the drawn range reaches this far beyond the swing and the turn, so a ▲ at an edge shows


@dataclass(frozen=True)
class WellSnapshot:
    """One evaluation of F's well test, in degrees on the unwrapped σ axis of the observed swing."""

    time_yr: float
    sigma_deg: Tuple[float, ...]  # the profile's abscissa over the drawn range
    depth: Tuple[float, ...]  # <D>(σ) scaled to [0, 1] over one turn (0 = the deepest point)
    minimum_deg: float  # the well's minimum F found (nearest the swing's middle)
    tops_deg: Tuple[float, ...]  # the global maximum of <D>, every copy inside the drawn range
    swing_lo_deg: float
    swing_hi_deg: float
    holds_minimum: bool
    crosses_top: bool

    @property
    def in_well(self) -> bool:
        return self.holds_minimum and not self.crosses_top

    @property
    def miss_deg(self) -> float:
        """How far the minimum lies outside the swing (0 inside)."""
        return float(max(0.0, self.swing_lo_deg - self.minimum_deg, self.minimum_deg - self.swing_hi_deg))

    def verdict(self) -> str:
        """'in the well', or why not: 'crosses the top', 'misses the minimum by 0.012°' (both when both)."""
        if self.in_well:
            return 'in the well'
        reasons = []
        if self.crosses_top:
            reasons.append('crosses the top')
        if not self.holds_minimum:
            reasons.append(f'misses the minimum by {_degrees(self.miss_deg)}')
        return ', '.join(reasons)


@dataclass(frozen=True)
class WellDiagram:
    """Every evaluation of F's well test, and F's count (equal to the panels' by construction)."""

    snapshots: Tuple[WellSnapshot, ...]
    n_consistent: int

    def lines(self) -> List[str]:
        """The diagram as text (the column's text export)."""
        out = [f'  well test of F: {self.n_consistent} of {len(self.snapshots)} snapshots in the well']
        for shot in self.snapshots:
            mark = '✓' if shot.in_well else '✗'
            top = _wrapped(shot.tops_deg[0]) if shot.tops_deg else 'outside'
            out.append(
                f'    {mark} t {_years(shot.time_yr)}: swing {_degrees(shot.swing_hi_deg - shot.swing_lo_deg)} wide from '
                f'{_wrapped(shot.swing_lo_deg)}, minimum {_wrapped(shot.minimum_deg)}, top {top}: {shot.verdict()}'
            )
        return out

    def caption(self) -> str:
        """The line over the panels."""
        return (
            f'Why F fails or holds: F reads only the snapshots where σ’s observed swing librates in the theory’s well, '
            f'here {self.n_consistent} of {len(self.snapshots)}'
        )

    @staticmethod
    def key() -> str:
        """The line under the panels."""
        return (
            'curve: the theory’s averaged potential ⟨D⟩(σ), 0 at its bottom; bar: σ’s observed half-cycle at that time; '
            '● the well’s minimum, ▲ the top. In the well (✓): the bar holds ● and no ▲'
        )

    def painter(self, index: int):
        """draw(ax) of the panel of snapshot `index`."""
        return lambda ax: draw_snapshot(ax, self.snapshots[index])


OK_COLOUR, FAIL_COLOUR = COLUMN_ICON_COLOURS['✓'], COLUMN_ICON_COLOURS['✗']
CURVE_COLOUR, TICK_COLOUR = '#1D1F23', '#5A6170'
BAR_Y = -0.3  # the swing bar under the curve, in units of the well's depth
PANEL_PT = 6.5


def draw_snapshot(ax, shot: WellSnapshot) -> None:
    """One panel: <D>(σ) over the swing and a turn about the minimum, the minimum ●, the top(s) ▲, the observed
    half-cycle as a bar under the curve (green in the well, red outside), the snapshot's time and verdict on top."""
    colour = OK_COLOUR if shot.in_well else FAIL_COLOUR
    sigma, depth = np.asarray(shot.sigma_deg), np.asarray(shot.depth)
    ax.axvspan(shot.swing_lo_deg, shot.swing_hi_deg, color=colour, alpha=0.08, lw=0)
    ax.plot(sigma, depth, color=CURVE_COLOUR, lw=0.8)
    bottom = float(np.interp(shot.minimum_deg, sigma, depth))
    ax.plot([shot.minimum_deg], [bottom], 'o', color=OK_COLOUR if shot.holds_minimum else FAIL_COLOUR, ms=3.5, zorder=4)
    for top in shot.tops_deg:  # red where the swing crosses it
        inside = shot.swing_lo_deg < top < shot.swing_hi_deg
        ax.plot([top], [1.0], '^', color=FAIL_COLOUR if inside else TICK_COLOUR, ms=4, zorder=4, clip_on=False)
    ax.plot([shot.swing_lo_deg, shot.swing_hi_deg], [BAR_Y, BAR_Y], color=colour, lw=2.2, solid_capstyle='butt')
    for end in (shot.swing_lo_deg, shot.swing_hi_deg):
        ax.plot([end, end], [BAR_Y - 0.12, BAR_Y + 0.12], color=colour, lw=0.9)
    ax.set_xlim(float(sigma[0]), float(sigma[-1]))
    ax.set_ylim(BAR_Y - 0.25, 1.25)
    ax.set_yticks([])
    span = float(sigma[-1] - sigma[0])
    step = 90 if span <= 540 else 180 if span <= 1080 else 360
    ticks = np.arange(np.ceil(sigma[0] / step) * step, sigma[-1] + 1e-9, step)
    ax.set_xticks(ticks)
    ax.set_xticklabels([_wrapped(t) for t in ticks])  # the unwrapped axis labeled in [0°, 360°)
    ax.tick_params(axis='x', labelsize=PANEL_PT - 1, length=2, pad=1, colors=TICK_COLOUR)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(TICK_COLOUR)
    ax.spines['bottom'].set_linewidth(0.5)
    mark = '✓' if shot.in_well else '✗'
    # two lines: the panels are ~1.7 in wide in the 5.55-in sub-column, a verdict does not fit beside the time
    ax.set_title(
        f'{mark} t {_years(shot.time_yr)}\n{shot.verdict()}', fontsize=PANEL_PT, color=colour, pad=2, family='DejaVu Sans', linespacing=1.1
    )


def _degrees(value: float) -> str:
    """Degrees with the precision the miss needs: 0.012° stays 0.012°, 302.31° prints 302°."""
    if abs(value) < 1:
        return f'{value:.2g}°'
    return f'{value:.0f}°'


def _wrapped(value: float) -> str:
    """An angle as the figures label it, in [0°, 360°) (the author, 2026-10-23)."""
    return f'{value % 360:.0f}°'


def _years(value: float) -> str:
    return f'{value / 1e3:.1f} kyr' if abs(value) >= 1e3 else f'{value:.0f} yr'


def _source_run(analysis):
    """The run F read (`strength._decisive_run`): the one whose span is the snapshots' window."""
    s = analysis.strength
    for run in getattr(analysis.geometry, 'runs', ()) or ():
        if run.t_start_yr == s.snap_t0_yr and run.t_end_yr == s.snap_t1_yr:
            return run
    return None


def _near(angle_rad: float, middle_rad: float) -> float:
    return angle_rad + TWO_PI * np.round((middle_rad - angle_rad) / TWO_PI)


def _snapshot(series, time_yr, body, phase, ellipse, episode, rule, frame=None) -> Optional[WellSnapshot]:
    spec = series.resonance
    k, k_p = spec.body_coefficient, spec.planet_coefficients[0]
    lo, hi = strength_module.observed_swing(episode, time_yr, frame)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None  # no half-cycle: F counts it without a test, there is nothing to draw
    seed = strength_module.observed_centre(episode, time_yr, frame)
    result = averaging.centre_curvature(body, ellipse, k, k_p, phase, seed, rule)
    if not result.measured:
        return None
    middle = (lo + hi) / 2
    minimum, top = _near(result.centre_rad, middle), _near(result.global_max_rad, middle)
    holds = bool(lo <= minimum <= hi)
    crosses = bool(lo < top < hi)
    # the drawn range: the swing and one turn about the minimum
    margin = np.radians(DRAW_MARGIN_DEG)
    start, end = min(lo, minimum - np.pi) - margin, max(hi, minimum + np.pi) + margin
    line = averaging.LineAverage(body, ellipse, k, k_p, phase, result.nodes_per_turn)
    nodes = line.nodes_per_turn
    turn = np.arange(PROFILE_POINTS) * TWO_PI / PROFILE_POINTS
    values, _, _ = line.evaluate(np.round(turn * nodes / TWO_PI).astype(np.int64))
    values = np.where(np.isfinite(values), values, np.nanmax(values[np.isfinite(values)]))
    span = float(np.max(values) - np.min(values))
    depth = (values - np.min(values)) / span if span > 0 else np.zeros_like(values)
    first, last = int(np.floor(start / TWO_PI * PROFILE_POINTS)), int(np.ceil(end / TWO_PI * PROFILE_POINTS))
    index = np.arange(first, last + 1)
    sigma = index * TWO_PI / PROFILE_POINTS
    tops = [top + TWO_PI * j for j in range(-3, 4) if start <= top + TWO_PI * j <= end]
    return WellSnapshot(
        float(time_yr),
        tuple(float(x) for x in np.degrees(sigma)),
        tuple(float(x) for x in depth[np.mod(index, PROFILE_POINTS)]),
        float(np.degrees(minimum)),
        tuple(float(np.degrees(t)) for t in tops),
        float(np.degrees(lo)),
        float(np.degrees(hi)),
        holds,
        crosses,
    )


def well_diagram(analysis, series, settings) -> Optional[WellDiagram]:
    """F's well test at each evaluation, or None when there is nothing to explain or it cannot be rebuilt exactly:
    not the direct averaging (the harmonic and the e^q scale have no well test), every evaluation in the well (the
    text says so), the planet's phase scanned (several evaluations per snapshot: the text only), no prep, episode or
    planet, or a count that differs from F's."""
    s = getattr(analysis, 'strength', None)
    if s is None or str(s.method) != strength_module.METHOD_DIRECT or str(s.planet_elements) != strength_module.PLANET_SAVED:
        return None
    if not 0 < int(s.n_evaluations) or int(s.n_consistent) >= int(s.n_evaluations):
        return None
    if analysis.prep is None or series is None:
        return None
    episode = _source_run(analysis)
    if episode is None:
        return None
    _, _, _, evaluations = strength_module._evaluations(series, analysis.context, episode, analysis.prep.cutoff.cutoff_yr, settings)
    if evaluations is None or len(evaluations) != int(s.n_evaluations):
        return None
    rule = strength_module.quadrature(settings)
    frame = strength_module.well_frame(episode, analysis.prep.t_yr, analysis.prep.angle_f)  # F's frame (psi episodes)
    shots = []
    for time_yr, body, phase, ellipse in evaluations:
        shot = _snapshot(series, time_yr, body, phase, ellipse, episode, rule, frame)
        if shot is None:
            return None
        shots.append(shot)
    if sum(shot.in_well for shot in shots) != int(s.n_consistent):
        return None  # never draw a reading F did not make
    return WellDiagram(tuple(shots), int(s.n_consistent))
