"""The potential well of a two-body angle along the record: its moving centre c(t) and the libration period in it.

A two-body angle librates about the minimum of the averaged disturbing function <D>(sigma) of its planet
(`averaged_potential`, direct + indirect part, no expansion), and that minimum moves when the slow elements of the
body and the planet change (e, i, omega, varpi_P). When the well changes much more slowly than one libration (the
adiabatic condition: Wisdom 1985, pp. 274, 279; Saillenfest et al. 2016, eq. 39) the angle librates about a slowly
moving centre (Gallardo 2006, sect. 3, p. 30: "the libration centers evolve as omega evolves"; Pons & Gallardo 2022,
sect. 2.2.3). 2013 AS27 31E-36+0+5 follows the minimum of Earth's well 56 deg over 20 kyr with an RMS of 1.4 deg; the
Mars resonances 27011 4M-7, 65366 6M-11, 82831 13M-24 follow it 160-330 deg.

Two measurements, both from the same well:

- the track (`WellAlongRecord.__call__`, the `geometry.WellModel` of a run): nodes every max(P_c, span /
  mmr_centre_track_nodes) years, the body's and the planet's elements averaged over P_c about each node (as the
  strength check, `strength.direct_theory`), the minimum reached by steepest descent from the observed full-cycle
  centre of the run's middle cycle at the nearest node, then node by node forward and backward from the previous
  node's centre (`averaged_potential.local_minimum`), on sigma's unwrapped branch. A node without a minimum of positive
  curvature ends the track (no_well), and so do a quadrature that does not converge (quadrature_not_converged, as in
  the strength check) and the body within mmr_strength_min_distance_hill Hill radii of the planet along the average at
  the centre (close_approach: an encounter is outside the averaged problem). Whether the observed centres follow the
  track is the geometry's test (`geometry.well_track_valid`); a descent that slid into another well when the first
  one vanished leaves the swings of the run, and the band test in psi requires the bottom inside every cycle's band
  (`geometry.bands_hold_bottom`);
- the libration period of each full cycle in the full well (`full_well_periods`): the orbit through each of the
  cycle's first two turning points in V = 3 k^2 mu_P n^2 a <D>(sigma) at the cycle's middle time (absolute scale,
  nothing fitted; `averaged_potential.periods_from_turning_points`), moved into that well's frame with the cycle's
  net advance as the well's rate (kinetic energy c_dot^2 / 2 at a TP of sigma), the mean of the two. R0's period law reads it in place
  of the fitted pendulum where it exists (`zone.analyse_separatrix`): a flat-bottomed well is no cosine (2003 UG22
  10E-17+0+7, 20 kyr: T_obs / T_pred 0.77 in the fitted pendulum, 1.03 in the full well). It is first order in the
  planet's mass: 2013 AS27 31:36 runs 2-8 % faster than it, a deficit that grows in proportion to m_E (W17 Q8).

Neither exists for a three-body angle (this implementation has no directly averaged three-body potential: the term is
second order in the masses, Nesvorny & Morbidelli 1998, §3; only the scale mu_i mu_j e^q is used), without
the planet's saved elements (its phase is unknown) or its mass. The period is not used for a 1:1 angle, which has its
own energy integral (`coorbital.potential_check`); the track is (the descent works on any two-body line).

Pure arrays: no Body/Simulation imports.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from resonances.resonance.analysis import geometry as geometry_module
from resonances.resonance.analysis.geometry import MovingWell
from resonances.resonance.analysis.mmr import averaged_potential as averaging
from resonances.resonance.analysis.mmr import multiplet
from resonances.resonance.analysis.mmr import strength as strength_module
from resonances.resonance.analysis.mmr.context import gm_primary as context_gm
from resonances.resonance.analysis.mmr.models import Context, MMRSeries, ResonanceKind
from resonances.resonance.analysis.residence import LoopTheory, RecordWell
from resonances.resonance.analysis.settings import AnalysisSettings

NAN = float('nan')
TWO_PI = 2 * np.pi

# why there is no track (geometry.MovingWell.status; WELL_OK when there is one)
WELL_OK = geometry_module.WELL_OK
THREE_BODY = 'three_body'
PLANET_NOT_SAVED = 'planet_not_saved'
NO_PLANET_MASS = 'no_planet_mass'
NO_WELL = 'no_well'
NOT_CONVERGED = 'quadrature_not_converged'
CLOSE_APPROACH = 'close_approach'


def availability(series: MMRSeries, context: Context) -> str:
    """WELL_OK when the well can be computed: a two-body angle (prograde, retrograde or 1:1) whose planet's elements are
    saved and whose mass is known; else the reason."""
    spec = series.resonance
    if spec is None or spec.kind == ResonanceKind.THREE_BODY or len(spec.planet_coefficients) != 1:
        return THREE_BODY
    planet = (series.planets or {}).get(spec.planets[0])
    if planet is None or any(getattr(planet, name, None) is None for name in ('a', 'e', 'inc', 'Omega', 'varpi')):
        return PLANET_NOT_SAVED
    mass = context.planet_mass.get(spec.planets[0], NAN)
    if not (np.isfinite(mass) and mass > 0):
        return NO_PLANET_MASS
    return WELL_OK


class WellAlongRecord:
    """The well of a two-body angle along its record (module docstring): a `geometry.WellModel` (called with a run's
    turning points it returns the track of the run) and the full-well periods of R0. Node results are cached: the
    pieces of one run (`geometry._find_episodes`) and the regimes between jumps reuse them."""

    def __init__(self, series: MMRSeries, context: Context, settings: AnalysisSettings, element_window_yr: float):
        self.series, self.settings = series, settings
        self.reason = availability(series, context)
        if self.reason != WELL_OK:
            return
        spec = series.resonance
        self.spec, self.name = spec, spec.planets[0]
        self.mu = float(context.planet_mass[self.name])
        self.t = np.asarray(series.t_yr, dtype=float)
        step = float(np.median(np.diff(self.t)))
        self.width = float(element_window_yr) if np.isfinite(element_window_yr) and element_window_yr > step else step
        span = float(self.t[-1] - self.t[0])
        self.node_step = max(self.width, span / settings.mmr_centre_track_nodes)
        self.nodes = self.t[0] + self.node_step * np.arange(int(np.floor(span / self.node_step)) + 1)
        self.rule = strength_module.quadrature(settings)
        self._elements: Dict[float, Tuple[averaging.Ellipse, averaging.Ellipse, float]] = {}
        self._minima: Dict[Tuple[int, int], Tuple[float, float]] = {}

    @property
    def available(self) -> bool:
        return self.reason == WELL_OK

    # --- elements and lines -------------------------------------------------------------------------------------

    def elements(self, time_yr: float) -> Tuple[averaging.Ellipse, averaging.Ellipse, float]:
        """(body, planet, phase) averaged over P_c about `time_yr` (`strength.body_ellipse`, `strength.saved_planet`)."""
        key = float(time_yr)
        if key not in self._elements:
            part = strength_module._window(self.t, key, self.width)
            body, body_phase = strength_module.body_ellipse(self.series, part)
            planet, varpi_p, node_p = strength_module.saved_planet(self.series, self.name, part)
            self._elements[key] = (body, planet, body_phase + strength_module.planet_phase(self.spec, varpi_p, node_p))
        return self._elements[key]

    def line(self, time_yr: float, nodes_per_turn: int) -> averaging.LineAverage:
        body, planet, phase = self.elements(time_yr)
        return averaging.LineAverage(body, planet, self.spec.body_coefficient, self.spec.planet_coefficients[0], phase, nodes_per_turn)

    def hill_au(self, planet: averaging.Ellipse) -> float:
        return strength_module.hill_radius(planet.a, self.mu)

    # --- the track ---------------------------------------------------------------------------------------------

    def _minimum(self, node: int, start_rad: float) -> Tuple[float, float, str]:
        """(centre on the branch of `start_rad` [rad], closest approach [Hill radii], status) at a node: the descent of
        `averaged_potential.local_minimum`, L doubled up to mmr_strength_max_nodes_per_turn until the curvature with
        L / 2 agrees (the strength check's convergence: where the orbits nearly meet the quadrature distorts the well);
        centre nan with NO_WELL or NOT_CONVERGED."""
        key = (node, int(round(start_rad * self.rule.nodes_per_turn / TWO_PI)))
        if key not in self._minima:
            time = float(self.nodes[node])
            nodes = int(self.rule.nodes_per_turn)
            while True:
                result = averaging.local_minimum(self.line(time, nodes), start_rad, self.rule)
                if not result.measured or averaging.converged(result, self.rule.tolerance) or 2 * nodes > self.rule.max_nodes_per_turn:
                    break
                nodes *= 2
            planet = self.elements(time)[1]
            status = WELL_OK
            if not result.measured:
                status = NO_WELL
            elif not averaging.converged(result, self.rule.tolerance):
                status = NOT_CONVERGED
            centre = start_rad + float(geometry_module.wrap_pi(result.centre_rad - start_rad)) if status == WELL_OK else NAN
            self._minima[key] = (centre, result.min_distance_au / self.hill_au(planet), status)
        return self._minima[key]

    def __call__(self, times: np.ndarray, values: np.ndarray) -> MovingWell:
        """The track of the run with turning points (`times`, `values`): nodes from the one before its first TP to the
        one after its last, started at the node nearest the cycle closest to the run's middle (module docstring)."""
        if not self.available:
            return MovingWell(self.reason)
        times, values = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
        cycle_times, cycle_mids, _ = geometry_module.cycle_centres(times, values)
        if not len(cycle_mids):
            return MovingWell(NO_WELL)
        first = max(0, int(np.searchsorted(self.nodes, times[0], 'right')) - 1)
        last = min(len(self.nodes) - 1, int(np.searchsorted(self.nodes, times[-1], 'left')))
        middle = int(np.argmin(np.abs(cycle_times - (times[0] + times[-1]) / 2)))
        start = int(np.clip(np.argmin(np.abs(self.nodes - cycle_times[middle])), first, last))
        centres: Dict[int, float] = {}
        closest = np.inf
        centre, distance, status = self._minimum(start, float(cycle_mids[middle]))
        if status != WELL_OK:
            return MovingWell(status)
        centres[start], closest = centre, distance
        for direction in (1, -1):
            node = start + direction
            while first <= node <= last:
                centre, distance, status = self._minimum(node, centres[node - direction])
                if status != WELL_OK:
                    return MovingWell(status)
                centres[node], closest = centre, min(closest, distance)
                node += direction
        if closest < self.settings.mmr_strength_min_distance_hill:
            return MovingWell(CLOSE_APPROACH)
        order = sorted(centres)
        return MovingWell(WELL_OK, self.nodes[order], np.array([centres[k] for k in order]))

    # --- the whole record: residences in the moving well (P3, `analysis.residence`) -------------------------------

    def profile(self, time_yr: float):
        """(sigma grid [rad], V = scale <D> with L and with L / 2 nodes per turn [rad^2/yr^2], closest approach [Hill
        radii]) at `time_yr`: the coarse grid of mmr_strength_sigma_grid points over one turn, one attempt at
        mmr_strength_nodes_per_turn (the track needs the shape of the well, the twin says where it is not converged);
        cached per time."""
        key = ('profile', float(time_yr))
        if key not in self._elements:
            nodes = int(self.rule.nodes_per_turn)
            line = self.line(float(time_yr), nodes)
            coarse = np.unique(np.round(np.arange(self.rule.sigma_grid) * nodes / self.rule.sigma_grid).astype(np.int64))
            full, half, closest = line.evaluate(coarse)
            body, planet, _ = self.elements(float(time_yr))
            scale = self.scale(body)
            self._elements[key] = (line.sigma(coarse), scale * full, scale * half, float(np.min(closest)) / self.hill_au(planet))
        return self._elements[key]

    def record_track(self, t0_yr: float, t1_yr: float, t_yr: np.ndarray, angle_f: np.ndarray):
        """The moving well over [t0, t1] (`residence.RecordWell`): at every node of the record from the one before t0 to
        the one after t1 the profile's minima and maxima (`_extrema`); the tracked minimum starts at the minimum nearest
        sigma_f at the first node and continues node by node into the minimum whose basin (between its neighbouring
        maxima) holds the previous centre; when none does, or the number of minima changes and the old basin is gone
        (a minimum merged with a saddle), the branch ends there: the node is invalid and the track restarts at the
        minimum nearest sigma_f (Codex P3: never descend silently into another well). The outer barrier is the global
        maximum placed in (c, c + 2 pi). A node is valid with a well, the curvature at its minimum from L and L / 2
        agreeing within mmr_strength_quadrature_tol and the body farther than mmr_strength_min_distance_hill Hill radii
        from the planet along the average. None without a well model or nodes."""
        if not self.available:
            return None
        first = max(0, int(np.searchsorted(self.nodes, t0_yr, 'right')) - 1)
        last = min(len(self.nodes) - 1, int(np.searchsorted(self.nodes, t1_yr, 'left')))
        if last - first < 1:
            return None
        t, sigma_f = np.asarray(t_yr, dtype=float), np.asarray(angle_f, dtype=float)
        finite = np.isfinite(sigma_f)
        if np.count_nonzero(finite) < 2:
            return None
        times, centres, barriers, omegas, valid, minima = [], [], [], [], [], []
        previous = NAN
        observed_at = np.interp(self.nodes[first : last + 1], t[finite], sigma_f[finite])  # sigma_f at the nodes
        for node in range(first, last + 1):
            time = float(self.nodes[node])
            sigma, full, half, closest = self.profile(time)
            observed = float(observed_at[node - first])
            lows, highs = _extrema(sigma, full), _extrema(sigma, -full)
            ok = len(lows) > 0 and len(highs) > 0 and np.all(np.isfinite(full)) and closest >= self.settings.mmr_strength_min_distance_hill
            if not ok:
                for column, value in ((times, time), (centres, NAN), (barriers, NAN), (omegas, NAN), (valid, False), (minima, len(lows))):
                    column.append(value)
                previous = NAN
                continue
            chosen = _basin_of(lows, highs, previous) if np.isfinite(previous) else None
            restart = chosen is None  # no basin holds the previous centre: the branch ends (a minimum met a saddle)
            if chosen is None:
                chosen = min(lows, key=lambda x: abs(float(geometry_module.wrap_pi(x[0] - observed))))
                reference = observed
            else:
                reference = previous
            centre = reference + float(geometry_module.wrap_pi(chosen[0] - reference))
            twin = _curvature_at(sigma, half, chosen[0])
            converged = np.isfinite(twin) and abs(twin - chosen[2]) <= self.rule.tolerance * abs(chosen[2])
            top = max(highs, key=lambda x: -x[1])  # the global maximum of V (the extrema of -V: the lowest -V)
            times.append(time)
            centres.append(centre)
            barriers.append(centre + float(np.mod(top[0] - centre, TWO_PI)))
            omegas.append(float(np.sqrt(chosen[2])) if chosen[2] > 0 else NAN)
            valid.append(bool(converged and chosen[2] > 0 and not (restart and np.isfinite(previous))))
            minima.append(len(lows))
            previous = centre
        centres_a, barriers_a = np.asarray(centres, dtype=float), np.asarray(barriers, dtype=float)
        good = np.isfinite(centres_a)
        if np.count_nonzero(good) < 2:
            return None
        times_a = np.asarray(times, dtype=float)
        # an invalid node keeps the neighbours' interpolation (it is marked invalid; the crossings there are merged)
        centres_a = np.interp(times_a, times_a[good], centres_a[good])
        barriers_a = np.interp(times_a, times_a[good], barriers_a[good])
        omega = np.asarray(omegas, dtype=float)
        return RecordWell(times_a, centres_a, barriers_a, omega, np.asarray(valid, dtype=bool), np.asarray(minima, dtype=int))

    def loop(self, t0_yr: float, t1_yr: float, starts_rad):
        """`residence.LoopTheory` of a cycle over [t0, t1]: at its middle time the orbits through `starts_rad` (at rest,
        psi's turning points moved onto the well) in V = scale <D> (`averaged_potential.orbit_in_profile` on the tiled
        coarse profile, its twin from L / 2 within mmr_strength_quadrature_tol), the period their mean and the largest
        |sigma_dot| on the loop sqrt(2 (E - min V)) between its turning points (the profile of the node nearest the middle:
        nodes are at most one element window apart); nan where not measured or within
        mmr_strength_min_distance_hill Hill radii. The overlap S of the two strongest planar members (`member_overlap`)."""
        if not self.available:
            return LoopTheory()
        middle = (float(t0_yr) + float(t1_yr)) / 2
        node = float(self.nodes[int(np.argmin(np.abs(self.nodes - middle)))])  # the node nearest the middle (its profile)
        sigma, full, half, closest = self.profile(node)
        overlap = self.member_overlap(t0_yr, t1_yr)
        if not (np.all(np.isfinite(full)) and np.all(np.isfinite(half))) or closest < self.settings.mmr_strength_min_distance_hill:
            return LoopTheory(overlap=overlap)
        grid = np.concatenate([sigma - TWO_PI, sigma, sigma + TWO_PI])
        values, twins = np.tile(full, 3), np.tile(half, 3)
        periods, rates = [], []
        for start in starts_rad:
            inside = float(sigma[0] + np.mod(float(start) - sigma[0], TWO_PI))
            period, lower, upper = averaging.orbit_in_profile(grid, values, inside)
            twin, _, _ = averaging.orbit_in_profile(grid, twins, inside)
            if not (np.isfinite(period) and np.isfinite(twin) and abs(period - twin) <= self.rule.tolerance * period):
                return LoopTheory(overlap=overlap)
            fine = np.linspace(lower, upper, 64)
            energy = float(np.interp(inside, grid, values))
            bottom = float(np.min(np.interp(fine, grid, values)))
            periods.append(period)
            rates.append(float(np.sqrt(max(2 * (energy - bottom), 0.0))))
        return LoopTheory(float(np.mean(periods)), float(np.max(rates)), overlap)

    def member_overlap(self, t0_yr: float, t1_yr: float) -> float:
        """S = (w_p + w_q) / (|j_p - j_q| x delta a) of the two strongest planar members of the multiplet over [t0, t1]
        (`multiplet.cached_coefficients` at the elements of its middle, half-widths a sqrt(16 mu_eff / 3), the spacing
        `multiplet.member_spacing_au` from the mean rates of varpi and varpi_P there; Morbidelli 2002 ch. 9; Codex P3
        review: S = 2 (w0_p + w0_q) / (|p - q| |beta_dot|) for cosine pendula); nan for one member, no theory or no rate."""
        spec = self.spec
        if spec.kind != ResonanceKind.TWO_BODY:
            return NAN
        js = multiplet.planar_members(spec.planet_coefficients[0], spec.body_coefficient)
        if len(js) < 2:
            return NAN
        middle = (float(t0_yr) + float(t1_yr)) / 2
        body, planet, _ = self.elements(middle)
        try:
            coefficients, _ = multiplet.cached_coefficients(
                spec.key, spec.planet_coefficients[0], spec.body_coefficient, body.a, planet.a, body.orbit.e, planet.orbit.e, self.mu, js
            )
        except (ValueError, FloatingPointError):
            return NAN
        span = (self.t >= t0_yr) & (self.t <= t1_yr)
        saved = self.series.planets.get(self.name)
        if np.count_nonzero(span) < 3 or saved is None:
            return NAN
        rate = float(np.polyfit(self.t[span], np.unwrap(np.asarray(self.series.varpi, dtype=float)[span]), 1)[0])
        planet_rate = float(np.polyfit(self.t[span], np.unwrap(np.asarray(saved.varpi, dtype=float)[span]), 1)[0])
        spacing = multiplet.member_spacing_au(body.a, rate, planet_rate, spec.body_coefficient)
        order = np.argsort(-np.abs(coefficients))[:2]
        widths = body.a * np.sqrt(16 * multiplet.mu_eff(np.abs(coefficients[order]), body.a) / 3)
        separation = abs(int(js[order[0]]) - int(js[order[1]])) * spacing
        return float(np.sum(widths) / separation) if separation > 0 else NAN

    # --- the period in the full well ---------------------------------------------------------------------------

    def scale(self, body: averaging.Ellipse) -> float:
        """3 k^2 mu_P n^2 a [rad^2/yr^2 per au^-1]: V = scale x <D> is the potential of sigma_ddot = -dV/dsigma."""
        mean_motion_sq = context_gm() / body.a**3
        return float(3 * self.spec.body_coefficient**2 * self.mu * mean_motion_sq * body.a)

    def periods(self, time_yr: float, starts_rad: Sequence[float], kinetic: Optional[Sequence[float]] = None) -> np.ndarray:
        """The libration periods [yr] of the orbits through `starts_rad` (the TPs of one swing, moved to the frame of
        the well at `time_yr`) in the full well at `time_yr`, at rest there or with the kinetic energies `kinetic`
        [rad^2/yr^2] (`full_well_periods`); nan for all where the swing does not librate in the well that holds its middle
        (`averaged_potential.swing_in_well`, as the strength check: an observed libration beside the theory's well is no
        orbit of it), where one is not measured (a node on the planet, no convergence), and when the swings come
        within mmr_strength_min_distance_hill Hill radii of the planet."""
        body, planet, _ = self.elements(time_yr)
        result = averaging.periods_from_turning_points(
            lambda nodes: self.line(time_yr, nodes), starts_rad, self.scale(body), self.rule, kinetic
        )
        blank = np.full(len(starts_rad), NAN)
        if not result.in_well or result.reason not in (averaging.REASON_NONE, averaging.REASON_NO_CENTRE):
            return blank
        if result.closest_au / self.hill_au(planet) < self.settings.mmr_strength_min_distance_hill:
            return blank
        return result.periods


def _extrema(sigma: np.ndarray, values: np.ndarray) -> List[Tuple[float, float, float]]:
    """The local minima of `values` on the circular grid `sigma` (one turn, uniform): (position [rad], value,
    curvature) of the parabola through each discrete minimum and its two neighbours (pass -V for the maxima)."""
    n = len(values)
    if n < 3:
        return []
    step = TWO_PI / n
    left, right = np.roll(values, 1), np.roll(values, -1)
    out = []
    for i in np.flatnonzero((values < left) & (values <= right)):
        a, b, c = float(values[(i - 1) % n]), float(values[i]), float(values[(i + 1) % n])
        bend = a - 2 * b + c
        shift = 0.5 * (a - c) / bend if bend != 0 else 0.0
        out.append((float(sigma[i] + shift * step), b - 0.25 * (a - c) * shift, bend / step**2))
    return out


def _curvature_at(sigma: np.ndarray, values: np.ndarray, position: float) -> float:
    """The parabola curvature of `values` at the grid point nearest `position` (circular), nan for a short grid."""
    n = len(values)
    if n < 3:
        return NAN
    step = TWO_PI / n
    i = int(np.argmin(np.abs(geometry_module.wrap_pi(sigma - position))))
    return float((values[(i - 1) % n] - 2 * values[i] + values[(i + 1) % n]) / step**2)


def _basin_of(lows, highs, previous: float):
    """The minimum of `lows` whose basin, between its neighbouring maxima of `highs`, holds `previous`; None."""
    tops = sorted(float(np.mod(h[0], TWO_PI)) for h in highs)
    for low in lows:
        position = float(np.mod(low[0], TWO_PI))
        right = min(((top - position) % TWO_PI for top in tops), default=np.pi)
        left = min(((position - top) % TWO_PI for top in tops), default=np.pi)
        offset = float(geometry_module.wrap_pi(previous - low[0]))
        if -left < offset < right:
            return low
    return None


def turning_point_energy(well: WellAlongRecord, time_yr: float, value_rad: float, middle_rad: float) -> Tuple[float, float, float]:
    """(h, J/J_s, J_s) of one turning point in the averaged well at its own time, in the well whose basin holds
    `middle_rad` (the middle of its swing): h over that well's barrier (`averaged_potential.energy_in_well`), the action
    of the loop of its energy over that well's separatrix action, both on the profile itself
    (`averaged_potential.action_in_well`, W25), and that separatrix action J_s(t) [rad^2/yr] in absolute units,
    sqrt(scale) times the profile's (V = scale <D>, `WellAlongRecord.scale`): J/J_s(t) is in the units of that moment,
    J_s(t) carries the well's depth to the record's mean (`mean_separatrix_action`). <D> on the coarse sigma grid with L
    nodes per turn, L doubled up to mmr_strength_max_nodes_per_turn until h with L and with L / 2 agree within
    mmr_strength_quadrature_tol (in units of the well's depth), and so do the two J/J_s when either is finite and the
    two J_s (relative). (nan, nan, nan) when h does not converge or there is no well; J/J_s nan alone where it does not
    converge or the loop encloses another well; J_s nan alone where it does not converge."""
    rule = well.rule
    nodes = int(rule.nodes_per_turn)
    root = float(np.sqrt(well.scale(well.elements(time_yr)[0])))
    while True:
        line = well.line(time_yr, nodes)
        coarse = np.unique(np.round(np.arange(rule.sigma_grid) * nodes / rule.sigma_grid).astype(np.int64))
        full, half, _ = line.evaluate(coarse)
        sigma = line.sigma(coarse)
        h_full = averaging.energy_in_well(sigma, full, value_rad, middle_rad)
        h_half = averaging.energy_in_well(sigma, half, value_rad, middle_rad)
        if not (np.isfinite(h_full) and np.isfinite(h_half)):
            return NAN, NAN, NAN
        j_full = averaging.action_in_well(sigma, full, value_rad, middle_rad)
        j_half = averaging.action_in_well(sigma, half, value_rad, middle_rad)
        both_nan = np.isnan(j_full) and np.isnan(j_half)
        j_agree = both_nan or abs(j_full - j_half) <= rule.tolerance
        s_full = averaging.separatrix_action_in_well(sigma, full, middle_rad)
        s_half = averaging.separatrix_action_in_well(sigma, half, middle_rad)
        s_agree = _relative_agree(s_full, s_half, rule.tolerance)
        if abs(h_full - h_half) <= rule.tolerance and j_agree and s_agree:
            return h_full, j_full, root * s_full
        if 2 * nodes > rule.max_nodes_per_turn:
            h = h_full if abs(h_full - h_half) <= rule.tolerance else NAN
            return h, (j_full if np.isfinite(h) and j_agree else NAN), (root * s_full if np.isfinite(h) and s_agree else NAN)
        nodes *= 2


def _relative_agree(first: float, second: float, tolerance: float) -> bool:
    """Both finite and |first - second| <= tolerance x |first|."""
    return bool(np.isfinite(first) and np.isfinite(second) and abs(first - second) <= tolerance * abs(first))


def separatrix_action(well: WellAlongRecord, time_yr: float, middle_rad: float) -> float:
    """J_s(t) [rad^2/yr] of the well whose basin holds `middle_rad` in the averaged profile at `time_yr` (as
    `turning_point_energy`, L doubled until J_s with L and L / 2 agree within mmr_strength_quadrature_tol, relative);
    nan without a basin or convergence."""
    rule = well.rule
    nodes = int(rule.nodes_per_turn)
    root = float(np.sqrt(well.scale(well.elements(time_yr)[0])))
    while True:
        line = well.line(time_yr, nodes)
        coarse = np.unique(np.round(np.arange(rule.sigma_grid) * nodes / rule.sigma_grid).astype(np.int64))
        full, half, _ = line.evaluate(coarse)
        sigma = line.sigma(coarse)
        s_full = averaging.separatrix_action_in_well(sigma, full, middle_rad)
        s_half = averaging.separatrix_action_in_well(sigma, half, middle_rad)
        if _relative_agree(s_full, s_half, rule.tolerance):
            return root * s_full
        if not (np.isfinite(s_full) and np.isfinite(s_half)) or 2 * nodes > rule.max_nodes_per_turn:
            return NAN
        nodes *= 2


def mean_separatrix_action(
    well: Optional[WellAlongRecord],
    t_start_yr: float,
    t_end_yr: float,
    tp_times: np.ndarray,
    middles_rad: np.ndarray,
    settings: AnalysisSettings,
) -> float:
    """<J_s> [rad^2/yr]: the time mean of the averaged well's separatrix action over the record [t_start, t_end], the
    reference of the zone's J_lo = J0/<J_s> (`zone.build_zone`: <J_s> is J_s at the record's mean Omega, J_s ~ Omega).
    J_s(t) on mmr_separatrix_avgpot_tp_max even times (`separatrix_action`), each in the well whose basin holds the
    swing middle of the turning point nearest in time (`middles_rad`, at `tp_times`): the well the angle librates in,
    followed when it moves. nan when any of them is not measured (a failed profile, no well, a close approach): the
    record's mean is then unknown and the averaged route keeps the pendulum's classes. nan without a well or turning
    points."""
    times, middles = np.asarray(tp_times, dtype=float), np.asarray(middles_rad, dtype=float)
    if well is None or not well.available or not len(times) or not t_end_yr >= t_start_yr:
        return NAN
    grid = np.linspace(t_start_yr, t_end_yr, max(int(settings.mmr_separatrix_avgpot_tp_max), 2))
    values = []
    for time in grid:
        value = separatrix_action(well, float(time), float(middles[int(np.argmin(np.abs(times - time)))]))
        if not np.isfinite(value):
            return NAN
        values.append(value)
    return float(np.mean(values))


def turning_point_energies(
    well: Optional[WellAlongRecord], tp_times: np.ndarray, tp_values: np.ndarray, settings: AnalysisSettings, middles_rad: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(h, J/J_s, J_s) of every turning point in the averaged well at its own time (`turning_point_energy`, in the well
    that holds `middles_rad`, the middle of each one's swing), measured at no more than mmr_separatrix_avgpot_tp_max of
    them chosen evenly in order and interpolated linearly in time between two neighbouring evaluated points that are
    both finite (the well changes over many cycles: 2004 TK14 31M-34 deepens 100 times over 20 kyr), each quantity on
    its own. A point whose evaluation failed stays nan, and so do the points between it and its evaluated neighbours:
    nothing is bridged across a failed profile (a close approach, no well) or a loop around several wells. All nan
    without a well."""
    times, values = np.asarray(tp_times, dtype=float), np.asarray(tp_values, dtype=float)
    middles = np.asarray(middles_rad, dtype=float)
    outs = tuple(np.full(len(times), NAN) for _ in range(3))
    if well is None or not well.available or not len(times):
        return outs
    chosen = np.unique(np.round(np.linspace(0, len(times) - 1, min(len(times), settings.mmr_separatrix_avgpot_tp_max))).astype(int))
    measured = np.asarray(
        [turning_point_energy(well, float(times[i]), float(values[i]), float(middles[i])) for i in chosen], dtype=float
    ).reshape(-1, 3)
    for k, out in enumerate(outs):
        column = measured[:, k]
        out[chosen] = column
        for (i, j), (x_i, x_j) in zip(zip(chosen[:-1], chosen[1:]), zip(column[:-1], column[1:])):
            if j > i + 1 and np.isfinite(x_i) and np.isfinite(x_j):
                out[i + 1 : j] = np.interp(times[i + 1 : j], [times[i], times[j]], [x_i, x_j])
    return outs


def full_well_periods(
    well: Optional[WellAlongRecord],
    bounds: Sequence[Tuple[float, float, bool]],
    tp_times: np.ndarray,
    tp_values: np.ndarray,
) -> List[float]:
    """The predicted period [yr] of each cycle of `bounds` (start, end, rotation; the cycles of `zone.cycle_bounds`, a
    libration cycle from TP_i to TP_i+2) in the full well at its middle time t_m: the mean of the periods of the orbits
    through TP_i and TP_i+1 (the same orbit: 2003 UG22 10E-17, laws 0.959 and 0.960 from the upper and the lower one).
    The well moves: sigma = c(t) + psi, and at a TP of sigma psi_dot = -c_dot, not 0. Over a closed cycle psi returns,
    so the cycle's net advance (sigma(TP_i+2) - sigma(TP_i)) / (t_i+2 - t_i) is c_dot, measured on sigma itself (no
    track is needed, and it is 0 in a fixed well). Each TP is moved to the well at t_m, sigma - c_dot (t - t_m), and
    starts with the kinetic energy c_dot^2 / 2: in a well translating at a steady rate this is the exact orbit of psi
    (Codex W18: a pendulum of 3.1 rad translating by 0.08 rad per period gave a law of 0.77 started at rest). A swing
    whose far side passes a lower top of <D> is predicted as the orbit of its own energy (over that top, or in another
    well), whose period then disagrees; an energy above the top behind the start gives no period. nan for a turn (no
    turning point gives its energy), for a cycle whose TPs are not found, for a swing that does not librate in the
    theory's well (`WellAlongRecord.periods`), where a period is not measured, and for every cycle
    without a well (`well` None or not available)."""
    out = [NAN] * len(bounds)
    if well is None or not well.available:
        return out
    times, values = np.asarray(tp_times, dtype=float), np.asarray(tp_values, dtype=float)
    for k, (start, end, rotation) in enumerate(bounds):
        i = int(np.searchsorted(times, start))
        if rotation or i + 1 >= len(times) or times[i] != start:
            continue
        if i + 2 >= len(times):
            continue
        middle = (start + end) / 2
        rate = float((values[i + 2] - values[i]) / (times[i + 2] - times[i]))
        starts = [float(values[j] - rate * (times[j] - middle)) for j in (i, i + 1)]
        periods = well.periods(middle, starts, [rate**2 / 2] * 2)
        if np.all(np.isfinite(periods)):
            out[k] = float(np.mean(periods))
    return out


def build(series: MMRSeries, context: Context, settings: AnalysisSettings, element_window_yr: float) -> Optional[WellAlongRecord]:
    """The well of `series` (`WellAlongRecord`), None for a three-body angle or without the planet's elements or mass."""
    well = WellAlongRecord(series, context, settings, element_window_yr)
    return well if well.available else None
