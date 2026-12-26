"""Whether a REBOUND simulation is the solar system the package builds, read from the states, never from the names.

REBOUND 5 can restore particle names wrongly after a read (dev/pitfalls.md), so the engine and the MMR catalogue read
the planets by position (Sun, Mercury..Neptune, Pluto, then the Moon when it is a separate body) and check here that
each position holds that body: every heliocentric a within `AXIS_TOLERANCE` of its mean value (the caches of 1990-2027
are within 1 %; the bands do not overlap, Neptune and Pluto included) and every mass within a factor `MASS_FACTOR` of
its value (a massless or exchanged planet fails), the Moon at its distance from the Earth (`MOON_DISTANCE_AU`) with
its mass ratio, finite states.
"""

import math
from typing import Optional, Sequence

from resonances.data.const import PLANETS_AXIS, PLANETS_MASS

AXIS_TOLERANCE = 0.1  # relative; measured: at most 0.0094 over the 44 caches of 2026-12-25
MASS_FACTOR = 2.0  # measured: 1.00-1.012 (the Earth-Moon barycentre), Pluto 1.12 (Pluto-Charon)
MOON_DISTANCE_AU = (0.0015, 0.004)  # the Moon's orbit: 0.0024-0.0027 au from the Earth
MOON_MASS_RATIO = 0.0123  # Moon / Earth


def _state_problem(sim, names: Sequence[str]) -> Optional[str]:
    """Non-finite states or masses, a negative mass, or a Sun without mass."""
    for i in range(len(names)):
        p = sim.particles[i]
        if not all(math.isfinite(v) for v in (p.m, p.x, p.y, p.z, p.vx, p.vy, p.vz)) or p.m < 0:
            return f'particle {i} ({names[i]}) has a non-finite state or a negative mass'
    return None if sim.particles[0].m > 0 else 'particle 0 (Sun) has no mass'


def _body_problem(sim, names: Sequence[str], i: int) -> Optional[str]:
    """Whether particle i is the body `names[i]`: a planet by its heliocentric a, the Moon by mass and distance."""
    p, sun, name = sim.particles[i], sim.particles[0], names[i]
    if name == 'Moon':
        earth = sim.particles[names.index('Earth')]
        distance = math.dist(p.xyz, earth.xyz)
        ratio = p.m / earth.m if earth.m > 0 else math.inf
        if MOON_DISTANCE_AU[0] < distance < MOON_DISTANCE_AU[1] and _within_factor(ratio, MOON_MASS_RATIO):
            return None
        return f'particle {i} is not the Moon (m = {p.m:.3e}, {distance:.4f} au from the Earth)'
    try:
        a = p.orbit(primary=sun).a
    except ValueError as error:  # coincident with the Sun, ...
        return f'particle {i} ({name}): {error}'
    if abs(a / PLANETS_AXIS[name] - 1) > AXIS_TOLERANCE:
        return f'particle {i} has a = {a:.3f} au, not {name} ({PLANETS_AXIS[name]:.3f} au)'
    if not _within_factor(p.m / sun.m, PLANETS_MASS[name]):
        return f'particle {i} has m = {p.m / sun.m:.3e} solar masses, not {name} ({PLANETS_MASS[name]:.3e})'
    return None


def _within_factor(value: float, expected: float) -> bool:
    return expected / MASS_FACTOR <= value <= expected * MASS_FACTOR


def layout_problem(sim, names: Sequence[str]) -> Optional[str]:
    """None when particles 0.. of `sim` are `names` (the Sun, then keys of PLANETS_AXIS and 'Moon' in the order the
    caller expects), else what is wrong. `sim` may hold more particles than `names` (the catalogue reads the first nine
    of a Moon system); the caller compares the count when it must be equal."""
    if sim.N < len(names):
        return f'{sim.N} particles, {len(names)} expected'
    problem = _state_problem(sim, names)
    for i in range(1, len(names)):
        problem = problem or _body_problem(sim, names, i)
    return problem
