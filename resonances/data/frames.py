"""The frame of the osculating elements the angles are built from (ELEMENTS_FRAME; docs/physics/signal.md, section
"The frame of the elements").

- 'heliocentric': every orbit about the Sun, mu = G (M_sun + m) (the package before 1.1; `sim.orbits(primary=Sun)`).
- 'jacobi' (default): the hierarchical (Jacobi) frame. A body's orbit is taken about the centre of mass of the Sun and
  the massive bodies interior to it, with mu = G (that mass + m). Interior = a smaller heliocentric a at the start of
  the run, fixed for the whole run (a frame that changes during a run would put jumps into the elements). A body
  that shares a planet's orbit (|a/a_P - 1| < ELEMENTS_COORBITAL_HILL_FACTOR (m_P / 3 M_sun)^(1/3), the planet's
  co-orbital zone) is not outside that planet: it gets the planet's own primary. The Moon (SOLAR_SYSTEM_MOON) goes
  with the Earth. A body on an unbound orbit (a <= 0) is outside everything (barycentric).

The planets get the same rule, so for Mercury..Pluto it is REBOUND's index-order Jacobi frame: Neptune about the
Sun..Uranus barycentre. For a main-belt asteroid, a Hilda or a Jupiter Trojan the primary is the Sun plus Mercury..Mars
(the heliocentric elements to ~1e-6); for a TNO it is the barycentre of the whole system, where the Sun's reflex
about the barycentre (Jupiter, Saturn: 11.9 and 29.5 yr) and the wave at the body's own period (mu without the
planets' mass) leave the elements (Gladman & Volk 2021, ARA&A 59, 203, sec. 2).

The catalogues' elements stay heliocentric (bodies are added with primary=Sun); only the output is read in the frame.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import rebound

HELIOCENTRIC = 'heliocentric'
JACOBI = 'jacobi'
ELEMENTS_FRAMES = (HELIOCENTRIC, JACOBI)


def check_frame(frame: str) -> str:
    """The frame name, or ValueError."""
    if frame not in ELEMENTS_FRAMES:
        raise ValueError(f"elements_frame is one of {', '.join(ELEMENTS_FRAMES)}, got {frame!r}")
    return frame


def coorbital_zone(mass_ratio: float, hill_factor: float) -> float:
    """Half-width of a planet's co-orbital zone in |a / a_P - 1|: hill_factor Hill radii, (m_P / 3 M_sun)^(1/3) each."""
    return hill_factor * (max(mass_ratio, 0.0) / 3.0) ** (1.0 / 3.0)


def interior_members(
    a_body: float,
    a_massive: Sequence[float],
    mass_ratio: Sequence[float],
    hill_factor: float,
    own: Optional[int] = None,
    follows: Optional[Dict[int, int]] = None,
) -> Tuple[int, ...]:
    """Indices of the massive bodies interior to an orbit of heliocentric semi-major axis `a_body` (index 0, the Sun,
    always). `a_massive[j]`, `mass_ratio[j]` = m_j / M_sun for j >= 1 (entry 0 is ignored). `own`: the body's own index
    when it is massive (never its own primary). `follows` {j: k}: j counts exactly when k does (the Moon follows the
    Earth). A planet whose co-orbital zone holds a_body is not interior."""
    follows = follows or {}
    unbound = not np.isfinite(a_body) or a_body <= 0
    members = [0]
    for j in range(1, len(a_massive)):
        if j == own or j in follows:
            continue
        if unbound:
            members.append(j)
            continue
        a_j = a_massive[j]
        if a_j < a_body and abs(a_body / a_j - 1.0) >= coorbital_zone(mass_ratio[j], hill_factor):
            members.append(j)
    for j, k in follows.items():
        if k in members and j != own:
            members.append(j)
    return tuple(sorted(members))


def primary_mass_ratio(
    frame: str, a_body_au: float, planets_axis: Mapping[str, float], planets_mass: Mapping[str, float], hill_factor: float
) -> float:
    """The mass of the primary of a body's orbit over M_sun in `frame` (item 7, v1.1.0 2026-11-27): 1 heliocentric; in
    the Jacobi frame 1 + the mass ratios of the planets interior to the body (`interior_members` on the heliocentric
    `a_body_au` at the start, the planets' `planets_axis`, co-orbital zone `hill_factor`), so that the analysis converts
    a <-> n with mu = G M_sun x this. The body's own mass is neglected (a test particle)."""
    if check_frame(frame) == HELIOCENTRIC or not np.isfinite(a_body_au):
        return 1.0
    names = list(planets_axis)
    a = [np.nan] + [float(planets_axis[name]) for name in names]
    ratio = [1.0] + [float(planets_mass.get(name, 0.0)) for name in names]
    members = interior_members(float(a_body_au), a, ratio, hill_factor)
    return float(1.0 + sum(ratio[j] for j in members if j > 0))


class ElementsFrame:
    """Reads the orbits of a REBOUND simulation in the run's frame.

    Built once at the start of the run (the interior sets are frozen then); `orbits()` at every output returns the
    list of `sim.orbits()`'s layout (entry i - 1 is particle i). `n_massive` massive particles come first (the Sun at
    0); `moon` is the Moon's particle index and `earth` the Earth's when the Moon is a separate body.
    """

    def __init__(
        self, sim, n_massive: int, frame: str = JACOBI, hill_factor: float = 3.0, moon: Optional[int] = None, earth: Optional[int] = None
    ):
        self.sim = sim
        self.frame = check_frame(frame)
        self.n_massive = int(n_massive)
        self.primaries: List[Tuple[int, ...]] = []
        if self.frame == HELIOCENTRIC:
            return
        ps = sim.particles
        sun = ps[0]
        a = [np.nan] + [ps[j].orbit(primary=sun).a for j in range(1, self.n_massive)]
        ratio = [1.0] + [ps[j].m / sun.m for j in range(1, self.n_massive)]
        follows = {moon: earth} if moon is not None and earth is not None else {}
        if follows:
            a[moon] = a[earth]
        for i in range(1, sim.N):
            if i < self.n_massive:
                if i in follows:  # the Moon: the Earth's primary
                    members = interior_members(a[follows[i]], a, ratio, 0.0, own=follows[i], follows=follows)
                    members = tuple(m for m in members if m != i)
                else:
                    members = interior_members(a[i], a, ratio, 0.0, own=i, follows=follows)
            else:
                orbit = ps[i].orbit(primary=sun)
                a_i = orbit.a if orbit.e < 1 else np.inf
                members = interior_members(a_i, a, ratio, hill_factor, follows=follows)
            self.primaries.append(members)
        self._distinct = sorted(set(self.primaries))

    def primary_names(self, names: Sequence[str]) -> List[Tuple[str, ...]]:
        """The primaries as particle names (`names` in particle order), for logs and tests."""
        return [tuple(names[j] for j in members) for members in self.primaries]

    def orbits(self) -> list:
        """The osculating orbits of every particle but the Sun, in particle order."""
        sim = self.sim
        ps = sim.particles
        if self.frame == HELIOCENTRIC:
            return sim.orbits(primary=ps[0])
        n = self.n_massive
        state = np.empty((n, 7))
        for j in range(n):
            p = ps[j]
            state[j] = (p.m, p.x, p.y, p.z, p.vx, p.vy, p.vz)
        centres = {}
        for members in self._distinct:
            rows = state[list(members)]
            mass = rows[:, 0].sum()
            x, y, z, vx, vy, vz = (rows[:, 0] @ rows[:, 1:]) / mass
            centres[members] = rebound.Particle(m=mass, x=x, y=y, z=z, vx=vx, vy=vy, vz=vz)
        return [ps[i].orbit(primary=centres[members], G=sim.G) for i, members in enumerate(self.primaries, start=1)]


def engine_frame(engine, sim=None) -> ElementsFrame:
    """The frame of an `IntegrationEngine`'s run (its config's ELEMENTS_FRAME), on `sim` (default engine.sim)."""
    from resonances.data.const import MOON

    sim = engine.sim if sim is None else sim
    config = engine.config
    massive = list(engine.massive_bodies)
    moon = massive.index(MOON) if MOON in massive else None
    earth = massive.index('Earth') if moon is not None and 'Earth' in massive else None
    return ElementsFrame(
        sim,
        len(massive),
        frame=config.elements_frame,
        hill_factor=float(config.elements_coorbital_hill_factor),
        moon=moon,
        earth=earth,
    )
