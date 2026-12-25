"""The frame of the output elements (resonances/data/frames.py, docs/physics/elements-frame.md).

The expectations are computed independently of the code under test: by hand (the interior sets, the reflex of the
Sun in a Sun + Jupiter system), from the definition of osculating elements (vis-viva about the barycentre), and from
REBOUND's own Jacobi coordinates (`sim.orbits()`), a separate implementation.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import rebound

from resonances.simulation import SimulationConfig
from resonances.data.frames import ElementsFrame, coorbital_zone, engine_frame, interior_members

M_J = 1.0e-3  # a Jupiter of 1e-3 solar masses at 5.2 au (G = 1, M_sun = 1)
A_J = 5.2
A_TNO = 43.0


def two_body_system():
    """Sun + Jupiter (circular) + a TNO on a circular orbit about the barycentre (mu = G M_tot) + an asteroid at 2.5 au
    on a circular heliocentric orbit; positions in the barycentric frame."""
    sim = rebound.Simulation()
    sim.add(m=1.0)
    sim.add(m=M_J, a=A_J, e=0.0)
    sim.move_to_com()
    sim.N_active = 2
    v = math.sqrt((1.0 + M_J) / A_TNO)
    sim.add(m=0.0, x=0.0, y=A_TNO, z=0.0, vx=-v, vy=0.0, vz=0.0)  # about the barycentre, which is at the origin
    sim.add(m=0.0, primary=sim.particles[0], a=2.5, e=0.0, f=1.0)
    sim.integrator = 'whfast'
    sim.dt = 0.05
    return sim


def test_coorbital_zone_is_hill_radii():
    # 3 Hill radii of a 1e-3 planet: 3 * (1e-3 / 3)^(1/3) = 3 * 0.069336 = 0.20801
    assert coorbital_zone(1.0e-3, 3.0) == pytest.approx(0.20801, abs=1e-5)
    assert coorbital_zone(1.0e-3, 0.0) == 0.0


@pytest.mark.parametrize(
    'a_body, expected',
    [
        (0.7, (0,)),  # inside the Earth: the Sun alone (heliocentric)
        (2.5, (0, 1)),  # main belt: Sun + Earth
        (5.3, (0, 1)),  # Jupiter's co-orbital zone (|5.3/5.2 - 1| = 0.019 < 0.208): Jupiter is not interior
        (6.5, (0, 1, 2)),  # 6.5/5.2 - 1 = 0.25 > 0.208: outside Jupiter
        (43.0, (0, 1, 2, 3)),  # beyond Neptune: everything (barycentric)
        (-20.0, (0, 1, 2, 3)),  # an unbound orbit: outside everything
    ],
)
def test_interior_members_by_axis(a_body, expected):
    a = [math.nan, 1.0, 5.2, 30.0]
    ratio = [1.0, 3.0e-6, 1.0e-3, 5.0e-5]
    assert interior_members(a_body, a, ratio, 3.0) == expected


def test_the_moon_goes_with_the_earth():
    # particles: Sun, Earth (1 au), Jupiter, Moon (index 3, follows the Earth)
    a = [math.nan, 1.0, 5.2, 1.0]
    ratio = [1.0, 3.0e-6, 1.0e-3, 3.7e-8]
    follows = {3: 1}
    assert interior_members(2.5, a, ratio, 3.0, follows=follows) == (0, 1, 3)
    assert interior_members(0.7, a, ratio, 3.0, follows=follows) == (0,)


def test_tno_frame_removes_the_suns_reflex():
    """A TNO on a circular orbit about the barycentre: in its own frame e stays ~0; heliocentric e carries the Sun's
    reflex velocity mu_J v_J (beta = mu_J v_J / v_TNO, here 2.87e-3), its reflex displacement (alpha = mu_J a_J / a,
    1.2e-4) and the monopole mismatch eps = mu_J: to first order the e-vector offset lies between beta - eps - alpha
    and 2 beta + eps + alpha (a radial and a tangential velocity offset give beta and 2 beta); 1 % for second order."""
    sim = two_body_system()
    helio = ElementsFrame(sim, 2, 'heliocentric')
    jac = ElementsFrame(sim, 2, 'jacobi')
    assert jac.primaries == [(0,), (0, 1), (0,)]  # Jupiter: Sun; TNO: Sun + Jupiter; asteroid: Sun
    beta = M_J * math.sqrt(1.0 / A_J) / math.sqrt((1.0 + M_J) / A_TNO)
    e_h, e_j = [], []
    for t in np.linspace(0.0, 2 * 2 * math.pi * A_J**1.5, 200):  # two orbits of Jupiter
        sim.integrate(t)
        e_h.append(helio.orbits()[1].e)
        e_j.append(jac.orbits()[1].e)
    assert max(e_j) < 0.02 * beta  # the quadrupole of Jupiter only: m_J (a_J / a)^2 ~ 1.5e-5
    alpha = M_J * A_J / A_TNO
    assert beta - M_J - alpha < min(e_h) and max(e_h) < 1.01 * (2 * beta + M_J + alpha)
    assert max(e_h) > 1.5 * beta


def test_tno_axis_is_vis_viva_about_the_barycentre():
    sim = two_body_system()
    sim.integrate(37.0)
    ps = sim.particles
    m = ps[0].m + ps[1].m
    cx, cy, cz = [(ps[0].m * getattr(ps[0], k) + ps[1].m * getattr(ps[1], k)) / m for k in ('x', 'y', 'z')]
    cvx, cvy, cvz = [(ps[0].m * getattr(ps[0], k) + ps[1].m * getattr(ps[1], k)) / m for k in ('vx', 'vy', 'vz')]
    r = math.dist((ps[2].x, ps[2].y, ps[2].z), (cx, cy, cz))
    v2 = (ps[2].vx - cvx) ** 2 + (ps[2].vy - cvy) ** 2 + (ps[2].vz - cvz) ** 2
    a_hand = 1.0 / (2.0 / r - v2 / (sim.G * m))
    assert ElementsFrame(sim, 2, 'jacobi').orbits()[1].a == pytest.approx(a_hand, rel=1e-12)


def test_inner_body_stays_heliocentric_and_differs_from_rebounds_naive_jacobi():
    """The asteroid at 2.5 au (inside Jupiter): its primary is the Sun, so its elements are the heliocentric ones
    exactly. REBOUND's index-order Jacobi would put it about the Sun-Jupiter barycentre (it was added after Jupiter)."""
    sim = two_body_system()
    sim.integrate(11.0)
    jac = ElementsFrame(sim, 2, 'jacobi').orbits()[2]
    helio = sim.orbits(primary=sim.particles[0])[2]
    naive = sim.orbits()[2]
    for key in ('a', 'e', 'inc', 'l', 'pomega'):
        assert getattr(jac, key) == getattr(helio, key)
    assert abs(naive.e - helio.e) > 1e-4


def test_planets_match_rebound_jacobi_coordinates():
    sim = rebound.Simulation()
    sim.add(m=1.0)
    for m, a, e, inc in ((3e-6, 1.0, 0.017, 0.0), (1e-3, 5.2, 0.048, 0.02), (3e-4, 9.5, 0.054, 0.04), (5e-5, 30.0, 0.009, 0.03)):
        sim.add(m=m, a=a, e=e, inc=inc, primary=sim.particles[0])
    sim.move_to_com()
    sim.integrate(25.0)
    ours = ElementsFrame(sim, sim.N, 'jacobi').orbits()
    reference = sim.orbits()  # REBOUND's Jacobi coordinates, mu = G (interior mass + m)
    for o, r in zip(ours, reference):
        assert o.a == pytest.approx(r.a, rel=1e-13)
        assert o.e == pytest.approx(r.e, abs=1e-13)
        assert math.remainder(o.l - r.l, 2 * math.pi) == pytest.approx(0.0, abs=1e-12)


def test_heliocentric_frame_is_the_old_reading():
    sim = two_body_system()
    sim.integrate(3.0)
    ours = ElementsFrame(sim, 2, 'heliocentric').orbits()
    old = sim.orbits(primary=sim.particles[0])
    assert [(o.a, o.e, o.l) for o in ours] == [(o.a, o.e, o.l) for o in old]


def test_primaries_are_fixed_at_the_start():
    """A body whose a moves across a planet's later keeps the primary it had at the start."""
    sim = two_body_system()
    frame = ElementsFrame(sim, 2, 'jacobi')
    sim.particles[3].vx *= 1.5  # the asteroid now goes far out; the frame was built before
    assert frame.primaries[2] == (0,)


def test_engine_frame_reads_the_config():
    config = SimulationConfig()
    assert config.elements_frame == 'jacobi'
    assert config.elements_coorbital_hill_factor == 3.0
    sim = two_body_system()
    engine = SimpleNamespace(sim=sim, config=SimulationConfig(elements_frame='heliocentric'), massive_bodies=['Sun', 'Jupiter'])
    assert engine_frame(engine).frame == 'heliocentric'
    engine.config = config
    assert engine_frame(engine).primaries[1] == (0, 1)
    with pytest.raises(ValueError, match='elements_frame'):
        SimulationConfig(elements_frame='barycentric')


@pytest.mark.parametrize('frame', ['heliocentric', 'jacobi'])
def test_run_integration_saves_the_configured_frame(frame):
    """The engine's saved body series are read in config.elements_frame: the TNO of a Sun + Jupiter system, circular
    about the barycentre, keeps e < 1e-4 in the Jacobi frame and shows the Sun's reflex (> 1.5 beta) heliocentric."""
    from resonances.body import Body
    from resonances.simulation import IntegrationEngine

    engine = IntegrationEngine(SimulationConfig(elements_frame=frame, integrator='whfast', dt=0.05))
    sim = two_body_system()
    sim.remove(3)  # the asteroid is not needed here
    engine.sim = sim
    engine.massive_bodies = ['Sun', 'Jupiter']
    body = Body()
    body.index_in_simulation = 2
    engine.run_integration([body], np.linspace(0.0, 2 * math.pi * 40, 100), planets=[])
    beta = M_J * math.sqrt(1.0 / A_J) / math.sqrt((1.0 + M_J) / A_TNO)
    if frame == 'jacobi':
        assert body.ecc.max() < 1e-4
    else:
        assert body.ecc.max() > 1.5 * beta


def test_a_non_default_frame_reaches_workers_and_the_resume_hash():
    """Batch workers are built from `_prepare_simulation_kwargs`; the resume hash and the clone-run identity read
    `_get_config_dict`. A frame other than the default must travel through both (else a worker would read jacobi)."""
    from resonances.simulation import Simulation, StateManager

    helio = Simulation(name='frame_h', save='none', plot='none', elements_frame='heliocentric', _skip_path_verification=True)
    jacobi = Simulation(name='frame_j', save='none', plot='none', _skip_path_verification=True)
    kwargs = helio.batch_manager._prepare_simulation_kwargs(helio)
    assert kwargs['elements_frame'] == 'heliocentric'
    assert Simulation(**{**kwargs, '_skip_path_verification': True}).config.elements_frame == 'heliocentric'
    hashes = {StateManager.compute_config_hash(s.batch_manager._get_config_dict()) for s in (helio, jacobi)}
    assert len(hashes) == 2
