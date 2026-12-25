"""REBOUND 5: the package's integrator names, integrator options that survive setup, and old (REBOUND 4) caches."""

import logging
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rebound

from resonances.resonance.analysis.mmr.io import PLANET_NAMES_ORDER, solar_system_longitudes
from resonances.simulation.integration import IntegrationEngine, _same_layout, load_solar_cache, saba_type, set_integrator
from tests.tools import TEST_CACHE

FIXTURE = Path(__file__).parents[2] / 'fixtures' / 'rebound4' / 'solar-rebound4.bin'

# REBOUND 4's SABA names and the REBOUND 5 types (rebound/integrator_saba.h, REB_SABA_*; 5.2.5 lists DEFAULT, 1..4,
# CM_1..4, CL_1..4, 10_4, 8_6_4, 10_6_4, H_8_4_4, H_8_6_4, H_10_6_4; DEFAULT is SABA1).
SABA_NAMES = [
    ('SABA(10,6,4)', '10_6_4'),
    ('SABA(8,6,4)', '8_6_4'),
    ('SABA(10,4)', '10_4'),
    ('SABAH(8,4,4)', 'H_8_4_4'),
    ('SABAH(8,6,4)', 'H_8_6_4'),
    ('SABAH(10,6,4)', 'H_10_6_4'),
    ('SABACM4', 'CM_4'),
    ('SABACL2', 'CL_2'),
    ('SABA3', '3'),
    ('SABA1', 'DEFAULT'),
    ('SABA(10, 6, 4)', '10_6_4'),  # REBOUND 4 ignored spaces and case
    ('sabah(8, 4, 4)', 'H_8_4_4'),
]


@pytest.mark.parametrize('name, expected', SABA_NAMES)
def test_saba_names_select_the_same_method(name, expected):
    assert saba_type(name) == expected
    sim = rebound.Simulation()
    set_integrator(sim, name)
    assert sim.integrator.name == b'saba'
    assert sim.integrator.type == expected


def test_bare_saba_keeps_the_type_set():
    """REBOUND 4: 'SABA' selected the family and kept the type, SABA(10,6,4) on a new simulation (src/rebound.c)."""
    sim = rebound.Simulation()
    set_integrator(sim, 'SABA')
    assert (sim.integrator.name, sim.integrator.type) == (b'saba', '10_6_4')
    set_integrator(sim, 'SABA4')
    set_integrator(sim, 'saba')
    assert sim.integrator.type == '4'


# REBOUND's WHFast shortcuts (the same in 4.6.0 and 5.1.1, measured): corrector and kernel.
WHFAST_SHORTCUTS = [('wh', 0, 'DEFAULT'), ('whc', 17, 'DEFAULT'), ('whckl', 17, 'LAZY'), ('whckm', 17, 'MODIFIEDKICK')]


@pytest.mark.parametrize('name, corrector, kernel', WHFAST_SHORTCUTS + [('whckc', 17, 'COMPOSITION')])
def test_whfast_shortcuts_keep_other_options(name, corrector, kernel):
    sim = rebound.Simulation()
    set_integrator(sim, name)
    sim.integrator.corrector2 = 1
    set_integrator(sim, name)  # again: corrector2 set in between survives, as in REBOUND 4
    assert (sim.integrator.name, sim.integrator.corrector, sim.integrator.kernel) == (b'whfast', corrector, kernel)
    assert sim.integrator.corrector2 == 1


def test_other_names_are_rebound_names():
    sim = rebound.Simulation()
    for name, expected in (('whfast', b'whfast'), ('IAS15', b'ias15'), ('leapfrog', b'leapfrog')):
        set_integrator(sim, name)
        assert sim.integrator.name == expected
    with pytest.raises(RuntimeError):
        set_integrator(sim, 'UNKNOWN_INTEGRATOR')


def _engine(integrator, safe_mode=None):
    config = SimpleNamespace(integrator=integrator, dt=0.5, integration_safe_mode=safe_mode, integration_corrector=None)
    engine = IntegrationEngine(config)
    engine.sim = rebound.Simulation()
    engine.sim.add(m=1.0)
    engine.sim.add(m=9.5e-4, a=5.2, e=0.048)
    engine.sim.add(a=2.6, e=0.1, inc=0.1)
    return engine


def test_integrator_options_set_before_setup_survive():
    """docs/config.md: options set on sim.integration_engine.sim.integrator before run() are kept (REBOUND 5 resets
    them when the integrator is selected again)."""
    engine = _engine('ias15')
    engine.sim.integrator.epsilon = 1e-10
    engine.setup_integrator(N_active=2)
    assert engine.sim.integrator.epsilon == 1e-10


@pytest.mark.parametrize('safe_mode, expected', [(None, 1), (0, 0), (1, 1)])
def test_saba_safe_mode(safe_mode, expected):
    engine = _engine('SABA(10,6,4)', safe_mode)
    engine.setup_integrator(N_active=2)
    engine.setup_integrator(N_active=2)  # twice: the second selection must not reset it
    assert (engine.sim.integrator.type, engine.sim.integrator.safe_mode) == ('10_6_4', expected)
    assert engine.sim.dt == 0.5 and engine.sim.N_active == 2


@pytest.mark.parametrize('safe_mode, expected', [(None, 0), (1, 1)])
def test_whfast_safe_mode(safe_mode, expected):
    engine = _engine('whfast', safe_mode)
    engine.setup_integrator(N_active=2)
    assert engine.sim.integrator.safe_mode == expected


def test_rebound4_cache_is_moved_aside(caplog):
    """A REBOUND 4 cache cannot be read by REBOUND 5: it is kept under another name and the planets are fetched again."""
    folder = Path(TEST_CACHE) / 'rebound4'
    shutil.rmtree(folder, ignore_errors=True)  # a fresh folder: files left by an earlier test would be appended to
    folder.mkdir(parents=True)
    cache = folder / 'solar-0.bin'
    shutil.copy(FIXTURE, cache)
    original = cache.read_bytes()
    with caplog.at_level(logging.WARNING):
        assert load_solar_cache(cache) is None
    aside = folder / 'solar-0.bin.unreadable'
    assert not cache.exists() and aside.read_bytes() == original
    assert 'unreadable' in caplog.text
    shutil.copy(FIXTURE, cache)  # a second old file never overwrites the first one moved aside
    assert load_solar_cache(cache) is None
    assert (folder / 'solar-0.bin.unreadable.1').read_bytes() == original and aside.read_bytes() == original


def _layout(path, names, axes=None):
    sim = rebound.Simulation()
    sim.add(m=1.0, name=names[0])
    for index, name in enumerate(names[1:]):
        a = 0.4 + index if axes is None else axes[index]
        sim.add(m=1e-9, a=a, primary=sim.particles[0], name=name)
    sim.save_to_file(str(path))


def test_cache_of_another_layout_is_moved_aside():
    """The engine reads the planets by index: a cache with another particle count, or planets not ordered outward, is
    not used (read from the states: names can come back wrong)."""
    from resonances.data.const import SOLAR_SYSTEM_WITH_SUN

    folder = Path(TEST_CACHE) / 'layout'
    shutil.rmtree(folder, ignore_errors=True)  # a fresh folder: files left by an earlier test would be appended to
    folder.mkdir(parents=True)
    names = list(SOLAR_SYSTEM_WITH_SUN)
    good = folder / 'good.bin'
    _layout(good, names)
    assert load_solar_cache(good, names) is not None
    for case, layout, axes in (
        ('reordered', names, [0.4 + k for k in (0, 1, 2, 3, 5, 4, 6, 7, 8)]),
        ('no-pluto', names[:-1], None),
    ):
        path = folder / f'{case}.bin'
        _layout(path, layout, axes)
        assert load_solar_cache(path, names) is None
        assert not path.exists() and (folder / f'{case}.bin.unreadable').exists()


def test_force_keeps_an_unreadable_cache(monkeypatch):
    """create_solar_system(force=True) over a REBOUND 4 cache moves the old file aside before writing the new one."""
    from resonances.data.const import SOLAR_SYSTEM_WITH_SUN

    original = rebound.Simulation.add

    def from_horizons(self, particle=None, **kwargs):
        if isinstance(particle, str):
            index = SOLAR_SYSTEM_WITH_SUN.index(particle)
            if index == 0:
                return original(self, m=1.0)
            return original(self, m=1e-9, a=0.4 + index, primary=self.particles[0])
        return original(self, particle, **kwargs)

    monkeypatch.setattr(rebound.Simulation, 'add', from_horizons)
    folder = Path(TEST_CACHE) / 'force-old'
    shutil.rmtree(folder, ignore_errors=True)  # a fresh folder: files left by an earlier test would be appended to
    folder.mkdir(parents=True)
    path = folder / 'solar-2.bin'
    shutil.copy(FIXTURE, path)
    config = SimpleNamespace(date=__import__('datetime').datetime(2020, 1, 1), solar_system_moon=False)
    IntegrationEngine(config)._create_or_load(SOLAR_SYSTEM_WITH_SUN, {}, str(path), force=True)
    monkeypatch.setattr(rebound.Simulation, 'add', original)
    assert (folder / 'solar-2.bin.unreadable').read_bytes() == FIXTURE.read_bytes()
    # the layout, not the names: read back in the writer's process they can come back wrong (test above)
    assert _same_layout(rebound.Simulation(str(path)), SOLAR_SYSTEM_WITH_SUN)


def test_numeric_body_name_is_a_string():
    """REBOUND 4 accepted a number as a hash; REBOUND 5 names are strings (body_manager converts)."""
    sim = rebound.Simulation()
    sim.add(m=1.0)
    sim.add(a=2.0, primary=sim.particles[0], name=str(463))
    assert sim.particles[1].name == '463'


@pytest.mark.parametrize('inc', [0.0, 0.5, 2.4])
def test_anomalies_are_finite_at_quadrature_and_pi_at_apocentre(inc):
    """Why rebound<5.2 (pyproject.toml): 5.2.0-5.2.5 take E from asin, which gives NaN for M and l when rounding puts
    its argument past 1 (E = pi/2, here a=1, e=0.01, M = pi/2 - e) and M = 0 at apocentre (vr = 0). REBOUND 4.6.0
    gives M = pi/2 - e and pi (measured)."""
    sim = rebound.Simulation()
    sim.add(m=1.0)
    sim.add(primary=sim.particles[0], a=1.0, e=0.01, inc=inc, M=np.pi / 2 - 0.01)
    orbit = sim.particles[1].orbit(primary=sim.particles[0])
    assert orbit.M == pytest.approx(np.pi / 2 - 0.01, abs=1e-9) and np.isfinite(orbit.l)
    apocentre = rebound.Simulation()
    apocentre.add(m=1.0)
    apocentre.add(x=1.5, vy=np.sqrt(1 / 3))  # a = 1, e = 0.5, at apocentre
    assert apocentre.particles[1].orbit(primary=apocentre.particles[0]).M == pytest.approx(np.pi, abs=1e-6)


def test_named_cache_gives_catalogue_longitudes():
    """mmr.io reads the planets by name: lambda = M + omega + Omega of each planet as it was added."""
    folder = Path(TEST_CACHE) / 'named'
    shutil.rmtree(folder, ignore_errors=True)  # a fresh folder: files left by an earlier test would be appended to
    folder.mkdir(parents=True)
    sim = rebound.Simulation()
    sim.add(m=1.0, name='Sun')
    expected = {}
    for index, name in enumerate(PLANET_NAMES_ORDER):
        # M away from 0: REBOUND <5.2 (as 4.x) takes E from acos, ~sqrt(eps)/e rad off at the pericentre
        M, omega, Omega = 0.4 + 0.3 * index, 0.2 + 0.1 * index, 1.0 + 0.05 * index
        sim.add(m=1e-9, a=0.4 + index, e=0.01, inc=0.01, M=M, omega=omega, Omega=Omega, name=name, primary=sim.particles[0])
        expected[name] = (M + omega + Omega) % (2 * np.pi)
    path = folder / 'solar-named.bin'
    sim.save_to_file(str(path))
    t, longitudes = solar_system_longitudes(path)
    assert t == 0.0
    for name in PLANET_NAMES_ORDER:
        assert longitudes[name] % (2 * np.pi) == pytest.approx(expected[name], abs=1e-12)

    unnamed = rebound.Simulation()
    unnamed.add(m=1.0)
    for index in range(len(PLANET_NAMES_ORDER)):
        unnamed.add(m=1e-9, a=0.4 + index, primary=unnamed.particles[0])
    path = folder / 'solar-unnamed.bin'
    unnamed.save_to_file(str(path))
    assert solar_system_longitudes(path) is None


def test_catalogue_reads_positions_not_names(caplog):
    """REBOUND 5 can restore names wrongly (dev/pitfalls.md), so the catalogue reads Mercury..Neptune by position:
    names in another order change nothing, planets not ordered outward give no catalogue."""
    folder = Path(TEST_CACHE) / 'positions'
    shutil.rmtree(folder, ignore_errors=True)  # a fresh folder: files left by an earlier test would be appended to
    folder.mkdir(parents=True)
    order = list(PLANET_NAMES_ORDER)
    order[4], order[5] = order[5], order[4]
    for case, names, axes in (
        ('relabelled', order, [0.4 + k for k in range(8)]),
        ('reordered', list(PLANET_NAMES_ORDER), [0.4 + k for k in (0, 1, 2, 3, 5, 4, 6, 7)]),
    ):
        sim = rebound.Simulation()
        sim.add(m=1.0, name='Sun')
        for index, (name, a) in enumerate(zip(names, axes)):
            sim.add(m=1e-9, a=a, M=0.4 + 0.3 * index, name=name, primary=sim.particles[0])
        sim.save_to_file(str(folder / f'{case}.bin'))
    _, longitudes = solar_system_longitudes(folder / 'relabelled.bin')
    for index, name in enumerate(PLANET_NAMES_ORDER):
        assert longitudes[name] % (2 * np.pi) == pytest.approx(0.4 + 0.3 * index, abs=1e-9)
    with caplog.at_level(logging.WARNING):
        assert solar_system_longitudes(folder / 'reordered.bin') is None
    assert 'no catalogue' in caplog.text


def test_names_can_come_back_wrong_in_the_writers_process():
    """Why nothing reads the names (REBOUND 5.1.1, src/binarydata.c, "Restore names"): a particle's stored name
    pointer is matched against every stored original pointer without stopping at the first match, so when the strings
    read land on addresses the freed writer used, a name is matched again under another planet. Measured: about 1 read
    in 3000 in one process; the order and states are never touched. This test documents it: it passes whether or not a
    read goes wrong, and fails only if a state or the order ever does."""
    names = ['Sun'] + list(PLANET_NAMES_ORDER)
    folder = Path(TEST_CACHE) / 'writer-freed'
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    path = folder / 'cache.bin'
    for _ in range(50):
        writer = rebound.Simulation()
        writer.add(m=1.0, name='Sun')
        for index, name in enumerate(PLANET_NAMES_ORDER):
            writer.add(m=1e-9, a=0.4 + index, name=name, primary=writer.particles[0])
        states = [(p.m, p.x, p.vy) for p in writer.particles]
        path.unlink(missing_ok=True)
        writer.save_to_file(str(path))
        del writer
        read = rebound.Simulation(str(path))
        assert [(p.m, p.x, p.vy) for p in read.particles] == states
        assert set(p.name for p in read.particles) <= set(names)


def test_cache_is_written_anew_never_appended(monkeypatch):
    """create_solar_system(force=True) over an existing cache leaves one snapshot with the planets' names in order (an
    archive appended to several times can restore its names wrongly in REBOUND 5)."""
    from resonances.data.const import SOLAR_SYSTEM_WITH_SUN

    def from_horizons(self, particle=None, **kwargs):
        # A stand-in for the Horizons query: a body named as Horizons would name it, on a circular orbit.
        if isinstance(particle, str):
            index = SOLAR_SYSTEM_WITH_SUN.index(particle)
            if index == 0:
                return original(self, m=1.0, name='Sun (10)')
            return original(self, m=1e-9, a=0.4 + index, primary=self.particles[0], name=f'{particle} Barycenter')
        return original(self, particle, **kwargs)

    original = rebound.Simulation.add
    monkeypatch.setattr(rebound.Simulation, 'add', from_horizons)
    folder = Path(TEST_CACHE) / 'anew'
    shutil.rmtree(folder, ignore_errors=True)  # a fresh folder: files left by an earlier test would be appended to
    folder.mkdir(parents=True)
    config = SimpleNamespace(date=__import__('datetime').datetime(2020, 1, 1), solar_system_moon=False)
    engine = IntegrationEngine(config)
    path = folder / 'solar-1.bin'
    for _ in range(3):
        engine._create_or_load(SOLAR_SYSTEM_WITH_SUN, {}, str(path), force=True)
    monkeypatch.setattr(rebound.Simulation, 'add', original)
    assert rebound.Simulationarchive(str(path)).nblobs == 1
    # the layout, not the names: read back in the writer's process they can come back wrong (test above)
    assert _same_layout(rebound.Simulation(str(path)), SOLAR_SYSTEM_WITH_SUN)
    assert not list(folder.glob('*.tmp'))
