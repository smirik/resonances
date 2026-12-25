"""REBOUND 5: the package's integrator names, integrator options that survive setup, and old (REBOUND 4) caches."""

import logging
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rebound

from resonances.resonance.analysis.mmr.io import PLANET_NAMES_ORDER, solar_system_longitudes
from resonances.simulation.integration import IntegrationEngine, load_solar_cache, saba_type, set_integrator
from tests.tools import TEST_CACHE

FIXTURE = Path(__file__).parents[2] / 'fixtures' / 'rebound4' / 'solar-rebound4.bin'

# REBOUND 4's SABA names and the REBOUND 5 types (rebound/integrator_saba.h, REB_SABA_*; 5.2.5 lists DEFAULT, 1..4,
# CM_1..4, CL_1..4, 10_4, 8_6_4, 10_6_4, H_8_4_4, H_8_6_4, H_10_6_4).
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
    ('SABA', 'DEFAULT'),
]


@pytest.mark.parametrize('name, expected', SABA_NAMES)
def test_saba_names_select_the_same_method(name, expected):
    assert saba_type(name) == expected
    sim = rebound.Simulation()
    set_integrator(sim, name)
    assert sim.integrator.name == b'saba'
    assert sim.integrator.type == expected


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
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / 'solar-0.bin'
    shutil.copy(FIXTURE, cache)
    original = cache.read_bytes()
    with caplog.at_level(logging.WARNING):
        assert load_solar_cache(cache) is None
    aside = folder / 'solar-0.bin.rebound4'
    assert not cache.exists() and aside.read_bytes() == original
    assert 'rebound4' in caplog.text
    shutil.copy(FIXTURE, cache)  # a second old file never overwrites the first one moved aside
    assert load_solar_cache(cache) is None
    assert (folder / 'solar-0.bin.rebound4.1').read_bytes() == original and aside.read_bytes() == original


def test_named_cache_gives_catalogue_longitudes():
    """mmr.io reads the planets by name: lambda = M + omega + Omega of each planet as it was added."""
    folder = Path(TEST_CACHE) / 'named'
    folder.mkdir(parents=True, exist_ok=True)
    sim = rebound.Simulation()
    sim.add(m=1.0, name='Sun')
    expected = {}
    for index, name in enumerate(PLANET_NAMES_ORDER):
        M, omega, Omega = 0.3 * index, 0.2 + 0.1 * index, 1.0 + 0.05 * index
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


def test_mislabelled_cache_gives_no_catalogue(caplog):
    """Names out of the cache's layout (REBOUND 5.2.5 can restore an appended archive's names mixed up) give no
    longitudes, never a planet's longitude under another planet's name."""
    folder = Path(TEST_CACHE) / 'mislabelled'
    folder.mkdir(parents=True, exist_ok=True)
    sim = rebound.Simulation()
    sim.add(m=1.0, name='Sun')
    order = list(PLANET_NAMES_ORDER)
    order[4], order[5] = order[5], order[4]  # Saturn where Jupiter should be
    for index, name in enumerate(order):
        sim.add(m=1e-9, a=0.4 + index, primary=sim.particles[0], name=name)
    path = folder / 'solar-swapped.bin'
    sim.save_to_file(str(path))
    with caplog.at_level(logging.WARNING):
        assert solar_system_longitudes(path) is None
    assert 'no catalogue' in caplog.text


def test_cache_is_written_anew_never_appended(monkeypatch):
    """create_solar_system(force=True) over an existing cache leaves one snapshot with the planets' names in order (an
    archive appended to several times can restore its names wrongly in REBOUND 5.2.5)."""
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
    folder.mkdir(parents=True, exist_ok=True)
    config = SimpleNamespace(date=__import__('datetime').datetime(2020, 1, 1), solar_system_moon=False)
    engine = IntegrationEngine(config)
    path = folder / 'solar-1.bin'
    for _ in range(3):
        engine._create_or_load(SOLAR_SYSTEM_WITH_SUN, {}, str(path), force=True)
    monkeypatch.setattr(rebound.Simulation, 'add', original)
    assert rebound.Simulationarchive(str(path)).nblobs == 1
    assert [p.name for p in rebound.Simulation(str(path)).particles] == list(SOLAR_SYSTEM_WITH_SUN)
    assert not list(folder.glob('*.tmp'))
