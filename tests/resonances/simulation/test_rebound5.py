"""REBOUND 5: the package's integrator names, integrator options that survive setup, and old (REBOUND 4) caches."""

import logging
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rebound

from resonances.resonance.analysis.mmr.io import PLANET_NAMES_ORDER, solar_system_longitudes
from resonances.data.const import PLANETS_AXIS, PLANETS_MASS, SOLAR_SYSTEM_WITH_SUN
from resonances.data.solar_layout import layout_problem
from resonances.simulation.integration import IntegrationEngine, load_solar_cache, saba_type, set_integrator
from tests.tools import TEST_CACHE, layout_sim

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


@pytest.mark.parametrize('name', ['SABA4', ' SABA(10, 6, 4) ', 'whfast', ' WHFast', 'whc', 'whckl', 'leapfrog'])
def test_fixed_step_names_are_one_spelling(name):
    """Every spelling that selects a fixed-step method is fixed-step for the dry-run and the orbit warnings."""
    from resonances.simulation.integration import is_fixed_step

    assert is_fixed_step(name)
    assert not is_fixed_step(' IAS15 ')


def test_spaced_names_get_the_package_options():
    """safe_mode and the corrector reach the method whatever the spelling (setup_integrator reads one normalised name)."""
    engine = _engine(' SABA4', safe_mode=0)
    engine.setup_integrator(N_active=2)
    assert (engine.sim.integrator.type, engine.sim.integrator.safe_mode) == ('4', 0)
    engine = _engine(' WHFast ', safe_mode=None)
    engine.config.integration_corrector = 11
    engine.setup_integrator(N_active=2)
    assert (engine.sim.integrator.name, engine.sim.integrator.safe_mode, engine.sim.integrator.corrector) == (b'whfast', 0, 11)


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
        a = PLANETS_AXIS[name] if axes is None else axes[index]
        sim.add(m=PLANETS_MASS[name], a=a, primary=sim.particles[0], name=name)
    sim.save_to_file(str(path))


def test_cache_of_another_layout_is_moved_aside():
    """The engine reads the planets by index: a cache with another particle count, or a body that is not the one its
    position holds (read from the states, data.solar_layout: names can come back wrong), is not used."""
    folder = Path(TEST_CACHE) / 'layout'
    shutil.rmtree(folder, ignore_errors=True)  # a fresh folder: files left by an earlier test would be appended to
    folder.mkdir(parents=True)
    names = list(SOLAR_SYSTEM_WITH_SUN)
    good = folder / 'good.bin'
    _layout(good, names)
    assert load_solar_cache(good, names) is not None
    real = [PLANETS_AXIS[name] for name in names[1:]]
    swap = lambda i, j: [real[j] if k == i else real[i] if k == j else a for k, a in enumerate(real)]  # noqa: E731
    for case, layout, axes in (
        ('neptune-pluto', names, swap(7, 8)),  # still ordered outward: only the bands tell them apart
        ('saturn-jupiter', names, swap(4, 5)),
        ('no-pluto', names[:-1], None),
    ):
        path = folder / f'{case}.bin'
        _layout(path, layout, axes)
        assert load_solar_cache(path, names) is None
        assert not path.exists() and (folder / f'{case}.bin.unreadable').exists()


def _saved(path, sim):
    sim.save_to_file(str(path))
    return path


def test_cache_of_wrong_states_units_or_epoch_is_moved_aside():
    """Readable but unusable: a massless Sun (no orbit can be read), a NaN state, other units (G), a later epoch (t),
    the Moon in the Earth's place. Each is moved aside, never raised and never integrated."""
    from resonances.data.const import SOLAR_SYSTEM_WITH_MOON

    folder = Path(TEST_CACHE) / 'states'
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    names = list(SOLAR_SYSTEM_WITH_SUN)
    cases = {}
    sim = layout_sim(names)
    sim.particles[0].m = 0.0
    cases['massless-sun'] = sim
    sim = layout_sim(names)
    sim.particles[9].vx = float('nan')
    cases['nan-pluto'] = sim
    sim = rebound.Simulation()
    sim.G = 4 * np.pi**2  # a consistent system in au, solar masses and years: every orbit as in the package's units
    sim.add(m=1.0)
    for name in names[1:]:
        sim.add(m=PLANETS_MASS[name], a=PLANETS_AXIS[name], primary=sim.particles[0])
    assert layout_problem(sim, names) is None  # only the units tell it apart
    cases['units'] = sim
    sim = layout_sim(names)
    sim.particles[5].m = 0.0
    cases['massless-jupiter'] = sim
    sim = layout_sim(names)
    sim.particles[1].m, sim.particles[5].m = sim.particles[5].m, sim.particles[1].m
    cases['mercury-jupiter-masses'] = sim
    sim = layout_sim(names)
    sim.t = 0.1
    cases['epoch'] = sim
    for case, sim in cases.items():
        path = _saved(folder / f'{case}.bin', sim)
        assert load_solar_cache(path, names) is None, case
        assert (folder / f'{case}.bin.unreadable').exists(), case

    moon_names = list(SOLAR_SYSTEM_WITH_MOON)
    good = layout_sim(moon_names[:-1])
    earth = good.particles[3]
    good.add(m=earth.m * 0.0123, x=earth.x + 0.00257, y=earth.y, z=earth.z, vx=earth.vx, vy=earth.vy, vz=earth.vz, name='Moon')
    assert layout_problem(good, moon_names) is None
    swapped = layout_sim(moon_names[:-1])
    earth = swapped.particles[3]
    swapped.add(m=earth.m / 0.0123, x=earth.x + 0.00257, y=earth.y, z=earth.z, vx=earth.vx, vy=earth.vy, vz=earth.vz)
    assert 'not the Moon' in layout_problem(swapped, moon_names)
    coincident = layout_sim(moon_names[:-1])
    earth = coincident.particles[3]
    coincident.add(m=earth.m * 0.0123, x=earth.x, y=earth.y, z=earth.z, vx=earth.vx, vy=earth.vy, vz=earth.vz)
    assert 'not the Moon' in layout_problem(coincident, moon_names)  # a singular pair, NaN after one IAS15 step


def test_a_cache_that_cannot_be_opened_is_not_moved(monkeypatch):
    """An I/O failure is not a bad archive: a directory in the cache's place raises and stays where it is."""
    folder = Path(TEST_CACHE) / 'unopenable'
    shutil.rmtree(folder, ignore_errors=True)
    (folder / 'solar-0.bin').mkdir(parents=True)

    def no_move(*args):
        raise AssertionError('an I/O failure must not move the cache aside')

    monkeypatch.setattr('resonances.simulation.integration._move_aside', no_move)
    with pytest.raises(OSError):
        load_solar_cache(folder / 'solar-0.bin', list(SOLAR_SYSTEM_WITH_SUN))
    assert (folder / 'solar-0.bin').is_dir() and not (folder / 'solar-0.bin.unreadable').exists()


def test_move_aside_never_overwrites_a_backup():
    """Two old caches in turn: the second goes to .unreadable.1, the first backup keeps its bytes (a hard link that
    fails on an existing name, not a rename that would replace it)."""
    from resonances.simulation.integration import _move_aside

    folder = Path(TEST_CACHE) / 'no-overwrite'
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    path = folder / 'solar-0.bin'
    path.write_bytes(b'first')
    _move_aside(path, 'test')
    path.write_bytes(b'second')
    _move_aside(path, 'test')
    assert (folder / 'solar-0.bin.unreadable').read_bytes() == b'first'
    assert (folder / 'solar-0.bin.unreadable.1').read_bytes() == b'second' and not path.exists()
    _move_aside(path, 'test')  # gone already (another process moved it): nothing happens


def test_move_aside_without_hard_links_copies(monkeypatch):
    """On a file system without hard links (FAT, exFAT: OSError ENOTSUP) the backup is an exclusive copy, which still
    never replaces an existing backup."""
    import errno

    from resonances.simulation.integration import _move_aside

    def unsupported(*args):
        raise OSError(errno.ENOTSUP, 'hard links not supported')

    monkeypatch.setattr('resonances.simulation.integration.os.link', unsupported)
    folder = Path(TEST_CACHE) / 'no-links'
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    path = folder / 'solar-0.bin'
    (folder / 'solar-0.bin.unreadable').write_bytes(b'older')
    path.write_bytes(b'old')
    _move_aside(path, 'test')
    assert (folder / 'solar-0.bin.unreadable').read_bytes() == b'older'
    assert (folder / 'solar-0.bin.unreadable.1').read_bytes() == b'old' and not path.exists()


def test_move_aside_keeps_a_cache_published_meanwhile(monkeypatch):
    """Another process publishes a new cache (os.replace) after the backup is made: the new file is not removed."""
    from resonances.simulation import integration

    folder = Path(TEST_CACHE) / 'published-meanwhile'
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    path = folder / 'solar-0.bin'
    path.write_bytes(b'old')
    backup = integration._backup

    def backup_then_publish(source, aside):
        backup(source, aside)
        (folder / 'new.tmp').write_bytes(b'new')
        os.replace(folder / 'new.tmp', path)

    monkeypatch.setattr(integration, '_backup', backup_then_publish)
    integration._move_aside(path, 'test')
    assert path.read_bytes() == b'new' and (folder / 'solar-0.bin.unreadable').read_bytes() == b'old'


def test_catalogue_needs_the_package_units_and_checks_the_moon(caplog):
    """The catalogue reads longitudes only from a system in the package's units (G = 1, a finite t) and checks a Moon
    system whole: a Moon on top of the Earth (a singular pair) gives no catalogue."""
    from resonances.data.const import SOLAR_SYSTEM_WITH_MOON

    folder = Path(TEST_CACHE) / 'catalogue-units'
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    names = list(SOLAR_SYSTEM_WITH_SUN)
    cases = {}
    sim = layout_sim(names)
    sim.G = 4 * np.pi**2
    cases['units'] = sim
    sim = layout_sim(names)
    sim.t = float('nan')
    cases['nan-epoch'] = sim
    moon = list(SOLAR_SYSTEM_WITH_MOON)
    sim = layout_sim(moon[:-1])
    earth = sim.particles[3]
    sim.add(m=earth.m * 0.0123, x=earth.x + 0.00257, y=earth.y, z=earth.z, vx=earth.vx, vy=earth.vy + 6e-3, vz=earth.vz, name='Moon')
    assert layout_problem(sim, moon) is None
    _saved(folder / 'moon.bin', sim)
    assert solar_system_longitudes(folder / 'moon.bin') is not None
    sim.particles[10].xyz, sim.particles[10].vxyz = sim.particles[3].xyz, sim.particles[3].vxyz
    cases['moon-on-the-earth'] = sim  # the first nine pass; only the whole Moon system's check sees it
    for case, sim in cases.items():
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert solar_system_longitudes(_saved(folder / f'{case}.bin', sim)) is None, case
        assert 'no catalogue' in caplog.text, case


def test_force_keeps_an_unreadable_cache(monkeypatch):
    """create_solar_system(force=True) over a REBOUND 4 cache moves the old file aside before writing the new one."""
    original = rebound.Simulation.add

    def from_horizons(self, particle=None, **kwargs):
        if isinstance(particle, str):
            index = SOLAR_SYSTEM_WITH_SUN.index(particle)
            if index == 0:
                return original(self, m=1.0)
            return original(self, m=PLANETS_MASS[particle], a=PLANETS_AXIS[particle], primary=self.particles[0])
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
    assert layout_problem(rebound.Simulation(str(path)), SOLAR_SYSTEM_WITH_SUN) is None


def test_numeric_body_name_is_a_string():
    """REBOUND 4 accepted a number as a hash; REBOUND 5 names are strings: BodyManager stores a numeric name as one."""
    from resonances.body import Body
    from resonances.simulation.body_manager import BodyManager

    sim = rebound.Simulation()
    sim.add(m=1.0)
    body = Body()
    body.name = 463
    body.initial_data = {'a': 2.6, 'e': 0.1, 'inc': 0.1, 'Omega': 1.0, 'omega': 2.0, 'M': 3.0}
    BodyManager._add_body_to_simulation(None, body, sim)
    assert sim.particles[1].name == '463' and body.index_in_simulation == 1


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
        sim.add(
            m=PLANETS_MASS[name], a=PLANETS_AXIS[name], e=0.01, inc=0.01, M=M, omega=omega, Omega=Omega, name=name, primary=sim.particles[0]
        )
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
        unnamed.add(m=PLANETS_MASS[PLANET_NAMES_ORDER[index]], a=PLANETS_AXIS[PLANET_NAMES_ORDER[index]], primary=unnamed.particles[0])
    path = folder / 'solar-unnamed.bin'
    unnamed.save_to_file(str(path))
    assert solar_system_longitudes(path) is None


def test_catalogue_reads_positions_not_names(caplog):
    """REBOUND 5 can restore names wrongly (dev/pitfalls.md), so the catalogue reads Mercury..Neptune by position:
    names in another order change nothing; a body that is not its position's planet gives no catalogue, also when the
    file is still ordered outward (Pluto's orbit in Neptune's place: an outward-order test passes it)."""
    folder = Path(TEST_CACHE) / 'positions'
    shutil.rmtree(folder, ignore_errors=True)  # a fresh folder: files left by an earlier test would be appended to
    folder.mkdir(parents=True)
    order = list(PLANET_NAMES_ORDER)
    order[4], order[5] = order[5], order[4]
    pluto_for_neptune = list(PLANET_NAMES_ORDER[:-1]) + ['Pluto']
    for case, names, bodies in (
        ('relabelled', order, PLANET_NAMES_ORDER),
        ('reordered', order, order),
        ('pluto-for-neptune', PLANET_NAMES_ORDER, pluto_for_neptune),
    ):
        sim = rebound.Simulation()
        sim.add(m=1.0, name='Sun')
        for index, (name, body) in enumerate(zip(names, bodies)):
            sim.add(m=PLANETS_MASS[body], a=PLANETS_AXIS[body], M=0.4 + 0.3 * index, name=name, primary=sim.particles[0])
        sim.save_to_file(str(folder / f'{case}.bin'))
    _, longitudes = solar_system_longitudes(folder / 'relabelled.bin')
    for index, name in enumerate(PLANET_NAMES_ORDER):
        assert longitudes[name] % (2 * np.pi) == pytest.approx(0.4 + 0.3 * index, abs=1e-9)
    for case in ('reordered', 'pluto-for-neptune'):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert solar_system_longitudes(folder / f'{case}.bin') is None, case
        assert 'no catalogue' in caplog.text, case


def test_names_can_come_back_wrong_in_the_writers_process():
    """Why nothing reads the names (REBOUND 5.1.1, src/binarydata.c, "Restore names"): a particle's stored name
    pointer is matched against every stored original pointer without stopping at the first match, so when the strings
    read land on addresses the freed writer used, a name is matched again under another planet. Measured: nearly every
    such read on Linux (glibc), heap-dependent on macOS; the order and states are never touched. This test documents it: it passes whether or not a
    read goes wrong, and fails only if a state or the order ever does."""
    names = ['Sun'] + list(PLANET_NAMES_ORDER)
    folder = Path(TEST_CACHE) / 'writer-freed'
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    path = folder / 'cache.bin'
    for _ in range(50):
        writer = rebound.Simulation()
        writer.add(m=1.0, name='Sun')
        for name in PLANET_NAMES_ORDER:
            writer.add(m=PLANETS_MASS[name], a=PLANETS_AXIS[name], name=name, primary=writer.particles[0])
        states = [(p.m, p.x, p.vy) for p in writer.particles]
        path.unlink(missing_ok=True)
        writer.save_to_file(str(path))
        del writer
        read = rebound.Simulation(str(path))
        assert [(p.m, p.x, p.vy) for p in read.particles] == states
        assert set(p.name for p in read.particles) <= set(names)


def test_cache_is_written_anew_never_appended(monkeypatch):
    """create_solar_system(force=True) over an existing cache fetches again and leaves one snapshot, the last fetch's,
    with the package's names on the live system (Horizons names them 'Jupiter Barycenter'; an archive appended to
    several times can restore its names wrongly in REBOUND 5)."""
    fetches = []

    def from_horizons(self, particle=None, **kwargs):
        # A stand-in for the Horizons query: named as Horizons names a body, each fetch at another mean anomaly.
        if isinstance(particle, str):
            if particle == 'Sun':
                fetches.append(particle)
                return original(self, m=1.0, name='Sun (10)')
            M = 0.1 * len(fetches)
            return original(
                self,
                m=PLANETS_MASS[particle],
                a=PLANETS_AXIS[particle],
                e=0.05,
                M=M,
                primary=self.particles[0],
                name=f'{particle} Barycenter',
            )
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
        assert [p.name for p in engine.sim.particles] == list(SOLAR_SYSTEM_WITH_SUN)  # the live system, set by name
    monkeypatch.setattr(rebound.Simulation, 'add', original)
    assert len(fetches) == 3 and rebound.Simulationarchive(str(path)).nblobs == 1
    read = rebound.Simulation(str(path))
    assert read.particles[5].orbit(primary=read.particles[0]).M == pytest.approx(0.3, abs=1e-9)  # the third fetch
    assert layout_problem(read, SOLAR_SYSTEM_WITH_SUN) is None
    assert not list(folder.glob('*.tmp'))
