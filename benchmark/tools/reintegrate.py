"""Re-integrate saved benchmark examples in another element frame (ELEMENTS_FRAME), each in its own regime.

    uv run python benchmark/tools/reintegrate.py plan --out DIR [--sources DIR] [--only id,..] [--new new.csv]
    uv run python benchmark/tools/reintegrate.py run --plan DIR/plan.json --root ROOT [--workers 4] [--frame jacobi]
        [--groups g,..] [--tasks t,..] [--limit N]
    uv run python benchmark/tools/reintegrate.py compare --plan DIR/plan.json --root ROOT --out FILE

`plan` reads every example's meta.json (data/examples) and writes one task per Simulation to plan.json, with
everything a worker needs: the initial elements, the regime and the companions. Nothing is looked up again in a
catalogue for an existing example:

- initial elements (heliocentric ecliptic J2000, as the package adds them): `meta.initial_elements` (integrate.py,
  rerun.py, the clone examples), else the source run's simulation.json `initial_data` (a local file or a JSON in
  `--sources`), else the first row of the saved series (t = 0, 12 significant digits). Which one: `start`.
- regime: epoch, integrator, dt, tmax and Nout of the source run (its time grid is checked against the saved t_yr),
  the Moon, integration_corrector and integration_safe_mode when the source recorded them.
- companions: a fixed-step (SABA) Simulation does not depend on its test particles, so SABA examples of one run are
  packed by 8. The adaptive ias15 step is shared by every particle of a Simulation, so an ias15 example is integrated
  with the bodies it was integrated with: the batch of the package run (`batch_size`, its body order), the whole
  Simulation of an unbatched run, the clone batch (`source_extra.batch`), alone for integrate.py runs (which ran one
  body per Simulation). Companions get no resonance; their series are not kept. A run whose composition is not
  recorded (lkr-ias15) runs alone: `composition = unknown`.
- the planets each example had (its planets.csv.gz and its run's file) are saved again, the same set.

`run` executes tasks in spawned workers (one task per process) and writes examples under ROOT/examples in the
LAYOUT.md layout, with the example ids, labels, notes and classifier_config of the old record; the old provenance
moves to `provenance.previous_record`. The run ids are new (`jac-<old run id>`): the old runs' planets files are
never reused. Every body's heliocentric elements are read beside the frame's at every output (the same integration)
and compared with the saved series: `provenance.reintegration.trajectory_check` says whether the old trajectory was
reproduced (max |d lambda|, |d e|, |d a|/a, the time |d lambda| first exceeds 0.01 rad). `--frame heliocentric` is
the control: the record must then equal the saved series.

`compare` reads the written examples' checks into one CSV.
"""

from __future__ import annotations

import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'

import argparse  # noqa: E402
import concurrent.futures as cf  # noqa: E402
import copy  # noqa: E402
import datetime  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Optional  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_io as io  # noqa: E402

REPO = io.REPO
SCRIPT = 'benchmark/tools/reintegrate.py'
CREATED = datetime.datetime.now().isoformat(timespec='seconds')
SABA_CHUNK = 8
DIVERGED_RAD = 0.01  # |d lambda| at which the old trajectory counts as left (a convention of this check)
PLANETS_TOL_RAD = 1e-6  # as integrate.py: planets of another task within this share the run's file
ALL_PLANETS = ['Mercury', 'Venus', 'Earth', 'Mars', 'Jupiter', 'Saturn', 'Uranus', 'Neptune', 'Pluto']
# the clones' initial elements of the Earth co-orbital study (100 clones per object; benchmark data inputs/README.md)
CLONE_ENSEMBLES = io.INPUTS / 'coorbital-clones100-ensembles'
ELEMENT_KEYS = ('a', 'e', 'inc', 'Omega', 'omega', 'M')
# Runs whose initial conditions cannot be placed: no epoch, no element source (LAYOUT.md, fixture-free-omega)
UNREPRODUCIBLE_RUNS = {'fixture-free-omega': 'mercurius run of unknown epoch and element source (tests/fixtures/free-omega)'}


def new_run_id(old: str) -> str:
    return f'jac-{old}'


def is_saba(integrator: str) -> bool:
    return not str(integrator).lower().startswith('ias15')


def jd_to_date(jd: float) -> datetime.datetime:
    from astropy.time import Time

    return Time(float(jd), format='jd').to_datetime()


def solar_cache_name(date: datetime.datetime, moon: bool) -> str:
    stamp = int(date.timestamp())  # IntegrationEngine._solar_system_filename: naive date, local time zone
    return f'cache/solar-moon-{stamp}.bin' if moon else f'cache/solar-{stamp}.bin'


# ------------------------------------------------------------------ sources


class Sources:
    """The source runs' configs and bodies (simulation.json), from data/runs/<id>/run.json or --sources/<id>.json."""

    def __init__(self, extra: Optional[Path]):
        self.extra = extra
        self._cache: Dict[str, Optional[dict]] = {}

    def get(self, run_id: str) -> Optional[dict]:
        if run_id in self._cache:
            return self._cache[run_id]
        out = None
        if self.extra and (self.extra / f'{run_id}.json').exists():
            out = json.load(open(self.extra / f'{run_id}.json'))
        else:
            rj = io.RUNS / run_id / 'run.json'
            info = json.load(open(rj)) if rj.exists() else {}
            path = info.get('simulation_json')
            if path and str(path).endswith('.json') and Path(path).exists() and Path(path).stat().st_size < 300e6:
                sim = json.load(open(path))
                out = {
                    'config': sim['config'],
                    'bodies': [
                        {'name': str(b['name']), 'initial_data': b.get('initial_data'), 'index': i}
                        for i, b in enumerate((sim.get('simulation') or {}).get('bodies') or [])
                    ],
                    'n_bodies': len((sim.get('simulation') or {}).get('bodies') or []),
                    'path': str(path),
                }
            elif info:
                out = {'config': info.get('config') or {}, 'bodies': [], 'n_bodies': None, 'path': None, 'run_json': info}
        self._cache[run_id] = out
        return out


def element_dict(d) -> Optional[Dict[str, float]]:
    """An element dict (a, e, inc, Omega, omega, M) or None (a catalogue id, missing keys)."""
    if not isinstance(d, dict) or not all(k in d for k in ELEMENT_KEYS):
        return None
    try:
        return {k: float(d[k]) for k in ELEMENT_KEYS}
    except (TypeError, ValueError):
        return None


def first_row(example_id: str) -> tuple[Dict[str, float], float]:
    with gzip.open(io.EXAMPLES / example_id / 'series.csv.gz', 'rt') as f:
        df = pd.read_csv(f, nrows=2)
    row = df.iloc[0]
    return {k: float(row[k]) for k in ELEMENT_KEYS}, float(row['t_yr'])


def same_start(a: Dict[str, float], b: Dict[str, float]) -> bool:
    """Two element dicts agree to the 12 digits of the saved series (angles modulo 2 pi)."""
    for k in ELEMENT_KEYS:
        x, y = a[k], b[k]
        if k in ('inc', 'Omega', 'omega', 'M'):
            d = abs(np.angle(np.exp(1j * (x - y))))
        else:
            d = abs(x - y) / max(abs(x), 1e-12)
        if d > 1e-9:
            return False
    return True


def planet_set(meta: dict, example_id: str) -> List[str]:
    """The planets the example reads: its planets.csv.gz and its run's file (mmr.io: planets_run before run_id)."""
    names = set()
    own = io.EXAMPLES / example_id / 'planets.csv.gz'
    files = [own] if own.exists() else []
    prov = meta.get('provenance') or {}
    run = prov.get('planets_run_id') or prov.get('run_id')
    run_file = io.RUNS / str(run) / 'planets.csv.gz'
    if run_file.exists():
        files.append(run_file)
    for f in files:
        cols = pd.read_csv(f, nrows=0).columns
        names |= {c.split('.', 1)[0] for c in cols if '.' in c}
    return [p for p in ALL_PLANETS + ['Moon'] if p in names]


def time_grid(meta: dict, src: Optional[dict], n_rows: int, t_last: float) -> tuple[float, int, str]:
    """(tmax in REBOUND units, Nout, how) of the source run."""
    reg = meta.get('regime') or {}
    cfg = (src or {}).get('config') or {}
    rj = (src or {}).get('run_json') or {}
    factor = int(((reg.get('decimation') or {}).get('factor')) or 1)
    nout = reg.get('source_Nout') or cfg.get('Nout') or rj.get('Nout') or ((n_rows - 1) * factor + 1)
    if cfg.get('tmax') is not None:
        return float(cfg['tmax']), int(nout), 'source config tmax'
    if rj.get('tmax') is not None:
        return float(rj['tmax']), int(nout), 'run.json tmax'
    if rj.get('span_yr') is not None:
        return float(rj['span_yr']) * 2 * np.pi, int(nout), 'run.json span_yr x 2 pi (integrate.py)'
    # The last bit of tmax moves every output time, and an ias15 run that stops elsewhere is another trajectory
    # (a chaotic one leaves the old record): a span saved as 999.9999999999999 was YEARS x 2 pi with YEARS = 1000
    span = round(float(t_last), 3)
    if abs(span - t_last) < 1e-9 * max(1.0, abs(span)):
        return span * 2 * np.pi, int(nout), 'saved t_yr[-1] rounded to 1e-3 yr, x 2 pi'
    return float(t_last) * 2 * np.pi, int(nout), 'saved t_yr[-1] x 2 pi'


def check_grid(example_id: str, tmax: float, nout: int, factor: int) -> float:
    """Max |t_saved - t_grid| over the saved rows, in units of the saved step."""
    with gzip.open(io.EXAMPLES / example_id / 'series.csv.gz', 'rt') as f:
        t = pd.read_csv(f, usecols=['t_yr'])['t_yr'].to_numpy(float)
    grid = np.linspace(0.0, tmax, nout)[::factor] / (2 * np.pi)
    if len(grid) != len(t):
        return float('inf')
    step = abs(np.median(np.diff(t)))
    return float(np.max(np.abs(grid - t)) / step)


# ------------------------------------------------------------------ plan


def classifier_overrides(meta: dict) -> Dict[str, Any]:
    """The in-run classification's settings (they change no record): the NEA trio when the source used it, and the
    secular angle settings (they shape the in-run src_angle)."""
    cfg = meta.get('classifier_config') or {}
    out: Dict[str, Any] = {}
    if cfg.get('oscillations_cutoff') == 0.01 and cfg.get('libration_period_min') == 50.0:
        out.update(oscillations_cutoff=0.01, periodogram_frequency_max=0.02, libration_period_min=50.0)
    for k in ('secular_angle_mode', 'secular_phase_window'):
        if cfg.get(k) is not None:
            out[k] = cfg[k]
    if meta.get('resonance_type') == 'secular':
        phases = str((meta.get('regime') or {}).get('secular_phases') or 'linear')
        out['secular_planet_phases'] = 'measured' if phases.startswith('measured') else 'linear'
    return out


def integration_overrides(src: Optional[dict]) -> Dict[str, Any]:
    cfg = (src or {}).get('config') or {}
    out = {}
    for k in ('integration_corrector', 'integration_safe_mode'):
        if cfg.get(k) is not None:
            out[k] = cfg[k]
    return out


def batch_of(src: dict, name: str) -> tuple[List[dict], str]:
    """The bodies of `name`'s Simulation in a package run, and how the composition was found."""
    cfg = src.get('config') or {}
    bodies = src.get('bodies') or []
    n_total = src.get('n_bodies') or len(bodies)
    by_name = {b['name']: b for b in bodies}
    me = by_name[name]
    enabled = bool(cfg.get('batch_enabled'))
    threshold = cfg.get('batch_threshold') or 0
    if not enabled or n_total <= threshold:
        if len(bodies) != n_total:
            raise LookupError(f'{name}: unbatched run of {n_total} bodies, only {len(bodies)} known')
        return bodies, f'whole Simulation of the unbatched run ({n_total} bodies)'
    size = cfg.get('batch_size')
    if size is None:
        size = min(50, max(1, n_total // (int(cfg.get('n_cores') or 1) * 2)))
    k = int(me['index']) // int(size)
    members = [b for b in bodies if int(b['index']) // int(size) == k]
    if len(members) != min(size, n_total - k * size):
        raise LookupError(f'{name}: batch {k} of size {size} has {len(members)} known bodies')
    return members, f'batch {k} (size {size}) of {n_total} bodies, body order of simulation.json'


def clone_members(meta: dict) -> List[dict]:
    """The clone batch of a clone example, elements <x>_start of the ensemble CSV."""
    members = meta['source_extra']['batch']['members']
    parent = members[0].split('~')[0]
    df = pd.read_csv(CLONE_ENSEMBLES / f'ensemble-{parent}.csv', dtype={'name': str})
    out = []
    for m in members:
        r = df[df['name'] == m]
        if len(r) != 1:
            raise LookupError(f'{m} not in ensemble-{parent}.csv')
        r = r.iloc[0]
        out.append({'name': m, 'initial_data': {k: float(r[f'{k}_start']) for k in ELEMENT_KEYS}})
    return out


def build_plan(only: Optional[List[str]], sources: Sources) -> tuple[List[dict], List[dict], List[dict]]:  # noqa: C901
    """(tasks, example rows, unreproducible rows)."""
    ids = io.list_examples() if not only else only
    rows, skipped = [], []
    groups: Dict[str, Dict[str, Any]] = {}
    for eid in ids:
        meta = io.read_meta(eid)
        prov = meta.get('provenance') or {}
        reg = meta.get('regime') or {}
        old_run = str(prov.get('run_id'))
        if old_run in UNREPRODUCIBLE_RUNS:
            skipped.append(dict(example_id=eid, run_id=old_run, why=UNREPRODUCIBLE_RUNS[old_run]))
            continue
        name = str(meta['name'])
        src = sources.get(old_run)
        row0, t0 = first_row(eid)
        if t0 != 0.0:
            raise ValueError(f'{eid}: the series starts at t = {t0}, not 0')
        start, how = None, None
        clone_batch = None
        if (meta.get('source_extra') or {}).get('batch') and not is_saba(str(reg['integrator'])):
            # the clone run read its starts with pandas from the ensemble CSV (its parser can differ from JSON's in the
            # last bit, and a chaotic co-orbital leaves the record within 400 yr): every member from there, as it did
            clone_batch = clone_members(meta)
            start = next(m['initial_data'] for m in clone_batch if m['name'] == name)
            how = 'ensemble CSV <x>_start read by pandas, as the clone run read it (source_extra.batch)'
        elif element_dict(meta.get('initial_elements')):
            start, how = element_dict(meta['initial_elements']), 'meta.initial_elements'
        elif element_dict((meta.get('source_extra') or {}).get('initial_elements')):
            start, how = element_dict(meta['source_extra']['initial_elements']), 'meta.source_extra.initial_elements'
        else:
            body = next((b for b in (src or {}).get('bodies', []) if b['name'] == name), None)
            if body is not None and element_dict(body.get('initial_data')):
                start, how = (
                    element_dict(body['initial_data']),
                    f'source simulation.json initial_data ({(src or {}).get("path")})',
                )
        start_check = None
        if start is not None:
            start_check = same_start(start, row0)
            if not start_check:
                raise ValueError(f'{eid}: {how} differs from the first saved row {row0} vs {start}')
        else:
            start, how = row0, 'first row of the saved series (t = 0, 12 significant digits)'
        with gzip.open(io.EXAMPLES / eid / 'series.csv.gz', 'rt') as f:
            tcol = pd.read_csv(f, usecols=['t_yr'])['t_yr'].to_numpy(float)
        factor = int(((reg.get('decimation') or {}).get('factor')) or 1)
        tmax, nout, grid_how = time_grid(meta, src, len(tcol), tcol[-1])
        grid_err = check_grid(eid, tmax, nout, factor)
        if not grid_err < 1e-6:
            raise ValueError(f'{eid}: grid tmax {tmax} Nout {nout} factor {factor} does not give the saved t_yr ({grid_err})')
        integrator = str(reg['integrator'])
        moon = bool(reg.get('moon'))
        # composition
        companions: List[dict] = []
        if is_saba(integrator):
            composition = 'fixed step: packed with other bodies of the run (test particles do not interact)'
            key = f'{old_run}::saba'
        elif clone_batch is not None:
            members = clone_batch
            companions = [m for m in members if m['name'] != name]
            composition = f'clone batch of {len(members)} (source_extra.batch)'
            key = f'{old_run}::' + ','.join(sorted(m['name'] for m in members))
        elif src and src.get('bodies') and any(b['name'] == name for b in src['bodies']):
            members, composition = batch_of(src, name)
            companions = [{'name': b['name'], 'initial_data': element_dict(b['initial_data'])} for b in members if b['name'] != name]
            if any(c['initial_data'] is None for c in companions):
                raise ValueError(f'{eid}: a companion without element initial_data')
            key = f'{old_run}::' + ','.join(sorted(b['name'] for b in members))
        elif old_run.startswith('bench2-') or (src or {}).get('run_json', {}).get('kind') == 'integrate':
            composition = 'alone (integrate.py ran one ias15 body per Simulation)'
            key = f'{old_run}::{name}'
        else:
            composition = 'unknown (the source run is not reachable): alone'
            key = f'{old_run}::{name}'
        g = groups.setdefault(
            key,
            dict(
                group=old_run,
                run_id=new_run_id(old_run),
                epoch_jd=float(reg['epoch_jd']),
                integrator=integrator,
                dt=float(reg['dt']) if reg.get('dt') is not None else 1.0,
                tmax=tmax,
                Nout=nout,
                moon=moon,
                integration=integration_overrides(src),
                classifier={},
                bodies={},
                companions={c['name']: c['initial_data'] for c in companions},
                composition=composition,
                grid=grid_how,
            ),
        )
        for k2, v2 in (
            ('epoch_jd', float(reg['epoch_jd'])),
            ('integrator', integrator),
            ('tmax', tmax),
            ('Nout', nout),
            ('moon', moon),
        ):
            if g[k2] != v2:
                raise ValueError(f'{eid}: {k2} {v2} differs from its run group {key} ({g[k2]})')
        g['companions'].update({c['name']: c['initial_data'] for c in companions})
        for k2, v2 in classifier_overrides(meta).items():
            if g['classifier'].get(k2, v2) != v2:
                raise ValueError(f'{eid}: classifier {k2} {v2} differs from its run group {key} ({g["classifier"][k2]})')
            g['classifier'][k2] = v2
        b = g['bodies'].setdefault(name, dict(name=name, elements=start, start=how, examples=[]))
        if b['elements'] != start:
            raise ValueError(f'{eid}: two starts for {name} in {key}')
        ex = dict(
            example_id=eid,
            resonance=meta['resonance'],
            rtype=meta['rtype'],
            resonance_type=meta.get('resonance_type'),
            decimation_factor=factor,
            planets=planet_set(meta, eid),
            free_omega=(io.EXAMPLES / eid / 'free_omega.csv.gz').exists(),
        )
        b['examples'].append(ex)
        rows.append(
            dict(
                example_id=eid,
                rtype=meta['rtype'],
                old_run=old_run,
                group=key,
                integrator=integrator,
                span_yr=tmax / (2 * np.pi),
                Nout=nout,
                factor=factor,
                moon=moon,
                start=how,
                start_check=start_check,
                composition=composition,
                n_companions=len(companions),
                planets='+'.join(ex['planets']),
            )
        )

    tasks = []
    for key, g in groups.items():
        names = sorted(g['bodies'])
        chunks = [names[i : i + SABA_CHUNK] for i in range(0, len(names), SABA_CHUNK)] if key.endswith('::saba') else [names]
        companions = {n: el for n, el in g['companions'].items() if n not in g['bodies']}
        for chunk in chunks:
            base = io.safe_token(key.split('::')[0])
            tid = f'{base}__{io.safe_token(chunk[0])}' + (f'+{len(chunk) - 1}' if len(chunk) > 1 else '')
            n = len(chunk) + len(companions)
            span = g['tmax'] / (2 * np.pi)
            weight = span * (1 + 0.15 * n) * (1 if is_saba(g['integrator']) else 20) * (3 if g['moon'] else 1)
            tasks.append(
                dict(
                    task_id=tid,
                    weight=weight,
                    **{k: v for k, v in g.items() if k not in ('bodies', 'companions')},
                    companions=companions,
                    bodies=[g['bodies'][nm] for nm in chunk],
                )
            )
    ids_seen = [t['task_id'] for t in tasks]
    if len(set(ids_seen)) != len(ids_seen):
        raise ValueError('task ids collide')
    tasks.sort(key=lambda t: -t['weight'])
    return tasks, rows, skipped


def new_examples(path: Path) -> List[dict]:
    """Tasks for examples that do not exist yet: CSV example_id, name, resonance, rtype, span_yr, step_yr. AstDyS
    osculating elements at their catalogue epoch; integrator and dt by the package dry-run rule (ias15 for a
    crosser or an NEA, else SABA(10,6,4) with dt = min(1, P / steps, tau_peri / steps) in REBOUND units)."""
    import integrate as ig
    from resonances.config import config as cfg_store  # noqa: F401  (loads .env.dist)
    from resonances.simulation import dry_run
    from resonances.simulation.config import SimulationConfig

    dry = SimulationConfig(save=None, plot=None, save_summary=False, _skip_path_verification=True)
    df = pd.read_csv(path, dtype=str)
    els = ig.Elements()
    tasks = []
    for r in df.itertuples(index=False):
        got = els.astdys(r.name)
        if got is None:
            raise LookupError(f'{r.name}: not in AstDyS')
        el, epoch, source = got
        q, big_q = el['a'] * (1 - el['e']), el['a'] * (1 + el['e'])
        crossing = dry_run.crossing_planets(q, big_q, dry.dryrun_hill_margin)
        rec = dry_run.recommend_integrator(el['a'], el['e'], crossing, 1.0 / (2 * np.pi), dry)
        integrator = 'ias15' if rec['integrator'].lower().startswith('ias15') else 'SABA(10,6,4)'
        dt = 1.0 if integrator == 'ias15' else float(min(1.0, rec['dt_yr'] * 2 * np.pi))
        span, step = float(r.span_yr), float(r.step_yr)
        nout = int(round(span / step)) + 1
        run = f'jac-run2-{"saba" if integrator != "ias15" else "ias15"}-{span / 1000:g}kyr-{step:g}yr-jd{epoch:.1f}'
        tasks.append(
            dict(
                task_id=f'{io.safe_token(run)}__{io.safe_token(r.name)}',
                weight=span * (1 if integrator != 'ias15' else 20),
                group=run,
                run_id=run,
                epoch_jd=epoch,
                integrator=integrator,
                dt=dt,
                tmax=span * 2 * np.pi,
                Nout=nout,
                moon=False,
                integration={},
                classifier={},
                companions={},
                composition='alone (new example)',
                grid='span x 2 pi',
                bodies=[
                    dict(
                        name=r.name,
                        elements=el,
                        start=source,
                        examples=[
                            dict(
                                example_id=r.example_id,
                                resonance=r.resonance,
                                rtype=r.rtype,
                                resonance_type='mmr',
                                decimation_factor=1,
                                planets=ALL_PLANETS,
                                free_omega=False,
                                new=True,
                                candidate_id=getattr(r, 'candidate_id', None),
                                integrator_why=rec['why'],
                            )
                        ],
                    )
                ],
            )
        )
    return tasks


# ------------------------------------------------------------------ worker


class _Shadow:
    """Wraps the run's ElementsFrame: the package reads the frame's orbits, and the heliocentric a, e, lambda of every
    test particle are kept beside them (the same integration, read twice)."""

    def __init__(self, frame, nout: int):
        self.frame = frame
        self.sim = frame.sim
        self.n_massive = frame.n_massive
        self.data = np.full((nout, max(self.sim.N - self.n_massive, 0), 3), np.nan)
        self.i = 0

    def orbits(self):
        orbits = self.frame.orbits()
        helio = orbits if self.frame.frame == 'heliocentric' else self.sim.orbits(primary=self.sim.particles[0])
        if self.i < len(self.data):
            for j in range(self.n_massive, self.sim.N):
                o = helio[j - 1]
                self.data[self.i, j - self.n_massive] = (o.a, o.e, o.l)
        self.i += 1
        return orbits

    def __getattr__(self, name):
        return getattr(self.frame, name)


SHADOW: Dict[str, _Shadow] = {}


def _install_shadow(nout: int) -> None:
    import resonances.simulation.integration as integration

    real = integration.engine_frame

    def engine_frame(engine, sim=None):
        frame = real(engine, sim)
        SHADOW['frame'] = _Shadow(frame, nout)
        return SHADOW['frame']

    integration.engine_frame = engine_frame


def trajectory_check(old: Optional[pd.DataFrame], t_new: np.ndarray, shadow: np.ndarray) -> Dict[str, Any]:
    """The new integration's heliocentric a, e, lambda against the saved (old) series at the saved times."""
    if old is None:
        return {'compared': False, 'why': 'no saved series'}
    t_old = old['t_yr'].to_numpy(float)
    step = float(np.median(np.diff(t_new)))
    idx = np.searchsorted(t_new, t_old - 0.25 * step)
    idx = np.clip(idx, 0, len(t_new) - 1)
    ok = np.abs(t_new[idx] - t_old) < 1e-6 * max(step, 1e-9) + 1e-9
    if not ok.all():
        return {'compared': False, 'why': f'{int((~ok).sum())} saved times not on the new grid'}
    a, e, lam = shadow[idx, 0], shadow[idx, 1], shadow[idx, 2]
    out: Dict[str, Any] = {'compared': True, 'rows': int(len(idx))}
    out['max_da_rel'] = float(np.nanmax(np.abs(a - old['a'].to_numpy(float)) / np.abs(old['a'].to_numpy(float))))
    out['max_de'] = float(np.nanmax(np.abs(e - old['e'].to_numpy(float))))
    if 'mean_longitude' in old and old['mean_longitude'].notna().all():
        dl = np.abs(np.angle(np.exp(1j * (lam - old['mean_longitude'].to_numpy(float)))))
        out['max_dlambda_rad'] = float(np.nanmax(dl))
        over = np.nonzero(dl > DIVERGED_RAD)[0]
        out['t_diverged_yr'] = float(t_old[over[0]]) if len(over) else None
    else:
        out['max_dlambda_rad'] = None
        out['t_diverged_yr'] = None
    out['reproduced'] = bool(out.get('t_diverged_yr') is None and out['max_de'] < 1e-4)
    return out


def _old_series(example_id: str, old_root: Optional[str]) -> Optional[pd.DataFrame]:
    if not old_root:
        return None
    path = Path(old_root) / 'examples' / example_id / 'series.csv.gz'
    if not path.exists():
        return None
    return pd.read_csv(path)


def _old_meta(example_id: str, old_root: Optional[str]) -> Optional[dict]:
    if not old_root:
        return None
    path = Path(old_root) / 'examples' / example_id / 'meta.json'
    return json.load(open(path)) if path.exists() else None


class _SecularRun:
    """The two things extract_existing.secular_angles reads of a run."""

    def __init__(self, date: datetime.datetime, config: dict):
        self._date = date
        self.config = config

    def epoch(self):
        return self._date


def _planets_code(planets: List[str]) -> str:
    return '' if planets == ALL_PLANETS else '~' + ''.join(p[:2] for p in planets)


def _write_planets(run_id: str, frame: pd.DataFrame, wait_s: float = 3600) -> Path:
    """data/runs/<run_id>/planets.csv.gz once (the first task to take the lock); the others wait for it."""
    run_dir = io.RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / 'planets.csv.gz'
    if target.exists():
        return target
    lock = run_dir / 'planets.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        io.write_csv_gz(target, frame)
        lock.unlink(missing_ok=True)
        return target
    except FileExistsError:
        t0 = time.time()
        while not target.exists():
            if time.time() - t0 > wait_s:
                raise TimeoutError(f'{target} not written within {wait_s} s')
            time.sleep(5)
        time.sleep(2)
        return target


def run_task(task: dict, opts: dict) -> dict:  # noqa: C901 - one linear driver
    os.chdir(REPO)
    root = Path(opts['root'])
    io.DATA = root
    io.EXAMPLES = root / 'examples'
    io.RUNS = root / 'runs'
    import integrate as ig

    frame = opts['frame']
    _install_shadow(int(task['Nout']))
    import resonances

    t0 = time.time()
    date = jd_to_date(task['epoch_jd'])
    cache = REPO / solar_cache_name(date, task['moon'])
    if not cache.exists():
        raise FileNotFoundError(f'{cache}: the solar-system cache of the run date is missing (never refetched in a worker)')
    task_dir = root / 'package' / io.safe_token(task['group']) / task['task_id']
    if task_dir.exists():
        shutil.rmtree(task_dir)
    task_dir.mkdir(parents=True)
    sim = resonances.Simulation(
        name=task['task_id'],
        date=date,
        source='astdys',
        integrator=task['integrator'],
        dt=task['dt'],
        tmax=task['tmax'],
        Nout=task['Nout'],
        solar_system_moon=task['moon'],
        save='all',
        save_summary=True,
        save_planets='all',
        plot=None,
        save_path=str(task_dir),
        plot_path=str(task_dir),
        data_folder='',
        batch_enabled=False,
        elements_frame=frame,
        **task['integration'],
        **task['classifier'],
    )
    c = sim.config
    assert c.elements_frame == frame, c.elements_frame
    assert c.integrator == task['integrator'] and float(c.dt) == float(task['dt']), (c.integrator, c.dt)
    assert int(c.Nout) == int(task['Nout']) and float(c.tmax) == float(task['tmax']), (c.Nout, c.tmax)
    assert bool(c.solar_system_moon) == bool(task['moon'])
    for k, v in {**task['integration'], **task['classifier']}.items():
        assert getattr(c, k) == v, (k, getattr(c, k), v)
    sim_jd = io.date_to_jd(c.date)
    assert abs(sim_jd - task['epoch_jd']) < 1e-6, (sim_jd, task['epoch_jd'])
    for b in task['bodies']:
        sim.add_body(dict(b['elements'], epoch_jd=task['epoch_jd']), [ex['resonance'] for ex in b['examples']], name=b['name'])
    for name, el in task['companions'].items():
        sim.add_body(dict(el, epoch_jd=task['epoch_jd']), [], name=name)
    sim.create_solar_system()
    t_setup = time.time()
    sim.run()
    t_run = time.time()
    if len(sim.times) != int(task['Nout']):
        raise AssertionError(f'{len(sim.times)} outputs, expected {task["Nout"]}')
    shadow = SHADOW['frame']
    if shadow.i != len(sim.times):
        raise AssertionError(f'the frame was read {shadow.i} times for {len(sim.times)} outputs')

    # package output: keep the tables and the examples' series, drop periodograms and companions' series
    for f in task_dir.glob('*periodogram*'):
        f.unlink()
    for name in task['companions']:
        for f in task_dir.glob(f'data-{name}.csv'):
            f.unlink()
    ig.gzip_package_output(task_dir)
    pframe = ig.planets_frame(sim)

    t_yr = sim.times / (2 * np.pi)
    commit = opts.get('commit') or io.package_commit()
    massive = list(sim.integration_engine.massive_bodies)
    n_massive = len(massive)
    results = []
    for b in task['bodies']:
        body = next(x for x in sim.bodies if x.name == b['name'])
        column = body.index_in_simulation - n_massive
        for ex in b['examples']:
            try:
                results.append(
                    _write_one(
                        task,
                        opts,
                        ex,
                        b,
                        body,
                        column,
                        sim,
                        shadow,
                        pframe,
                        t_yr,
                        date,
                        cache,
                        task_dir,
                        commit,
                        massive,
                        t0,
                        t_setup,
                        t_run,
                    )
                )
            except Exception as exc:  # the integration is kept in task_dir: one bad example does not lose the others
                results.append(dict(example_id=ex['example_id'], status=None, check={}, error=''.join(traceback.format_exception(exc))))
    errors = [r['example_id'] for r in results if r.get('error')]
    if not errors:
        for f in task_dir.glob('data-planet-*.csv.gz'):
            f.unlink()
    marker = dict(
        task_id=task['task_id'],
        group=task['group'],
        frame=frame,
        wall_s=round(time.time() - t0, 1),
        errors=errors,
        integrate_s=round(t_run - t_setup, 1),
        examples=results,
        finished=datetime.datetime.now().isoformat(timespec='seconds'),
    )
    io.write_json(root / ('done' if not errors else 'partial') / f'{task["task_id"]}.json', marker)
    if errors:
        raise RuntimeError(f'{task["task_id"]}: examples not written: {errors} (see partial/{task["task_id"]}.json)')
    return marker


def _write_one(
    task, opts, ex, b, body, column, sim, shadow, pframe, t_yr, date, cache, task_dir, commit, massive, t0, t_setup, t_run
):  # noqa: C901
    """Write one example of a finished task (run_task's second half)."""
    import integrate as ig
    import extract_existing as ext
    import resonances
    from resonances.lidov_kozai.lidov_kozai_resonance import LidovKozaiResonance

    frame = opts['frame']
    c = sim.config
    res = resonances.create_resonance(ex['resonance'])
    key = res.to_s()
    old_meta = _old_meta(ex['example_id'], opts.get('old_root')) or {}
    old = _old_series(ex['example_id'], opts.get('old_root'))
    check = trajectory_check(old, t_yr, shadow.data[:, column, :])
    cols = {
        't_yr': t_yr,
        'a': body.axis,
        'e': body.ecc,
        'inc': body.inc,
        'Omega': body.Omega,
        'omega': body.omega,
        'varpi': body.varpi,
        'M': body.M,
        'mean_longitude': body.longitude,
    }
    angles: Dict[str, Any]
    decimation = None
    phases = None
    factor = int(ex['decimation_factor'])
    if res.type == 'secular':
        cfg = {
            'secular_planet_phases': task['classifier'].get('secular_planet_phases', 'linear'),
            'secular_phase_window': task['classifier'].get('secular_phase_window'),
        }
        raw, reduced, phases, epoch_years = ext.secular_angles(cols, key, _SecularRun(date, cfg), pframe)
        cols['angle_raw'] = raw
        cols['angle_reduced'] = reduced
        cols['src_angle'] = np.asarray(body.angles_unwrapped[key], dtype=float)
        _, decimation = ext.decimation_factor(t_yr, {'varpi': body.varpi, 'Omega': body.Omega, 'angle_raw': raw, 'angle_reduced': reduced})
        decimation.update(factor=factor, step_yr=decimation['source_step_yr'] * factor, rule='the factor of the previous record')
        angles = {
            'angle_raw': 'body osculating varpi/Omega (Omega from the invariable plane) against planet mode longitudes; not reduced '
            '(extract_existing.secular_angles, remove_forced=False)',
            'angle_reduced': 'same with the forced terms not in the angle removed: what the package classifies',
            'src_angle': f'the in-run classified angle body.angles_unwrapped[{key!r}] (package {commit})',
            'phases': phases,
            'epoch_years_from_J2000': epoch_years,
            'computed_with_commit': commit,
            'check': {'reduced_vs_src_angle': ext.circ_diff_deg(reduced, cols['src_angle'])},
        }
    else:
        cols['angle_raw'] = np.asarray(body.angles_unwrapped[key], dtype=float)
        angles = {'angle_raw': f'body.angles_unwrapped[{key!r}]: unwrapped resonant angle as integrated, no filter'}
        if res.type == 'lidov_kozai':
            angles['angle_raw'] = (
                f'body.angles_unwrapped[{key!r}] after the run: omega in the ZLK_ANGLE_FRAME plane '
                f'({c.analysis_settings.zlk_angle_frame}), written back by the analysis (Simulation._store_zlk_angle); the '
                'classifier rebuilds it from omega, inc, Omega (ecliptic columns) and does not read this column'
            )
    series = pd.DataFrame(cols)
    if factor > 1:
        series = series.iloc[::factor].reset_index(drop=True)
    for col in ('a', 'e', 'angle_raw'):
        if not np.all(np.isfinite(series[col].to_numpy())):
            raise ValueError(f'{ex["example_id"]}: non-finite {col}')
    status = body.statuses.get(key)
    tt = series['t_yr'].to_numpy()
    meta = copy.deepcopy(old_meta) if old_meta else {}
    regime = dict(meta.get('regime') or {})
    regime.update(
        integrator=task['integrator'],
        dt=task['dt'],
        span_yr=float(tt[-1] - tt[0]),
        step_yr=float(np.median(np.diff(tt))),
        direction='forward',
        epoch_jd=task['epoch_jd'],
        epoch_date=c.date.isoformat(),
        planets=[p for p in massive if p != 'Sun'],
        moon=bool(task['moon']),
        elements_frame=frame,
        source_Nout=int(task['Nout']),
        secular_phases=phases,
        decimation=decimation,
        times_check='years (Simulation.times / 2pi, reintegrate.py)',
    )
    if ex.get('new'):
        regime['elements_source'] = b['start']
        regime['integrator_why'] = ex.get('integrator_why')
    previous = meta.get('provenance')
    planets_run = None
    own_planets = None
    planets_check = None
    if ex['planets']:
        keep = ['t_yr'] + [col for col in pframe.columns if col.split('.', 1)[0] in ex['planets']]
        sub = pframe[keep].iloc[::factor].reset_index(drop=True)
        planets_run = f'{task["run_id"]}{_planets_code(ex["planets"])}'
        target = _write_planets(planets_run, sub)
        planets_check = ig.compare_planets(sub, target)
        if not (planets_check.get('same_grid') and planets_check['max_dl_rad'] <= PLANETS_TOL_RAD):
            own_planets, planets_run = sub, None
        else:
            run_json = io.RUNS / planets_run / 'run.json'
            if not run_json.exists():
                io.write_json(
                    run_json,
                    {
                        'run_id': planets_run,
                        'kind': 'reintegrate',
                        'script': SCRIPT,
                        'source_dir': str(task_dir.parent),
                        'package_commit': commit,
                        'epoch_date': c.date.isoformat(),
                        'epoch_jd': task['epoch_jd'],
                        'integrator': task['integrator'],
                        'dt': task['dt'],
                        'tmax': task['tmax'],
                        'Nout': task['Nout'],
                        'moon': task['moon'],
                        'elements_frame': frame,
                        'planets': ex['planets'],
                        'solar_system_cache': {'path': solar_cache_name(date, task['moon']), 'sha1': ig.sha1_of(cache)},
                        'planets_file': 'planets.csv.gz',
                        'previous_run_id': task['group'],
                        'created': CREATED,
                    },
                )
    meta.update(
        candidate_id=meta.get('candidate_id', ex.get('candidate_id')),
        name=b['name'],
        resonance=key,
        rtype=ex['rtype'],
        resonance_type=res.type,
        regime=regime,
        initial_elements=dict(b['elements'], epoch_jd=task['epoch_jd'], units='au, rad; heliocentric ecliptic J2000', start=b['start']),
        angles=angles,
    )
    meta['provenance'] = {
        'run_id': task['run_id'],
        **({'planets_run_id': planets_run} if planets_run else {}),
        'task_id': task['task_id'],
        'task_bodies': [x['name'] for x in task['bodies']],
        'task_companions': sorted(task['companions']),
        'source_files': [{'path': str(task_dir / f'data-{b["name"]}.csv.gz'), 'size': None, 'sha256': None}],
        'source_columns': {k: f'body.{k}' for k in cols},
        'derived': [],
        'source_package_commit': commit,
        'solar_system_cache': {'path': solar_cache_name(date, task['moon']), 'sha1': ig.sha1_of(cache)},
        'planets_check': planets_check,
        'reintegration': {
            'script': SCRIPT,
            'created': CREATED,
            'finished': datetime.datetime.now().isoformat(timespec='seconds'),
            'frame': frame,
            'previous_run_id': task['group'],
            'start': b['start'],
            'composition': task['composition'],
            'time_grid': task['grid'],
            'trajectory_check': check,
            'wall_s_task': round(t_run - t0, 1),
            'wall_s_integration': round(t_run - t_setup, 1),
            'host': os.uname().nodename,
        },
        **({'previous_record': previous} if previous else {}),
    }
    labels = dict(meta.get('labels') or {})
    labels['source_status'] = None if status is None else str(status)
    meta['labels'] = labels
    gate = body.free_gates.get(key) if hasattr(body, 'free_gates') else None
    extra = dict(meta.get('source_extra') or {})
    extra['reintegration_libration'] = ig.flat_libration(body.librations.get(key))
    if gate is not None and isinstance(res, LidovKozaiResonance):
        extra['reintegration_free_gate'] = {'outcome': str(gate.outcome), 'matches': list(gate.matches), 'detail': gate.detail}
    meta['source_extra'] = extra
    if ex.get('new'):
        meta.setdefault('classifier_config', {})
        meta.setdefault('labels', {})
    files = {}
    notes = []
    free = task_dir / f'{b["name"]}-omega-free.csv.gz'
    if ex['free_omega']:
        if free.exists():
            files['free_omega.csv.gz'] = free
        else:
            notes.append('the previous record had free_omega.csv.gz; this run wrote none')
            meta['provenance']['reintegration']['notes'] = notes
    io.write_example(ex['example_id'], series, meta, planets_run_id=planets_run, planets=own_planets, extra_files=files)
    return dict(example_id=ex['example_id'], status=labels['source_status'], rows=len(series), check=check, notes=notes)


# ------------------------------------------------------------------ main


def main() -> int:  # noqa: C901
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--out', required=True)
    p.add_argument('--sources', default=None)
    p.add_argument('--only', default=None)
    p.add_argument('--new', default=None, help='CSV of new examples (example_id,name,resonance,rtype,span_yr,step_yr[,candidate_id])')
    r = sub.add_parser('run')
    r.add_argument('--plan', required=True)
    r.add_argument('--root', required=True, help='data root the examples are written to (never benchmark/data)')
    r.add_argument('--old-root', default=str(io.DATA), help='data root of the previous records (trajectory check)')
    r.add_argument('--frame', default='jacobi', choices=['jacobi', 'heliocentric'])
    r.add_argument('--workers', type=int, default=4)
    r.add_argument('--groups', default=None)
    r.add_argument('--tasks', default=None)
    r.add_argument('--exclude-groups', default=None)
    r.add_argument('--limit', type=int, default=None)
    r.add_argument('--force', action='store_true')
    r.add_argument('--commit', default=None, help='package commit recorded in meta (the shipped tree)')
    q = sub.add_parser('compare')
    q.add_argument('--root', required=True)
    q.add_argument('--out', required=True)
    args = ap.parse_args()
    os.chdir(REPO)

    if args.cmd == 'plan':
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        sources = Sources(Path(args.sources) if args.sources else None)
        tasks, rows, skipped = build_plan(args.only.split(',') if args.only else None, sources)
        if args.new:
            tasks += new_examples(Path(args.new))
            tasks.sort(key=lambda t: -t['weight'])
        io.write_json(out / 'plan.json', {'created': CREATED, 'tasks': tasks})
        pd.DataFrame(rows).to_csv(out / 'plan.csv', index=False)
        pd.DataFrame(skipped).to_csv(out / 'unreproducible.csv', index=False)
        caches = sorted({solar_cache_name(jd_to_date(t['epoch_jd']), t['moon']) for t in tasks})
        (out / 'caches.txt').write_text('\n'.join(caches) + '\n')
        io.log(f'{len(tasks)} tasks, {len(rows)} examples (+ new), {len(skipped)} unreproducible; caches: {caches}')
        return 0

    if args.cmd == 'compare':
        root = Path(args.root)
        out = []
        for d in sorted((root / 'examples').iterdir()):
            if not (d / 'meta.json').exists():
                continue
            m = json.load(open(d / 'meta.json'))
            rr = m['provenance'].get('reintegration') or {}
            ck = rr.get('trajectory_check') or {}
            out.append(
                dict(
                    example_id=d.name,
                    frame=rr.get('frame'),
                    start=rr.get('start'),
                    composition=rr.get('composition'),
                    status=m['labels'].get('source_status'),
                    **{f'chk_{k}': v for k, v in ck.items()},
                )
            )
        pd.DataFrame(out).to_csv(args.out, index=False)
        io.log(f'{len(out)} examples -> {args.out}')
        return 0

    root = Path(args.root).resolve()
    if root == (io.BENCH / 'data').resolve():
        ap.error('--root must not be benchmark/data: the previous records stay until the comparison is made')
    plan = json.load(open(args.plan))
    tasks = plan['tasks']
    if args.groups:
        keep = set(args.groups.split(','))
        tasks = [t for t in tasks if t['group'] in keep]
    if args.exclude_groups:
        drop = set(args.exclude_groups.split(','))
        tasks = [t for t in tasks if t['group'] not in drop]
    if args.tasks:
        keep = set(args.tasks.split(','))
        tasks = [t for t in tasks if t['task_id'] in keep]
    if not args.force:
        tasks = [t for t in tasks if not (root / 'done' / f'{t["task_id"]}.json').exists()]
    if args.limit:
        tasks = tasks[: args.limit]
    opts = {'root': str(root), 'old_root': args.old_root, 'frame': args.frame, 'commit': args.commit}
    io.log(f'{len(tasks)} tasks on {args.workers} workers, frame {args.frame}, root {root}')
    failed = []
    ctx = multiprocessing.get_context('spawn')
    with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, max_tasks_per_child=1) as pool:
        futures = {pool.submit(run_task, t, opts): t for t in tasks}
        for i, fut in enumerate(cf.as_completed(futures), 1):
            t = futures[fut]
            try:
                res = fut.result()
            except Exception as exc:
                failed.append(t['task_id'])
                fdir = root / 'failed'
                fdir.mkdir(parents=True, exist_ok=True)
                (fdir / f'{t["task_id"]}.txt').write_text(''.join(traceback.format_exception(exc)))
                io.log(f'[{i}/{len(tasks)}] FAILED {t["task_id"]}: {type(exc).__name__}: {exc}')
                continue
            summary = ', '.join(
                f'{e["example_id"]}={e["status"]} (repro {e["check"].get("reproduced")}, dl {e["check"].get("max_dlambda_rad")})'
                for e in res['examples']
            )
            io.log(f'[{i}/{len(tasks)}] {t["task_id"]}: {res["wall_s"]} s; {summary}')
    io.log(f'done; failed: {failed}')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
