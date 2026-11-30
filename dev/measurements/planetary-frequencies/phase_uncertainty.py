"""range_j(T): how far the phase of each planetary mode strays from the linear law over a record of length T.

W28 D5 (card g09-3). For every saved run (`output/*.npz`, written by measure.py: the planets' k, h, q, p every 100 yr)
phi_j(t) is fitted in 5 Myr sliding windows of planet j's own vector against the package's carrier g_j t
(`resonances.secular.planet_modes.mode_phase`, the same fit `SECULAR_PLANET_PHASES=measured` uses), and range_j(T) is
the largest max - min of phi_j over the windows [t, t + T] of that run (`phase_uncertainty.mode_phase_ranges`).
The table is the maximum over the runs; it is written to resonances/data/mode_phase_uncertainty.json with its
provenance (`--write`). A per-run table goes to output/phase_uncertainty.txt.

    uv run python dev/measurements/planetary-frequencies/phase_uncertainty.py [--write]
"""

import argparse
import datetime
import json
import os
import sys

import numpy as np

from resonances.secular.phase_uncertainty import MODE_LABELS, NO_PHASE_MODES, TABLE_PATH, window_ranges
from resonances.secular.planet_modes import DEFAULT_WINDOW, mode_phase

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = ('saba-dt0.5-50myr', 'saba-dt0.25-50myr', 'whfast-3d-20myr')
SPANS_MYR = (0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0)
DECIMATE_TO_YR = 1000.0  # the fit decimates each 5 Myr window to 4000 samples anyway
WINDOW_STEP_YR = 50_000.0  # the start of the sliding window [t, t + T]
# Which windows [t, t + T] count, as (latest start after the epoch, end of the part of the run used) in years:
#   within_20myr  any window inside the first 20 Myr: the span all three runs cover and agree on (SABA 0.5 / 0.25 and
#                 WHFast 3 d give the same phases there), and the longest record of the package; a record of length T
#                 may sit anywhere in it (another epoch, a backward run of the same length is assumed alike);
#   epoch         the window starting at the epoch only (every record the package makes starts there);
#   sliding_all   any window of the run: reaches the jump of the inner modes 22-25 Myr ahead in both SABA runs (g3
#                 by ~125 deg in 2.5 Myr, where the 5 Myr fit no longer follows one line), shown for comparison.
# The table (TABLE_VARIANT) is within_20myr up to 20 Myr and epoch beyond (a record longer than 20 Myr starts at the
# epoch and meets the jump).
VARIANTS = {'within_20myr': (None, 20e6), 'epoch': (0.0, None), 'sliding_all': (None, None)}
TABLE_SPLIT_YR = 20e6


def vectors(d, stride):
    out = {}
    for j in range(8):
        out[f'g{j + 1}'] = d['k'][j, ::stride] + 1j * d['h'][j, ::stride]
        out[f's{j + 1}'] = d['q'][j, ::stride] + 1j * d['p'][j, ::stride]
    return {label: z for label, z in out.items() if label not in NO_PHASE_MODES}


def run_tables(name):
    """{variant: {mode: range_j(T) [deg]}} of one run; the variants differ in where a window may start (VARIANTS)."""
    d = np.load(os.path.join(HERE, 'output', f'{name}.npz'))
    t_all = d['times']
    stride = max(1, int(round(DECIMATE_TO_YR / (t_all[1] - t_all[0]))))
    t = t_all[::stride]
    spans = [s * 1e6 for s in SPANS_MYR]
    phis = {label: mode_phase(t, z, label, DEFAULT_WINDOW) for label, z in vectors(d, stride).items()}
    tables = {}
    for variant, (latest, end) in VARIANTS.items():
        used = t <= t[0] + end + 1e-6 if end is not None else np.ones(len(t), bool)
        tables[variant] = {
            label: np.degrees(window_ranges(t[used], phi[used], spans, WINDOW_STEP_YR, latest)) for label, phi in phis.items()
        }
    return tables, float(t[-1] - t[0]), str(d['integrator']), float(d['dt'])


def table_lines(title, table):
    """A table of range_j(T) [deg] as text lines."""
    lines = [f'\n=== {title} ===', 'mode ' + ' '.join(f'{s:>7g}' for s in SPANS_MYR) + '   (T in Myr)']
    for label in MODE_LABELS:
        if label in table:
            lines.append(f'{label:4s} ' + ' '.join(f'{v:7.2f}' if np.isfinite(v) else '      -' for v in table[label]))
    return lines


def maximum_over_runs(tables, variant):
    """{mode: range_j(T)}: the maximum over the runs (a span longer than a run is nan there), monotone in T."""
    final = {}
    for label in MODE_LABELS:
        if label not in NO_PHASE_MODES:
            maximum = np.nanmax(np.vstack([tables[name][variant][label] for name in RUNS]), axis=0)
            final[label] = [round(float(v), 3) for v in np.maximum.accumulate(maximum)]
    return final


def the_table(finals):
    """within_20myr for T <= TABLE_SPLIT_YR, epoch beyond, monotone in T."""
    split = np.asarray(SPANS_MYR) * 1e6 <= TABLE_SPLIT_YR
    final = {}
    for label in finals['epoch']:
        values = np.where(split, finals['within_20myr'][label], finals['epoch'][label])
        final[label] = [round(float(v), 3) for v in np.maximum.accumulate(values)]
    return final


def payload(final, runs):
    return {
        'spans_yr': [s * 1e6 for s in SPANS_MYR],
        'ranges_deg': final,
        'provenance': {
            'what': 'range_j(T) = max over windows [t, t+T] of max - min of phi_j(t), the phase of mode j against the '
            'carrier g_j t of PLANETARY_FREQUENCIES (planet_modes.mode_phase, 5 Myr fits); maximum over the runs',
            'windows': 'T <= 20 Myr: every window inside the first 20 Myr after the epoch 2026-09-29 (the span the three '
            'runs agree on and the longest record of the package); T > 20 Myr: the window starting at the epoch. '
            'Windows sliding over all 50 Myr reach the jump of the inner modes 22-25 Myr ahead (output/phase_uncertainty.txt)',
            'script': 'dev/measurements/planetary-frequencies/phase_uncertainty.py',
            'runs': runs,
            'model': 'Sun, Mercury..Neptune, Pluto, Newtonian, Horizons snapshot 2026-09-29 (cache/solar-1790632800.bin)',
            'fit_window_yr': DEFAULT_WINDOW,
            'decimated_step_yr': DECIMATE_TO_YR,
            'window_step_yr': WINDOW_STEP_YR,
            'date': datetime.date.today().isoformat(),
            'card': 'W28 D5, g09-3',
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--write', action='store_true', help='write resonances/data/mode_phase_uncertainty.json')
    args = ap.parse_args(argv)
    tables, runs, lines = {}, [], []
    for name in RUNS:
        per_variant, span, integrator, dt = run_tables(name)
        tables[name] = per_variant
        runs.append({'run': name, 'integrator': integrator, 'dt_rebound': dt, 'span_yr': span})
        for variant, table in per_variant.items():
            lines += table_lines(f'{name} [{variant}]: {integrator}, span {span / 1e6:.1f} Myr; range_j(T) in degrees', table)
    finals = {variant: maximum_over_runs(tables, variant) for variant in VARIANTS}
    for variant, final in finals.items():
        lines += table_lines(f'[{variant}] maximum over the runs (monotone in T)', final)
    final = the_table(finals)
    lines += table_lines(f'the table: within_20myr for T <= {TABLE_SPLIT_YR / 1e6:g} Myr, epoch beyond (monotone in T)', final)
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(HERE, 'output', 'phase_uncertainty.txt'), 'w') as handle:
        handle.write(text + '\n')
    if args.write:
        with open(TABLE_PATH, 'w') as handle:
            json.dump(payload(final, runs), handle, indent=1)
            handle.write('\n')
        print(f'wrote {TABLE_PATH}')


if __name__ == '__main__':
    sys.exit(main())
