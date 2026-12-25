"""Fundamental secular frequencies g1..g8, s1..s8 of the package's own Solar System model.

Integrates the Sun, eight planets and Pluto exactly as `resonances` builds them (the Horizons
snapshot cached in cache/solar-<timestamp>.bin, Newtonian, no GR, Earth = Earth-Moon barycentre),
writes the planets' (k, h) and (q, p) every `--step` years, and runs a frequency analysis on them.

    uv run python dev/measurements/planetary-frequencies/measure.py --integrator whfast --dt-days 3
    uv run python dev/measurements/planetary-frequencies/measure.py --integrator "SABA(10,6,4)" --dt 0.5
    uv run python dev/measurements/planetary-frequencies/measure.py --analyse output/whfast-3d.npz

The frequency analysis is a plain NAFF (Laskar 1988): Hann window, coarse FFT peak, refinement of
the peak by maximising |<z, exp(i w t)>|, subtraction, repeat. Frequencies are in arcsec/yr.
Mode j is the strongest term of planet j within 0.4 arcsec/yr of the La90 value (Laskar 1990);
every term is printed so the identification can be checked by eye.
"""

import argparse
import datetime
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar

import resonances
from resonances.simulation.integration import integrator_name, is_saba, set_integrator

HERE = os.path.dirname(os.path.abspath(__file__))
PLANETS = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
ARCSEC_PER_TURN = 1_296_000.0
EPOCH = datetime.datetime(2026, 9, 29)  # the asteroid-pairs epoch; cache/solar-1790632800.bin

# Literature: Laskar (1990), Icarus 88, 266, Tables II and III (La90: secular theory with GR and the Moon,
# 20 Myr, origin J2000, ecliptic and equinox J2000). Frequency of mode j in arcsec/yr and its phase in
# planet j's own z_j = e exp(i varpi) or zeta_j = sin(i/2) exp(i Omega), degrees at J2000.
LA90 = {
    "g1": (5.5964355, 111.179), "g2": (7.4559199, 200.618), "g3": (17.3646123, 304.902), "g4": (17.9154053, 334.852),
    "g5": (4.2488163, 30.676), "g6": (28.2206942, 128.112), "g7": (3.0895181, 121.370), "g8": (0.6670822, 73.974),
    "s1": (-5.6173887, 349.155), "s2": (-7.0797656, 93.231), "s3": (-18.8511680, 240.034), "s4": (-17.7481582, 303.401),
    "s5": (0.0, 107.586), "s6": (-26.3302328, 127.291), "s7": (-3.0055704, 320.330), "s8": (-0.6918915, 203.963),
}  # fmt: skip


def integrate(args):
    # The package's own cache of the epoch (fetched from Horizons, or an old REBOUND 4 one moved aside and refetched)
    engine = resonances.Simulation(date=EPOCH, integrator=args.integrator, solar_system_moon=False, source='nasa').integration_engine
    engine.create_solar_system()
    sim = engine.sim
    # The results in results/ were measured with REBOUND 4 (sim.ri_whfast / sim.ri_saba); REBOUND 5 spells it so.
    set_integrator(sim, args.integrator)
    sim.dt = args.dt if args.dt is not None else args.dt_days / 365.25 * 2 * np.pi
    if integrator_name(args.integrator) == "whfast":
        sim.integrator.safe_mode = 0
        sim.integrator.corrector = 11
    elif is_saba(args.integrator):
        sim.integrator.safe_mode = 0
    if args.gr:
        # Post-Newtonian precession of the planets (needs REBOUNDx: uv run --with reboundx ...).
        import reboundx

        rebx = reboundx.Extras(sim)
        gr = rebx.load_force("gr_potential")
        rebx.add_force(gr)
        gr.params["c"] = 10065.32  # speed of light in au / (yr/2pi)
    sim.move_to_com()

    n = int(round(args.years / args.step)) + 1
    times = np.linspace(0, args.years, n)
    k = np.empty((8, n))
    h = np.empty((8, n))
    q = np.empty((8, n))
    p = np.empty((8, n))
    a = np.empty((8, n))
    t0 = time.time()
    for i, t in enumerate(times):
        sim.integrate(t * 2 * np.pi, exact_finish_time=0)
        orbits = sim.orbits(primary=sim.particles[0])
        for j in range(8):
            o = orbits[j]
            varpi = o.Omega + o.omega
            k[j, i], h[j, i] = o.e * np.cos(varpi), o.e * np.sin(varpi)
            q[j, i], p[j, i] = np.sin(o.inc / 2) * np.cos(o.Omega), np.sin(o.inc / 2) * np.sin(o.Omega)
            a[j, i] = o.a
        if i % max(1, n // 100) == 0:
            el = time.time() - t0
            print(f"{t:12.0f} yr  {100 * i / n:5.1f}%  {el / 60:6.1f} min", flush=True)
    os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
    np.savez(args.out, times=times, k=k, h=h, q=q, p=p, a=a, integrator=args.integrator, dt=sim.dt, run_s=time.time() - t0)
    print(f"saved {args.out} in {(time.time() - t0) / 60:.1f} min")
    return args.out


def _projection(z, w, t, f):
    """<z, exp(2 pi i f t)> with window w, f in cycles/yr."""
    return np.sum(z * w * np.exp(-2j * np.pi * f * t)) / np.sum(w)


def naff(t, z, nterms=8):
    """The `nterms` strongest quasi-periodic terms of z(t): list of (freq arcsec/yr, amplitude, phase deg at t=0)."""
    t = t - t[0]
    T = t[-1]
    w = 1.0 - np.cos(2 * np.pi * t / T)  # Hann
    dt = t[1] - t[0]
    resid = z.astype(complex).copy()
    terms = []
    for _ in range(nterms):
        npad = 1 << int(np.ceil(np.log2(len(t) * 8)))
        spec = np.fft.fft(resid * w, npad)
        freqs = np.fft.fftfreq(npad, dt)
        f0 = freqs[np.argmax(np.abs(spec))]
        df = 1.0 / T
        res = minimize_scalar(
            lambda f, z=resid: -abs(_projection(z, w, t, f)), bounds=(f0 - df, f0 + df), method="bounded", options={"xatol": 1e-13}
        )
        f = res.x
        c = _projection(resid, w, t, f)
        resid = resid - c * np.exp(2j * np.pi * f * t)
        terms.append((f * ARCSEC_PER_TURN, abs(c), np.degrees(np.angle(c)) % 360))
    return terms


def identify(spectra, letter, window=0.4):
    """Mode j = the strongest term of planet j within `window` arcsec/yr of the La90 value.

    The literature value is used only to pick the line, never as a result: a line of planet j
    near La2004 is what "the g_j mode" means. Falls back to the nearest line when none is inside.
    """
    modes = {}
    for j in range(8):
        label = f"{letter}{j + 1}"
        if label == "s5":
            continue
        ref = LA90[label][0]
        near = [term for term in spectra[j] if abs(term[0] - ref) < window]
        modes[j] = max(near, key=lambda term: term[1]) if near else min(spectra[j], key=lambda term: abs(term[0] - ref))
    return modes


J2000 = datetime.datetime(2000, 1, 1, 12)


def analyse(path, nterms, split=1):  # noqa: C901 (a linear report, kept as measured)
    d = np.load(path)
    t_all = d["times"]
    years_since_j2000 = (EPOCH - J2000).total_seconds() / 86400 / 365.25
    print(f"{path}: integrator {d['integrator']}, dt {float(d['dt']) / 2 / np.pi * 365.25:.2f} d, "
          f"T = {t_all[-1] / 1e6:.2f} Myr, step {t_all[1] - t_all[0]:.0f} yr")  # fmt: skip
    n = len(t_all) // split
    windows = [slice(i * n, (i + 1) * n) for i in range(split)]
    table = {}
    for wi, sl in enumerate(windows):
        t = t_all[sl]
        print(f"\n##### window {wi + 1}/{split}: {t[0] / 1e6:.1f}-{t[-1] / 1e6:.1f} Myr, Rayleigh 1/T = "
              f"{ARCSEC_PER_TURN / (t[-1] - t[0]):.3f} arcsec/yr")  # fmt: skip
        for letter, x, y in (("g", d["k"][:, sl], d["h"][:, sl]), ("s", d["q"][:, sl], d["p"][:, sl])):
            spectra = [naff(t, x[j] + 1j * y[j], nterms) for j in range(8)]
            print(f"\n=== {letter}: the {nterms} strongest terms of each planet (freq arcsec/yr, amplitude) ===")
            for j in range(8):
                line = "  ".join(f"{f:+9.4f} {amp:.5f}" for f, amp, _ in spectra[j])
                print(f"{PLANETS[j]:8s} {line}")
            if letter == "s":
                const = [term for term in spectra[4] if abs(term[0]) < 0.05]
                if const:
                    f, amp, ph = const[0]
                    print(f"\nconstant term of Jupiter's (q, p): sin(i/2) = {amp:.6f} -> i = {np.degrees(2 * np.arcsin(amp)):.4f} deg, "
                          f"Omega = {ph:.3f} deg  (invariable plane w.r.t. the ecliptic J2000)")  # fmt: skip
            modes = identify(spectra, letter)
            print(f"\n{'mode':5s} {'measured':>10s} {'La90':>10s} {'diff':>8s}  {'amplitude':>9s}  phase at t0 (J2000; La90)")
            for j in sorted(modes):
                label = f"{letter}{j + 1}"
                f, amp, ph = modes[j]
                ref, ref_ph = LA90[label]
                ph_j2000 = (ph - f / 3600.0 * (years_since_j2000 + t[0])) % 360
                table.setdefault(label, []).append((f, ph_j2000))
                print(f"{label:5s} {f:+10.4f} {ref:+10.4f} {f - ref:+8.4f}  {amp:9.5f}  {ph:6.1f} ({ph_j2000:6.1f}; {ref_ph:6.1f})")
            print(f"\nmean rate of the osculating {'varpi' if letter == 'g' else 'Omega'} of each planet vs its mode:")
            for j in range(8):
                ang = np.unwrap(np.arctan2(y[j], x[j]))
                rate = np.polyfit(t, ang, 1)[0] / (2 * np.pi) * ARCSEC_PER_TURN
                if j in modes:
                    f, _, ph = modes[j]
                    lag = np.degrees(ang - (2 * np.pi * f / ARCSEC_PER_TURN * (t - t[0]) + np.radians(ph)))
                    lag = lag - 360 * np.round(lag[0] / 360)
                    spread = f"osculating - mode phase: {lag.min():+9.1f} .. {lag.max():+9.1f} deg"
                else:
                    spread = ""
                print(f"{PLANETS[j]:8s} {rate:+10.4f}   {spread}")
    if split > 1:
        print("\n##### frequency per window (arcsec/yr)")
        for label, rows in table.items():
            fs = [f for f, _ in rows]
            print(f"{label:4s} " + "  ".join(f"{f:+9.4f}" for f in fs) + f"   spread {max(fs) - min(fs):.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--integrator", default="whfast")
    ap.add_argument("--dt", type=float, default=None, help="step in rebound units (2pi = 1 yr)")
    ap.add_argument("--dt-days", type=float, default=3.0)
    ap.add_argument("--years", type=float, default=10_000_000)
    ap.add_argument("--step", type=float, default=100.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--gr", action="store_true", help="add general relativity (REBOUNDx gr_potential)")
    ap.add_argument("--analyse", default=None, help="analyse an existing .npz and stop")
    ap.add_argument("--nterms", type=int, default=8)
    ap.add_argument("--split", type=int, default=1, help="analyse N consecutive windows separately")
    args = ap.parse_args(argv)
    if args.analyse:
        analyse(args.analyse, args.nterms, args.split)
        return
    if args.out is None:
        tag = (f"dt{args.dt}" if args.dt is not None else f"{args.dt_days:g}d") + ("-gr" if args.gr else "")
        name = args.integrator.lower().replace("(", "").replace(")", "").replace(",", "")
        args.out = os.path.join(HERE, "output", f"{name}-{tag}-{args.years / 1e6:g}myr.npz")
    analyse(integrate(args), args.nterms)


if __name__ == "__main__":
    sys.exit(main())
