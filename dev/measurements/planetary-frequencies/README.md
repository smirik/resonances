# Fundamental secular frequencies of the package's Solar System model

Moved here from the research study of 2026-10 (now archived) on 2026-11-30: the scripts are the provenance of the
numbers in `resonances/data/const.py` and `data/mode_phase_uncertainty.json`. `results/` holds the text output of the
runs; the saved series (`output/*.npz`, 0.4 GB) are not distributed, `measure.py` writes them again.

Purpose: the values `g1…g4`, `s1…s4` and all the mode phases in `resonances/data/const.py`
(`PLANETARY_FREQUENCIES`, `PLANETARY_PHASES`, `INVARIABLE_PLANE`), and the reason secular angles are
no longer built from the planets' osculating elements. 2026-10-12.

`measure.py` integrates exactly what `resonances` integrates — `cache/solar-1790632800.bin`, the
Horizons snapshot of 2026-09-29 (Sun, Mercury…Neptune, Pluto; Earth = Earth–Moon barycentre;
Newtonian) — writes every planet's `z = e·exp(iϖ)` and `ζ = sin(i/2)·exp(iΩ)` each 100 yr and runs a
plain NAFF (Laskar 1988: Hann window, FFT peak, refinement, subtraction) on them. Mode `j` is the
strongest line of planet `j` within 0.4″/yr of the La90 value; all ten lines of every planet are
printed, so the identification can be checked by eye.

## Runs

| file | integrator | span | wall |
|---|---|---|---|
| `results/saba-dt0.5-10myr.log`, `.analysis.txt` | SABA(10,6,4), dt = 0.5 (29 d) — the setting of the pairs run | 10 Myr | 8.6 min |
| `results/whfast-3d-20myr.log`, `.analysis.txt`, `.split2.txt` | WHFast, 3 d, corrector 11 | 20 Myr | ~20 min |
| `results/whfast-3d-gr-10myr.log` | WHFast, 3 d, + GR (REBOUNDx `gr_potential`) | 10 Myr | ~13 min |

`experiments/` is not in git; the `.npz` files hold 100 001 samples × 8 planets each (~30 MB).

## Results (arcsec/yr; phase in degrees at J2000, in planet j's own vector)

| mode | SABA 0.5, 0–10 Myr | WHFast, 0–10 / 10–20 Myr | + GR | La90 | phase (ours) | phase La90 |
|---|---|---|---|---|---|---|
| g1 | 5.2131 | 5.2131 / 5.2075 | 5.5202 | 5.5964 | 90.4 | 111.2 |
| g2 | 7.3353 | 7.3353 / 7.3371 | 7.4349 | 7.4559 | 195.9 | 200.6 |
| g3 | 17.3164 | 17.3164 / 17.3079 | 17.3785 | 17.3646 | 294.3 | 304.9 |
| g4 | 17.8603 | 17.8603 / 17.8743 | 17.9341 | 17.9154 | 335.0 | 334.9 |
| g5 | 4.2570 | 4.2570 / 4.2570 | 4.2575 | 4.2488 | 30.6 | 30.7 |
| g6 | 28.2456 | 28.2456 / 28.2458 | 28.2458 | 28.2207 | 127.6 | 128.1 |
| g7 | 3.0878 | 3.0878 / 3.0880 | 3.0878 | 3.0895 | 120.9 | 121.4 |
| g8 | 0.6720 | 0.6720 / 0.6729 | 0.6720 | 0.6671 | 76.1 | 74.0 |
| s1 | −5.5055 | −5.5055 / −5.4969 | −5.6129 | −5.6174 | 22.0 | 349.2 |
| s2 | −6.8001 | −6.8001 / −6.7776 | −7.0499 | −7.0798 | 287.1 | 93.2 |
| s3 | −18.8610 | −18.8610 / −18.8547 | −18.8506 | −18.8512 | 243.3 | 240.0 |
| s4 | −17.7386 | −17.7386 / −17.7413 | −17.7342 | −17.7482 | 280.9 | 303.4 |
| s6 | −26.3484 | −26.3484 / −26.3484 | −26.3483 | −26.3302 | 127.3 | 127.3 |
| s7 | −2.9930 | −2.9930 / −2.9927 | −2.9930 | −3.0056 | 320.9 | 320.3 |
| s8 | −0.6923 | −0.6924 / −0.6919 | −0.6923 | −0.6919 | 204.9 | 204.0 |

Invariable plane (constant term of every `ζ`): sin(i/2) = 0.013777, i = 1.5788°, Ω = 107.575°;
La90: 0.013775, Ω = 107.586°; Souami & Souchay (2012): i = 1.5787°, Ω = 107.5822°.

- SABA with dt = 0.5 reproduces WHFast with a 3-day step to the fourth decimal for every mode:
  the 29-day step of the pairs run does not distort the planets' secular dynamics, Mercury included.
- The outer modes agree with La90 to 0.01–0.02″/yr and 0.5–2° in phase; `g5…g8`, `s6…s8` in the
  package stay the AstDyS values, which agree with ours to ≤ 0.004″/yr.
- `g1`, `g2`, `s1`, `s2` differ from La90 because the model has no general relativity: with GR
  (REBOUNDx `gr_potential`, same initial conditions) g1 moves 5.213 → 5.520, g2 7.335 → 7.435,
  g4 17.860 → 17.934, s1 −5.506 → −5.613, s2 −6.800 → −7.050, all to within 0.02–0.08 of La90 (which
  also has the Moon and is a secular theory). The package integrates without GR, so its angles must
  use the Newtonian values, and they do. For real inner-planet secular resonances (Hungarias, ν4/ν14
  borders) GR shifts g4 by +0.07″/yr; the asteroid integration lacks it too.
- `s2`: our line −6.80 sits 194° away from La90's `s2` phase and matches La90's satellite `s2 + 2σ`
  (−6.844, 276.8° in Venus). In the Newtonian model the s2 mode is split into lines −6.46, −6.80,
  −7.6 and is the least certain number in the table. It does not matter for main-belt orbits.
- Phases of the inner modes depend on the window by tens of degrees (s4: 280.9 over 0–10 Myr,
  332.2 over 0–20 Myr): they shift a libration centre, never a status.

## Why the planets' osculating elements cannot be used

"mean rate of the osculating varpi/Omega" in the logs, 0–20 Myr: Venus 8.87 (g2 = 7.34), Earth 8.77
(g3 = 17.31), Mars 17.07 (g4 = 17.86), Uranus 5.05 (g7 = 3.09), Neptune −0.20 (g8 = 0.67); and the
ecliptic Ω of Jupiter, Saturn, Uranus, Neptune turns at 0.000. Only Mercury's, Jupiter's and Saturn's
ϖ stay within ±60° of their mode.

## Checking it independently

1. Literature: Laskar (1990), Icarus 88, 266, Tables II–III (frequencies and J2000 phases of the
   leading terms of every planet; ecliptic and equinox J2000). Compare with the table above.
2. Re-run: `uv run python dev/measurements/planetary-frequencies/measure.py --integrator whfast --dt-days 3 --years 10000000`
   (~10 min). With GR: `uv run --with reboundx==5.1.0 python … --gr` (REBOUNDx 5.1 runs on the package's REBOUND 5.1). The results below were measured with REBOUND 4.6.0 (and REBOUNDx 4.x for GR); with REBOUND 5 the integration agrees only to round-off growth, and the script needs a solar-system cache that REBOUND 5 reads (the package moves an old one aside and fetches the planets again).
3. Re-analyse a saved run with another window or more terms:
   `… measure.py --analyse output/<file>.npz --nterms 15 --split 2`.
4. Any other frequency analysis (e.g. TRIP/NAFF, SBDART, a plain FFT of `k + i h` over 20 Myr with
   resolution 0.065″/yr) on the same `.npz` must give the same lines.

## How far the linear phases stray (W28 D5, 2026-10-31)

`phase_uncertainty.py` fits phi_j(t) of every mode (`planet_modes.mode_phase`, 5 Myr windows) in
`saba-dt0.5-50myr`, `saba-dt0.25-50myr` and `whfast-3d-20myr` and writes range_j(T), the largest max − min of
phi_j over a window of length T, to `resonances/data/mode_phase_uncertainty.json` (`--write`; all variants in
`results/phase_uncertainty.txt`). The table: windows inside the first 20 Myr for T ≤ 20 Myr (the three runs agree
there), the window from the epoch beyond. At 10 Myr: g4 30°, g3 24°, s4 81°, s2 87°, g1 18°, s1 17°, s3 23°,
g2 2.7°, outer modes < 10°. Windows sliding over all 50 Myr meet a jump of the inner modes 22–25 Myr ahead in
both SABA runs (g3 125° in 2.5 Myr; g3 378°, g4 191° at 10 Myr); the window from the epoch only gives g4 11.5°,
g3 15.7° at 10 Myr. Check: 5026 g+g2−g4−g6 and 21028 g−g3 rebuilt with the measured longitudes of
`saba-dt0.5-50myr` (the same model, epoch and integrator as their benchmark runs) differ from the linear angle by
13° and 16° over 10 Myr; both still librate (5026: half-amplitude 10°, P 5.0 Myr, one cycle).
