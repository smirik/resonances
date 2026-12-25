# mmr and matrix — MMR classes and catalogues

User docs: `docs/matrix.md`. The analysis of an MMR angle is in `resonances/resonance/analysis/mmr/`.

## Catalogues (`matrix/matrix.py` base, `mmr/*_matrix.py`)

- `TwoBodyMatrix`, `ThreeBodyMatrix`, `RetrogradeTwoBodyMatrix` list resonances with their resonant semi-major axes.
  Two-body axes match Standish within ≤ 0.0012 AU (Neptune 0.016 AU); three-body axes match Nesvorný & Morbidelli 1998, Table 1, within
  1.6e-3 AU (`dev/verified.md`).
- A cached catalogue carries a build record `<file>.meta.json` (limits, planets, versions). A cache built with other
  settings, or without a record, is read as it is with a warning (`Matrix.check_cached`), never rebuilt or deleted
  silently: rebuilding changes which resonances a finder proposes.
- `TwoBodyMatrix` has no m > 0 "retrograde twins" any more; retrograde resonances are their own class.

## Notation and node terms

- One parser, `resonances/resonance/mmr_notation.py` (`parse_mmr`, pure): `TwoBody`/`ThreeBody` strings, `create_mmr`
  and `analysis.mmr.models.ResonanceSpec.from_key` all read through it. Short, positional (λ, then ϖ, then Ω; planets
  first, the body last) and markers (`p`, `n`, a part not written is zero; input only). Planet letters upper case
  (a lower-case letter is the planet too, except `n`, the node marker).
- `coeff` stays the λ + ϖ part (2n + 2, every old reader unchanged); `node_coeff` (n + 1) the Ω part. `to_s()` of a
  planar angle is byte-identical to before; a nodal one prints all 3n + 3 numbers. d'Alembert counts the nodes, the
  node sum is even; gcd: planar as before (λ coefficients), nodal refused only as a multiple of another valid
  argument (the author's 6J-2S-2+0+0+0+0+0-2 = 2 (3J-1S-1 − Ω) is a term of its own).
- A nodal prograde angle is measured from the invariable plane, all of it (`MMR.nodal_angle`,
  `data.invariable_plane.longitudes_in_invariable_plane`, λ' = ϖ' + M); its `MMRSeries` too (`models.in_plane`,
  applied by `mmr_adapter.series_from_body`, `mmr.io` and `subresonances.member_series`), so every analysis site that
  rebuilds σ reads one frame. Gate on `models.nodal_prograde`, never on a node coefficient alone: a retrograde angle
  carries 2k Ω with ecliptic elements.
- The author's list of 2026-11-27 had `7J-2S-3+0+0-1+0-1-1` as valid; it sums to −1 and is refused (reported).

## Retrograde resonances

- `RetrogradeTwoBody` (`mmr/retrograde_two_body.py`): the p/−q resonance of an orbit with i > 90° (`1J-3r0` = p, planet, q, k), the angle of Li,
  Huang & Gong 2019 eq. 2 (Morais & Namouni: λ* = M + ω − Ω, ϖ* = ω − Ω) from Ω, ω, M only (`calc_angle`).
  `RetrogradeTwoBodyMatrix` lists all k; for i > 90° bodies `find` gives only these.
- REBOUND's `orbit.l` and `orbit.pomega` are −λ* and −ϖ* there and jump when i crosses 90°: never build an angle from
  them (root rule). The `longitude`/`varpi` data columns of such bodies are in different conventions, hence no FAIR.

## Traps

- An MMR key starting with `2S…` once went to the secular parser (`create_resonance`, restore, CLI); keep the type
  detection tested.
- The finder warns about an alias before integrating; the output step must resolve the fastest angle (`dry_run`).
