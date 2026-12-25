"""Node (Omega) terms of MMR arguments: the notation (docs/matrix.md, the author's list of 2026-11-27), the angle
measured from the invariable plane, and the key of a nodal member.

Every expected coefficient below is read off the formula the author wrote next to each string, not from the parser;
the invariable elements are computed here by Rodrigues' rotation about the invariable plane's node line, independently
of `resonances.data.invariable_plane` (which composes Rz Rx Rz)."""

from types import SimpleNamespace

import numpy as np
import pytest

from resonances.data import const
from resonances.mmr.three_body import ThreeBody
from resonances.mmr.two_body import TwoBody
from resonances.resonance.analysis.mmr import subresonances
from resonances.resonance.analysis.mmr.models import MMRSeries, PlanetSeries, Regime, ResonanceSpec, in_plane
from resonances.resonance.factory import create_mmr, create_resonance
from resonances.resonance.mmr_notation import parse_mmr

# (positional, markers or None, planets, lambda k_j.., k, varpi p_j.., p, node v_j.., v), from the author's formulas
VALID = [
    ('3J-1', None, 'J', (3, -1), (0, -2), (0, 0)),  # 3lJ - l - 2w
    ('4J-2S-1', None, 'JS', (4, -2, -1), (0, 0, -1), (0, 0, 0)),  # 4lJ - 2lS - l - w
    ('3J-1+0-2', '3J-1p0-2', 'J', (3, -1), (0, -2), (0, 0)),  # 3lJ - l - 2w
    ('3J-1-1-1', '3J-1p-1-1', 'J', (3, -1), (-1, -1), (0, 0)),  # 3lJ - l - wJ - w
    ('3J-1-2+0', '3J-1p-2+0', 'J', (3, -1), (-2, 0), (0, 0)),  # 3lJ - l - 2wJ
    ('4J-2S-1+0+0-1', '4J-2S-1p0+0-1', 'JS', (4, -2, -1), (0, 0, -1), (0, 0, 0)),  # ... - w
    ('4J-2S-1-1+0+0', '4J-2S-1p-1+0+0', 'JS', (4, -2, -1), (-1, 0, 0), (0, 0, 0)),  # ... - wJ
    ('3J-1+0+0-1-1', '3J-1n-1-1', 'J', (3, -1), (0, 0), (-1, -1)),  # 3lJ - l - OJ - O
    ('3J-1+0+0+0-2', '3J-1n0-2', 'J', (3, -1), (0, 0), (0, -2)),  # 3lJ - l - 2O
    ('5J-1+0-2+0-2', '5J-1p0-2n0-2', 'J', (5, -1), (0, -2), (0, -2)),  # 5lJ - l - 2w - 2O
    ('5J-1-1-1-1-1', '5J-1p-1-1n-1-1', 'J', (5, -1), (-1, -1), (-1, -1)),  # 5lJ - l - wJ - w - OJ - O
    ('2J-1+0+1+0-2', '2J-1p0+1n0-2', 'J', (2, -1), (0, 1), (0, -2)),  # 2lJ - l + w - 2O
    ('6J-2S-2+0+0+0+0-1-1', '6J-2S-2n0-1-1', 'JS', (6, -2, -2), (0, 0, 0), (0, -1, -1)),  # ... - OS - O
    ('6J-2S-2+0+0+0+0+0-2', '6J-2S-2n0+0-2', 'JS', (6, -2, -2), (0, 0, 0), (0, 0, -2)),  # ... - 2O
]
INVALID = [
    ('3J-1+0-2+0-2', "D'Alembert"),  # sum -2
    ('3J-1p0-2n0-2', "D'Alembert"),
    ('3J-1+0-1+0-1', 'even sum'),  # odd sum of the node coefficients
    ('3J-1p0-1n0-1', 'even sum'),
    # The author listed this pair as valid ("7lJ - 2lS - 3l - w - OS - O"), but 7 - 2 - 3 - 1 - 1 - 1 = -1: it breaks
    # d'Alembert like the first pair above. Reported to him; the rule is not relaxed for it.
    ('7J-2S-3+0+0-1+0-1-1', "D'Alembert"),
    ('7J-2S-3p0+0-1n0-1-1', "D'Alembert"),
]
LETTER = {'J': 'Jupiter', 'S': 'Saturn'}


@pytest.mark.parametrize('positional, markers, letters, lambdas, varpi, nodes', VALID)
def test_author_notations_parse_to_their_formulas(positional, markers, letters, lambdas, varpi, nodes):
    planets = tuple(LETTER[c] for c in letters)
    for text in (positional, markers) if markers else (positional,):
        parsed = parse_mmr(text)
        assert (parsed.planets, parsed.lambda_coefficients, parsed.varpi_coefficients, parsed.node_coefficients) == (
            planets,
            lambdas,
            varpi,
            nodes,
        )
        mmr = create_mmr(text)
        assert isinstance(mmr, TwoBody if len(planets) == 1 else ThreeBody)
        assert list(mmr.coeff) == list(lambdas + varpi)
        assert list(mmr.node_coeff) == list(nodes)
        assert mmr.planets_names == list(planets)
        spec = ResonanceSpec.from_key(text)
        assert (spec.planet_coefficients, spec.body_coefficient) == (lambdas[:-1], lambdas[-1])
        assert (spec.planet_varpi_coefficients, spec.body_varpi_coefficient) == (varpi[:-1], varpi[-1])
        assert spec.body_node_coefficient == nodes[-1]
        assert tuple(spec.planet_node_coefficient(i) for i in range(len(planets))) == nodes[:-1]


@pytest.mark.parametrize('positional, markers, letters, lambdas, varpi, nodes', [v for v in VALID if v[1]])
def test_marker_and_positional_forms_are_one_resonance(positional, markers, letters, lambdas, varpi, nodes):
    first, second = create_mmr(positional), create_mmr(markers)
    assert first.to_s() == second.to_s() == positional
    assert first.to_short() == second.to_short()
    assert ResonanceSpec.from_key(markers) == ResonanceSpec.from_key(positional)
    assert ResonanceSpec.from_key(markers).key == positional  # a marker key is stored positionally


@pytest.mark.parametrize('text, words', INVALID)
def test_invalid_notations_raise(text, words):
    with pytest.raises(ValueError, match=words):
        parse_mmr(text)
    with pytest.raises(Exception, match=words):
        create_mmr(text)
    with pytest.raises(ValueError):
        ResonanceSpec.from_key(text)


def test_planar_keys_are_unchanged():
    # summary.csv rows, benchmark ids and saved runs read these keys
    assert create_mmr('2J-1').to_s() == '2J-1+0-1'
    assert create_mmr('8J-3-1-4').to_s() == '8J-3-1-4'
    assert create_mmr('4J-2S-1').to_s() == '4J-2S-1+0+0-1'
    assert create_mmr('1J-3r0').to_s() == '1J-3r0'
    assert create_mmr('3J-1+0+0+0-2').to_short() == '3J-1'
    assert create_resonance('3J-1n0-2').to_s() == '3J-1+0+0+0-2'


@pytest.mark.parametrize('text', [v[0] for v in VALID] + ['8J-3-1+0+0-4', '2J-1', '1J-3r0'])
def test_key_round_trip(text):
    mmr = create_mmr(text)
    again = create_mmr(mmr.to_s())
    assert again.to_s() == mmr.to_s()
    assert ResonanceSpec.from_resonance(mmr).key == mmr.to_s()
    assert ResonanceSpec.from_key(mmr.to_s()) == ResonanceSpec.from_resonance(again).__class__.from_key(again.to_s())


def test_from_resonance_keeps_the_nodes():
    spec = ResonanceSpec.from_resonance(create_mmr('8J-3-1+0+0-4'))
    assert (spec.body_node_coefficient, spec.planet_node_coefficient(0)) == (-4, 0)
    spec = ResonanceSpec.from_resonance(create_mmr('6J-2S-2n0-1-1'))
    assert (spec.body_node_coefficient, spec.planet_node_coefficients) == (-1, (0, -1))


def test_lists_of_coefficients():
    assert create_mmr([3, -1, 0, 0, 0, -2], ['Jupiter']).to_s() == '3J-1+0+0+0-2'  # one planet: two-body nodal
    assert isinstance(create_mmr([4, -2, -1, 0, 0, -1], ['Jupiter', 'Saturn']), ThreeBody)
    assert create_mmr([6, -2, -2, 0, 0, 0, 0, -1, -1], ['Jupiter', 'Saturn']).to_s() == '6J-2S-2+0+0+0+0-1-1'


def test_multiples_of_another_argument_are_refused():
    with pytest.raises(Exception, match='gcd'):
        create_mmr('4J-2')  # the 2:1 again
    with pytest.raises(Exception, match='gcd'):
        create_mmr('6J-2+0+0+0-4')  # 2 (3J-1+0+0+0-2), itself an argument
    assert create_mmr('4J-2+0+0+0-2').to_s() == '4J-2+0+0+0-2'  # 2 (2J-1 - Omega): an odd node sum is no argument
    assert create_mmr('6J-2S-2n0+0-2').to_s() == '6J-2S-2+0+0+0+0+0-2'  # the author's 2 (3J-1S-1 - Omega)


# --- the angle ------------------------------------------------------------------------------------------------------


def _rodrigues(vector, axis, angle):
    axis = axis / np.linalg.norm(axis)
    return vector * np.cos(angle) + np.cross(axis, vector) * np.sin(angle) + axis * np.dot(axis, vector) * (1 - np.cos(angle))


def _invariable_by_hand(inc, node, omega, anomaly):
    """(lambda', varpi', Omega') of one orbit: angular momentum and perihelion rotated by -I about the plane's node
    line (the invariable plane's normal goes to z), the angles read back."""
    plane_i, plane_node = np.radians(const.INVARIABLE_PLANE['inc']), np.radians(const.INVARIABLE_PLANE['Omega'])
    axis = np.array([np.cos(plane_node), np.sin(plane_node), 0.0])
    h = np.array([np.sin(inc) * np.sin(node), -np.sin(inc) * np.cos(node), np.cos(inc)])
    line = np.array([np.cos(node), np.sin(node), 0.0])
    perihelion = np.cos(omega) * line + np.sin(omega) * np.cross(h, line)
    h2, p2 = _rodrigues(h, axis, -plane_i), _rodrigues(perihelion, axis, -plane_i)
    node2 = np.arctan2(h2[0], -h2[1])
    line2 = np.array([np.cos(node2), np.sin(node2), 0.0])
    omega2 = np.arctan2(np.dot(p2, np.cross(h2, line2)), np.dot(p2, line2))
    return node2 + omega2 + anomaly, node2 + omega2, node2


def _wrapped_equal(first, second):
    assert np.cos(first - second) == pytest.approx(1.0, abs=1e-12)


def _orbit(inc, node, omega, anomaly):
    """A REBOUND-like orbit (inc, Omega, omega, M and the prograde mean longitude)."""
    return SimpleNamespace(inc=inc, Omega=node, omega=omega, M=anomaly, **{'l': node + omega + anomaly})


BODY = _orbit(0.31, 2.2, 0.7, 4.1)
JUPITER = _orbit(0.023, 1.75, 4.8, 0.9)
SATURN = _orbit(0.043, 1.98, 5.9, 3.3)


def test_nodal_two_body_angle_is_measured_from_the_invariable_plane():
    lam, varpi, node = _invariable_by_hand(BODY.inc, BODY.Omega, BODY.omega, BODY.M)
    lam_j, varpi_j, node_j = _invariable_by_hand(JUPITER.inc, JUPITER.Omega, JUPITER.omega, JUPITER.M)
    _wrapped_equal(create_mmr('5J-1p-1-1n-1-1').calc_angle(BODY, [JUPITER]), 5 * lam_j - lam - varpi_j - varpi - node_j - node)
    _wrapped_equal(create_mmr('3J-1n0-2').calc_angle(BODY, [JUPITER]), 3 * lam_j - lam - 2 * node)


def test_nodal_three_body_angle_is_measured_from_the_invariable_plane():
    lam, _, node = _invariable_by_hand(BODY.inc, BODY.Omega, BODY.omega, BODY.M)
    lam_j = _invariable_by_hand(JUPITER.inc, JUPITER.Omega, JUPITER.omega, JUPITER.M)[0]
    lam_s, _, node_s = _invariable_by_hand(SATURN.inc, SATURN.Omega, SATURN.omega, SATURN.M)
    _wrapped_equal(create_mmr('6J-2S-2n0-1-1').calc_angle(BODY, [JUPITER, SATURN]), 6 * lam_j - 2 * lam_s - 2 * lam - node_s - node)


def test_planar_and_retrograde_angles_are_byte_identical():
    planar = create_mmr('3J-1+0-2').calc_angle(BODY, [JUPITER])
    assert planar == 3 * JUPITER.l + (-1) * BODY.l + 0 * (JUPITER.Omega + JUPITER.omega) + (-2) * (BODY.Omega + BODY.omega)
    retro = create_mmr('1J-3r1')
    lam_star, varpi_star = BODY.M + BODY.omega - BODY.Omega, BODY.omega - BODY.Omega
    assert retro.calc_angle(BODY, [JUPITER]) == 3 * lam_star - 1 * JUPITER.l - (1 + 3 - 2) * varpi_star + 2 * BODY.Omega


# --- the series side ------------------------------------------------------------------------------------------------


def _series(key='8J-3+0-5', n=60):
    t = np.linspace(0.0, 5900.0, n)
    rate = np.radians(0.05)
    body = dict(inc=0.2 + 0.01 * np.sin(t / 900), Omega=1.0 - rate * t, omega=0.4 + 2 * rate * t, M=np.mod(3.0 + 0.9 * t, 2 * np.pi))
    jup = dict(inc=0.022 + 0 * t, Omega=1.75 + 0.1 * rate * t, omega=4.8 + 0.3 * rate * t, M=np.mod(0.5 + 0.53 * t, 2 * np.pi))
    body_varpi, jup_varpi = body['Omega'] + body['omega'], jup['Omega'] + jup['omega']
    jupiter = PlanetSeries('Jupiter', t, 5.2 + 0 * t, 0.048 + 0 * t, jup['inc'], jup['Omega'], jup_varpi, jup_varpi + jup['M'])
    spec = ResonanceSpec.from_key(key)
    lam, lam_j = body_varpi + body['M'], jup_varpi + jup['M']
    sigma = 8 * lam_j - 3 * lam - 5 * body_varpi
    series = MMRSeries(
        t_yr=t,
        a=3.0 + 0 * t,
        e=0.1 + 0 * t,
        inc=body['inc'],
        Omega=body['Omega'],
        omega=body['omega'],
        varpi=body_varpi,
        angle_wrapped=np.mod(sigma, 2 * np.pi),
        resonance=spec,
        regime=Regime(step_yr=float(t[1] - t[0]), span_yr=float(t[-1]), n_rows=n),
        planets={'Jupiter': jupiter},
        mean_longitude=lam,
        mean_anomaly=body['M'],
    )
    return series, body, jup


def test_nodal_member_series_is_the_angle_from_invariable_elements():
    series, body, jup = _series()
    member = subresonances.member_spec(series.resonance, (0, -1, -4, 0))
    assert member.key == '8J-3-1+0+0-4'
    derived = subresonances.member_series(series, member)
    assert derived.plane == 'invariable'
    for k in range(0, len(series.t_yr), 7):
        lam, _, node = _invariable_by_hand(body['inc'][k], body['Omega'][k], body['omega'][k], body['M'][k])
        lam_j, varpi_j, _ = _invariable_by_hand(jup['inc'][k], jup['Omega'][k], jup['omega'][k], jup['M'][k])
        _wrapped_equal(derived.angle_wrapped[k], 8 * lam_j - 3 * lam - varpi_j - 4 * node)
        # the derived series' own elements rebuild the same angle (one frame for every analysis site)
        planet = derived.planets['Jupiter']
        rebuilt = 8 * planet.mean_longitude[k] - 3 * derived.mean_longitude[k] - planet.varpi[k] - 4 * derived.Omega[k]
        _wrapped_equal(rebuilt, derived.angle_wrapped[k])


def test_in_plane_is_idempotent_and_reversible():
    series, _, _ = _series()
    moved = in_plane(series, 'invariable')
    assert in_plane(moved, 'invariable') is moved
    back = in_plane(moved, 'ecliptic')
    assert np.allclose(np.cos(back.Omega - series.Omega), 1.0) and np.allclose(back.inc, series.inc)
    assert np.allclose(np.cos(back.planets['Jupiter'].mean_longitude - series.planets['Jupiter'].mean_longitude), 1.0)
    # a series already in the invariable plane is not rotated twice by the scan's slow angles
    assert np.allclose(subresonances.slow_angles(moved, True)['Omega'], subresonances.slow_angles(series, True)['Omega'])
    assert np.allclose(np.cos(subresonances.slow_angles(moved, False)['Omega'] - subresonances.slow_angles(series, False)['Omega']), 1.0)


def test_planar_member_series_is_unchanged():
    series, _, _ = _series()
    member = subresonances.member_spec(series.resonance, (-4, -1, 0, 0))
    derived = subresonances.member_series(series, member)
    assert derived.plane == 'ecliptic' and derived.Omega is series.Omega
    lam_j = series.planets['Jupiter'].mean_longitude
    expected = 8 * lam_j - 3 * series.mean_longitude - series.planets['Jupiter'].varpi - 4 * series.varpi
    assert np.allclose(np.cos(derived.angle_wrapped - expected), 1.0)
