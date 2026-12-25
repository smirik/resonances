"""The package notation of a prograde two- or three-body MMR: one parser for the classes, the factory and the analysis.

Pure (no import of resonances.mmr or the analysis): `TwoBody`/`ThreeBody`, `factory.create_mmr` and
`analysis.mmr.models.ResonanceSpec.from_key` all read a string through `parse_mmr`.

The angle with n = 1 or 2 planets P_j is

    sigma = sum_j k_j lambda_j + k lambda + sum_j p_j varpi_j + p varpi + sum_j v_j Omega_j + v Omega.

Spellings (planet letters R V E M J S U N; a lower-case letter is read as the planet too, except `n`, the node marker;
the leading coefficient unsigned):

- short: the lambda part only, `3J-1`, `4J-2S-1`: p_j = 0, v = v_j = 0, p = -(sum k_j + k) (d'Alembert);
- positional: the lambda part followed by every slow coefficient, planets first, then the body: 2n + 2 numbers
  (lambda + varpi: `3J-1+0-2`, `4J-2S-1+0+0-1`) or 3n + 3 (lambda + varpi + Omega: `3J-1+0+0-1-1`,
  `6J-2S-2+0+0+0+0-1-1`);
- markers: the lambda part followed by `p` and n + 1 varpi coefficients and/or `n` and n + 1 node coefficients, `p`
  before `n`, the first number after a marker may be unsigned (`3J-1p0-2`, `3J-1n-1-1`, `5J-1p0-2n0-2`); a part
  not written is zero (no d'Alembert fill). Markers are read on input only: `to_s()` prints the positional form.

Validation: the d'Alembert rule (every coefficient, the nodes included, sums to 0) and an even sum of the node
coefficients (the nodal factor is a power of sin^2(i/2): Murray & Dermott 1999, sect. 6.7). The gcd and the sign of
the leading coefficient are the classes' rules. Retrograde resonances (`1J-3r0`) have their own notation
(`RetrogradeTwoBody`) and never reach this parser.
"""

import re
from dataclasses import dataclass
from typing import Tuple

from resonances.resonance.planets_mappings import PLANET_LETTER_TO_NAME, PLANET_NAME_TO_LETTER

_TOKEN = re.compile(r'[+-]?\d+|[A-Za-z]')
_MARKERS = ('p', 'n')


@dataclass(frozen=True)
class MMRNotation:
    """The coefficients of a parsed MMR (`parse_mmr`). Every tuple has n + 1 entries: the planets', then the body's."""

    planets: Tuple[str, ...]  # planet names, in the order of the notation
    lambda_coefficients: Tuple[int, ...]  # k_1..k_n, k
    varpi_coefficients: Tuple[int, ...]  # p_1..p_n, p
    node_coefficients: Tuple[int, ...]  # v_1..v_n, v

    @property
    def nodal(self) -> bool:
        return any(self.node_coefficients)

    @property
    def planar_coefficients(self) -> Tuple[int, ...]:
        """k_1..k_n, k, p_1..p_n, p: the `coeff` of TwoBody/ThreeBody."""
        return self.lambda_coefficients + self.varpi_coefficients


def _is_planet(token: str) -> bool:
    """A planet letter (either case, as before markers existed), but never the lower-case marker `n` (`N` is Neptune)."""
    return token not in _MARKERS and token.upper() in PLANET_LETTER_TO_NAME


def _bad(text: str, why: str) -> ValueError:
    return ValueError(
        f'Bad MMR notation {text!r}: {why}. Use 3J-1 (short), 3J-1+0-2 or 3J-1+0+0+0-2 (positional: lambda, then varpi and '
        'Omega coefficients, planets first), or markers 3J-1p0-2 / 3J-1n0-2.'
    )


def check_dalembert(text: str, coefficients, nodes) -> None:
    """ValueError unless every coefficient (nodes included) sums to 0 and the node coefficients sum to an even number."""
    total = int(sum(coefficients)) + int(sum(nodes))
    if total != 0:
        raise ValueError(f"Sum of integers in a resonance should follow the D'Alembert rule. Given {text}, the sum is equal to {total}.")
    if int(sum(nodes)) % 2:
        raise ValueError(f"The node coefficients of {text} sum to {int(sum(nodes))}: d'Alembert needs an even sum (a power of sin^2(i/2)).")


class _Reader:
    """The tokens of one notation, read left to right (`parse_mmr`)."""

    def __init__(self, notation: str):
        self.notation = notation
        text = notation.replace(' ', '')
        self.tokens = _TOKEN.findall(text)
        if not self.tokens or ''.join(self.tokens) != text:
            raise _bad(notation, 'unexpected characters')
        self.position = 0

    def peek(self) -> str:
        return self.tokens[self.position] if self.position < len(self.tokens) else ''

    def number(self, signed: bool = True) -> int:
        token = self.peek()
        if not token or token.isalpha():
            raise _bad(self.notation, 'a number is missing')
        if signed and token[0] not in '+-':
            raise _bad(self.notation, f'{token!r} needs a sign')
        self.position += 1
        return int(token)

    def planet(self) -> str:
        letter = self.peek().upper()
        if letter not in PLANET_LETTER_TO_NAME:
            raise _bad(self.notation, f'{letter!r} is not a planet letter')
        self.position += 1
        return PLANET_LETTER_TO_NAME[letter]

    def marker_part(self, n: int) -> Tuple[int, ...]:
        """The n + 1 numbers after a marker, the first one with or without its sign."""
        first = self.number(signed=not self.peek().isdigit())
        return (first,) + tuple(self.number() for _ in range(n))


def _slow_parts(reader: _Reader, n: int, lambdas) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """(varpi, node) coefficients after the lambda part: short, positional or markers (module docstring)."""
    rest = reader.tokens[reader.position :]
    zeros = (0,) * (n + 1)
    if not rest:  # short form
        return (0,) * n + (-sum(lambdas),), zeros
    if not any(token.isalpha() for token in rest):  # positional
        if any(token[0] not in '+-' for token in rest):
            raise _bad(reader.notation, 'every positional number needs a sign')
        values = tuple(int(token) for token in rest)
        if len(values) == n + 1:
            return values, zeros
        if len(values) == 2 * (n + 1):
            return values[: n + 1], values[n + 1 :]
        raise _bad(reader.notation, f'{len(lambdas) + len(values)} coefficients for {n} planet(s): {2 * n + 2} or {3 * n + 3} expected')
    parts = {}
    for marker in _MARKERS:
        if reader.peek() == marker:
            reader.position += 1
            parts[marker] = reader.marker_part(n)
    if reader.peek():
        raise _bad(reader.notation, f"markers are 'p' then 'n', each followed by {n + 1} numbers")
    return parts.get('p', zeros), parts.get('n', zeros)


def parse_mmr(notation: str) -> MMRNotation:
    """The coefficients of a prograde MMR in the package notation (module docstring); ValueError for anything else,
    including a resonance that breaks the d'Alembert rule or has an odd sum of node coefficients."""
    reader = _Reader(notation)
    if not reader.peek().isdigit():
        raise _bad(notation, 'it must start with the unsigned coefficient of a planet')
    lambdas, planets = [reader.number(signed=False)], [reader.planet()]
    lambdas.append(reader.number())
    if _is_planet(reader.peek()):  # a second planet
        planets.append(reader.planet())
        lambdas.append(reader.number())
    varpi, nodes = _slow_parts(reader, len(planets), lambdas)
    check_dalembert(notation, tuple(lambdas) + tuple(varpi), nodes)
    return MMRNotation(tuple(planets), tuple(lambdas), tuple(varpi), tuple(nodes))


def positional_key(parsed: MMRNotation) -> str:
    """The package key (`to_s()`) of a parsed MMR: 2n + 2 numbers for a planar angle (`3J-1+0-2`), 3n + 3 for a nodal
    one (`3J-1+0+0+0-2`)."""
    text = ''.join(f'{k:+d}{PLANET_NAME_TO_LETTER[p]}' for p, k in zip(parsed.planets, parsed.lambda_coefficients)).lstrip('+')
    slow = parsed.lambda_coefficients[-1:] + parsed.varpi_coefficients + (parsed.node_coefficients if parsed.nodal else ())
    return text + ''.join(f'{c:+d}' for c in slow)


def planets_parsed(notation: str, n_planets: int, wrong_count: str):
    """(coeff, planets, node_coeff) lists of a notation that must name `n_planets` planets (TwoBody 1, ThreeBody 2);
    Exception(`wrong_count` + the reason) when it names another number of planets."""
    tokens = _TOKEN.findall(notation.replace(' ', ''))
    letters = [token for token in tokens if token.isalpha() and token not in _MARKERS]
    numbers = sum(1 for token in tokens if not token.isalpha())
    markers = any(token in _MARKERS for token in tokens)
    counts = {n_planets + 1, 2 * n_planets + 2, 3 * n_planets + 3}
    try:
        parsed = parse_mmr(notation)
    except ValueError as exc:
        if len(letters) != n_planets or not (markers or numbers in counts):
            raise Exception(f'{wrong_count} {exc}') from exc
        raise
    if len(parsed.planets) != n_planets:
        raise Exception(f'{wrong_count} {notation} names {len(parsed.planets)} planet(s).')
    return list(parsed.planar_coefficients), list(parsed.planets), list(parsed.node_coefficients)
