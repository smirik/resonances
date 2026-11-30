import re
from typing import Union

from resonances.mmr.mmr import MMR
from resonances.resonance.resonance import Resonance
from resonances.secular.secular_resonance import SECULAR_RESONANCE_ALIASES, SecularResonance
from resonances.mmr.three_body import ThreeBody
from resonances.mmr.two_body import TwoBody
from resonances.mmr.retrograde_two_body import RetrogradeTwoBody
from resonances.lidov_kozai.lidov_kozai_resonance import LidovKozaiResonance
from resonances.resonance.mmr_notation import parse_mmr

RETROGRADE_LOOKALIKE = re.compile(r'^\d+[A-Za-z][-+]\d+[rR]\d*$')


def create_mmr(coeff, planets_names=None):  # noqa: C901
    """Create Mean Motion Resonance (MMR) object(s) based on the input format.
    This function serves as a factory method for creating MMR objects. It supports multiple input formats
    and provides a universal interface for MMR creation.

    Args:
        coeff: Input that defines the resonance(s). Can be:
            - An MMR instance (returned as-is)
            - A string in format "2J-1" (two-body) or "4M-2J-1" (three-body) for MMR, with the slow coefficients
              positionally ("3J-1+0-2", nodal "3J-1+0+0+0-2") or after markers ("3J-1p0-2", "3J-1n0-2";
              `resonances.resonance.mmr_notation`)
            - A string "1J-3r0" for the 1/-3 retrograde resonance with Jupiter, k = 0
              (RetrogradeTwoBody; a list of numbers always means a prograde MMR)
            - A list of coefficients: 4 elements for two-body or 6 elements for three-body resonance; a nodal
              two-body angle has 6 (k_P, k, p_P, p, v_P, v) and needs `planets_names` of one planet, a nodal
              three-body angle has 9
            - A list of strings, each in format "2J-1", "4M-2J-1"
            - A list of MMR objects (returned as-is)
        planets_names (list, optional): List of planet names when using coefficient list format.
            Defaults to None.
    Returns:
        MMR or list: A single MMR object or list of MMR objects
    Raises:
        Exception: If the input format is invalid or the number of coefficients doesn't match
            required format (2 or 3 bodies)
    Examples:
        >>> create_mmr("2J-1")  # Creates two-body MMR from string
        >>> create_mmr([1, 2, -3, 4])  # Creates two-body MMR from coefficients
        >>> create_mmr("4M-2J-1")  # Creates three-body MMR from string
        >>> create_mmr("1J-3r0")  # Creates retrograde two-body MMR
        >>> create_mmr(['4J-2S-1', '1J-1'])  # Creates list of MMRs
        >>> create_mmr(existing_mmr)  # Returns existing MMR instance as-is
        >>> create_mmr([mmr1, mmr2])  # Returns list of MMR instances as-is
    """

    if isinstance(coeff, MMR):
        return coeff

    if isinstance(coeff, list):
        if len(coeff) == 0:
            raise Exception('If input is a list, it should contain a string representation of MMRs, MMR objects, or coefficients.')
        if isinstance(coeff[0], MMR):
            return coeff
        if isinstance(coeff[0], str):
            return [create_mmr(c) for c in coeff]
        size = len(coeff)
        n_planets = len(planets_names) if planets_names is not None else None
        if size == 6 and n_planets == 1:  # a nodal two-body angle [k_P, k, p_P, p, v_P, v]
            return TwoBody(list(coeff[:4]), planets_names, node_coeff=list(coeff[4:]))
        if size == 9:  # a nodal three-body angle [k_1, k_2, k, p_1, p_2, p, v_1, v_2, v]
            return ThreeBody(list(coeff[:6]), planets_names, node_coeff=list(coeff[6:]))
        if 6 == size:
            return ThreeBody(coeff, planets_names)
        elif 4 == size:
            return TwoBody(coeff, planets_names)
        else:
            raise Exception(
                'Cannot create a resonance because the number of coefficients is wrong. '
                'It should be 4 or 6 (two-body), 6 or 9 (three-body). Given {}.'.format(len(coeff))
            )

    if isinstance(coeff, str):
        # Parse as MMR string
        coeff = coeff.replace(" ", "")
        # Before the parser: '1J-3r0' is a retrograde resonance. A lowercase r appears in no other MMR notation, so
        # '1J-3r', '1J+3r0' or '1J-3R0' is a malformed retrograde one, and RetrogradeTwoBody raises its notation
        # message for it.
        if RETROGRADE_LOOKALIKE.match(coeff):
            return RetrogradeTwoBody(coeff)
        try:
            parsed = parse_mmr(coeff)
        except ValueError as exc:
            raise Exception(f"""Cannot create a resonance because the notation is wrong.
                 It should have either two or three bodies (i.e. 2J-1 or 4M-2J-1) for MMR. Given {coeff}. {exc}""") from exc
        cls = TwoBody if len(parsed.planets) == 1 else ThreeBody
        return cls(list(parsed.planar_coefficients), list(parsed.planets), node_coeff=list(parsed.node_coefficients))

    raise Exception(
        'The argument should be either a string if you use the short notation (i.e. 2J-1) or a list containing 2 or 3 elements.'
    )


def create_secular_resonance(secular_type):
    """Create Secular Resonance object based on the input format.

    This function serves as a factory method for creating secular resonance objects.

    Args:
        secular_type: Input that defines the secular resonance. Can be:
            - A SecularResonance instance (returned as-is)
            - A string in format "nu6", "nu5", "nu16"
            - A string in mathematical format like "g-g5", "2g-g5-g6", "2(g-g6)+(s-s6)", etc.
            - A list of strings, each representing a secular resonance type
            - A list of SecularResonance objects (returned as-is)
        planets_names (list, optional): List of planet names for custom
            Defaults to None.

    Returns:
        SecularResonance or list: A single SecularResonance object or list of objects

    Raises:
        Exception: If the input format is invalid or the secular resonance type is unknown

    Examples:
        >>> create_secular_resonance("nu6")  # Creates ν₆ secular resonance
        >>> create_secular_resonance("nu5")  # Creates ν₅ secular resonance
        >>> create_secular_resonance("nu16") # Creates ν₁₆ secular resonance
        >>> create_secular_resonance("g-g5") # Creates secular resonance from formula
        >>> create_secular_resonance("2*g-g5-g6") # Creates complex secular resonance
        >>> create_secular_resonance(['nu6', 'nu5'])  # Creates list of secular resonances
        >>> create_secular_resonance(existing_secular)  # Returns existing instance as-is
        >>> create_secular_resonance([sec1, sec2])  # Returns list of instances as-is
    """

    if isinstance(secular_type, SecularResonance):
        return secular_type

    if isinstance(secular_type, str):
        secular_lower = secular_type.lower()
        formula = SECULAR_RESONANCE_ALIASES.get(secular_lower, secular_type)
        return SecularResonance(formula=formula)

    if isinstance(secular_type, list):
        return [create_secular_resonance(s) for s in secular_type]

    raise Exception('The argument should be either a string (i.e. "nu6" or "g-g5") or a SecularResonance object.')


LIDOV_KOZAI_NAMES = ('lk', 'lkr', 'lidov-kozai', 'lidov_kozai', 'lidovkozai', 'lidov', 'kozai')


def detect_resonance_type(resonance: Union[Resonance, str]) -> str:
    """'mmr', 'secular' or 'lidov_kozai' for a Resonance or its string notation.

    A string is secular if it is an alias ('nu6', 'z1', case-insensitive) or if its only
    letters are the lowercase g and s of a secular formula ('g-g6', '2(g-g6)+(s-s6)').
    Anything else is an MMR: MMR notation names planets by capital letters, so '2S-1',
    '2S-1+0-1' and '4J-2S-1' are MMRs although they start like '2s'.
    """
    if isinstance(resonance, Resonance):
        return resonance.type
    elif isinstance(resonance, str):
        normalized = resonance.lower()
        if normalized.split(':', 1)[0] in LIDOV_KOZAI_NAMES:
            return 'lidov_kozai'
        if normalized in SECULAR_RESONANCE_ALIASES:
            return 'secular'
        letters = {c for c in resonance if c.isalpha()}
        if letters and letters <= {'g', 's'}:
            return 'secular'
        return 'mmr'
    raise Exception('The argument should be either a string (i.e. "nu6") or a Resonance object.')


def create_resonance(resonance: Union[Resonance, str]) -> Resonance:
    if isinstance(resonance, Resonance):
        return resonance
    elif isinstance(resonance, str):
        res_type = detect_resonance_type(resonance)
        if res_type == 'mmr':
            try:
                return create_mmr(resonance)
            except Exception as exc:
                if {c for c in resonance if c.isalpha()} <= {'g', 's', 'G', 'S'}:
                    raise ValueError(f"{exc} If '{resonance}' is a secular formula, write g and s in lowercase (e.g. 'g-g6').") from exc
                raise
        elif res_type == 'secular':
            return create_secular_resonance(resonance)
        elif res_type == 'lidov_kozai':
            identifier = resonance.split(':', 1)[1].strip() if ':' in resonance else resonance.strip()
            if identifier.lower() in ['lk', 'lkr', 'lidov-kozai', 'lidov_kozai', 'lidovkozai', 'kozai']:
                identifier = 'LK'
            return LidovKozaiResonance(identifier=identifier or 'LK')
        else:
            raise Exception(f'Unknown resonance type: {res_type}')
    raise Exception('The argument should be either a valid secular resonance (i.e. "nu6") or a Resonance object.')
