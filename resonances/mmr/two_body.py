from typing import ClassVar
from resonances.mmr.mmr import MMR
from resonances.data import const
from resonances.resonance.mmr_notation import planets_parsed


class TwoBody(MMR):
    """sigma = k_P lambda_P + k lambda + p_P varpi_P + p varpi (+ v_P Omega_P + v Omega): `coeff` = [k_P, k, p_P, p],
    `node_coeff` = [v_P, v]. Notation (`resonances.resonance.mmr_notation`): `3J-1`, `3J-1+0-2`, nodal `3J-1+0+0+0-2` or
    `3J-1n0-2`. A nodal angle is measured from the invariable plane."""

    mmr_type: ClassVar[str] = "two-body"

    def __init__(self, coeff, planets_names=None, node_coeff=None):
        if isinstance(coeff, str):
            coeff, planets_names, node_coeff = self.init_from_short_notation(coeff)

        super().__init__(coeff, planets_names, node_coeff=node_coeff)

        self.check_gcd()

    def calc_angle(self, body, planets):
        if self.nodal:
            return self.nodal_angle(body, planets[:1])
        body1 = planets[0]
        angle = (
            self.coeff[0] * body1.l
            + self.coeff[1] * body.l
            + self.coeff[2] * (body1.Omega + body1.omega)
            + self.coeff[3] * (body.Omega + body.omega)
        )
        return angle

    def order(self) -> int:
        return int(abs((0 - self.coeff[0] - self.coeff[1])))

    def init_from_short_notation(self, s):
        """(coeff, planets_names, node_coeff) of any notation of this class (short, positional, markers; `parse_mmr`)."""
        return planets_parsed(s, 1, 'You must specify two integers only for a short notation, i.e., 2J-1.')

    def to_s(self):
        if not hasattr(self, '_to_s'):
            self._to_s = (
                '{:d}{:.1}{:+d}{:+d}{:+d}'.format(
                    int(self.coeff[0]),
                    self.get_letter_from_planet_name(self.planets_names[0]),
                    int(self.coeff[1]),
                    int(self.coeff[2]),
                    int(self.coeff[3]),
                )
                + self.nodal_suffix()
            )
        return self._to_s

    def to_short(self):
        if not hasattr(self, '_to_short'):
            self._to_short = '{:d}{:.1}{:+d}'.format(
                int(self.coeff[0]),
                self.get_letter_from_planet_name(self.planets_names[0]),
                int(self.coeff[1]),
            )
        return self._to_short

    def calculate_resonant_axis(self):
        """Kepler's third law at the commensurability m_p n_p + m n = 0, i.e. n = -m_p/m n_p.

        Prograde orbits only: the condition has a solution n > 0 only when the planet's and the
        body's coefficients have opposite signs. '3J+2' (n = -1.5 n_J) is not a resonance of a
        prograde body, and its angle circulates at about 6 n_J. Resonances of orbits with
        i > 90 deg are RetrogradeTwoBody ('3J-2r0').
        """
        if len(self.planets_names) != 1:
            raise Exception('Cannot calculate resonant axis if the only planet is not specified!')
        if self.coeff[1] >= 0:
            raise Exception(f'{self.to_short()} has no prograde solution: the body coefficient must be negative.')

        planet_axis = const.PLANETS_AXIS[self.planets_names[0]]
        return planet_axis * (-self.coeff[1] / self.coeff[0]) ** (2.0 / 3.0)
