from typing import ClassVar
import numpy as np
from resonances.mmr.mmr import MMR
import resonances.data.util as util
from resonances.data import const
from resonances.resonance.mmr_notation import planets_parsed


class ThreeBody(MMR):
    """sigma = k_1 lambda_1 + k_2 lambda_2 + k lambda + p_1 varpi_1 + p_2 varpi_2 + p varpi (+ v_1 Omega_1 + v_2 Omega_2 +
    v Omega): `coeff` = [k_1, k_2, k, p_1, p_2, p], `node_coeff` = [v_1, v_2, v]. Notation: `4J-2S-1`,
    `4J-2S-1+0+0-1`, nodal `6J-2S-2+0+0+0+0-1-1` or `6J-2S-2n0-1-1`. A nodal angle is measured from the invariable
    plane."""

    mmr_type: ClassVar[str] = "three-body"

    def __init__(self, coeff, planets_names=None, node_coeff=None):
        if isinstance(coeff, str):
            coeff, planets_names, node_coeff = self.init_from_short_notation(coeff)

        super().__init__(coeff, planets_names, node_coeff=node_coeff)

        self.check_gcd()

    def calc_angle(self, body, planets):
        if self.nodal:
            return self.nodal_angle(body, planets[:2])
        body1 = planets[0]
        body2 = planets[1]
        angle = (
            self.coeff[0] * body1.l
            + self.coeff[1] * body2.l
            + self.coeff[2] * body.l
            + self.coeff[3] * (body1.Omega + body1.omega)
            + self.coeff[4] * (body2.Omega + body2.omega)
            + self.coeff[5] * (body.Omega + body.omega)
        )
        return angle

    def order(self):
        return abs((0 - self.coeff[0] - self.coeff[1] - self.coeff[2]))

    def init_from_short_notation(self, s):
        """(coeff, planets_names, node_coeff) of any notation of this class (short, positional, markers; `parse_mmr`)."""
        return planets_parsed(s, 2, 'You must specify three integers only for a short notation, i.e., 4J-2S-1.')

    def to_s(self):
        if not hasattr(self, '_to_s'):
            self._to_s = (
                '{:d}{:.1}{:+d}{:.1}{:+d}{:+d}{:+d}{:+d}'.format(
                    int(self.coeff[0]),
                    self.get_letter_from_planet_name(self.planets_names[0]),
                    int(self.coeff[1]),
                    self.get_letter_from_planet_name(self.planets_names[1]),
                    int(self.coeff[2]),
                    int(self.coeff[3]),
                    int(self.coeff[4]),
                    int(self.coeff[5]),
                )
                + self.nodal_suffix()
            )
        return self._to_s

    def to_short(self):
        if not hasattr(self, '_to_short'):
            self._to_short = '{:d}{:.1}{:+d}{:.1}{:+d}'.format(
                int(self.coeff[0]),
                self.get_letter_from_planet_name(self.planets_names[0]),
                int(self.coeff[1]),
                self.get_letter_from_planet_name(self.planets_names[1]),
                int(self.coeff[2]),
            )
        return self._to_short

    def calculate_resonant_axis(self):
        if len(self.planets_names) != 2:
            raise Exception('Cannot calculate resonant axis if the amount of planets is not equal to 2!')

        """ "
        a_i - semi-major axis of two planets and the body
        n_i — mean motions
        l_i — longitude of node
        p_i — the names of the planets
        The indexes 1,2 refers to the planets, no index — to the body
        k — gravitational constant (~0.017)
        """
        p1 = self.planets_names[0]
        p2 = self.planets_names[1]

        n1 = util.mean_motion_from_axis(const.PLANETS_AXIS[p1])
        n2 = util.mean_motion_from_axis(const.PLANETS_AXIS[p2])

        l1 = 0
        l2 = 0

        n = (-self.coeff[0] * n1 - self.coeff[1] * n2 - self.coeff[3] * l1 - self.coeff[4] * l2) / self.coeff[2]

        if n < 0:
            raise Exception('Something weird has happened for {}. Mean motion = {}'.format(self.to_short(), n))

        la = 0.0
        for planet in const.SOLAR_SYSTEM:
            ap = const.PLANETS_AXIS[planet]
            mp = const.PLANETS_MASS[planet]
            a = util.axis_from_mean_motion(n)

            if a > ap:
                la = la + (3 * np.pi / 2 * mp / (1.0 + mp) ** 1.5 * (ap**2 / a**3.5)) / const.DAYS_IN_YEAR
            else:
                la = la + (3 * np.pi / 2 * mp * (np.sqrt(a) / ap) ** 3) / const.DAYS_IN_YEAR

        n = (-self.coeff[0] * n1 - self.coeff[1] * n2 - self.coeff[3] * l1 - self.coeff[4] * l2 - self.coeff[5] * la) / self.coeff[
            2
        ]  # noqa: B950

        if n < 0:
            raise Exception('Something weird has happened for {}. Mean motion = {}'.format(self.to_short(), n))

        a = util.axis_from_mean_motion(n)

        return a

    # Yes, I know that it is a bad practice to keep commented code.
    # However, this might be useful for some edge cases.
    # def another_calculate_axis(self):
    #     """ "
    #     a_i - semi-major axis of two planets and the body
    #     n_i — mean motions
    #     l_i — longitude of node
    #     p_i — the names of the planets
    #     The indexes 1,2 refers to the planets, no index — to the body
    #     k — gravitational constant (~0.017)
    #     """
    #     p1 = self.planets_names[0]
    #     p2 = self.planets_names[1]

    #     a1 = const.PLANETS_AXIS[p1]
    #     a2 = const.PLANETS_AXIS[p2]

    #     n1 = util.mean_motion_from_axis(a1)
    #     n2 = util.mean_motion_from_axis(a2)

    #     l1 = util.from_s_to_yr(const.PLANETS_LONGITUDE[p1])
    #     l2 = util.from_s_to_yr(const.PLANETS_LONGITUDE[p2])

    #     k = const.K

    #     n = (-self.coeff[0] * n1 - self.coeff[1] * n2 - self.coeff[3] * l1 - self.coeff[4] * l2) / self.coeff[2]

    #     if n < 0:
    #         raise Exception('Something weird has happened for {}. Mean motion = {}'.format(self.to_short(), n))

    #     a = util.axis_from_mean_motion(n)
    #     eps = (a1 - a) / a1
    #     l = k / (2 * np.pi) * np.sqrt(a / a1) * (eps ** 2) * n1

    #     n = (-self.coeff[0] * n1 - self.coeff[1] * n2 - self.coeff[3] * l1 - self.coeff[4] * l2 - self.coeff[5] * l) / self.coeff[2] # noqa: B950

    #     if n < 0:
    #         raise Exception('Something weird has happened for {}. Mean motion = {}'.format(self.to_short(), n))

    #     a = util.axis_from_mean_motion(n)
    #     return a
