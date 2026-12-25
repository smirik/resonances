from typing import ClassVar, Optional, Tuple
import numpy as np
from resonances.resonance.resonance import Resonance
from resonances.data.invariable_plane import longitudes_in_invariable_plane
from resonances.resonance.mmr_notation import check_dalembert
from resonances.resonance.planets_mappings import planet_name_from_letter, planet_letter_from_name


class MMR(Resonance):
    mmr_type: ClassVar[str] = "mmr"
    # True for resonances of orbits with i > 90 deg (RetrogradeTwoBody)
    retrograde: ClassVar[bool] = False
    # How each angle in coeff turns when the frame is rotated about z: None = all +1, the
    # D'Alembert rule sum(coeff) == 0. A retrograde angle mixes angles that turn both ways.
    rotation_weights: ClassVar[Optional[Tuple[int, ...]]] = None

    def __init__(self, coeff, planets_names=None, index_of_planets=None, node_coeff=None):
        """`coeff`: the lambda and varpi coefficients (planets', then the body's: TwoBody [k_P, k, p_P, p]); `node_coeff`:
        the Omega coefficients of a prograde angle in the same order (None = zeros; d'Alembert counts them, their sum
        must be even). A nodal prograde angle is measured from the invariable plane (`calc_angle`)."""
        self.coeff = np.array(coeff)
        if self.coeff[0] <= 0:
            raise Exception("The primary coefficient of the resonance should be greater than 0. Given {}.".format(self.coeff[0]))

        size = len(self.coeff) // 2
        self.node_coeff = np.zeros(size, dtype=int) if node_coeff is None else np.array([int(c) for c in node_coeff])
        if len(self.node_coeff) != size:
            raise Exception(f'{len(self.node_coeff)} node coefficients for {size - 1} planet(s): {size} expected.')
        if self.nodal:
            if self.rotation_weights is not None:
                raise Exception('Node coefficients are written into the coefficients of a retrograde resonance (its k).')
            check_dalembert(', '.join(str(int(e)) for e in list(coeff) + list(self.node_coeff)), self.coeff, self.node_coeff)

        weights = np.ones(len(self.coeff)) if self.rotation_weights is None else np.array(self.rotation_weights)
        if not self.nodal and np.dot(weights, self.coeff) != 0:
            raise Exception(
                "Sum of integers in a resonance should follow the D'Alembert rule. Given {}, the sum is equal to {}.".format(
                    ', '.join(str(e) for e in coeff), int(np.dot(weights, self.coeff))
                )
            )

        if planets_names is None:
            self.planets_names = []
        else:
            self.planets_names = planets_names

        self._resonant_axis = None
        self.index_of_planets = index_of_planets

    @property
    def type(self) -> str:
        return 'mmr'

    @property
    def nodal(self) -> bool:
        """A prograde angle with an Omega term (its angle is measured from the invariable plane)."""
        return bool(np.any(self.node_coeff))

    def check_gcd(self) -> None:
        """Exception when the angle is an integer multiple of another argument. A planar angle: the lambda coefficients
        have gcd 1 (`4J-2` is the 2:1 again). A nodal angle: refused only when every coefficient shares a factor d > 1
        and the angle / d is itself a d'Alembert argument (even node sum): 6J-2S-2+0+0+0+0+0-2 = 2 (3J-1S-1 - Omega),
        whose node sum is odd, is a term of its own (the sin^2(i/2) factor), 4J-2+0+0+0-2 likewise."""
        n_lambda = len(self.coeff) // 2
        lambdas = [int(c) for c in self.coeff[:n_lambda]]
        if not self.nodal:
            if np.gcd.reduce(lambdas) > 1:
                raise Exception('The integers should have gcd equals 1. Given {}.'.format(', '.join(str(e) for e in self.coeff)))
            return
        everything = [int(c) for c in self.coeff] + [int(c) for c in self.node_coeff]
        factor = int(np.gcd.reduce(everything))
        if factor > 1 and (sum(int(c) for c in self.node_coeff) // factor) % 2 == 0:
            raise Exception(
                'The integers should have gcd equals 1 (the angle is {} times another argument). Given {}.'.format(
                    factor, ', '.join(str(e) for e in everything)
                )
            )

    def nodal_angle(self, body, planets) -> float:
        """The angle of a nodal prograde resonance from REBOUND orbits, every longitude, perihelion and node of the body
        and its planets measured from the invariable plane (`longitudes_in_invariable_plane`, from Omega, omega, M only).
        Coefficient order: `coeff` = k_j.., k, p_j.., p; `node_coeff` = v_j.., v."""
        n = len(planets)
        angle = 0.0
        for index, orbit in enumerate(list(planets) + [body]):
            lam, varpi, node = longitudes_in_invariable_plane(orbit.inc, orbit.Omega, orbit.omega, orbit.M)
            angle += self.coeff[index] * float(lam) + self.coeff[n + 1 + index] * float(varpi) + self.node_coeff[index] * float(node)
        return angle

    def nodal_suffix(self) -> str:
        """The node coefficients of the positional key (`+0-4`), empty for a planar angle (its key is unchanged)."""
        return ''.join(f'{int(c):+d}' for c in self.node_coeff) if self.nodal else ''

    def number_of_bodies(self):
        return len(self.coeff) // 2

    def get_planet_name_from_letter(self, letter):
        planet = planet_name_from_letter(letter)
        if planet == letter:
            raise Exception('Bad notation used. Only the following letter are available: R (for Mercury), V, E, M, J, S, U, N ')
        return planet

    def get_letter_from_planet_name(self, planet_name: str) -> str:
        return planet_letter_from_name(planet_name)

    @property
    def resonant_axis(self):
        if self._resonant_axis is None:
            self._resonant_axis = self.calculate_resonant_axis()
        return self._resonant_axis

    @resonant_axis.setter
    def resonant_axis(self, value):
        self._resonant_axis = value

    def calculate_resonant_axis(self):  # pragma: no cover
        pass
