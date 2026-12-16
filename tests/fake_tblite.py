"""A stand-in for tblite.interface.Calculator built on ASE's EMT.

Optimization and frequency tests patch ``core._make_calculator`` with
:func:`make_fake`, so they exercise the whole plugin path (single point
summary, ASE optimizer, Hessian, IR intensities, dialog) quickly and
without tblite.  Fixed atomic charges give a dipole that is linear in
the coordinates, so IR intensities have a closed form to check against.
"""

import numpy as np
from ase import Atoms
from ase.calculators.emt import EMT

from tblite_calculator import core

CALLS = []


class FakeResult:
    def __init__(self, data):
        self._data = data

    def get(self, key):
        return self._data[key]


def fixed_charges(numbers):
    """O/N/C negative, H positive, summing to zero for neutral molecules."""
    q = np.array([0.2 if z == 1 else 0.0 for z in numbers], dtype=float)
    n_h = sum(1 for z in numbers if z == 1)
    heavy = [i for i, z in enumerate(numbers) if z != 1]
    if heavy:
        q[heavy] = -0.2 * n_h / len(heavy)
    return q


class FakeCalculator:
    def __init__(self, numbers, positions_bohr, **settings):
        self.numbers = np.asarray(numbers, dtype=int)
        self.positions_bohr = np.asarray(positions_bohr, dtype=float)
        self.settings = settings
        CALLS.append(settings)

    def singlepoint(self):
        nat = len(self.numbers)
        pos_a = self.positions_bohr / core.BOHR_PER_ANGSTROM
        atoms = Atoms(numbers=self.numbers, positions=pos_a)
        atoms.calc = EMT()
        e_ev = float(atoms.get_potential_energy())
        forces = atoms.get_forces()
        q = fixed_charges(self.numbers)
        wiberg = np.zeros((nat, nat))
        for i in range(nat):
            for j in range(i + 1, nat):
                if np.linalg.norm(pos_a[i] - pos_a[j]) < 1.2:
                    wiberg[i, j] = wiberg[j, i] = 0.95
        return FakeResult({
            "energy": e_ev / core.HARTREE_TO_EV,
            "gradient": -forces / core.HARTREE_BOHR_TO_EV_ANGSTROM,
            "energies": np.full(nat, e_ev / core.HARTREE_TO_EV / nat),
            "charges": q,
            # positions are already centred on the centre of mass
            "dipole": (q[:, None] * self.positions_bohr).sum(axis=0),
            "quadrupole": np.zeros(6),
            "orbital-energies": np.array([-0.8, -0.5, -0.4, 0.1]),
            "orbital-occupations": np.array([2.0, 2.0, 2.0, 0.0]),
            "bond-orders": wiberg,
        })


def make_fake(numbers, positions_bohr, **settings):
    return FakeCalculator(numbers, positions_bohr, **settings)
