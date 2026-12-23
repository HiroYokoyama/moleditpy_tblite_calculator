"""Core tests for the Tblite Calculator plugin (real tblite, no Qt)."""

import numpy as np
import pytest

from tblite_calculator import core

# Water at a reasonable geometry (Angstrom)
NUMBERS = [8, 1, 1]
POSITIONS = [[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]]


def test_singlepoint_matches_ase_interface():
    """The direct interface must agree with tblite's own ASE calculator."""
    from ase import Atoms
    from tblite.ase import TBLite

    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS)
    atoms.calc = TBLite(method="GFN2-xTB", verbosity=0)
    expected_ev = atoms.get_potential_energy()

    result = core.run_singlepoint(NUMBERS, POSITIONS)
    # 1e-4 eV, not tighter: the ASE wrapper and the direct interface use
    # slightly different Kelvin->Hartree constants for the electronic
    # temperature, which moves the smeared energy at the 1e-6 eV level.
    assert result["energy_ev"] == pytest.approx(expected_ev, abs=1e-4)
    # Charges are Mulliken and must sum to the total charge
    assert sum(result["charges"]) == pytest.approx(0.0, abs=1e-4)
    assert result["charges"][0] < 0 < result["charges"][1]
    # GFN2's dipole for water is 2.27 D. Cross-check: tblite's ASE wrapper
    # reports 0.4726 for the same geometry, which is the value in e*Angstrom
    # -- 0.4726 * 4.8032 = 2.27 D, so the two interfaces agree and the ASE
    # wrapper's "Debye" label is the odd one out.
    assert result["dipole_magnitude_debye"] == pytest.approx(2.27, abs=0.1)
    assert result["homo_lumo_gap_ev"] > 0
    # O-H Wiberg bond orders close to 1, H...H essentially zero (filtered)
    orders = {(i, j): v for i, j, v in result["bond_orders"]}
    assert orders[(0, 1)] == pytest.approx(0.9, abs=0.25)
    assert (1, 2) not in orders


def test_gfn1_and_ipea1_methods_run():
    for method in ("GFN1-xTB", "IPEA1-xTB"):
        result = core.run_singlepoint(NUMBERS, POSITIONS, method=method)
        assert np.isfinite(result["energy_hartree"])


def test_alpb_solvation_stabilises_water():
    gas = core.run_singlepoint(NUMBERS, POSITIONS)
    solv = core.run_singlepoint(
        NUMBERS, POSITIONS, solvation=("alpb", "water")
    )
    assert solv["energy_hartree"] < gas["energy_hartree"]
    gbsa = core.run_singlepoint(
        NUMBERS, POSITIONS, solvation=("gbsa", "water")
    )
    assert gbsa["energy_hartree"] < gas["energy_hartree"]


def test_unknown_solvent_fails_loudly():
    with pytest.raises(Exception):
        core.run_singlepoint(
            NUMBERS, POSITIONS, solvation=("alpb", "not-a-solvent")
        )


def test_cation_charge_and_multiplicity():
    result = core.run_singlepoint(NUMBERS, POSITIONS, charge=1, multiplicity=2)
    assert sum(result["charges"]) == pytest.approx(1.0, abs=1e-4)


def test_ip_ea_water():
    result = core.run_ip_ea(NUMBERS, POSITIONS)
    # xtb's documented --vipea example for water: delta-SCC differences
    # minus the 4.8455 eV empirical shift give IP 13.79 / EA -2.03 eV.
    # This geometry is close to theirs, so the values must land nearby.
    assert result["vertical_ip_ev"] == pytest.approx(13.79, abs=0.3)
    assert result["vertical_ea_ev"] == pytest.approx(-2.03, abs=0.3)
    assert result["cation_energy_hartree"] > result["energy_hartree"]


def test_electric_field_changes_energy():
    base = core.run_singlepoint(NUMBERS, POSITIONS)
    field = core.run_singlepoint(
        NUMBERS, POSITIONS, electric_field=(0.0, 0.0, 0.01)
    )
    assert field["energy_hartree"] != pytest.approx(base["energy_hartree"])


def test_spin_polarization_changes_triplet_energy():
    """Spin polarisation must reach the calculator: triplet O2 with the
    interaction on differs from the same run without it."""
    numbers = [8, 8]
    positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.208]]
    base = core.run_singlepoint(numbers, positions, multiplicity=3)
    spinpol = core.run_singlepoint(
        numbers, positions, multiplicity=3, spin_polarization=1.0
    )
    assert np.isfinite(spinpol["energy_hartree"])
    assert spinpol["energy_hartree"] != pytest.approx(base["energy_hartree"])
    assert sum(spinpol["charges"]) == pytest.approx(0.0, abs=1e-4)


def test_derive_charge_and_multiplicity_branches():
    from rdkit import Chem

    cases = {
        "O": (0, 1),          # closed-shell neutral
        "[CH3]": (0, 2),      # neutral radical -> doublet
        "[OH]": (0, 2),       # hydroxyl radical -> doublet
        "[OH-]": (-1, 1),     # anion, closed shell
        "[NH4+]": (1, 1),     # cation, closed shell
        "[CH3+]": (1, 1),     # methyl cation, closed shell
    }
    for smiles, expected in cases.items():
        mol = Chem.MolFromSmiles(smiles)
        assert core.derive_charge_and_multiplicity(mol) == expected, smiles


def test_derive_multiplicity_parity_reconciliation():
    """A radical cation whose radical electron is not reconciled with the
    electron count must be corrected (odd unpaired + even electrons)."""
    from rdkit import Chem

    # No sanitisation: re-sanitising would rewrite the radical markers,
    # and derive only reads formal charge / radical electrons / atoms.
    mol = Chem.RWMol(Chem.MolFromSmiles("[CH3]"))
    mol.GetAtomWithIdx(0).SetFormalCharge(1)
    mol = mol.GetMol()
    # 8 electrons, 1 marked radical -> parity fix drops it to a singlet.
    assert core.derive_charge_and_multiplicity(mol) == (1, 1)


def test_ip_ea_with_solvation():
    """Solvation settings must propagate into the ion calculations:
    the cation is stabilised (lower IP) and the anion too (higher EA)."""
    gas = core.run_ip_ea(NUMBERS, POSITIONS)
    solv = core.run_ip_ea(NUMBERS, POSITIONS, solvation=("alpb", "water"))
    assert np.isfinite(solv["vertical_ip_ev"])
    assert np.isfinite(solv["vertical_ea_ev"])
    assert solv["vertical_ip_ev"] < gas["vertical_ip_ev"]
    assert solv["vertical_ea_ev"] > gas["vertical_ea_ev"]


def test_open_shell_bond_orders_are_the_true_wiberg_matrix():
    """Regression: tblite's getter scrambles the open-shell bond-order
    array; the plugin must decode the raw buffer, not slice it. A methyl
    radical has three equivalent C-H bonds and no H-H bond."""
    import math

    positions = [[0.0, 0.0, 0.0]] + [
        [0.95 * math.sin(math.radians(a)), 0.95 * math.cos(math.radians(a)), 0.0]
        for a in (90, 210, 330)
    ]
    result = core.run_singlepoint([6, 1, 1, 1], positions, multiplicity=2)
    orders = {(i, j): v for i, j, v in result["bond_orders"]}
    for pair in ((0, 1), (0, 2), (0, 3)):
        assert orders[pair] == pytest.approx(0.996, abs=0.05)
    assert (1, 2) not in orders and (1, 3) not in orders and (2, 3) not in orders


def test_triplet_o2_bond_order():
    result = core.run_singlepoint(
        [8, 8], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.208]], multiplicity=3
    )
    orders = {(i, j): v for i, j, v in result["bond_orders"]}
    assert orders[(0, 1)] == pytest.approx(2.0, abs=0.4)


def test_ion_dipole_is_translation_invariant():
    """The dipole of a charged species is reported in the centre-of-mass
    frame, so moving the molecule must not change it."""
    numbers = [6, 6, 8, 8, 1, 1, 1]  # acetate
    positions = [
        [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.1, 1.0, 0.0],
        [2.1, -1.0, 0.0], [-0.4, 0.9, 0.0], [-0.4, -0.5, 0.8],
        [-0.4, -0.5, -0.8],
    ]
    here = core.run_singlepoint(numbers, positions, charge=-1)
    shifted = [[x + 5.0, y - 3.0, z + 2.0] for x, y, z in positions]
    there = core.run_singlepoint(numbers, shifted, charge=-1)
    assert there["dipole_magnitude_debye"] == pytest.approx(
        here["dipole_magnitude_debye"], abs=0.05
    )
    assert there["energy_hartree"] == pytest.approx(
        here["energy_hartree"], abs=1e-8
    )


def test_ip_ea_ion_multiplicity_for_closed_and_open_shell(monkeypatch):
    """Closed-shell (mult=1) uses doublet ions (2); open-shell (mult>1) uses mult-1."""
    calls = []

    class _FakeResult:
        def __init__(self, e):
            self._e = e

        def get(self, key):
            return self._e

    class _FakeCalc:
        def __init__(self, chg, mult):
            self._chg = chg
            self._mult = mult

        def singlepoint(self):
            calls.append((self._chg, self._mult))
            return _FakeResult(-10.0)

    monkeypatch.setattr(
        core,
        "run_singlepoint",
        lambda *a, **kw: {"energy_hartree": -10.0},
    )
    monkeypatch.setattr(
        core,
        "_make_calculator",
        lambda *a, charge, multiplicity, **kw: _FakeCalc(charge, multiplicity),
    )

    core.run_ip_ea([8, 1, 1], [[0, 0, 0], [1, 0, 0], [0, 1, 0]], charge=0, multiplicity=1)
    assert calls == [(1, 2), (-1, 2)]

    calls.clear()
    core.run_ip_ea([6, 1, 1, 1], [[0, 0, 0], [1, 0, 0], [-0.5, 0.86, 0], [-0.5, -0.86, 0]], charge=0, multiplicity=2)
    assert calls == [(1, 1), (-1, 1)]

    calls.clear()
    core.run_ip_ea([8, 8], [[0, 0, 0], [1.2, 0, 0]], charge=0, multiplicity=3)
    assert calls == [(1, 2), (-1, 2)]


def test_spin_polarized_orbitals_are_listed_per_spin_channel():
    """Regression: with spin polarization tblite returns one row of orbital
    energies and occupations per spin; the result must stay a flat list
    the orbital table can show, labelled alpha / beta."""
    import math

    positions = [[0.0, 0.0, 0.0]] + [
        [1.08 * math.sin(math.radians(a)), 1.08 * math.cos(math.radians(a)), 0.0]
        for a in (90, 210, 330)
    ]
    result = core.run_singlepoint([6, 1, 1, 1], positions, multiplicity=2,
                                  spin_polarization=1.0)
    energies = result["orbital_energies_ev"]
    occupations = result["orbital_occupations"]
    spins = result["orbital_spins"]
    assert all(isinstance(e, float) for e in energies)
    assert len(energies) == len(occupations) == len(spins)
    nao = len(spins) // 2
    assert spins == ["alpha"] * nao + ["beta"] * nao
    alpha = sum(o for o, s in zip(occupations, spins) if s == "alpha")
    beta = sum(o for o, s in zip(occupations, spins) if s == "beta")
    assert alpha == pytest.approx(4.0, abs=1e-3)
    assert beta == pytest.approx(3.0, abs=1e-3)
    assert result["homo_lumo_gap_ev"] > 0


def test_closed_shell_orbitals_have_no_spin_labels():
    result = core.run_singlepoint(NUMBERS, POSITIONS)
    assert result["orbital_spins"] is None
    assert len(result["orbital_energies_ev"]) == len(result["orbital_occupations"])


def test_ion_optimization_converges_in_an_electric_field():
    pytest.importorskip("ase")
    from tblite_calculator import geometry

    h = 0.6
    positions = [[0, 0, 0], [h, h, h], [h, -h, -h], [-h, h, -h], [-h, -h, h]]
    settings = dict(method="GFN2-xTB", charge=1, multiplicity=1,
                    electric_field=(0.0, 0.0, 0.01))
    r = geometry.run_optimization([7, 1, 1, 1, 1], positions, settings,
                                  fmax=0.02, max_steps=100)
    assert r["converged"] and r["max_force_ev_per_angstrom"] < 0.02
    raw = core.run_singlepoint([7, 1, 1, 1, 1], r["positions"], **settings)
    # tblite's gradient holds charge * field, which never vanishes.
    net = np.sum(raw["forces_ev_per_angstrom"], axis=0)
    assert net[2] == pytest.approx(0.01 * core.HARTREE_BOHR_TO_EV_ANGSTROM, rel=0.02)
