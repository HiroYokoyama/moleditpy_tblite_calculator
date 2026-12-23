"""Optimization and frequencies (geometry.py) on a fake tblite backend."""

import math

import numpy as np
import pytest
from ase.calculators.emt import EMT

import fake_tblite
from tblite_calculator import core, geometry

H2O = ([8, 1, 1], [[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]])
SETTINGS = dict(method="GFN2-xTB", charge=0, multiplicity=1, solvation=None,
                electric_field=None, spin_polarization=None, accuracy=1.0,
                electronic_temperature=300.0, max_iterations=250)


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    fake_tblite.CALLS.clear()
    monkeypatch.setattr(core, "_make_calculator", fake_tblite.make_fake)
    return fake_tblite.CALLS


def test_ase_calculator_units_and_settings(fake):
    calc = geometry.TbliteASE(**SETTINGS)
    atoms = geometry._atoms(*H2O, calc)
    sp = core.run_singlepoint(*H2O, **SETTINGS)
    assert atoms.get_potential_energy() == pytest.approx(sp["energy_ev"])
    assert np.allclose(atoms.get_forces(), sp["forces_ev_per_angstrom"])
    assert np.allclose(atoms.get_charges(), sp["charges"])
    dip_debye = atoms.get_dipole_moment() * core.AU_DIPOLE_TO_DEBYE * core.BOHR_PER_ANGSTROM
    assert np.allclose(dip_debye, sp["dipole_debye"])
    # The single point keeps the overlap matrix for the orbital plots;
    # the ASE calculator (every optimizer / Hessian step) does not.
    assert fake[0] == {**SETTINGS, "save_integrals": True}
    assert fake[1] == SETTINGS
    with pytest.raises(ValueError):
        geometry.TbliteASE(basis="sto-3g")


@pytest.mark.parametrize("optimizer", geometry.OPTIMIZERS)
def test_optimization_lowers_energy(optimizer):
    steps = []
    start = core.run_singlepoint(*H2O, **SETTINGS)["energy_ev"]
    r = geometry.run_optimization(*H2O, dict(SETTINGS, mode="optimization"),
                                  fmax=0.05, optimizer=optimizer,
                                  on_step=lambda *a: steps.append(a))
    assert r["converged"] and r["energy_ev"] < start
    assert r["steps"] == len(steps) - 1 and r["optimizer"] == optimizer
    assert r["mode"] == "optimization" and r["fmax_threshold"] == 0.05
    assert r["max_force_ev_per_angstrom"] < 0.05
    assert len(r["positions"]) == 3 and r["bond_orders"]  # full tblite summary


def test_optimization_not_converged_and_cancel():
    r = geometry.run_optimization(*H2O, SETTINGS, fmax=1e-4, max_steps=2)
    assert not r["converged"]
    with pytest.raises(geometry.CalculationCancelled):
        geometry.run_optimization(*H2O, SETTINGS, should_stop=lambda: True)
    with pytest.raises(ValueError):
        geometry.run_optimization(*H2O, SETTINGS, optimizer="SD")


def test_optimization_rejects_non_finite(monkeypatch):
    from ase import optimize

    class Exploding(optimize.LBFGS):
        def run(self, fmax, steps):
            atoms = getattr(self, "atoms", None) or self.optimizable.atoms
            atoms.positions[0, 0] = float("nan")
            return False

    monkeypatch.setattr(optimize, "LBFGS", Exploding)
    with pytest.raises(RuntimeError, match="non-finite"):
        geometry.run_optimization(*H2O, SETTINGS)


def test_frequencies_and_ir_intensities():
    opt = geometry.run_optimization(*H2O, SETTINGS, fmax=1e-3)
    r = geometry.run_frequencies(H2O[0], opt["positions"], SETTINGS)
    assert len(r["frequencies_cm1"]) == 3 and r["n_imaginary"] == 0
    assert r["hessian_method"] == "numerical" and r["stationary"]
    assert r["zpe_kcal_mol"] > 0 and r["mode"] == "frequencies"
    # Fixed charges: the dipole is linear, so I = k |sum q c|^2 / mu exactly.
    q = fake_tblite.fixed_charges(H2O[0])
    masses = geometry._masses(geometry._atoms(H2O[0], opt["positions"], None))
    for mode, value in zip(np.asarray(r["normal_modes"]), r["ir_intensities_km_mol"]):
        dmu = (q[:, None] * mode).sum(axis=0)
        mu = float((masses[:, None] * mode ** 2).sum())
        assert value == pytest.approx(geometry.KM_MOL_PER_E2_AMU * dmu @ dmu / mu, rel=1e-4)


def test_frequencies_away_from_minimum_and_cancel():
    r = geometry.run_frequencies(*H2O, SETTINGS)
    assert not r["stationary"]
    with pytest.raises(geometry.CalculationCancelled):
        geometry.run_frequencies(*H2O, SETTINGS, should_stop=lambda: True)


def test_ir_needs_a_dipole_and_restores_positions():
    atoms = geometry._atoms(*H2O, EMT())  # EMT has no dipole
    assert geometry.ir_intensities(atoms, np.ones((1, 3, 3))) is None
    r = geometry.run_frequencies(*H2O, SETTINGS, calculator=EMT())
    assert r["ir_intensities_km_mol"] is None
    atoms = geometry._atoms(*H2O, geometry.TbliteASE(**SETTINGS))
    before = atoms.get_positions().copy()
    with pytest.raises(geometry.CalculationCancelled):
        geometry.ir_intensities(atoms, np.ones((1, 3, 3)), should_stop=lambda: True)
    assert np.allclose(atoms.get_positions(), before)


def test_harmonic_frequencies_linear_and_single_atom():
    r = geometry.harmonic_frequencies(np.eye(6) * 30.0, [[0, 0, 0], [0, 0, 1.1]], [12.0, 16.0])
    assert len(r["frequencies_cm1"]) == 1
    r = geometry.harmonic_frequencies(np.zeros((3, 3)), [[0, 0, 0]], [1.0])
    assert r["frequencies_cm1"] == [] and r["zpe_ev"] == 0
    h = np.zeros((6, 6))
    h[2, 2] = h[5, 5] = -10.0
    h[2, 5] = h[5, 2] = 10.0
    r = geometry.harmonic_frequencies(h, [[0, 0, 0], [0, 0, 1.0]], [1.0, 1.0])
    assert r["n_imaginary"] == 1 and r["frequencies_cm1"][0] < 0
    assert math.isclose(r["zpe_ev"], 0.0)


def _linear_co2_hessian(masses):
    """A Cartesian Hessian with four known vibrations of exactly linear CO2."""
    pos = np.array([[0.0, 0.0, 0.0], [1.16, 0.0, 0.0], [-1.16, 0.0, 0.0]])
    basis = geometry._translation_rotation_basis(pos, masses)
    assert basis.shape[1] == 5
    internal = np.linalg.svd(basis, full_matrices=True)[0][:, 5:]
    hmw = internal @ np.diag([2.0, 3.0, 5.0, 7.0]) @ internal.T
    sqm = np.repeat(np.sqrt(masses), 3)
    return hmw * np.outer(sqm, sqm)


@pytest.mark.parametrize("bend", [0.0, 1e-5, 1e-3, 3e-3])
def test_nearly_linear_molecule_keeps_all_bending_modes(bend):
    # An optimizer leaves CO2 bent by a few thousandths of an angstrom.
    # It must still get 3N-5 = 4 modes, with no bend lost or set to zero.
    masses = np.array([12.0, 16.0, 16.0])
    hessian = _linear_co2_hessian(masses)
    pos = [[0.0, 0.0, 0.0], [1.16, bend, 0.0], [-1.16, bend, 0.0]]
    r = geometry.harmonic_frequencies(hessian, pos, masses)
    exact = geometry.harmonic_frequencies(hessian, [[0, 0, 0], [1.16, 0, 0], [-1.16, 0, 0]], masses)
    assert len(r["frequencies_cm1"]) == 4
    assert r["n_imaginary"] == 0
    assert r["frequencies_cm1"] == pytest.approx(exact["frequencies_cm1"], rel=1e-3)
    assert min(r["frequencies_cm1"]) > 100


def test_long_linear_molecule_keeps_a_soft_bend():
    # Diacetylene with a leftover bend of about 0.02 angstrom off the axis.
    x = np.array([-2.95, -1.89, -0.69, 0.69, 1.89, 2.95])
    masses = np.array([1.0, 12.0, 12.0, 12.0, 12.0, 1.0])
    straight = np.column_stack([x, np.zeros(6), np.zeros(6)])
    basis = geometry._translation_rotation_basis(straight, masses)
    internal = np.linalg.svd(basis, full_matrices=True)[0][:, basis.shape[1]:]
    hmw = internal @ np.diag(np.linspace(0.05, 5.0, 13)) @ internal.T
    sqm = np.repeat(np.sqrt(masses), 3)
    hessian = hmw * np.outer(sqm, sqm)
    exact = geometry.harmonic_frequencies(hessian, straight, masses)
    bent = straight.copy()
    bent[:, 1] = 0.006 * x ** 2
    r = geometry.harmonic_frequencies(hessian, bent, masses)
    assert len(r["frequencies_cm1"]) == 13 and r["n_imaginary"] == 0
    assert r["zpe_kcal_mol"] == pytest.approx(exact["zpe_kcal_mol"], rel=0.01)


def test_bent_molecule_has_three_n_minus_six_modes():
    assert geometry._is_linear([[0, 0, 0], [1.16, 0.0, 0], [-1.16, 0.003, 0]])
    assert not geometry._is_linear([[0, 0, 0], [1.16, 0.3, 0], [-1.16, 0.3, 0]])
    masses = np.array([12.0, 16.0, 16.0])
    bent = [[0.0, 0.0, 0.0], [1.16, 0.3, 0.0], [-1.16, 0.3, 0.0]]
    assert geometry._translation_rotation_basis(np.array(bent), masses).shape[1] == 6
    r = geometry.harmonic_frequencies(np.eye(9), bent, masses)
    assert len(r["frequencies_cm1"]) == 3


def _in_field(charge, field):
    """The fake backend with total charge ``charge`` pushed by ``field`` (a.u.)."""
    class Pushed(fake_tblite.FakeCalculator):
        def singlepoint(self):
            data = super().singlepoint()._data
            q = data["charges"] + charge / len(self.numbers)
            data["energy"] -= float((q[:, None] * self.positions_bohr).sum(axis=0) @ field)
            data["gradient"] = data["gradient"] - np.outer(q, field)
            return fake_tblite.FakeResult(data)

    return Pushed


@pytest.mark.parametrize("charge", [1, -1])
def test_ion_in_an_electric_field_converges(monkeypatch, charge):
    field = np.array([0.0, 0.0, 0.003])
    monkeypatch.setattr(core, "_make_calculator",
                        lambda n, p, **s: _in_field(charge, field)(
                            n, core._recentre_on_com(n, p), **s))
    settings = dict(SETTINGS, charge=charge, electric_field=tuple(field))
    r = geometry.run_optimization(*H2O, settings, fmax=0.01)
    assert r["converged"] and r["max_force_ev_per_angstrom"] < 0.01

    # The corrected force is the gradient of the reported energy.
    atoms = geometry._atoms(*H2O, geometry.TbliteASE(**settings))
    forces, pos = atoms.get_forces(), atoms.get_positions()
    step = np.zeros((3, 3))
    step[0, 2] = 1e-3
    energies = []
    for sign in (1, -1):
        atoms.set_positions(pos + sign * step)
        energies.append(atoms.get_potential_energy())
    assert forces[0, 2] == pytest.approx(-(energies[0] - energies[1]) / 2e-3, abs=1e-3)
    # A single point still reports the full force on the ion.
    raw = core.run_singlepoint(*H2O, **settings)["forces_ev_per_angstrom"]
    assert np.sum(raw, axis=0)[2] == pytest.approx(
        charge * 0.003 * core.HARTREE_BOHR_TO_EV_ANGSTROM, rel=1e-6)
