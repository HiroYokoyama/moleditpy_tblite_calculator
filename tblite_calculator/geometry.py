"""Geometry optimisation and harmonic frequencies with tblite.

tblite gives energies and gradients; ASE's optimizers walk the geometry,
and the Hessian is built from central differences of the forces.  The
optimisation and frequency code below matches the AIMNet2 and OrbMol
Calculators line for line (same optimizers, same rigid-body projection,
same unit conventions), so the three plugins give comparable results.
After each run a full tblite single point at the final geometry fills in
the properties the other tabs show (charges, orbitals, bond orders).

IR intensities come from finite differences of tblite's own dipole moment
along each normal mode (double harmonic approximation).  Qt-free; ASE is
imported here, so this module is loaded only for these tasks.
"""

from __future__ import annotations

import math

import numpy as np
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes

from . import core

OPTIMIZERS = ("LBFGS", "BFGS", "FIRE")
EV_TO_KCAL_MOL = core.HARTREE_TO_KCAL_MOL / core.HARTREE_TO_EV
KM_MOL_PER_E2_AMU = 974.88  # (e^2/amu) -> km/mol, double harmonic intensity


class CalculationCancelled(RuntimeError):
    """Raised inside a run when the user pressed Cancel."""


# Keyword arguments of core._make_calculator that a run passes through.
SETTING_KEYS = ("method", "charge", "multiplicity", "solvation", "electric_field",
                "spin_polarization", "accuracy", "electronic_temperature",
                "max_iterations")


class TbliteASE(Calculator):
    """ASE calculator around core._make_calculator (same settings as a single point)."""

    implemented_properties = ["energy", "free_energy", "forces", "charges", "dipole"]

    def __init__(self, **settings):
        super().__init__()
        unknown = set(settings) - set(SETTING_KEYS)
        if unknown:
            raise ValueError(f"Unknown tblite settings: {sorted(unknown)}")
        self.settings = settings

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        numbers = self.atoms.get_atomic_numbers()
        positions_bohr = self.atoms.get_positions() * core.BOHR_PER_ANGSTROM
        res = core._make_calculator(numbers, positions_bohr, **self.settings).singlepoint()
        energy = float(res.get("energy")) * core.HARTREE_TO_EV
        gradient = np.asarray(res.get("gradient"), dtype=float).reshape(-1, 3)
        if _pushed_by_field(self.settings):
            gradient = core.remove_net_force(gradient, numbers)
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": -gradient * core.HARTREE_BOHR_TO_EV_ANGSTROM,
            "charges": np.asarray(res.get("charges"), dtype=float).reshape(-1),
            # tblite reports e*bohr about the centre of mass (core recentres).
            "dipole": np.asarray(res.get("dipole"), dtype=float).reshape(3)
            / core.BOHR_PER_ANGSTROM,
        }


def _pushed_by_field(settings: dict) -> bool:
    return bool(settings.get("charge")) and settings.get("electric_field") is not None


def _settings(settings: dict) -> dict:
    return {k: settings[k] for k in SETTING_KEYS if k in settings}


def _atoms(numbers, positions, calc) -> Atoms:
    atoms = Atoms(numbers=list(numbers), positions=np.asarray(positions, dtype=float))
    atoms.calc = calc
    return atoms


def _masses(atoms) -> np.ndarray:
    return np.asarray(atoms.get_masses(), dtype=float)


def _fmax(forces) -> float:
    f = np.asarray(forces, dtype=float)
    return float(np.sqrt((f ** 2).sum(axis=1).max())) if len(f) else 0.0


def _full_result(numbers, positions, settings: dict, mode: str) -> dict:
    """tblite single point at the final geometry, for every other tab."""
    result = core.run_singlepoint(numbers, np.asarray(positions).tolist(), **settings)
    result["mode"] = mode
    result["positions"] = np.asarray(positions, dtype=float).tolist()
    if _pushed_by_field(settings):
        forces = core.remove_net_force(result["forces_ev_per_angstrom"], numbers)
        result["forces_ev_per_angstrom"] = forces.tolist()
        result["max_force_ev_per_angstrom"] = _fmax(forces)
        result["rms_force_ev_per_angstrom"] = float(
            np.sqrt((forces ** 2).sum(axis=1).mean()))
    return result


def run_optimization(numbers, positions, settings: dict, *, fmax=0.05, max_steps=500,
                     optimizer="LBFGS", on_step=None, should_stop=None,
                     calculator=None) -> dict:
    """Relax the geometry with an ASE optimizer.

    ``on_step(step, energy_ev, fmax)`` is called after every step;
    ``should_stop()`` returning True cancels with :class:`CalculationCancelled`.
    ``calculator`` replaces tblite (tests).
    """
    from ase import optimize

    if optimizer not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {optimizer!r}")
    settings = _settings(settings)
    atoms = _atoms(numbers, positions, calculator or TbliteASE(**settings))
    trajectory: list[float] = []
    fmaxes: list[float] = []

    def observer():
        if should_stop is not None and should_stop():
            raise CalculationCancelled("Optimization cancelled by user.")
        e = float(atoms.get_potential_energy())
        trajectory.append(e)
        fmaxes.append(_fmax(atoms.get_forces()))
        if on_step is not None:
            on_step(len(trajectory) - 1, e, fmaxes[-1])

    opt = getattr(optimize, optimizer)(atoms, logfile=None)
    opt.attach(observer, interval=1)
    converged = bool(opt.run(fmax=fmax, steps=max_steps))

    new_positions = atoms.get_positions()
    if not np.isfinite(new_positions).all():
        raise RuntimeError("The optimizer produced non-finite coordinates.")
    result = _full_result(numbers, new_positions, settings, "optimization")
    result.update({
        "converged": converged,
        "steps": max(len(trajectory) - 1, 0),
        "energies_ev": trajectory,
        "fmaxes": fmaxes,
        "optimizer": optimizer,
        "fmax_threshold": fmax,
    })
    return result


def _numerical_hessian(atoms, delta, should_stop=None) -> np.ndarray:
    """Central-difference Hessian (eV/A^2) from forces."""
    n = len(atoms)
    hessian = np.zeros((3 * n, 3 * n))
    ref = atoms.get_positions().copy()
    try:
        for i in range(n):
            for k in range(3):
                if should_stop is not None and should_stop():
                    raise CalculationCancelled("Frequency calculation cancelled by user.")
                pos = ref.copy()
                pos[i, k] += delta
                atoms.set_positions(pos)
                f_plus = atoms.get_forces().reshape(-1).copy()
                pos[i, k] -= 2 * delta
                atoms.set_positions(pos)
                f_minus = atoms.get_forces().reshape(-1).copy()
                hessian[3 * i + k] = -(f_plus - f_minus) / (2 * delta)
    finally:
        atoms.set_positions(ref)
    return 0.5 * (hessian + hessian.T)


# An atom farther than this from the molecular axis makes the molecule
# non-linear.  An absolute distance, not a ratio of singular values: an
# optimizer leaves a linear molecule slightly bent (a soft one such as
# diacetylene by about 0.02 angstrom at a force of 0.01 eV/angstrom), and
# such a molecule must still get 3N-5 modes.
LINEAR_TOLERANCE_ANGSTROM = 0.05


def _is_linear(positions, tol=LINEAR_TOLERANCE_ANGSTROM) -> bool:
    """True when every atom lies within ``tol`` angstrom of one line."""
    pos = np.asarray(positions, dtype=float)
    if len(pos) < 3:
        return True
    centred = pos - pos.mean(axis=0)
    axis = np.linalg.svd(centred)[2][0]
    off_axis = centred - np.outer(centred @ axis, axis)
    return float(np.sqrt((off_axis ** 2).sum(axis=1)).max()) <= tol


def _translation_rotation_basis(positions, masses) -> np.ndarray:
    """Orthonormal mass-weighted basis of rigid-body motions (3N x k).

    k is 3 for one atom, 5 for a linear molecule and 6 otherwise.  For a
    (nearly) linear molecule the rotation about the molecular axis is left
    out: its vector is tiny and points along a bending mode, so keeping it
    would remove a real vibration.
    """
    pos = np.asarray(positions, dtype=float)
    sqm = np.sqrt(masses)
    com = (pos * masses[:, None]).sum(axis=0) / masses.sum()
    r = pos - com
    vecs = []
    for k in range(3):
        v = np.zeros_like(pos)
        v[:, k] = sqm
        vecs.append(v.reshape(-1))
    if len(pos) > 1:
        if _is_linear(pos):
            line = np.linalg.svd(r)[2][0]
            axes = np.linalg.svd(np.eye(3) - np.outer(line, line))[0][:, :2].T
        else:
            axes = np.eye(3)
        for axis in axes:
            vecs.append((np.cross(axis, r) * sqm[:, None]).reshape(-1))
    mat = np.array(vecs).T
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    return u[:, s > 1e-6 * s.max()]


def harmonic_frequencies(hessian, positions, masses) -> dict:
    """Wavenumbers (cm^-1) with rigid-body motions projected out.

    Imaginary frequencies are returned as negative numbers.
    """
    masses = np.asarray(masses, dtype=float)
    n = len(masses)
    inv_sqm = np.repeat(1.0 / np.sqrt(masses), 3)
    hmw = np.asarray(hessian, dtype=float) * np.outer(inv_sqm, inv_sqm)
    basis = _translation_rotation_basis(positions, masses)
    # Diagonalise in the space orthogonal to the rigid-body motions, so
    # exactly 3N-6 (3N-5) vibrations come out and none is dropped by size.
    internal = np.linalg.svd(basis, full_matrices=True)[0][:, basis.shape[1]:]
    if internal.shape[1]:
        h_int = internal.T @ hmw @ internal
        evals, vecs = np.linalg.eigh(0.5 * (h_int + h_int.T))
        evecs = internal @ vecs
    else:
        evals, evecs = np.zeros(0), np.zeros((3 * n, 0))
    keep = np.arange(len(evals))
    # eigenvalue eV/(A^2 amu) -> hbar*omega in eV -> cm^-1 (as ase.vibrations)
    s = units._hbar * 1e10 / math.sqrt(units._e * units._amu)
    freqs = []
    for ev in evals[keep]:
        energy = s * math.sqrt(abs(ev))
        freqs.append((energy if ev >= 0 else -energy) / units.invcm)
    modes = (evecs[:, keep] * inv_sqm[:, None]).T.reshape(len(keep), n, 3)
    norms = np.linalg.norm(modes.reshape(len(keep), 3 * n), axis=1)
    modes = modes / np.where(norms > 0, norms, 1.0)[:, None, None]
    real = [f for f in freqs if f > 0]
    zpe_ev = 0.5 * sum(f * units.invcm for f in real)
    return {
        "frequencies_cm1": freqs,
        "normal_modes": modes.tolist(),
        "n_imaginary": sum(1 for f in freqs if f < 0),
        "zpe_ev": zpe_ev,
        "zpe_kcal_mol": zpe_ev * EV_TO_KCAL_MOL,
    }


def _dipole_e_angstrom(atoms):
    """The calculator's dipole moment (e*A), or None when it has none."""
    try:
        mu = atoms.get_dipole_moment()
    except Exception:  # noqa: BLE001 - PropertyNotImplementedError and friends
        return None
    return np.asarray(mu, dtype=float).reshape(3)


def ir_intensities(atoms, modes, step=0.01, should_stop=None):
    """IR intensities (km/mol) from dipole derivatives along the normal modes.

    The dipole is evaluated at +/- ``step`` A along each (unit, Cartesian)
    mode; its derivative with respect to the mass-weighted normal
    coordinate gives the intensity in the double harmonic approximation.
    Returns None when the calculator gives no dipole.
    """
    masses = _masses(atoms)
    rest = atoms.get_positions().copy()
    out = []
    try:
        for mode in np.asarray(modes, dtype=float):
            if should_stop is not None and should_stop():
                raise CalculationCancelled("Frequency calculation cancelled by user.")
            reduced_mass = float((masses[:, None] * mode ** 2).sum())
            dip = []
            for sign in (1.0, -1.0):
                atoms.set_positions(rest + sign * step * mode)
                mu = _dipole_e_angstrom(atoms)
                if mu is None:
                    return None
                dip.append(mu)
            dmu_dq = (dip[0] - dip[1]) / (2 * step) / math.sqrt(reduced_mass)
            out.append(float(KM_MOL_PER_E2_AMU * (dmu_dq ** 2).sum()))
    finally:
        atoms.set_positions(rest)
    return out


def run_frequencies(numbers, positions, settings: dict, *, delta=0.005,
                    should_stop=None, calculator=None) -> dict:
    """Harmonic frequencies at the given geometry (6N tblite gradients)."""
    settings = _settings(settings)
    atoms = _atoms(numbers, positions, calculator or TbliteASE(**settings))
    hessian = _numerical_hessian(atoms, delta, should_stop)
    freq = harmonic_frequencies(hessian, atoms.get_positions(), _masses(atoms))
    intensities = None
    if freq["normal_modes"]:
        intensities = ir_intensities(atoms, freq["normal_modes"], should_stop=should_stop)
    result = _full_result(numbers, atoms.get_positions(), settings, "frequencies")
    result.update(freq)
    result.update({
        "ir_intensities_km_mol": intensities,
        "hessian_method": "numerical",
        # Frequencies away from a stationary point are not meaningful.
        "stationary": result["max_force_ev_per_angstrom"] < 0.05,
    })
    return result
