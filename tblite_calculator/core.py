"""Core single-point calculations for the Tblite Calculator plugin.

This module is deliberately Qt-free (and RDKit-free) so it can be unit
tested headlessly: everything takes plain lists / numpy arrays and returns
plain dictionaries.

Geometry optimisation and frequencies live in :mod:`.geometry` (they
need ASE); this module covers what tblite exposes for a single geometry
-- energies, forces, Mulliken charges, dipole / quadrupole, orbital
energies, Wiberg bond orders, implicit solvation (ALPB / GBSA), electric
fields, spin polarisation, and vertical IP / EA from IPEA1-xTB.
"""

from __future__ import annotations

import numpy as np

# Unit conversions
BOHR_PER_ANGSTROM = 1.8897261254578281  # positions: Angstrom -> bohr
HARTREE_TO_EV = 27.211386245988
HARTREE_TO_KCAL_MOL = 627.5094740637137
HARTREE_BOHR_TO_EV_ANGSTROM = 51.42206747632595  # gradient: Eh/bohr -> eV/Angstrom
AU_DIPOLE_TO_DEBYE = 2.541746230034
AU_QUADRUPOLE_TO_DEBYE_ANGSTROM = 1.345038  # e*bohr^2 -> Debye*Angstrom

# Empirical shift of the xtb --vipea protocol (0.178069 Eh), subtracted
# from both delta-SCC IP and EA.  Value as printed by xtb for water.
IPEA_SHIFT_EV = 4.8455

METHODS = ("GFN2-xTB", "GFN1-xTB", "IPEA1-xTB")
SOLVATION_MODELS = ("alpb", "gbsa")

# Solvents recognised by the ALPB / GBSA implementations in tblite.
# The GUI presents these in an editable combo box: any other name tblite
# knows can be typed in, and an unknown name fails loudly at run time.
SOLVENTS = (
    "water",
    "methanol",
    "ethanol",
    "acetonitrile",
    "acetone",
    "dmso",
    "dmf",
    "thf",
    "dichloromethane",
    "chloroform",
    "toluene",
    "benzene",
    "hexane",
    "octanol",
    "nitromethane",
    "ether",
    "ethylacetate",
    "dioxane",
    "cs2",
    "aniline",
)

# GBSA parameter coverage is a subset of ALPB's (verified against
# tblite 0.8.0: ethanol, octanol, nitromethane, ethylacetate, dioxane
# and aniline raise "No ALPB/GBSA parameters found" under GBSA). The
# GUI offers this shorter list when GBSA is selected; the combo stays
# editable, so other names can still be typed and fail loudly.
GBSA_SOLVENTS = tuple(
    name for name in SOLVENTS
    if name not in {
        "ethanol", "octanol", "nitromethane",
        "ethylacetate", "dioxane", "aniline",
    }
)

# Standard atomic weights, for the centre-of-mass recentring below.
_ATOMIC_MASSES = {
    1: 1.008, 2: 4.003, 3: 6.94, 4: 9.012, 5: 10.81, 6: 12.011,
    7: 14.007, 8: 15.999, 9: 18.998, 10: 20.180, 11: 22.990,
    12: 24.305, 13: 26.982, 14: 28.085, 15: 30.974, 16: 32.06,
    17: 35.45, 18: 39.948, 19: 39.098, 20: 40.078, 21: 44.956,
    22: 47.867, 23: 50.942, 24: 51.996, 25: 54.938, 26: 55.845,
    27: 58.933, 28: 58.693, 29: 63.546, 30: 65.38, 31: 69.723,
    32: 72.630, 33: 74.922, 34: 78.971, 35: 79.904, 36: 83.798,
    37: 85.468, 38: 87.62, 39: 88.906, 40: 91.224, 41: 92.906,
    42: 95.95, 43: 98.0, 44: 101.07, 45: 102.91, 46: 106.42,
    47: 107.87, 48: 112.41, 49: 114.82, 50: 118.71, 51: 121.76,
    52: 127.60, 53: 126.90, 54: 131.29, 55: 132.91, 56: 137.33,
    57: 138.91, 58: 140.12, 59: 140.91, 60: 144.24, 62: 150.36,
    63: 151.96, 64: 157.25, 65: 158.93, 66: 162.50, 67: 164.93,
    68: 167.26, 69: 168.93, 70: 173.05, 71: 174.97, 72: 178.49,
    73: 180.95, 74: 183.84, 75: 186.21, 76: 190.23, 77: 192.22,
    78: 195.08, 79: 196.97, 80: 200.59, 81: 204.38, 82: 207.2,
    83: 208.98, 84: 209.0, 85: 210.0, 86: 222.0,
}


def _recentre_on_com(numbers, positions):
    """Shift positions so the centre of mass sits at the origin.

    Energies, forces, charges and bond orders are translation
    invariant, but the dipole (and quadrupole) of a charged species is
    not: tblite reports it about the input origin, which in an editor
    is arbitrary. Recentring makes the reported moments reproducible
    -- the centre-of-mass frame is the usual convention for ions.
    """
    masses = np.array(
        [_ATOMIC_MASSES.get(int(z), float(z)) for z in numbers], dtype=float
    )
    com = (np.asarray(positions, dtype=float) * masses[:, None]).sum(axis=0)
    return np.asarray(positions, dtype=float) - com / masses.sum()


def remove_net_force(forces, numbers):
    """Forces of an ion in an electric field with its centre of mass held.

    The field pushes the whole ion with charge * field, so the raw forces
    never vanish. The energy is computed about the centre of mass
    (:func:`_recentre_on_com`), and its gradient is exactly the raw one with
    the net force taken out in proportion to the masses.
    """
    f = np.asarray(forces, dtype=float)
    masses = np.array([_ATOMIC_MASSES.get(int(z), float(z)) for z in numbers])
    return f - np.outer(masses / masses.sum(), f.sum(axis=0))


def is_unchecked_xyz(mol) -> bool:
    """True for a molecule MoleditPy loaded from XYZ without RDKit chemistry.

    MoleditPy does this for d- and f-block metals and on request. Bonds come
    from distances, there are no formal charges, and RDKit has not worked out
    the hydrogen counts: asking for them raises an error. Every atom,
    hydrogens included, came from the file, so no hydrogen is missing.
    """
    return bool(mol.HasProp("_xyz_skip_checks"))


def derive_charge_and_multiplicity(mol) -> tuple[int, int]:
    """Read total charge and spin multiplicity off an RDKit molecule.

    Mirrors the xTB Optimizer plugin's logic -- multiplicity from the
    explicit radical electrons, reconciled with the electron count so xTB
    is never handed an impossible combination -- with one correction:
    implicit hydrogens are included in the electron count (the Optimizer
    counts graph atoms only, which misfires on molecules without
    explicit Hs; through its GUI that path is unreachable because the
    missing-H guard fires first, and the same holds here).
    """
    from rdkit import Chem

    charge = Chem.GetFormalCharge(mol)
    unpaired = sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())

    # Implicit hydrogens carry electrons too: count them, or the parity
    # reconciliation below misfires on molecules without explicit Hs
    # (a methyl radical would come out as a singlet).
    n_electrons = sum(atom.GetAtomicNum() for atom in mol.GetAtoms()) - charge
    if not is_unchecked_xyz(mol):
        n_electrons += sum(atom.GetTotalNumHs() for atom in mol.GetAtoms())
    if (n_electrons - unpaired) % 2 != 0:
        unpaired = unpaired + 1 if unpaired == 0 else unpaired - 1

    return charge, unpaired + 1


def _make_calculator(numbers, positions_bohr, *, method, charge, multiplicity,
                     solvation=None, electric_field=None,
                     spin_polarization=None, accuracy=1.0,
                     electronic_temperature=300.0, max_iterations=250,
                     save_integrals=False):
    """Build a tblite Calculator with all requested interactions attached.

    ``save_integrals`` keeps the overlap matrix in the result, which the
    orbital plots need to check their rebuilt basis against.
    """
    from tblite.interface import Calculator

    calc = Calculator(
        method,
        np.asarray(numbers, dtype=int),
        _recentre_on_com(numbers, positions_bohr),
        charge=charge,
        uhf=multiplicity - 1,
    )
    calc.set("verbosity", 0)
    calc.set("accuracy", accuracy)
    calc.set("max-iter", max_iterations)
    calc.set("temperature", electronic_temperature * 3.166808578545117e-6)
    if save_integrals:
        calc.set("save-integrals", 1)

    if solvation is not None:
        model, solvent = solvation
        if model not in SOLVATION_MODELS:
            raise ValueError(f"Unsupported solvation model: {model!r}")
        calc.add(f"{model}-solvation", solvent)
    if electric_field is not None:
        calc.add("electric-field", [float(v) for v in electric_field])
    if spin_polarization is not None:
        calc.add("spin-polarization", float(spin_polarization))
    return calc


def _summarise(res, numbers) -> dict:
    """Turn a tblite single-point result into plain, unit-labelled data."""
    energy_eh = float(res.get("energy"))
    gradient = np.asarray(res.get("gradient"), dtype=float)  # Eh/bohr
    forces = -gradient * HARTREE_BOHR_TO_EV_ANGSTROM  # eV/Angstrom
    force_norms = np.sqrt((forces ** 2).sum(axis=1))

    dipole_au = np.asarray(res.get("dipole"), dtype=float)
    dipole_debye = dipole_au * AU_DIPOLE_TO_DEBYE

    orb_e = np.asarray(res.get("orbital-energies"), dtype=float)  # Eh
    orb_occ = np.asarray(res.get("orbital-occupations"), dtype=float)
    # With spin polarization tblite returns one row per spin channel,
    # shape (2, nao); list alpha then beta and label each orbital.
    orb_spins = None
    if orb_e.ndim == 2:
        if orb_e.shape[0] != 2 and orb_e.shape[-1] == 2:
            orb_e, orb_occ = orb_e.T, orb_occ.T
        nao = orb_e.shape[1]
        orb_spins = ["alpha"] * nao + ["beta"] * nao
        orb_e, orb_occ = orb_e.reshape(-1), orb_occ.reshape(-1)
    occupied = orb_occ > 0.5
    homo = lumo = gap = None
    if occupied.any() and (~occupied).any():
        homo = float(orb_e[occupied].max()) * HARTREE_TO_EV
        lumo = float(orb_e[~occupied].min()) * HARTREE_TO_EV
        gap = lumo - homo

    bond_orders_raw = np.asarray(res.get("bond-orders"), dtype=float)
    # tblite's post-processing getter misassembles the open-shell array:
    # for uhf > 0 it comes back with shape (nat, nat, 2) and its [..., 0]
    # slice is a scrambled, non-symmetric matrix (a methyl radical run
    # reported an H-H "bond" of 0.996 and lost a C-H bond). The first
    # nat**2 entries of the raw buffer, read in order, are the true
    # symmetric Wiberg matrix for closed- and open-shell runs alike
    # (verified against the closed-shell CH3- matrix and ASE).
    nat = len(numbers)
    wiberg = bond_orders_raw.reshape(-1)[: nat * nat].reshape(nat, nat)
    bond_orders = [
        (i, j, float(wiberg[i, j]))
        for i in range(len(numbers))
        for j in range(i + 1, len(numbers))
        if abs(wiberg[i, j]) >= 0.05
    ]

    return {
        "energy_hartree": energy_eh,
        "energy_ev": energy_eh * HARTREE_TO_EV,
        "energy_kcal_mol": energy_eh * HARTREE_TO_KCAL_MOL,
        "atom_energies_ev": (
            np.asarray(res.get("energies"), dtype=float) * HARTREE_TO_EV
        ).tolist(),
        "forces_ev_per_angstrom": forces.tolist(),
        "max_force_ev_per_angstrom": float(force_norms.max()),
        "rms_force_ev_per_angstrom": float(np.sqrt((force_norms ** 2).mean())),
        "charges": np.asarray(res.get("charges"), dtype=float).tolist(),
        "dipole_debye": dipole_debye.tolist(),
        "dipole_magnitude_debye": float(np.linalg.norm(dipole_debye)),
        "quadrupole_au": np.asarray(res.get("quadrupole"), dtype=float).tolist(),
        # tblite packs the quadrupole as (xx, xy, yy, xz, yz, zz)
        "quadrupole_debye_angstrom": (
            np.asarray(res.get("quadrupole"), dtype=float)
            * AU_QUADRUPOLE_TO_DEBYE_ANGSTROM
        ).tolist(),
        "orbital_energies_ev": (orb_e * HARTREE_TO_EV).tolist(),
        "orbital_occupations": orb_occ.tolist(),
        "orbital_spins": orb_spins,
        "homo_ev": homo,
        "lumo_ev": lumo,
        "homo_lumo_gap_ev": gap,
        "bond_orders": bond_orders,
    }


def _orbital_data(res, numbers, positions_angstrom, method):
    """What the orbital plots need, or None if tblite did not provide it.

    Coefficients stay in tblite's AO order, shape (n_spin, n_ao, n_mo)
    with one column per orbital; :mod:`.mo_basis` maps them onto the
    rebuilt basis. Positions are the editor's (not the recentred ones),
    so the cubes line up with the molecule in the 3D view; orbitals do
    not depend on the origin.
    """
    try:
        coeffs = np.asarray(res.get("orbital-coefficients"), dtype=float)
        overlap = np.asarray(res.get("overlap-matrix"), dtype=float)
    except Exception:  # noqa: BLE001 - older tblite / test stand-ins
        return None
    if coeffs.ndim == 2:
        coeffs = coeffs[None]
    nao = overlap.shape[0]
    if coeffs.ndim != 3 or coeffs.shape[1] != nao or overlap.shape != (nao, nao):
        return None
    return {
        "method": method,
        "numbers": [int(z) for z in numbers],
        "positions_angstrom": np.asarray(positions_angstrom, dtype=float).tolist(),
        "coefficients": coeffs,
        "overlap": overlap,
    }


def run_singlepoint(numbers, positions_angstrom, *, method="GFN2-xTB",
                    charge=0, multiplicity=1, solvation=None,
                    electric_field=None, spin_polarization=None,
                    accuracy=1.0, electronic_temperature=300.0,
                    max_iterations=250) -> dict:
    """Run one tblite single point and return the summarised properties.

    ``solvation`` is ``(model, solvent)`` with model ``"alpb"`` or
    ``"gbsa"``, or None for a gas-phase calculation.  CPCM / COSMO / PCM
    are not offered: they need a ddX-enabled tblite build, which the
    standard wheels do not ship (verified against tblite 0.8.0 -- the
    interactions raise ``TBLiteValueError: not supported``).
    """
    positions_bohr = np.asarray(positions_angstrom, dtype=float) * BOHR_PER_ANGSTROM
    calc = _make_calculator(
        numbers, positions_bohr, method=method, charge=charge,
        multiplicity=multiplicity, solvation=solvation,
        electric_field=electric_field, spin_polarization=spin_polarization,
        accuracy=accuracy, electronic_temperature=electronic_temperature,
        max_iterations=max_iterations, save_integrals=True,
    )
    res = calc.singlepoint()
    result = _summarise(res, numbers)
    result["orbitals"] = _orbital_data(res, numbers, positions_angstrom, method)
    result.update({
        "mode": "singlepoint",
        "method": method,
        "charge": charge,
        "multiplicity": multiplicity,
        "solvation": solvation,
    })
    return result


def run_ip_ea(numbers, positions_angstrom, *, charge=0, multiplicity=1,
              solvation=None, accuracy=1.0, electronic_temperature=300.0,
              max_iterations=250) -> dict:
    """Vertical IP / EA with IPEA1-xTB at a fixed geometry.

    Follows the xtb program's --vipea protocol: a delta-SCC difference of
    IPEA1 total energies (reference vs. one electron removed / added at
    the same geometry), minus the empirical IPEA shift of 4.8455 eV
    (0.178069 Eh, ``global_ipeashift``).  Removing or adding an electron
    flips the electron-count parity, so both ion states take one more
    unpaired electron than the reference (closed shell -> doublet ions).

    Reference check (xtb documentation, water): raw differences of
    18.64 / 2.81 eV minus the shift give IP 13.79 eV / EA -2.03 eV.
    Note the IPEA1 HOMO energy (-12.61 eV for water) landing on the
    experimental IP is a coincidence of that one molecule; it is not
    the protocol.
    """
    positions_bohr = np.asarray(positions_angstrom, dtype=float) * BOHR_PER_ANGSTROM

    def energy(chg, mult):
        calc = _make_calculator(
            numbers, positions_bohr, method="IPEA1-xTB", charge=chg,
            multiplicity=mult, solvation=solvation, accuracy=accuracy,
            electronic_temperature=electronic_temperature,
            max_iterations=max_iterations,
        )
        return float(calc.singlepoint().get("energy"))

    result = run_singlepoint(
        numbers, positions_angstrom, method="IPEA1-xTB", charge=charge,
        multiplicity=multiplicity, solvation=solvation, accuracy=accuracy,
        electronic_temperature=electronic_temperature,
        max_iterations=max_iterations,
    )
    e_ref = result["energy_hartree"]
    # Closed-shell singlet (mult=1) -> doublet ions (mult=2).
    # Open-shell radical/multiplet (mult>1) -> removing/adding an electron
    # pairs/empties a singly occupied orbital, reducing multiplicity by 1
    # (e.g. doublet radical -> closed-shell singlet cation/anion, not triplet).
    ion_multiplicity = 2 if multiplicity == 1 else multiplicity - 1
    e_cation = energy(charge + 1, ion_multiplicity)
    e_anion = energy(charge - 1, ion_multiplicity)
    result.update({
        "mode": "ip_ea",
        "cation_energy_hartree": e_cation,
        "anion_energy_hartree": e_anion,
        "ipea_shift_ev": IPEA_SHIFT_EV,
        "vertical_ip_ev": (e_cation - e_ref) * HARTREE_TO_EV - IPEA_SHIFT_EV,
        "vertical_ea_ev": (e_ref - e_anion) * HARTREE_TO_EV - IPEA_SHIFT_EV,
    })
    return result
