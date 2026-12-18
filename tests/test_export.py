"""Save results: report, orbital CSV and Molden file (real tblite).

The Molden checks read the file back two ways: with a small parser here
(orbitals evaluated from the file equal the plugin's own, so the
per-shell normalisation and the component order are right) and, where
it is installed (CI), with PySCF's Molden reader, which knows nothing
of this plugin's conventions.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("tblite.interface")
pytest.importorskip("PySide6")

from tblite_calculator import core, export, mo_basis  # noqa: E402
from tblite_calculator.mo_engine import BasisSetEngine  # noqa: E402

B = core.BOHR_PER_ANGSTROM
ACROLEIN = (
    [6, 6, 6, 8, 1, 1, 1, 1],
    [[-1.82, 0.31, 0.02], [-0.55, -0.08, -0.01], [0.55, 0.88, 0.01], [1.72, 0.55, 0.03],
     [-2.66, -0.37, 0.05], [-2.05, 1.37, 0.01], [-0.31, -1.14, -0.04], [0.30, 1.96, -0.02]],
)
SYMBOLS = {1: "H", 6: "C", 8: "O", 22: "Ti", 17: "Cl"}
METHODS = ["GFN2-xTB", "GFN1-xTB", "IPEA1-xTB"]


def _symbols(numbers):
    return [SYMBOLS[z] for z in numbers]


def parse_molden(text):
    """Atoms (Bohr), shells (engine dicts) and MOs from a Molden file."""
    lines = text.splitlines()
    i = lines.index("[Atoms] Angs") + 1
    centers = []
    while not lines[i].startswith("["):
        parts = lines[i].split()
        centers.append(np.array([float(v) for v in parts[3:6]]) * B)
        i += 1
    assert lines[i] == "[GTO]"
    i += 1
    shells = []
    while not lines[i].startswith("["):
        if not lines[i].strip():
            i += 1
            continue
        atom = int(lines[i].split()[0]) - 1
        i += 1
        while lines[i].strip():
            letter, nprim, _ = lines[i].split()
            prims = np.array([[float(v) for v in lines[i + 1 + k].split()]
                              for k in range(int(nprim))])
            shells.append({"type": "spd".index(letter), "atom": atom,
                           "center": centers[atom], "exps": prims[:, 0],
                           "coeffs": prims[:, 1]})
            i += 1 + int(nprim)
    assert "[5D]" in lines[i:i + 2]
    i = lines.index("[MO]") + 1
    mos = []
    while i < len(lines):
        head = {}
        while "=" in lines[i]:
            key, value = lines[i].split("=", 1)
            head[key.strip()] = value.strip()
            i += 1
        coeffs = []
        while i < len(lines) and "=" not in lines[i]:
            coeffs.append(float(lines[i].split()[1]))
            i += 1
        mos.append((head, np.array(coeffs)))
    return shells, mos


@pytest.mark.parametrize("method", METHODS)
def test_molden_orbitals_equal_the_plugins_own(method):
    numbers, positions = ACROLEIN
    result = core.run_singlepoint(numbers, positions, method=method)
    text = export.molden_text(result, _symbols(numbers))
    shells, mos = parse_molden(text)
    file_engine = BasisSetEngine(shells)

    own_shells, perm = mo_basis.build_shells(method, numbers, positions)
    own_engine = BasisSetEngine(own_shells)
    coeffs = result["orbitals"]["coefficients"][0]

    nao = coeffs.shape[0]
    assert len(mos) == nao and all(len(c) == nao for _, c in mos)
    # Shells are written normalised.
    S = mo_basis.overlap_matrix(file_engine.shells, range(len(file_engine.shells)))
    assert np.diag(S) == pytest.approx(1.0, abs=1e-10)
    # The orbitals in the file are orthonormal ...
    C = np.array([c for _, c in mos]).T
    assert C.T @ S @ C == pytest.approx(np.eye(nao), abs=1e-6)
    # ... and are the same functions the plugin plots.
    rng = np.random.default_rng(1)
    points = np.asarray(positions).mean(axis=0) * B + rng.normal(0, 2.0, (400, 3))
    for k in (0, nao // 2, nao - 1):
        from_file = file_engine.evaluate_mo_on_grid(k, points, mos[k][1])
        own = own_engine.evaluate_mo_on_grid(k, points, coeffs[:, k][perm])
        assert from_file == pytest.approx(own, abs=1e-9)

    energies = [float(h["Ene"]) for h, _ in mos]
    assert energies == pytest.approx(
        np.asarray(result["orbital_energies_ev"]) / core.HARTREE_TO_EV, abs=1e-9)
    assert sum(float(h["Occup"]) for h, _ in mos) == pytest.approx(22.0)  # valence electrons


def test_molden_spin_polarized_has_alpha_and_beta():
    positions = [[0, 0, 0], [1.08, 0, 0], [-0.54, 0.93, 0], [-0.54, -0.93, 0.05]]
    result = core.run_singlepoint([6, 1, 1, 1], positions, multiplicity=2,
                                  spin_polarization=1.0)
    _, mos = parse_molden(export.molden_text(result, ["C", "H", "H", "H"]))
    spins = [h["Spin"] for h, _ in mos]
    assert spins == ["Alpha"] * 7 + ["Beta"] * 7
    alpha = sum(float(h["Occup"]) for h, _ in mos if h["Spin"] == "Alpha")
    beta = sum(float(h["Occup"]) for h, _ in mos if h["Spin"] == "Beta")
    assert (alpha, beta) == pytest.approx((4.0, 3.0), abs=1e-3)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("molecule", ["acrolein", "TiCl4"])
def test_pyscf_reads_the_molden_file_as_the_same_orbitals(tmp_path, method, molecule):
    """Independent reader: PySCF's own conventions for Molden files."""
    molden = pytest.importorskip("pyscf.tools.molden")
    from pyscf.dft import numint

    if molecule == "acrolein":
        numbers, positions = ACROLEIN
    else:
        numbers = [22, 17, 17, 17, 17]
        positions = [[0, 0, 0], [1.25, 1.27, 1.22], [-1.24, -1.26, 1.28],
                     [-1.27, 1.23, -1.25], [1.26, -1.25, -1.24]]
    result = core.run_singlepoint(numbers, positions, method=method)
    path = tmp_path / "run.molden"
    path.write_text(export.molden_text(result, _symbols(numbers)))

    mol, mo_energy, mo_coeff, mo_occ, _, _ = molden.load(str(path))
    S = mol.intor("int1e_ovlp")
    nao = mo_coeff.shape[1]
    assert mo_coeff.T @ S @ mo_coeff == pytest.approx(np.eye(nao), abs=1e-6)
    assert mo_energy == pytest.approx(
        np.asarray(result["orbital_energies_ev"]) / core.HARTREE_TO_EV, abs=1e-8)

    shells, perm = mo_basis.build_shells(method, numbers, positions)
    engine = BasisSetEngine(shells)
    coeffs = result["orbitals"]["coefficients"][0]
    rng = np.random.default_rng(2)
    points = np.asarray(positions).mean(axis=0) * B + rng.normal(0, 2.0, (500, 3))
    ao = numint.eval_ao(mol, points)
    for k in range(nao):
        own = engine.evaluate_mo_on_grid(k, points, coeffs[:, k][perm])
        assert ao @ mo_coeff[:, k] == pytest.approx(own, abs=1e-8), k


def test_report_and_csv_cover_the_run(tmp_path):
    numbers, positions = ACROLEIN
    result = core.run_singlepoint(numbers, positions)
    written = export.write_results(
        str(tmp_path / "acrolein.txt"), result, symbols=_symbols(numbers),
        positions=positions, summary_text="Energy  -1.0 Eh",
        settings={"method": "GFN2-xTB", "charge": 0, "accuracy": 1.0},
        plugin_version="9.9.9", tblite_version="0.8.0")
    assert [os.path.basename(p) for p in written] == [
        "acrolein.txt", "acrolein.pmetbl", "acrolein_orbitals.csv", "acrolein.molden"]

    # The .pmetbl file brings the orbitals back exactly.
    doc = export.load_result_json(str(tmp_path / "acrolein.pmetbl"))
    back = doc["result"]["orbitals"]
    assert np.array_equal(back["coefficients"], result["orbitals"]["coefficients"])
    assert np.array_equal(back["overlap"], result["orbitals"]["overlap"])
    assert export.molden_text(doc["result"], _symbols(numbers)) == export.molden_text(
        result, _symbols(numbers))

    report = (tmp_path / "acrolein.txt").read_text(encoding="utf-8")
    for heading in ("Settings", "Summary", "Atoms", "Orbitals",
                    "Wiberg bond orders", "Geometry (Angstrom)"):
        assert heading in report
    assert "Tblite Calculator 9.9.9" in report and "tblite 0.8.0" in report
    assert "HOMO" in report and "LUMO" in report

    rows = (tmp_path / "acrolein_orbitals.csv").read_text().splitlines()
    assert rows[0] == "orbital,energy_eV,energy_Eh,occupation,label"
    assert len(rows) - 1 == len(result["orbital_energies_ev"])
    assert sum(1 for r in rows if r.endswith(",HOMO")) == 1


def test_report_lists_optimization_and_frequencies():
    result = {
        "mode": "opt_freq", "method": "GFN2-xTB", "energy_hartree": -5.0,
        "charges": [0.1, -0.1], "atom_energies_ev": [-1.0, -2.0],
        "forces_ev_per_angstrom": [[0, 0, 0.01], [0, 0, -0.01]],
        "orbital_energies_ev": [-10.0, 1.0], "orbital_occupations": [2.0, 0.0],
        "bond_orders": [(0, 1, 0.98)], "energies_ev": [-1.0, -1.5, -1.6],
        "frequencies_cm1": [-35.2, 4100.5], "ir_intensities_km_mol": [0.5, 12.25],
        "orbitals": None,
    }
    report = export.text_report(result, symbols=["H", "F"],
                                positions=[[0, 0, 0], [0, 0, 0.92]], summary_text="")
    assert "Optimization steps" in report and "-1.600000" in report
    assert "-35.20" in report and "12.250" in report


def test_dialog_save_results_writes_all_three_files(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from tblite_calculator import gui

    QApplication.instance() or QApplication([])
    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(mol, randomSeed=1)

    class Context:
        current_mol = mol
        plotter = None

        def register_window(self, *a):
            pass

        def show_status_message(self, *a):
            pass

    dialog = gui.TbliteCalculatorDialog(Context())
    assert not dialog.btn_save.isEnabled()
    dialog._on_run()
    dialog._worker.wait(60000)
    QApplication.processEvents()
    assert dialog.btn_save.isEnabled()

    target = tmp_path / "water.txt"
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(target), ""))
    dialog.save_results()
    assert sorted(os.listdir(tmp_path)) == [
        "water.molden", "water.pmetbl", "water.txt", "water_orbitals.csv"]
    assert "Saved water.txt" in dialog.lbl_status.text()
    report = target.read_text(encoding="utf-8")
    assert "accuracy" in report and "Geometry (Angstrom)" in report

    # A basis that fails the overlap check gets no Molden file.
    dialog._result["orbitals"]["overlap"] = dialog._result["orbitals"]["overlap"] * 0.5
    dialog.orbitals.set_result(dialog._result)
    for name in os.listdir(tmp_path):
        os.remove(tmp_path / name)
    dialog.save_results()
    assert sorted(os.listdir(tmp_path)) == ["water.pmetbl", "water.txt", "water_orbitals.csv"]
    dialog.done(0)
