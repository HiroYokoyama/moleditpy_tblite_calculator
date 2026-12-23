"""Dialog end to end for optimization and frequencies, on a fake tblite."""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from rdkit import Chem
from rdkit.Chem import AllChem

import fake_tblite
import tblite_calculator.gui as gui_mod
from tblite_calculator import core, worker as worker_mod
from tblite_calculator.gui import TbliteCalculatorDialog


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    fake_tblite.CALLS.clear()
    monkeypatch.setattr(core, "_make_calculator", fake_tblite.make_fake)
    return fake_tblite.CALLS


@pytest.fixture()
def boxes(monkeypatch):
    calls = []
    for name in ("warning", "critical"):
        monkeypatch.setattr(gui_mod.QMessageBox, name,
                            staticmethod(lambda *a, **k: calls.append(a[2])))
    return calls


class FakeContext:
    def __init__(self, mol):
        self.current_mol = mol
        self._windows = {}
        self.status_messages = []
        self.refreshed = 0
        self.checkpoints = 0
        self.drawn = 0

    def get_main_window(self):
        return None

    def get_window(self, name):
        return self._windows.get(name)

    def register_window(self, name, window):
        self._windows[name] = window

    def show_status_message(self, text, timeout=0):
        self.status_messages.append(text)

    def refresh_3d_view(self):
        self.refreshed += 1

    def push_undo_checkpoint(self):
        self.checkpoints += 1

    def draw_molecule_3d(self, mol):
        self.drawn += 1


def _water():
    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    return mol


def _set_mode(dialog, mode):
    dialog.combo_mode.setCurrentIndex(dialog.combo_mode.findData(mode))


def _run(app, dialog, timeout=60):
    dialog._on_run()
    assert dialog._worker is not None
    end = time.time() + timeout
    while dialog._worker is not None and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    assert dialog._worker is None, "calculation did not finish"


def test_mode_list_and_optimization_settings(app):
    dialog = TbliteCalculatorDialog(FakeContext(_water()))
    keys = [dialog.combo_mode.itemData(i) for i in range(dialog.combo_mode.count())]
    assert keys == ["singlepoint", "ip_ea", "optimization", "frequencies", "opt_freq"]
    assert not dialog.grp_opt.isEnabled()
    _set_mode(dialog, "opt_freq")
    assert dialog.grp_opt.isEnabled() and dialog.combo_method.isEnabled()
    _set_mode(dialog, "frequencies")
    assert not dialog.grp_opt.isEnabled()
    dialog.done(0)


def test_optimization_writes_coordinates_back(app, boxes):
    mol = _water()
    before = mol.GetConformer().GetPositions().copy()
    ctx = FakeContext(mol)
    dialog = TbliteCalculatorDialog(ctx)
    _set_mode(dialog, "optimization")
    dialog.combo_optimizer.setCurrentText("FIRE")
    dialog.spin_fmax.setValue(0.05)
    _run(app, dialog)
    assert not boxes
    assert dialog.tbl_steps.rowCount() > 1
    assert len(dialog.conv_plot.steps) == dialog.tbl_steps.rowCount()
    assert abs(mol.GetConformer().GetPositions() - before).max() > 1e-3
    assert ctx.checkpoints == 1 and ctx.refreshed == 1
    assert "Coordinates updated" in dialog.lbl_status.text()
    text = dialog.summary.plain_text()
    assert "Optimization: converged" in text and "FIRE" in text
    assert dialog.tbl_charges.rowCount() == 3  # full summary at the end
    dialog.done(0)


def test_opt_freq_fills_the_vibrations_tab(app, boxes):
    mol = _water()
    ctx = FakeContext(mol)
    dialog = TbliteCalculatorDialog(ctx)
    _set_mode(dialog, "opt_freq")
    dialog.spin_fmax.setValue(0.001)
    _run(app, dialog)
    assert not boxes
    panel = dialog.vibrations
    assert dialog.tabs.currentWidget() is panel
    assert panel.table.rowCount() == 3 and panel.intensities is not None
    text = dialog.summary.plain_text()
    assert "Frequencies: 3 modes, 0 imaginary" in text and "ZPE:" in text
    panel.select_mode(0)
    assert panel.animation_problem() is None
    optimized = mol.GetConformer().GetPositions().copy()
    panel.play()
    panel._next_frame()
    assert ctx.drawn == 1
    dialog.done(0)  # stops the animation and puts the atoms back
    assert np.allclose(mol.GetConformer().GetPositions(), optimized)


def test_frequencies_warn_away_from_minimum(app, boxes):
    dialog = TbliteCalculatorDialog(FakeContext(_water()))
    _set_mode(dialog, "frequencies")
    _run(app, dialog)
    assert "not a stationary point" in dialog.summary.plain_text()
    assert dialog.lbl_status.text() == "Done."
    dialog.done(0)


def test_optimization_discarded_when_molecule_changes(app, boxes):
    ctx = FakeContext(_water())
    dialog = TbliteCalculatorDialog(ctx)
    _set_mode(dialog, "optimization")
    dialog._on_run()
    ctx.current_mol = _water()  # the user opened another molecule
    end = time.time() + 60
    while dialog._worker is not None and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    assert ctx.checkpoints == 0
    assert boxes and "discarded" in boxes[0]
    dialog.done(0)


def test_cancel_stops_an_optimization(app, boxes, monkeypatch):
    dialog = TbliteCalculatorDialog(FakeContext(_water()))
    _set_mode(dialog, "optimization")
    dialog.spin_fmax.setValue(1e-4)
    dialog._on_run()
    assert dialog.btn_cancel.isEnabled()
    dialog.done(0)  # refused while running
    assert "Cancel" in dialog.lbl_status.text()
    dialog._on_cancel()
    end = time.time() + 60
    while dialog._worker is not None and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    assert dialog.summary.plain_text() == "Cancelled."
    assert dialog.lbl_status.text() == "Cancelled."
    assert not boxes
    dialog.done(0)


def test_cancel_before_frequencies(app):
    w = worker_mod.TbliteWorker([8, 1, 1], [[0, 0, 0], [0, 0.757, 0.586],
                                            [0, -0.757, 0.586]], _settings("opt_freq"))
    failures = []
    w.failed.connect(failures.append)
    w.step_update.connect(lambda *a: w.cancel() if a[0] == 0 else None)
    w.run()
    assert failures == ["Cancelled by user."]


def _settings(mode):
    return {
        "mode": mode, "method": "GFN2-xTB", "charge": 0, "multiplicity": 1,
        "solvation": None, "accuracy": 1.0, "electronic_temperature": 300.0,
        "max_iterations": 250, "electric_field": None, "spin_polarization": None,
        "optimizer": "LBFGS", "fmax": 0.05, "max_steps": 500,
    }


def test_worker_reports_missing_ase(app, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_ase(name, *args, **kwargs):
        if name == "ase" or name.startswith("ase."):
            raise ModuleNotFoundError("No module named 'ase'", name="ase")
        return real_import(name, *args, **kwargs)

    import sys
    monkeypatch.delitem(sys.modules, "tblite_calculator.geometry", raising=False)
    monkeypatch.setattr(builtins, "__import__", no_ase)
    w = worker_mod.TbliteWorker([8, 1, 1], [[0, 0, 0], [0, 0.757, 0.586],
                                            [0, -0.757, 0.586]], _settings("optimization"))
    failures = []
    w.failed.connect(failures.append)
    w.run()
    assert failures and "need ASE" in failures[0]


def test_worker_rejects_unknown_mode(app):
    w = worker_mod.TbliteWorker([1, 1], [[0, 0, 0], [0, 0, 0.74]], _settings("md"))
    failures = []
    w.failed.connect(failures.append)
    w.run()
    assert failures and "Unknown mode" in failures[0]


def _nickel_carbonyl():
    """Ni-C-O as MoleditPy loads it from an XYZ file: no RDKit chemistry."""
    rw = Chem.RWMol()
    conf = Chem.Conformer(3)
    for i, (symbol, x) in enumerate((("Ni", 0.0), ("C", 1.7), ("O", 2.85))):
        rw.AddAtom(Chem.Atom(symbol))
        conf.SetAtomPosition(i, (x, 0.0, 0.0))
    rw.AddConformer(conf)
    rw.AddBond(0, 1, Chem.BondType.SINGLE)
    rw.AddBond(1, 2, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    mol.SetIntProp("_xyz_skip_checks", 1)
    return mol


def _answer(monkeypatch, button):
    asked = []
    monkeypatch.setattr(gui_mod.QMessageBox, "question",
                        staticmethod(lambda *a, **k: asked.append(a[2]) or button))
    return asked


@pytest.mark.parametrize("cached", [False, True])
def test_metal_complex_from_xyz_asks_for_the_charge(app, boxes, fake, monkeypatch, cached):
    mol = _nickel_carbonyl()
    if cached:  # a host action may have filled in hydrogens on the CO carbon
        mol.UpdatePropertyCache(strict=False)
    dialog = TbliteCalculatorDialog(FakeContext(mol))
    asked = _answer(monkeypatch, gui_mod.QMessageBox.StandardButton.No)
    dialog._on_run()
    assert dialog._worker is None and not fake
    assert "charge +0 and multiplicity 1" in asked[0]

    asked = _answer(monkeypatch, gui_mod.QMessageBox.StandardButton.Yes)
    _run(app, dialog)
    assert len(asked) == 1 and not boxes
    assert (fake[0]["charge"], fake[0]["multiplicity"]) == (0, 1)

    # The saved molecule comes back without invented hydrogens.
    from tblite_calculator import export

    loaded = export.molecule_from_doc({
        "molblock": dialog._final_molblock(), "settings": dialog._settings,
        "result": dialog._result})
    assert loaded.GetNumBonds() == 2 and core.is_unchecked_xyz(loaded)
    dialog.done(0)


def test_charge_set_by_hand_is_not_asked_for(app, boxes, fake, monkeypatch):
    dialog = TbliteCalculatorDialog(FakeContext(_nickel_carbonyl()))
    asked = _answer(monkeypatch, gui_mod.QMessageBox.StandardButton.No)
    dialog.chk_auto_charge.setChecked(False)
    dialog.spin_charge.setValue(2)
    _run(app, dialog)
    assert not asked and not boxes and fake[0]["charge"] == 2
    dialog.done(0)


def test_ip_ea_report_names_the_method_that_ran(app, boxes, fake):
    dialog = TbliteCalculatorDialog(FakeContext(_water()))
    dialog.chk_efield.setChecked(True)
    dialog.chk_spinpol.setChecked(True)
    _set_mode(dialog, "ip_ea")
    _run(app, dialog)
    assert not boxes and {c["method"] for c in fake} == {"IPEA1-xTB"}
    assert dialog._settings["method"] == "IPEA1-xTB"
    assert dialog._settings["electric_field"] is None
    assert dialog._settings["spin_polarization"] is None
    dialog.done(0)


def test_orbital_is_not_drawn_over_another_structure(app):
    from tblite_calculator.orbitals import OrbitalPanel

    ctx = FakeContext(_water())
    ctx.plotter = object()
    panel = OrbitalPanel(ctx)
    panel._orbitals = {
        "numbers": [8, 1, 1],
        "positions_angstrom": ctx.current_mol.GetConformer().GetPositions().tolist()}
    assert panel._editor_problem() is None
    ctx.current_mol.GetConformer().SetAtomPosition(1, (3.0, 0.0, 0.0))
    assert not panel._draw("unused.cube") and "has moved" in panel.lbl_status.text()
    ctx.current_mol = _nickel_carbonyl()
    assert not panel._draw("unused.cube")
    assert "different molecule" in panel.lbl_status.text()
    ctx.current_mol = None
    assert "different molecule" in panel._editor_problem()
    panel.shutdown()
