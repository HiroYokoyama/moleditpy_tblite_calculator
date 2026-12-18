"""GUI test: dialog end to end with a real (tiny) tblite calculation."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication
from rdkit import Chem
from rdkit.Chem import AllChem

from tblite_calculator.gui import TbliteCalculatorDialog

POSITIONS_H2O = [[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class FakeContext:
    def __init__(self, mol):
        self.current_mol = mol
        self._windows = {}
        self.status_messages = []

    def get_main_window(self):
        return None

    def get_window(self, name):
        return self._windows.get(name)

    def register_window(self, name, window):
        self._windows[name] = window

    def show_status_message(self, text, timeout=0):
        self.status_messages.append(text)


def _water_mol():
    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    return mol


def test_dialog_singlepoint_end_to_end(app):
    ctx = FakeContext(_water_mol())
    dialog = TbliteCalculatorDialog(ctx)
    dialog._on_run()
    assert dialog._worker is not None
    dialog._worker.wait(30000)
    app.processEvents()
    assert "Energy:" in dialog.summary.plain_text()
    assert dialog.tbl_charges.rowCount() == 3
    assert dialog.tbl_orbitals.rowCount() > 0
    assert dialog.lbl_status.text() == "Done."
    dialog.done(0)


def test_dialog_ip_ea_mode(app):
    ctx = FakeContext(_water_mol())
    dialog = TbliteCalculatorDialog(ctx)
    dialog.combo_mode.setCurrentIndex(1)
    dialog._on_run()
    dialog._worker.wait(30000)
    app.processEvents()
    text = dialog.summary.plain_text()
    assert "Vertical IP:" in text and "Vertical EA:" in text
    dialog.done(0)


@pytest.fixture()
def captured_boxes(monkeypatch):
    """Replace the modal QMessageBox statics with recorders."""
    import tblite_calculator.gui as gui_mod

    calls = []
    monkeypatch.setattr(
        gui_mod.QMessageBox, "warning",
        staticmethod(lambda *a, **k: calls.append(("warning", a[2]))),
    )
    monkeypatch.setattr(
        gui_mod.QMessageBox, "critical",
        staticmethod(lambda *a, **k: calls.append(("critical", a[2]))),
    )
    return calls


def test_dialog_no_molecule_warns(app, captured_boxes):
    dialog = TbliteCalculatorDialog(FakeContext(None))
    dialog._on_run()
    assert dialog._worker is None
    assert any("No molecule" in text for _, text in captured_boxes)


def test_dialog_no_conformer_warns(app, captured_boxes):
    mol = Chem.AddHs(Chem.MolFromSmiles("O"))  # never embedded: no conformer
    dialog = TbliteCalculatorDialog(FakeContext(mol))
    dialog._on_run()
    assert dialog._worker is None
    assert any("no 3D coordinates" in text for _, text in captured_boxes)


def test_dialog_missing_hydrogens_warns(app, captured_boxes):
    mol = Chem.MolFromSmiles("CCO")  # heavy atoms only, implicit Hs
    AllChem.EmbedMolecule(mol, randomSeed=42)
    dialog = TbliteCalculatorDialog(FakeContext(mol))
    dialog._on_run()
    assert dialog._worker is None
    assert any("hydrogen(s) with no 3D" in text for _, text in captured_boxes)


def test_dialog_dummy_atom_warns(app, captured_boxes):
    mol = Chem.AddHs(Chem.MolFromSmiles("*C"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    dialog = TbliteCalculatorDialog(FakeContext(mol))
    dialog._on_run()
    assert dialog._worker is None
    assert any("dummy atoms" in text for _, text in captured_boxes)


def test_dialog_refuses_close_while_running(app):
    from PySide6.QtCore import QThread

    class SlowThread(QThread):
        def run(self):
            self.msleep(5000)

    ctx = FakeContext(_water_mol())
    dialog = TbliteCalculatorDialog(ctx)
    dialog.show()
    dialog._worker = SlowThread()
    dialog._worker.start()
    try:
        dialog.done(0)
        # done() must have refused: still open, window not deregistered
        assert dialog.isVisible()
        assert "running" in dialog.lbl_status.text()
    finally:
        dialog._worker.requestInterruption()
        dialog._worker.quit()
        dialog._worker.wait(6000)
        dialog._worker = None
        dialog.done(0)


def test_worker_missing_dependency_message(app):
    from tblite_calculator import worker as worker_mod

    def _boom(*a, **k):
        raise ImportError("No module named 'tblite'")

    settings = {
        "mode": "singlepoint", "method": "GFN2-xTB", "charge": 0,
        "multiplicity": 1, "solvation": None, "accuracy": 1.0,
        "electronic_temperature": 300.0, "max_iterations": 250,
        "electric_field": None, "spin_polarization": None,
    }
    failures = []
    w = worker_mod.TbliteWorker([8, 1, 1], POSITIONS_H2O, settings)
    w.failed.connect(failures.append)
    orig = worker_mod.core.run_singlepoint
    worker_mod.core.run_singlepoint = _boom
    try:
        w.run()
    finally:
        worker_mod.core.run_singlepoint = orig
    assert failures and "conda-forge" in failures[0]


def test_ip_ea_mode_disables_field_and_spinpol(app):
    dialog = TbliteCalculatorDialog(FakeContext(_water_mol()))
    dialog.combo_mode.setCurrentIndex(1)
    assert not dialog.chk_efield.isEnabled()
    assert not dialog.chk_spinpol.isEnabled()
    assert not dialog.combo_method.isEnabled()
    dialog.combo_mode.setCurrentIndex(0)
    assert dialog.chk_efield.isEnabled()
    assert dialog.chk_spinpol.isEnabled()


def test_gbsa_solvent_list_is_the_supported_subset(app):
    dialog = TbliteCalculatorDialog(FakeContext(_water_mol()))
    dialog.combo_solv_model.setCurrentIndex(1)  # ALPB
    alpb = [dialog.combo_solvent.itemText(i)
            for i in range(dialog.combo_solvent.count())]
    assert "ethanol" in alpb
    dialog.combo_solv_model.setCurrentIndex(2)  # GBSA
    gbsa = [dialog.combo_solvent.itemText(i)
            for i in range(dialog.combo_solvent.count())]
    assert "water" in gbsa and "ethanol" not in gbsa
    assert len(gbsa) < len(alpb)


def test_manual_parity_mismatch_warns(app, captured_boxes):
    dialog = TbliteCalculatorDialog(FakeContext(_water_mol()))
    dialog.chk_auto_charge.setChecked(False)
    dialog.spin_charge.setValue(0)
    dialog.spin_multiplicity.setValue(2)  # water has 10 electrons, even
    dialog._on_run()
    assert dialog._worker is None
    assert any("impossible" in text for _, text in captured_boxes)


def test_running_disables_settings(app):
    from PySide6.QtCore import QThread

    class SlowThread(QThread):
        def run(self):
            self.msleep(5000)

    dialog = TbliteCalculatorDialog(FakeContext(_water_mol()))
    dialog.chk_auto_charge.setChecked(False)
    dialog._worker = SlowThread()
    dialog._worker.start()
    try:
        dialog._set_running(True)
        assert not dialog.spin_charge.isEnabled()
        assert not dialog.spin_multiplicity.isEnabled()
        assert not dialog.combo_method.isEnabled()
        assert not dialog.btn_run.isEnabled()
    finally:
        dialog._worker.quit()
        dialog._worker.wait(6000)
        dialog._worker = None
        dialog._set_running(False)
    assert dialog.btn_run.isEnabled()


def test_dialog_spin_polarized_radical_fills_orbitals(app):
    """Regression: a spin-polarized open-shell run used to raise inside the
    result slot (orbital rows came back per spin channel), leaving the
    orbital and bond tables empty."""
    mol = Chem.AddHs(Chem.MolFromSmiles("[CH3]"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    dialog = TbliteCalculatorDialog(FakeContext(mol))
    dialog.chk_spinpol.setChecked(True)
    dialog._on_run()
    assert dialog._worker is not None
    dialog._worker.wait(30000)
    app.processEvents()
    assert dialog.lbl_status.text() == "Done."
    rows = dialog.tbl_orbitals.rowCount()
    assert rows > 0 and rows % 2 == 0
    labels = [dialog.tbl_orbitals.item(i, 0).text() for i in range(rows)]
    markers = {dialog.tbl_orbitals.item(i, 3).text() for i in range(rows)}
    # Highest orbital first (energy-diagram order), alpha block above beta.
    n = rows // 2
    assert labels[0] == f"{n} α" and labels[n - 1] == "1 α"
    assert labels[n] == f"{n} β" and labels[-1] == "1 β"
    energies = [float(dialog.tbl_orbitals.item(i, 1).text()) for i in range(rows)]
    assert energies[:n] == sorted(energies[:n], reverse=True)
    assert energies[n:] == sorted(energies[n:], reverse=True)
    # The HOMO is selected and the plot uses the orbital on that row.
    row = dialog.orbitals.selected_orbital()
    assert dialog.tbl_orbitals.item(row, 3).text() == "HOMO α"
    assert dialog.orbitals._rows[row] == (0, int(labels[row].split()[0]) - 1)
    assert {"HOMO α", "LUMO α", "HOMO β", "LUMO β"} <= markers
    assert dialog.tbl_bonds.rowCount() == 3
    dialog.done(0)


def _wheel(widget, steps=1):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent

    pos = QPointF(widget.rect().center())
    event = QWheelEvent(pos, QPointF(widget.mapToGlobal(pos.toPoint())), QPoint(0, 0),
                        QPoint(0, 120 * steps), Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(widget, event)


def test_scrolling_settings_does_not_change_values(app):
    """The settings column scrolls; the wheel must not edit what it passes over."""
    dialog = TbliteCalculatorDialog(FakeContext(None))
    dialog.resize(1000, 400)  # short, so the settings column scrolls
    dialog.show()
    app.processEvents()
    bar = dialog.settings_scroll.verticalScrollBar()
    assert bar.maximum() > 0
    bar.setValue(bar.maximum())

    spin, combo = dialog.spin_maxiter, dialog.combo_mode
    before = (spin.value(), combo.currentIndex())
    dialog.btn_run.setFocus()
    _wheel(spin)
    _wheel(combo)
    assert (spin.value(), combo.currentIndex()) == before
    assert bar.value() < bar.maximum()  # the wheel scrolled the column instead

    # A field that has focus still takes the wheel.
    dialog.activateWindow()
    spin.setFocus()
    app.processEvents()
    assert spin.hasFocus()
    _wheel(spin)
    assert spin.value() != before[0]
    dialog.done(0)
