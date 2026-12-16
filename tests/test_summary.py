"""Summary panel and the dialog's result summary, without running tblite."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from tblite_calculator import summary
from tblite_calculator.gui import TbliteCalculatorDialog


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class FakeContext:
    def __init__(self):
        self.current_mol = None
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


BASE = {
    "method": "GFN2-xTB", "charge": 0, "multiplicity": 1, "solvation": None,
    "energy_hartree": -5.0702173, "energy_ev": -137.9678,
    "charges": [-0.56, 0.28, 0.28], "atom_energies_ev": [-1.0, -0.5, -0.5],
    "orbital_energies_ev": [-20.0, -12.0, 2.0], "orbital_occupations": [2.0, 2.0, 0.0],
    "bond_orders": [(0, 1, 0.92), (0, 2, 0.92)],
}


def _single_point(**extra):
    r = dict(BASE, mode="singlepoint", dipole_debye=[0.0, 0.0, 2.1],
             dipole_magnitude_debye=2.1, max_force_ev_per_angstrom=0.123,
             rms_force_ev_per_angstrom=0.071, homo_ev=-12.0, lumo_ev=2.0,
             homo_lumo_gap_ev=14.0,
             quadrupole_debye_angstrom=[0.1, 0.0, -0.2, 0.0, 0.0, 0.1])
    r.update(extra)
    return r


def test_summary_panel(app):
    panel = summary.SummaryPanel()
    assert panel.plain_text() == "" and not panel.btn_copy.isEnabled()
    panel.set_result(summary.SummaryRow("Energy", "-1 Eh", "x eV"),
                     [summary.SummaryRow("A", "1 <b>", "d"),
                      summary.SummaryRow("B", "2", tone="good"),
                      summary.SummaryRow("C", "3", tone="warn")])
    assert panel.plain_text().splitlines() == [
        "Energy: -1 Eh  (x eV)", "A: 1 <b>  (d)", "B: 2", "C: 3"]
    assert [r.label for r in panel.rows()] == ["A", "B", "C"]
    panel.resize(400, 200)
    panel.grab()
    panel.copy_to_clipboard()
    assert QApplication.clipboard().text() == panel.plain_text()
    panel.clear("Calculation failed: boom", "bad")
    assert panel.plain_text() == "Calculation failed: boom" and panel.rows() == []
    assert "#c62828" in panel.lbl_headline.styleSheet()
    panel.clear()
    assert panel.plain_text() == ""
    with pytest.raises(ValueError):
        summary.SummaryRow("a", "b", tone="loud")


def test_single_point_summary(app):
    ctx = FakeContext()
    dialog = TbliteCalculatorDialog(ctx)
    dialog._symbols = ["O", "H", "H"]
    dialog._on_result(_single_point(solvation=("alpb", "water")))
    text = dialog.summary.plain_text()
    assert text.splitlines()[0] == "Energy: -5.0702173000 Eh  (-137.967800 eV)"
    for part in ("Method: GFN2-xTB", "Solvation: ALPB / water", "Dipole: 2.1000 D",
                 "HOMO-LUMO gap: 14.0000 eV", "Quadrupole: xx +0.100"):
        assert part in text
    assert dialog.tbl_charges.rowCount() == 3 and dialog.tbl_bonds.rowCount() == 2
    assert dialog.lbl_status.text() == "Done." and ctx.status_messages
    assert dialog.format_summary(_single_point()) == text.replace(
        "\nSolvation: ALPB / water", "")
    dialog.done(0)


def test_single_point_without_gap_or_quadrupole(app):
    rows = TbliteCalculatorDialog.summary_rows(
        _single_point(homo_lumo_gap_ev=None, quadrupole_debye_angstrom=None))[1]
    labels = [r.label for r in rows]
    assert "HOMO-LUMO gap" not in labels and "Quadrupole" not in labels


def test_ip_ea_summary(app):
    dialog = TbliteCalculatorDialog(FakeContext())
    dialog._on_result(dict(BASE, mode="ip_ea", vertical_ip_ev=12.5, vertical_ea_ev=-3.2,
                           cation_energy_hartree=-4.5, anion_energy_hartree=-5.1,
                           ipea_shift_ev=1.78))
    text = dialog.summary.plain_text()
    assert "Vertical IP: 12.5000 eV" in text and "Vertical EA: -3.2000 eV" in text
    assert dialog.lbl_status.text().startswith("IP = 12.500 eV")
    dialog.done(0)


def test_failure_is_shown_in_the_summary(app, monkeypatch):
    import tblite_calculator.gui as gui_mod

    shown = []
    monkeypatch.setattr(gui_mod.QMessageBox, "critical",
                        staticmethod(lambda *a, **k: shown.append(a[2])))
    dialog = TbliteCalculatorDialog(FakeContext())
    dialog._on_failed("SCF did not converge\ndetails")
    assert dialog.summary.plain_text() == "Calculation failed: SCF did not converge"
    dialog._on_failed("")
    assert dialog.summary.plain_text() == "Calculation failed."
    assert len(shown) == 2
    dialog.done(0)
