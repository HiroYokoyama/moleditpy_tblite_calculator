"""Dialog for the Tblite Calculator plugin.

Modelled on the xTB Optimizer dialog (same molecule guards, same
charge/multiplicity handling, same window-lifecycle pattern) with the
settings/results layout following the PySCF Calculator plugin.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)
from rdkit.Chem import GetPeriodicTable

from . import core
from .summary import SummaryPanel, SummaryRow
from .worker import TbliteWorker

logger = logging.getLogger(__name__)

PLUGIN_NAME = "Tblite Calculator"


class TbliteCalculatorDialog(QDialog):
    """Settings + results dialog for tblite single-point calculations."""

    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.setWindowTitle("Tblite Calculator")
        self.setMinimumSize(560, 640)
        self.resize(640, 720)
        self._worker: TbliteWorker | None = None
        self._symbols: list[str] = []
        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(8)

        grp = QGroupBox("Settings")
        form = QFormLayout(grp)

        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["Single point", "Vertical IP / EA (IPEA1-xTB)"])
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow("Mode:", self.combo_mode)

        self.combo_method = QComboBox()
        self.combo_method.addItems(list(core.METHODS))
        form.addRow("Method:", self.combo_method)

        self.chk_auto_charge = QCheckBox("Read charge and spin from the molecule")
        self.chk_auto_charge.setChecked(True)
        self.chk_auto_charge.setToolTip(
            "Uses the RDKit formal charge and radical electrons. Uncheck to "
            "set them by hand, e.g. for a triplet or a charge RDKit cannot "
            "perceive."
        )
        self.chk_auto_charge.toggled.connect(self._on_auto_charge_toggled)
        form.addRow("", self.chk_auto_charge)

        self.spin_charge = QSpinBox()
        self.spin_charge.setRange(-20, 20)
        self.spin_charge.setEnabled(False)
        form.addRow("Charge:", self.spin_charge)

        self.spin_multiplicity = QSpinBox()
        self.spin_multiplicity.setRange(1, 21)
        self.spin_multiplicity.setValue(1)
        self.spin_multiplicity.setEnabled(False)
        self.spin_multiplicity.setToolTip(
            "Spin multiplicity 2S+1. 1 = closed shell, 2 = doublet, 3 = triplet."
        )
        form.addRow("Spin multiplicity:", self.spin_multiplicity)

        self.combo_solv_model = QComboBox()
        self.combo_solv_model.addItems(["None (gas phase)", "ALPB", "GBSA"])
        self.combo_solv_model.currentIndexChanged.connect(self._on_solv_changed)
        form.addRow("Solvation:", self.combo_solv_model)

        self.combo_solvent = QComboBox()
        self.combo_solvent.setEditable(True)
        self.combo_solvent.addItems(list(core.SOLVENTS))
        self.combo_solvent.setEnabled(False)
        self.combo_solvent.setToolTip(
            "Solvent name as known to tblite. The list holds the common "
            "ones; any other supported name can be typed in."
        )
        form.addRow("Solvent:", self.combo_solvent)

        root.addWidget(grp)

        grp_adv = QGroupBox("Advanced")
        adv = QFormLayout(grp_adv)

        self.spin_accuracy = QDoubleSpinBox()
        self.spin_accuracy.setRange(0.01, 1000.0)
        self.spin_accuracy.setDecimals(2)
        self.spin_accuracy.setValue(1.0)
        self.spin_accuracy.setToolTip("tblite accuracy factor (1.0 = default).")
        adv.addRow("Accuracy:", self.spin_accuracy)

        self.spin_temperature = QDoubleSpinBox()
        self.spin_temperature.setRange(0.0, 10000.0)
        self.spin_temperature.setDecimals(0)
        self.spin_temperature.setValue(300.0)
        self.spin_temperature.setSuffix(" K")
        adv.addRow("Electronic temperature:", self.spin_temperature)

        self.spin_maxiter = QSpinBox()
        self.spin_maxiter.setRange(1, 10000)
        self.spin_maxiter.setValue(250)
        adv.addRow("Max SCF iterations:", self.spin_maxiter)

        self.chk_efield = QCheckBox("Apply a uniform electric field (a.u.)")
        self.chk_efield.toggled.connect(self._on_efield_toggled)
        adv.addRow("", self.chk_efield)
        efield_row = QHBoxLayout()
        self.spin_efield = []
        for axis in ("x", "y", "z"):
            spin = QDoubleSpinBox()
            spin.setRange(-1.0, 1.0)
            spin.setDecimals(4)
            spin.setSingleStep(0.001)
            spin.setEnabled(False)
            spin.setToolTip(f"Field component along {axis}, in atomic units.")
            self.spin_efield.append(spin)
            efield_row.addWidget(QLabel(axis))
            efield_row.addWidget(spin)
        adv.addRow("Field:", efield_row)

        self.chk_spinpol = QCheckBox("Spin polarisation (scaling factor)")
        self.chk_spinpol.toggled.connect(
            lambda on: self.spin_spinpol.setEnabled(on)
        )
        adv.addRow("", self.chk_spinpol)
        self.spin_spinpol = QDoubleSpinBox()
        self.spin_spinpol.setRange(0.0, 2.0)
        self.spin_spinpol.setDecimals(2)
        self.spin_spinpol.setValue(1.0)
        self.spin_spinpol.setEnabled(False)
        adv.addRow("Factor:", self.spin_spinpol)

        root.addWidget(grp_adv)

        # ── Results ───────────────────────────────────────────────────
        self.summary = SummaryPanel()
        root.addWidget(self.summary)

        self.tabs = QTabWidget()
        self.tbl_charges = self._make_table(
            ["#", "Element", "Mulliken charge (e)", "Atom energy (eV)"]
        )
        self.tabs.addTab(self.tbl_charges, "Charges")
        self.tbl_orbitals = self._make_table(
            ["#", "Energy (eV)", "Occupation", ""]
        )
        self.tabs.addTab(self.tbl_orbitals, "Orbitals")
        self.tbl_bonds = self._make_table(["Atom 1", "Atom 2", "Wiberg order"])
        self.tabs.addTab(self.tbl_bonds, "Bond orders")
        root.addWidget(self.tabs)

        self.lbl_status = QLabel("Ready.")
        root.addWidget(self.lbl_status)

        btn_row = QHBoxLayout()
        self.btn_run = QPushButton("▶  Run")
        self.btn_run.setDefault(True)
        self.btn_run.clicked.connect(self._on_run)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_run)
        btn_row.addStretch()
        btn_row.addWidget(self.btn_close)
        root.addLayout(btn_row)

    @staticmethod
    def _make_table(headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setStretchLastSection(True)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        return table

    # ------------------------------------------------------------------
    # Widget state helpers
    # ------------------------------------------------------------------

    def _ip_ea_mode(self) -> bool:
        return self.combo_mode.currentIndex() == 1

    def _on_mode_changed(self):
        ip_ea = self._ip_ea_mode()
        idle = self._worker is None
        self.combo_method.setEnabled(not ip_ea and idle)
        # run_ip_ea has no electric-field / spin-polarisation settings
        # (the xtb --vipea protocol defines neither); disable the
        # controls in IP/EA mode instead of silently ignoring them.
        self.chk_efield.setEnabled(not ip_ea and idle)
        self.chk_spinpol.setEnabled(not ip_ea and idle)
        self._on_efield_toggled(self.chk_efield.isChecked())
        self.spin_spinpol.setEnabled(
            self.chk_spinpol.isChecked() and not ip_ea and idle
        )

    def _on_auto_charge_toggled(self, checked: bool):
        self.spin_charge.setEnabled(not checked)
        self.spin_multiplicity.setEnabled(not checked)

    def _on_solv_changed(self):
        idx = self.combo_solv_model.currentIndex()
        self.combo_solvent.setEnabled(idx > 0)
        if idx > 0:
            model = self.combo_solv_model.currentText().lower()
            solvents = core.SOLVENTS if model == "alpb" else core.GBSA_SOLVENTS
            current = self.combo_solvent.currentText()
            self.combo_solvent.clear()
            self.combo_solvent.addItems(solvents)
            # The combo is editable: keep a typed-in name as-is, fall
            # back to water when the field is empty.
            self.combo_solvent.setCurrentText(current if current else "water")

    def _on_efield_toggled(self, checked: bool):
        for spin in self.spin_efield:
            spin.setEnabled(checked and not self._ip_ea_mode())

    def _set_running(self, running: bool):
        self.btn_run.setEnabled(not running)
        for widget in (
            self.combo_mode, self.combo_solv_model, self.combo_solvent,
            self.chk_auto_charge, self.spin_charge, self.spin_multiplicity,
            self.spin_accuracy, self.spin_temperature,
            self.spin_maxiter, self.chk_efield, self.chk_spinpol,
            self.spin_spinpol, *self.spin_efield,
        ):
            widget.setEnabled(not running)
        self._on_mode_changed()
        if not running:
            self._on_auto_charge_toggled(self.chk_auto_charge.isChecked())
            self._on_solv_changed()
        self.lbl_status.setText("Running…" if running else self.lbl_status.text())

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------

    def _on_run(self):
        if self._worker is not None:
            return
        mol = self.context.current_mol
        if not mol:
            QMessageBox.warning(self, PLUGIN_NAME, "No molecule loaded.")
            return
        if mol.GetNumConformers() == 0:
            QMessageBox.warning(
                self, PLUGIN_NAME,
                "The molecule has no 3D coordinates.\n"
                "Use '3D Edit ▸ Generate 3D Coordinates' first.",
            )
            return

        conf = mol.GetConformer()
        numbers: list[int] = []
        positions: list[list[float]] = []
        symbols: list[str] = []
        try:
            pt = GetPeriodicTable()
            # Same guard as the xTB Optimizer: hydrogens that are not atoms
            # in the graph have no coordinates and would silently vanish
            # from the calculation.
            missing_h = sum(atom.GetTotalNumHs() for atom in mol.GetAtoms())
            if missing_h:
                QMessageBox.warning(
                    self, PLUGIN_NAME,
                    f"The molecule has {missing_h} hydrogen(s) with no 3D "
                    "coordinates, which would be left out of the "
                    "calculation.\n\nAdd explicit hydrogens first.",
                )
                return
            for atom in mol.GetAtoms():
                symbol = atom.GetSymbol()
                if symbol == "*":
                    QMessageBox.warning(
                        self, PLUGIN_NAME,
                        "Molecule contains dummy atoms (*). "
                        "Remove them before calculating.",
                    )
                    return
                symbols.append(symbol)
                numbers.append(pt.GetAtomicNumber(symbol))
                pos = conf.GetAtomPosition(atom.GetIdx())
                positions.append([pos.x, pos.y, pos.z])
        except Exception as exc:
            QMessageBox.critical(self, PLUGIN_NAME, f"Failed to read molecule: {exc}")
            return

        if self.chk_auto_charge.isChecked():
            try:
                charge, multiplicity = core.derive_charge_and_multiplicity(mol)
            except Exception as exc:
                logger.warning("Could not derive charge/multiplicity: %s", exc)
                charge, multiplicity = 0, 1
            self.spin_charge.setValue(charge)
            self.spin_multiplicity.setValue(multiplicity)
        else:
            charge = self.spin_charge.value()
            multiplicity = self.spin_multiplicity.value()
            n_electrons = sum(numbers) - charge
            unpaired = multiplicity - 1
            if unpaired > n_electrons or (n_electrons - unpaired) % 2 != 0:
                QMessageBox.warning(
                    self, PLUGIN_NAME,
                    f"Charge {charge:+d} with multiplicity {multiplicity} "
                    f"is impossible for this molecule ({n_electrons} "
                    "electrons). Adjust the charge or the multiplicity.",
                )
                return

        solvation = None
        if self.combo_solv_model.currentIndex() > 0:
            solvation = (
                self.combo_solv_model.currentText().lower(),
                self.combo_solvent.currentText().strip(),
            )
            if not solvation[1]:
                QMessageBox.warning(self, PLUGIN_NAME, "Enter a solvent name.")
                return

        settings = {
            "mode": "ip_ea" if self.combo_mode.currentIndex() == 1 else "singlepoint",
            "method": self.combo_method.currentText(),
            "charge": charge,
            "multiplicity": multiplicity,
            "solvation": solvation,
            "electric_field": (
                tuple(spin.value() for spin in self.spin_efield)
                if self.chk_efield.isChecked() else None
            ),
            "spin_polarization": (
                self.spin_spinpol.value() if self.chk_spinpol.isChecked() else None
            ),
            "accuracy": self.spin_accuracy.value(),
            "electronic_temperature": self.spin_temperature.value(),
            "max_iterations": self.spin_maxiter.value(),
        }

        self._symbols = symbols
        self._worker = TbliteWorker(numbers, positions, settings, parent=self)
        self._worker.result_ready.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._worker_stopped)
        self.summary.clear("Running…")
        self._set_running(True)
        self._worker.start()

    def _worker_stopped(self):
        self._worker = None
        self._set_running(False)

    def _on_failed(self, message: str):
        self.lbl_status.setText("Calculation failed.")
        first = message.splitlines()[0] if message else ""
        self.summary.clear(f"Calculation failed: {first}" if first
                           else "Calculation failed.", "bad")
        QMessageBox.critical(self, PLUGIN_NAME, message)

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    @staticmethod
    def summary_rows(result: dict):
        """The headline and rows shown in the summary panel."""
        headline = SummaryRow("Energy", f"{result['energy_hartree']:.10f} Eh",
                              f"{result['energy_ev']:.6f} eV")
        rows = [
            SummaryRow("Method", str(result["method"])),
            SummaryRow("Charge / mult.",
                       f"{result['charge']:+d} / {result['multiplicity']}"),
        ]
        if result.get("solvation"):
            model, solvent = result["solvation"]
            rows.append(SummaryRow("Solvation", f"{model.upper()} / {solvent}"))

        if result["mode"] == "ip_ea":
            rows += [
                SummaryRow("Vertical IP", f"{result['vertical_ip_ev']:.4f} eV"),
                SummaryRow("Vertical EA", f"{result['vertical_ea_ev']:.4f} eV"),
                SummaryRow("Cation energy", f"{result['cation_energy_hartree']:.10f} Eh"),
                SummaryRow("Anion energy", f"{result['anion_energy_hartree']:.10f} Eh"),
                SummaryRow("IPEA shift", f"{result['ipea_shift_ev']:.4f} eV", "empirical"),
            ]
            return headline, rows

        dipole = result["dipole_debye"]
        rows += [
            SummaryRow("Dipole", f"{result['dipole_magnitude_debye']:.4f} D",
                       f"{dipole[0]:+.4f}, {dipole[1]:+.4f}, {dipole[2]:+.4f}"),
            SummaryRow("Max force", f"{result['max_force_ev_per_angstrom']:.4f} eV/Å"),
            SummaryRow("RMS force", f"{result['rms_force_ev_per_angstrom']:.4f} eV/Å"),
        ]
        quad = result.get("quadrupole_debye_angstrom")
        if quad:
            rows.append(SummaryRow(
                "Quadrupole",
                f"xx {quad[0]:+.3f}  yy {quad[2]:+.3f}  zz {quad[5]:+.3f} D·Å",
                "centre-of-mass frame"))
        if result["homo_lumo_gap_ev"] is not None:
            rows += [
                SummaryRow("HOMO-LUMO gap", f"{result['homo_lumo_gap_ev']:.4f} eV"),
                SummaryRow("HOMO / LUMO",
                           f"{result['homo_ev']:.4f} / {result['lumo_ev']:.4f} eV"),
            ]
        return headline, rows

    def format_summary(self, result: dict) -> str:
        headline, rows = self.summary_rows(result)
        return "\n".join([headline.text()] + [row.text() for row in rows])

    def _on_result(self, result: dict):
        self.summary.set_result(*self.summary_rows(result))
        self._fill_charges(result)
        self._fill_orbitals(result)
        self._fill_bonds(result)
        if result["mode"] == "ip_ea":
            self.lbl_status.setText(
                f"IP = {result['vertical_ip_ev']:.3f} eV, "
                f"EA = {result['vertical_ea_ev']:.3f} eV"
            )
            return
        self.lbl_status.setText("Done.")
        self.context.show_status_message(
            f"{PLUGIN_NAME}: E = {result['energy_ev']:.4f} eV "
            f"({result['method']})", 5000
        )

    def _fill_charges(self, result: dict):
        charges = result["charges"]
        energies = result["atom_energies_ev"]
        self.tbl_charges.setRowCount(len(charges))
        for i, (charge, energy) in enumerate(zip(charges, energies)):
            symbol = self._symbols[i] if i < len(self._symbols) else "?"
            for col, text in enumerate(
                (str(i + 1), symbol, f"{charge:+.5f}", f"{energy:.4f}")
            ):
                self.tbl_charges.setItem(i, col, QTableWidgetItem(text))

    def _fill_orbitals(self, result: dict):
        energies = result["orbital_energies_ev"]
        occupations = result["orbital_occupations"]
        homo_idx = None
        for i, occ in enumerate(occupations):
            if occ > 0.5:
                homo_idx = i
        self.tbl_orbitals.setRowCount(len(energies))
        for i, (energy, occ) in enumerate(zip(energies, occupations)):
            marker = ""
            if homo_idx is not None and i == homo_idx:
                marker = "HOMO"
            elif homo_idx is not None and i == homo_idx + 1:
                marker = "LUMO"
            for col, text in enumerate(
                (str(i + 1), f"{energy:.4f}", f"{occ:.3f}", marker)
            ):
                self.tbl_orbitals.setItem(i, col, QTableWidgetItem(text))

    def _fill_bonds(self, result: dict):
        bonds = result["bond_orders"]
        self.tbl_bonds.setRowCount(len(bonds))
        for row, (i, j, order) in enumerate(bonds):
            si = self._symbols[i] if i < len(self._symbols) else "?"
            sj = self._symbols[j] if j < len(self._symbols) else "?"
            for col, text in enumerate(
                (f"{si}{i + 1}", f"{sj}{j + 1}", f"{order:.3f}")
            ):
                self.tbl_bonds.setItem(row, col, QTableWidgetItem(text))

    # ------------------------------------------------------------------
    # Dialog lifecycle (same pattern as the xTB Optimizer)
    # ------------------------------------------------------------------

    def done(self, result: int):
        """Refuse to close mid-calculation; deregister on the way out.

        A tblite single point cannot be interrupted once the Fortran call
        is running, and the runs are short, so closing waits for the worker
        instead of cancelling it.
        """
        if self._worker is not None and self._worker.isRunning():
            self.lbl_status.setText(
                "Calculation is running; it finishes in a few seconds."
            )
            return
        self.context.register_window("main_panel", None)
        super().done(result)
