"""Dialog for the Tblite Calculator plugin.

Modelled on the xTB Optimizer dialog (same molecule guards, same
charge/multiplicity handling, same window-lifecycle pattern) with the
settings/results layout following the PySCF Calculator plugin.
"""

from __future__ import annotations

import logging
import math
import os

import numpy as np

from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from rdkit.Chem import GetPeriodicTable

from . import core
from .orbitals import OrbitalPanel
from .plots import ConvergencePlot
from .summary import SummaryPanel, SummaryRow
from .vibrations import VibrationPanel
from .worker import TbliteWorker

logger = logging.getLogger(__name__)

FRAMES_PER_GIF = 20  # one cycle, as the 3D animation

PLUGIN_NAME = "Tblite Calculator"

# (key, label); the first two keep their historical positions.
MODE_LABELS = (
    ("singlepoint", "Single point"),
    ("ip_ea", "Vertical IP / EA (IPEA1-xTB)"),
    ("optimization", "Geometry optimization"),
    ("frequencies", "Frequencies (at current geometry)"),
    ("opt_freq", "Optimization + frequencies"),
)
GEOMETRY_MODES = ("optimization", "frequencies", "opt_freq")
OPTIMIZERS = ("LBFGS", "BFGS", "FIRE")  # geometry.OPTIMIZERS, without importing ASE


class TbliteCalculatorDialog(QDialog):
    """Settings + results dialog for tblite calculations."""

    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.setWindowTitle("Tblite Calculator")
        self.setMinimumSize(900, 600)
        self.resize(1200, 780)
        self._worker: TbliteWorker | None = None
        self._symbols: list[str] = []
        self._run_mol = None
        # The last finished run, for Save results.
        self._result: dict | None = None
        self._settings: dict | None = None
        self._positions: list | None = None
        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        # Settings on the left (scrolls when the screen is short), results
        # on the right, so the summary and the plots keep their height.
        outer = QVBoxLayout(self)
        outer.setSpacing(8)
        self.body = QSplitter(Qt.Orientation.Horizontal)
        settings = QWidget()
        root = QVBoxLayout(settings)
        root.setContentsMargins(0, 0, 6, 0)
        root.setSpacing(8)

        grp = QGroupBox("Settings")
        form = QFormLayout(grp)

        self.combo_mode = QComboBox()
        for key, label in MODE_LABELS:
            self.combo_mode.addItem(label, key)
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

        grp_opt = QGroupBox("Optimization")
        opt = QFormLayout(grp_opt)
        self.combo_optimizer = QComboBox()
        self.combo_optimizer.addItems(list(OPTIMIZERS))
        opt.addRow("Optimizer:", self.combo_optimizer)
        self.spin_fmax = QDoubleSpinBox()
        self.spin_fmax.setRange(1e-4, 10.0)
        self.spin_fmax.setDecimals(4)
        self.spin_fmax.setSingleStep(0.01)
        self.spin_fmax.setValue(0.01)
        self.spin_fmax.setToolTip("Convergence threshold on the largest atomic force (eV/Å).")
        opt.addRow("Force threshold (eV/Å):", self.spin_fmax)
        self.spin_maxsteps = QSpinBox()
        self.spin_maxsteps.setRange(1, 10000)
        self.spin_maxsteps.setValue(500)
        opt.addRow("Max steps:", self.spin_maxsteps)
        self.grp_opt = grp_opt
        root.addWidget(grp_opt)

        root.addStretch(1)
        self.settings_scroll = QScrollArea()
        self.settings_scroll.setWidget(settings)
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.settings_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.settings_scroll.setMinimumWidth(
            settings.minimumSizeHint().width()
            + self.settings_scroll.verticalScrollBar().sizeHint().width())
        self.body.addWidget(self.settings_scroll)
        # Scrolling the settings must not change the value under the mouse.
        self._wheel_guard = _ScrollWheelGuard(self.settings_scroll)
        for widget in settings.findChildren(QAbstractSpinBox) + settings.findChildren(QComboBox):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            widget.installEventFilter(self._wheel_guard)

        # ── Results ───────────────────────────────────────────────────
        results = QWidget()
        root = QVBoxLayout(results)
        root.setContentsMargins(6, 0, 0, 0)
        root.setSpacing(8)
        self.summary = SummaryPanel()
        root.addWidget(self.summary)

        self.tabs = QTabWidget()
        self.tbl_charges = self._make_table(
            ["#", "Element", "Mulliken charge (e)", "Atom energy (eV)"]
        )
        self.tabs.addTab(self.tbl_charges, "Charges")
        self.orbitals = OrbitalPanel(self.context)
        self.tbl_orbitals = self.orbitals.table
        self.tabs.addTab(self.orbitals, "Orbitals")
        self.tbl_bonds = self._make_table(["Atom 1", "Atom 2", "Wiberg order"])
        self.tabs.addTab(self.tbl_bonds, "Bond orders")
        self.conv_plot = ConvergencePlot()
        self.tbl_steps = self._make_table(["Step", "Energy (eV)", "Fmax (eV/Å)"])
        self.opt_tab = QSplitter(Qt.Orientation.Vertical)
        self.opt_tab.addWidget(self.conv_plot)
        self.opt_tab.addWidget(self.tbl_steps)
        self.opt_tab.setStretchFactor(0, 3)
        self.opt_tab.setStretchFactor(1, 1)
        self.tabs.addTab(self.opt_tab, "Optimization")
        self.vibrations = VibrationPanel(self.context)
        self.tabs.addTab(self.vibrations, "Vibrations")
        root.addWidget(self.tabs, 1)
        save_row = QHBoxLayout()
        save_row.addStretch()
        self.btn_save_plot = QPushButton("Save plot…")
        self.btn_save_plot.setToolTip(
            "Save the graph on this tab as PNG or SVG, or its data as CSV.")
        self.btn_save_plot.clicked.connect(self.save_plot)
        save_row.addWidget(self.btn_save_plot)
        self.btn_save_gif = QPushButton("Save GIF…")
        self.btn_save_gif.setToolTip("Save the selected mode's animation as a GIF.")
        self.btn_save_gif.clicked.connect(self.save_gif)
        save_row.addWidget(self.btn_save_gif)
        root.addLayout(save_row)
        self.tabs.currentChanged.connect(lambda _i: self._update_media_buttons())
        self.vibrations.table.currentCellChanged.connect(
            lambda *_: self._update_media_buttons())
        self.body.addWidget(results)
        self.body.setStretchFactor(0, 0)
        self.body.setStretchFactor(1, 1)
        self.body.setChildrenCollapsible(False)
        self._sized = False
        outer.addWidget(self.body, 1)
        root = outer

        self.lbl_status = QLabel("Ready.")
        root.addWidget(self.lbl_status)

        btn_row = QHBoxLayout()
        self.btn_run = QPushButton("▶  Run")
        self.btn_run.setDefault(True)
        self.btn_run.clicked.connect(self._on_run)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_run)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.setToolTip(
            "Stops an optimization or frequency run at its next step. "
            "A single point cannot be interrupted.")
        self.btn_cancel.clicked.connect(self._on_cancel)
        btn_row.addWidget(self.btn_cancel)
        self.btn_save = QPushButton("Save results")
        self.btn_save.setToolTip("Save the run to reopen it, or as logs for other programs.")
        self.save_menu = QMenu(self.btn_save)
        self.act_save_pmetbl = self.save_menu.addAction(
            "Results file (.pmetbl)…", lambda: self.save_results("pmetbl"))
        self.act_save_pmetbl.setToolTip(
            "The whole run; reopen it with Load results, File > Open or drag and drop.")
        self.act_save_logs = self.save_menu.addAction(
            "Logs (report, orbital CSV, Molden)…", lambda: self.save_results("logs"))
        self.act_save_logs.setToolTip(
            "A text report (.txt), the orbital energies (_orbitals.csv) and the "
            "orbitals as a Molden file (.molden).")
        self.save_menu.setToolTipsVisible(True)
        self.btn_save.setMenu(self.save_menu)
        self.btn_save.setEnabled(False)
        btn_row.addWidget(self.btn_save)
        self.btn_load = QPushButton("Load results…")
        self.btn_load.setToolTip(
            "Show a run saved with Save results (its .pmetbl file) again.")
        self.btn_load.clicked.connect(self.load_results)
        btn_row.addWidget(self.btn_load)
        btn_row.addStretch()
        btn_row.addWidget(self.btn_close)
        root.addLayout(btn_row)
        self._on_mode_changed()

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

    def _mode(self) -> str:
        return self.combo_mode.currentData()

    def _ip_ea_mode(self) -> bool:
        return self._mode() == "ip_ea"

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
        self.grp_opt.setEnabled(idle and self._mode() in ("optimization", "opt_freq"))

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
        self.btn_cancel.setEnabled(running and self._mode() in GEOMETRY_MODES)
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
        # Put the editor's coordinates back before reading them.
        self.vibrations.stop()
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
            unchecked_xyz = core.is_unchecked_xyz(mol)
            missing_h = 0
            if not unchecked_xyz:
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
            if unchecked_xyz:
                # Without formal charges an ion would be run as a neutral molecule.
                answer = QMessageBox.question(
                    self, PLUGIN_NAME,
                    "This molecule was loaded from XYZ without chemistry checks, so "
                    "its charge and spin are not known.\nRun with charge "
                    f"{charge:+d} and multiplicity {multiplicity}?\n\n"
                    "To use other values, choose No, untick 'Read charge and spin "
                    "from the molecule' and set them.")
                if answer != QMessageBox.StandardButton.Yes:
                    return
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
            "mode": self._mode(),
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
            "optimizer": self.combo_optimizer.currentText(),
            "fmax": float(self.spin_fmax.value()),
            "max_steps": int(self.spin_maxsteps.value()),
            "unchecked_xyz": unchecked_xyz,
        }
        if settings["mode"] == "ip_ea":
            # What run_ip_ea uses, whatever the disabled controls show.
            settings.update(method="IPEA1-xTB", electric_field=None,
                            spin_polarization=None)

        self._symbols = symbols
        self._run_mol = mol
        self._result = None
        self._settings = settings
        self._positions = positions
        self.btn_save.setEnabled(False)
        for table in (self.tbl_charges, self.tbl_bonds, self.tbl_steps):
            table.setRowCount(0)
        self.orbitals.clear()
        self.vibrations.clear()
        self.conv_plot.reset(settings["fmax"])
        self._worker = TbliteWorker(numbers, positions, settings, parent=self)
        self._worker.step_update.connect(self._on_step_update)
        self._worker.result_ready.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._worker_stopped)
        self.summary.clear("Running…")
        self._set_running(True)
        if settings["mode"] in ("optimization", "opt_freq"):
            self.tabs.setCurrentWidget(self.opt_tab)
        self._worker.start()

    def _on_cancel(self):
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self.lbl_status.setText("Cancelling…")
            self.btn_cancel.setEnabled(False)

    def _on_step_update(self, step: int, energy: float, fmax: float):
        row = self.tbl_steps.rowCount()
        self.tbl_steps.insertRow(row)
        for col, text in enumerate((str(step), f"{energy:.6f}", f"{fmax:.4f}")):
            self.tbl_steps.setItem(row, col, QTableWidgetItem(text))
        self.tbl_steps.scrollToBottom()
        self.conv_plot.add_point(step, energy, fmax)
        self.lbl_status.setText(
            f"Step {step}  |  E = {energy:.6f} eV  |  Fmax = {fmax:.4f} eV/Å")

    def _worker_stopped(self):
        self._worker = None
        self._set_running(False)

    def _on_failed(self, message: str):
        if message == "Cancelled by user.":
            self.lbl_status.setText("Cancelled.")
            self.summary.clear("Cancelled.", "warn")
            return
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
        if "converged" in result:
            rows.append(SummaryRow(
                "Optimization",
                f"{'converged' if result['converged'] else 'NOT converged'} "
                f"in {result['steps']} steps",
                str(result.get("optimizer") or ""),
                "good" if result["converged"] else "warn"))
        if "frequencies_cm1" in result:
            n_imag = result["n_imaginary"]
            rows.append(SummaryRow(
                "Frequencies",
                f"{len(result['frequencies_cm1'])} modes, {n_imag} imaginary",
                f"{result.get('hessian_method')} Hessian", "warn" if n_imag else "good"))
            rows.append(SummaryRow("ZPE", f"{result['zpe_kcal_mol']:.3f} kcal/mol"))
            if not result.get("stationary", True):
                rows.append(SummaryRow(
                    "Warning", "not a stationary point",
                    "forces > 0.05 eV/Å; optimize first for meaningful frequencies",
                    "bad"))
        return headline, rows

    def format_summary(self, result: dict) -> str:
        headline, rows = self.summary_rows(result)
        return "\n".join([headline.text()] + [row.text() for row in rows])

    def _display(self, result: dict):
        """Fill the summary and every tab from a result (run or loaded)."""
        self._result = result
        if result.get("positions") is not None:
            self._positions = result["positions"]  # optimised geometry
        self.btn_save.setEnabled(True)
        self.summary.set_result(*self.summary_rows(result))
        self._fill_charges(result)
        self.orbitals.set_result(result)
        self._fill_bonds(result)
        fmaxes = result.get("fmaxes")
        if fmaxes and result.get("energies_ev"):
            self.conv_plot.reset(result.get("fmax_threshold"))
            self.tbl_steps.setRowCount(0)
            for step, (energy, fmax) in enumerate(zip(result["energies_ev"], fmaxes)):
                self._on_step_update(step, energy, fmax)
        if "frequencies_cm1" in result:
            self.vibrations.set_modes(
                result["frequencies_cm1"], result.get("normal_modes") or [],
                result.get("positions"), self._run_mol,
                result.get("ir_intensities_km_mol"))
            self.tabs.setCurrentWidget(self.vibrations)
        self._update_media_buttons()

    def _on_result(self, result: dict):
        if result["mode"] == "ip_ea":
            self._display(result)
            self.lbl_status.setText(
                f"IP = {result['vertical_ip_ev']:.3f} eV, "
                f"EA = {result['vertical_ea_ev']:.3f} eV"
            )
            return
        applied = True
        if "converged" in result:
            applied = self._apply_positions(result["positions"])
        self._display(result)
        if not applied:
            return
        if "converged" in result:
            msg = (f"Optimization {'converged' if result['converged'] else 'stopped (not converged)'}"
                   f" in {result['steps']} steps. Coordinates updated.")
            self.lbl_status.setText(msg)
            self.context.show_status_message(f"{PLUGIN_NAME}: {msg}", 5000)
            return
        self.lbl_status.setText("Done.")
        self.context.show_status_message(
            f"{PLUGIN_NAME}: E = {result['energy_ev']:.4f} eV "
            f"({result['method']})", 5000
        )

    def showEvent(self, event):  # noqa: N802 - Qt API
        super().showEvent(event)
        if not self._sized:
            # Settings at their narrowest; the results get the rest.
            self._sized = True
            self.body.setSizes([self.settings_scroll.minimumWidth(),
                                max(1, self.body.width() - self.settings_scroll.minimumWidth())])

    # ------------------------------------------------------------------
    # Plots, GIF, loading
    # ------------------------------------------------------------------

    def _update_media_buttons(self):
        tab = self.tabs.currentWidget()
        if tab is self.opt_tab:
            self.btn_save_plot.setEnabled(bool(self.conv_plot.steps))
        elif tab is self.vibrations:
            self.btn_save_plot.setEnabled(bool(self.vibrations.freqs))
        else:
            self.btn_save_plot.setEnabled(False)
        self.btn_save_gif.setEnabled(
            tab is self.vibrations and self.vibrations.current_mode() is not None)

    def save_plot(self):
        from . import media

        tab = self.tabs.currentWidget()
        if tab is self.opt_tab and self.conv_plot.steps:
            widget, text, name = self.conv_plot, media.convergence_csv(self.conv_plot), "optimization"
        elif tab is self.vibrations and self.vibrations.freqs:
            widget = self.vibrations.spectrum
            text = media.spectrum_csv(self.vibrations.freqs, self.vibrations.intensities)
            name = "spectrum"
        else:
            return
        path, chosen = QFileDialog.getSaveFileName(
            self, "Save plot", f"{name}.png", media.PLOT_FILTERS)
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += {"SVG": ".svg", "CSV": ".csv"}.get((chosen or "PNG")[:3], ".png")
        try:
            path = media.save_plot(widget, path, text)
        except (OSError, ImportError) as exc:
            QMessageBox.warning(self, PLUGIN_NAME, f"Could not save the plot:\n{exc}")
            return
        self.lbl_status.setText(f"Saved {os.path.basename(path)}.")

    def save_gif(self):
        from . import media

        panel = self.vibrations
        idx = panel.current_mode()
        problem = panel.animation_problem()
        if idx is None or problem is not None:
            QMessageBox.information(self, PLUGIN_NAME, problem or "Select a mode first.")
            return
        try:
            import PIL  # noqa: F401
        except ImportError:
            QMessageBox.warning(self, PLUGIN_NAME,
                                "Saving a GIF needs Pillow (pip install pillow).")
            return
        options = media.GifOptionsDialog(self)
        if options.exec() != QDialog.DialogCode.Accepted:
            return
        opts = options.options()
        path, _ = QFileDialog.getSaveFileName(
            self, "Save GIF", f"mode{idx + 1}.gif", "GIF image (*.gif)")
        if not path:
            return
        if not path.lower().endswith(".gif"):
            path += ".gif"
        try:
            frames = media.capture_mode_frames(
                panel, FRAMES_PER_GIF, transparent=opts["transparent"])
            media.write_gif(frames, path, fps=opts["fps"],
                            transparent=opts["transparent"],
                            high_quality=opts["high_quality"])
        except Exception as exc:  # noqa: BLE001 - Qt slot; report, never crash the host
            logger.exception("Saving the GIF failed")
            QMessageBox.warning(self, PLUGIN_NAME, f"Could not save the GIF:\n{exc}")
            return
        self.lbl_status.setText(f"Saved {os.path.basename(path)}.")

    def load_results(self):
        """Show a run saved with Save results (its .pmetbl file)."""
        from . import export

        if self._worker is not None and self._worker.isRunning():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load results", "", f"Tblite Calculator results (*{export.RESULT_EXTENSION})")
        if not path:
            return
        try:
            doc = export.load_result_json(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, PLUGIN_NAME, f"Could not load the results:\n{exc}")
            return
        self._show_loaded(doc, os.path.basename(path))

    def _final_molblock(self) -> str:
        """The calculated molecule at the final geometry, for the .pmetbl file."""
        from rdkit import Chem

        mol = self._run_mol
        if mol is None or self._positions is None or mol.GetNumAtoms() != len(self._positions):
            return ""
        try:
            copy = Chem.Mol(mol)
            conf = copy.GetConformer()
            for i, (x, y, z) in enumerate(self._positions):
                conf.SetAtomPosition(i, (float(x), float(y), float(z)))
            return Chem.MolToMolBlock(copy)
        except (ValueError, RuntimeError):
            return ""

    def _show_loaded(self, doc: dict, name: str = "", open_molecule: bool | None = None) -> bool:
        """Show a loaded run.

        ``open_molecule``: True puts the saved molecule into the editor
        (File > Open, drag and drop), None asks when the editor holds a
        different molecule, False never replaces it.  Returns False when the
        user kept the open document.
        """
        from . import export

        self.vibrations.stop()
        result = doc["result"]
        symbols = list(doc.get("symbols") or [])
        saved = result.get("positions") or doc.get("positions_angstrom")

        def is_saved_molecule(mol):
            return (mol is not None and saved is not None
                    and [a.GetSymbol() for a in mol.GetAtoms()] == symbols
                    and export.same_bonds(mol, doc))

        mol = getattr(self.context, "current_mol", None)
        matches = is_saved_molecule(mol)
        if not matches and open_molecule is not False:
            if open_molecule is None:
                open_molecule = QMessageBox.question(
                    self, PLUGIN_NAME,
                    "The editor holds a different molecule.\nOpen the saved "
                    "molecule in the editor?") == QMessageBox.StandardButton.Yes
            saved_mol = export.molecule_from_doc(doc) if open_molecule else None
            if saved_mol is not None:
                if not self._open_in_editor(saved_mol):
                    self.lbl_status.setText("Loading cancelled.")
                    return False
                mol = getattr(self.context, "current_mol", None)
                matches = is_saved_molecule(mol)
        self._symbols = symbols
        self._settings = doc.get("settings") or None
        self._positions = doc.get("positions_angstrom")
        # The 3D view features (mode animation) work on the editor molecule
        # when it is the same molecule; offer to put the saved geometry in.
        self._run_mol = None
        note = ""
        if matches:
            self._run_mol = mol
            try:
                current = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
                moved = np.abs(current - np.asarray(saved, dtype=float)).max() > 1e-4
            except (ValueError, RuntimeError):
                moved = True
            if moved:
                answer = QMessageBox.question(
                    self, PLUGIN_NAME,
                    "The molecule in the editor matches the saved run but its "
                    "geometry differs.\nPut the saved geometry into the editor? "
                    "(Needed to animate the modes; it can be undone.)")
                if answer == QMessageBox.StandardButton.Yes:
                    if not self._apply_positions(saved):
                        note = " The saved geometry could not be applied."
                else:
                    note = " The editor keeps its geometry, so modes are not animated."
        else:
            note = (" The editor holds a different molecule, so the 3D view "
                    "features are off." if symbols else "")
        for table in (self.tbl_charges, self.tbl_bonds, self.tbl_steps):
            table.setRowCount(0)
        self.conv_plot.reset()
        self.vibrations.clear()
        self._display(result)
        self.lbl_status.setText(f"Loaded {name}.{note}".replace("Loaded .", "Loaded."))
        return True

    def _open_in_editor(self, mol) -> bool:
        """Open ``mol`` as a new document; False if the user keeps the old one.

        Same steps as the host's own 3D loaders. Setting only the molecule
        would leave the old 2D drawing and file name in place, and the next
        save would write both structures into the old project.
        """
        mw = self.context.get_main_window()
        if mw is not None:
            if not mw.state_manager.check_unsaved_changes():
                return False
            mw.edit_actions_manager.clear_all(skip_check=True)
            # Keeps the host's RDKit optimization off, as for any such XYZ.
            mw.is_xyz_derived = core.is_unchecked_xyz(mol)
        self.context.current_mol = mol
        self.context.enter_3d_viewer_mode()
        self.context.reset_3d_camera()
        self.context.push_undo_checkpoint()
        return True

    def _confirm_overwrite(self, paths) -> bool:
        """Ask before replacing files the save dialog did not mention."""
        names = "\n".join(os.path.basename(p) for p in paths)
        return QMessageBox.question(
            self, PLUGIN_NAME, f"These files exist already:\n{names}\n\nReplace them?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def save_results(self, kind: str = "all"):
        """Save the last run.

        ``kind``: "pmetbl" (the run, for Load results), "logs" (report,
        orbital CSV, Molden) or "all".
        """
        if self._result is None:
            return
        from . import PLUGIN_VERSION, export

        method = str(self._result.get("method", "tblite")).replace("-", "")
        if kind == "pmetbl":
            title, name, filt = ("Save results file", f"{method}_results{export.RESULT_EXTENSION}",
                                 f"Tblite Calculator results (*{export.RESULT_EXTENSION})")
            parts = ("pmetbl",)
        else:
            title, name, filt = "Save logs", f"{method}_results.txt", "Text report (*.txt)"
            parts = ("logs",) if kind == "logs" else ("pmetbl", "logs")
        path, _ = QFileDialog.getSaveFileName(self, title, name, filt)
        if not path:
            return
        # The Molden file needs the same basis check as the orbital plots.
        molden = ("logs" in parts and self._result.get("orbitals") is not None
                  and self.orbitals.basis_ok())
        try:
            written = export.write_results(
                path, self._result, symbols=self._symbols, positions=self._positions,
                summary_text=self.format_summary(self._result), settings=self._settings,
                plugin_version=PLUGIN_VERSION, tblite_version=_tblite_version(),
                molden=molden, molblock=self._final_molblock(), parts=parts,
                confirm=self._confirm_overwrite)
        except (OSError, ValueError) as exc:
            logger.exception("Saving results failed")
            QMessageBox.warning(self, PLUGIN_NAME, f"Could not save the results:\n{exc}")
            return
        if not written:
            return
        names = ", ".join(os.path.basename(p) for p in written)
        self.lbl_status.setText(f"Saved {names}.")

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

    def _apply_positions(self, new_positions) -> bool:
        """Write optimized coordinates back, as the xTB Optimizer does."""
        mol = self.context.current_mol
        # The run is asynchronous: if another molecule was loaded meanwhile,
        # SetAtomPosition would silently overwrite the wrong structure.
        if mol is None or mol is not self._run_mol or mol.GetNumAtoms() != len(new_positions):
            msg = ("The molecule changed while the calculation was running, so "
                   "the optimized coordinates were discarded.")
            self.lbl_status.setText(msg)
            QMessageBox.warning(self, PLUGIN_NAME, msg)
            return False
        try:
            if any(len(p) != 3 or not all(math.isfinite(float(v)) for v in p)
                   for p in new_positions):
                raise ValueError("Optimizer returned invalid coordinates.")
            conf = mol.GetConformer()
            for i, (x, y, z) in enumerate(new_positions):
                conf.SetAtomPosition(i, (float(x), float(y), float(z)))
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            logger.exception("Failed to apply optimized coordinates")
            self.lbl_status.setText(f"Error applying coordinates: {exc}")
            return False
        self.context.current_mol = mol
        self.context.refresh_3d_view()
        self.context.push_undo_checkpoint()
        return True

    # ------------------------------------------------------------------
    # Dialog lifecycle (same pattern as the xTB Optimizer)
    # ------------------------------------------------------------------

    def done(self, result: int):
        """Refuse to close mid-calculation; deregister on the way out.

        A tblite single point cannot be interrupted once the Fortran call
        is running, so closing waits for the worker instead of killing it;
        a longer optimization or frequency run can be stopped with Cancel.
        """
        if self._worker is not None and self._worker.isRunning():
            self.lbl_status.setText(
                "Calculation is running; press Cancel or wait for it to finish."
                if self.btn_cancel.isEnabled() else
                "Calculation is running; it finishes in a few seconds."
            )
            return
        self.vibrations.shutdown()
        self.orbitals.shutdown()
        self.context.register_window("main_panel", None)
        super().done(result)


def _tblite_version() -> str:
    try:
        from importlib.metadata import version

        return version("tblite")
    except Exception:  # noqa: BLE001 - only for the report header
        return ""


class _ScrollWheelGuard(QObject):
    """Sends the wheel to the scroll area unless the field has focus.

    Without it, scrolling the settings column changes whichever spin box
    or combo box passes under the mouse.
    """

    def __init__(self, scroll_area):
        super().__init__(scroll_area)
        self._scroll = scroll_area

    def eventFilter(self, obj, event):  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Wheel and not obj.hasFocus():
            QCoreApplication.sendEvent(self._scroll.viewport(), event)
            return True
        return False
