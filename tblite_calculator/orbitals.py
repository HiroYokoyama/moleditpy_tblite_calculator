"""Orbitals tab: the orbital energy table plus molecular-orbital plots.

Selecting an orbital and pressing Show (or double-clicking it) evaluates
it on a grid with the shared ``mo_engine`` -- the same engine the ORCA /
Gaussian / GAMESS / Molden analyzers use -- writes a cube file and draws
its +/- isosurfaces in the 3D view. The basis comes from
:mod:`.mo_basis`, which is checked against tblite's overlap matrix
before the first orbital is drawn.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import types

import numpy as np
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QColorDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

logger = logging.getLogger(__name__)

#: Program name the vendored engine stamps into cube files.
CUBE_PROGRAM_NAME = "Tblite Calculator"


def _mo_engine():
    """The vendored engine, branded for this plugin.

    Imported on first use rather than at module load: the engine reads
    PLUGIN_VERSION from the package, which is only defined once
    ``__init__`` has finished importing the dialog.
    """
    from . import mo_engine

    mo_engine.ANALYZER_NAME = CUBE_PROGRAM_NAME
    return mo_engine


#: Name prefix of the isosurface actors in the 3D view.
ACTOR_PREFIX = "tblite_mo"
POSITION_TOLERANCE = 1e-3  # A: the orbital belongs to the computed geometry
SUFFIX = {None: "", "alpha": " α", "beta": " β"}


def orbital_rows(result: dict):
    """(number label, energy, occupation, marker, (spin channel, MO index)) per row.

    Spin-polarized runs list the alpha orbitals, then the beta ones;
    HOMO / LUMO are marked within each channel.
    """
    energies = result["orbital_energies_ev"]
    occupations = result["orbital_occupations"]
    spins = result.get("orbital_spins") or [None] * len(energies)
    homo_idx, first = {}, {}
    for i, (occ, spin) in enumerate(zip(occupations, spins)):
        first.setdefault(spin, i)
        if occ > 0.5:
            homo_idx[spin] = i
    rows = []
    for i, (energy, occ, spin) in enumerate(zip(energies, occupations, spins)):
        marker = ""
        homo = homo_idx.get(spin)
        if homo is not None and i == homo:
            marker = "HOMO"
        elif homo is not None and i == homo + 1:
            marker = "LUMO"
        if marker:
            marker += SUFFIX.get(spin, "")
        index = i - first[spin]
        channel = 1 if spin == "beta" else 0
        rows.append((f"{index + 1}{SUFFIX.get(spin, '')}", energy, occ, marker,
                     (channel, index)))
    return rows


class OrbitalPanel(QWidget):
    """Orbital table with Show / Save cube / Hide for the selected orbital."""

    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self._orbitals = None  # core._orbital_data() of the shown result
        self._rows: list[tuple[int, int]] = []
        self._labels: list[str] = []
        self._engine = None
        self._perm = None
        self._basis_error: str | None = None
        self._cube_dir: str | None = None
        self._cubes: dict = {}
        self._worker = None
        self._pending = None  # (key, action, save_path)
        self._last_cube: str | None = None
        self._vis = None  # CubeVisualizer holding the parsed _last_cube
        # Workers stopped by cancel(), kept alive until their queued
        # finished signal arrives, so sender() can tell them apart.
        self._retired: list = []
        self._colors = {"p": "#ff0000", "n": "#0000ff"}
        self._build_ui()
        self._update_buttons()
        # The host never closes plugin windows on exit, so done() may not
        # run: stop the worker thread and remove the temporary cubes when
        # the application quits.
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.shutdown)

    # -- UI ----------------------------------------------------------------

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["#", "Energy (eV)", "Occupation", ""])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.cellDoubleClicked.connect(lambda *_: self.show_selected())
        layout.addWidget(self.table, 1)

        grp = QGroupBox("Orbital plot")
        form = QFormLayout(grp)
        self.spin_iso = QDoubleSpinBox()
        self.spin_iso.setRange(0.001, 1.0)
        self.spin_iso.setSingleStep(0.005)
        self.spin_iso.setDecimals(3)
        self.spin_iso.setValue(0.02)
        self.spin_iso.valueChanged.connect(self._redraw)
        self.spin_opacity = QDoubleSpinBox()
        self.spin_opacity.setRange(0.0, 1.0)
        self.spin_opacity.setSingleStep(0.1)
        self.spin_opacity.setValue(0.5)
        self.spin_opacity.valueChanged.connect(self._redraw)
        row = QHBoxLayout()
        row.addWidget(self.spin_iso)
        row.addWidget(QLabel("Opacity:"))
        row.addWidget(self.spin_opacity)
        self.btn_color_p = QPushButton("+")
        self.btn_color_p.clicked.connect(lambda: self._pick_color("p"))
        self.btn_color_n = QPushButton("−")
        self.btn_color_n.clicked.connect(lambda: self._pick_color("n"))
        for btn in (self.btn_color_p, self.btn_color_n):
            btn.setFixedWidth(36)
            row.addWidget(btn)
        self._paint_color_buttons()
        form.addRow("Isovalue:", row)

        grid_row = QHBoxLayout()
        self.spin_points = QSpinBox()
        self.spin_points.setRange(10, 200)
        self.spin_points.setValue(40)
        self.spin_points.setToolTip("Grid points per axis of the cube file.")
        self.spin_margin = QDoubleSpinBox()
        self.spin_margin.setRange(1.0, 15.0)
        self.spin_margin.setValue(4.0)
        self.spin_margin.setSuffix(" Å")
        self.spin_margin.setToolTip("Space added around the molecule on every side.")
        grid_row.addWidget(self.spin_points)
        grid_row.addWidget(QLabel("Margin:"))
        grid_row.addWidget(self.spin_margin)
        form.addRow("Grid points:", grid_row)

        btn_row = QHBoxLayout()
        self.btn_show = QPushButton("Show orbital")
        self.btn_show.clicked.connect(self.show_selected)
        self.btn_save = QPushButton("Save cube…")
        self.btn_save.clicked.connect(self.save_selected)
        self.btn_hide = QPushButton("Hide")
        self.btn_hide.clicked.connect(self.hide_surfaces)
        for btn in (self.btn_show, self.btn_save, self.btn_hide):
            btn_row.addWidget(btn)
        btn_row.addStretch()
        form.addRow(btn_row)
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        form.addRow(self.lbl_status)
        layout.addWidget(grp)

    def _paint_color_buttons(self):
        for key, btn in (("p", self.btn_color_p), ("n", self.btn_color_n)):
            btn.setStyleSheet(f"background-color: {self._colors[key]}; color: white;")

    def _pick_color(self, which):
        color = QColorDialog.getColor(QColor(self._colors[which]), self)
        if color.isValid():
            self._colors[which] = color.name()
            self._paint_color_buttons()
            self._redraw()

    def _update_buttons(self):
        busy = self._worker is not None
        selected = self.selected_orbital() is not None
        usable = self._orbitals is not None and self._basis_error is None
        self.btn_show.setEnabled(selected and usable and not busy)
        self.btn_save.setEnabled(selected and usable and not busy)
        self.btn_hide.setEnabled(self._last_cube is not None)

    # -- data ----------------------------------------------------------------

    def set_result(self, result: dict):
        """Fill the table from a run's result; drop the previous orbitals."""
        self.clear()
        # Highest orbital at the top, as in an energy-level diagram; a
        # spin-polarized run keeps the alpha block above the beta block.
        rows = orbital_rows(result)
        rows = [r for c in (0, 1) for r in reversed(rows) if r[4][0] == c]
        self.table.setRowCount(len(rows))
        for i, (number, energy, occ, marker, key) in enumerate(rows):
            for col, text in enumerate((number, f"{energy:.4f}", f"{occ:.3f}", marker)):
                self.table.setItem(i, col, QTableWidgetItem(text))
            self._rows.append(key)
            self._labels.append(number.replace(" α", "a").replace(" β", "b"))
        self._orbitals = result.get("orbitals")
        if self._orbitals is None:
            self.lbl_status.setText(
                "This run has no orbital coefficients, so orbitals cannot be plotted.")
        else:
            self.lbl_status.setText("Select an orbital and press Show (or double-click it).")
            homo = next((i for i, r in enumerate(rows) if r[3].startswith("HOMO")), None)
            if homo is not None:
                self.table.selectRow(homo)
                self.table.scrollToItem(self.table.item(homo, 0),
                                        QAbstractItemView.ScrollHint.PositionAtCenter)
        self._update_buttons()

    def clear(self):
        """Empty the table and remove any drawn orbital."""
        self.cancel()
        self.hide_surfaces()
        self.table.setRowCount(0)
        self._rows, self._labels = [], []
        self._orbitals = None
        self._engine = self._perm = None
        self._basis_error = None
        self._cubes = {}
        self._remove_cube_dir()
        self.lbl_status.setText("")
        self._update_buttons()

    def selected_orbital(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        row = rows[0].row()
        return row if 0 <= row < len(self._rows) else None

    def _prepare_engine(self) -> bool:
        """Build and verify the basis once per result; False if unusable."""
        if self._engine is not None:
            return True
        if self._orbitals is None or self._basis_error is not None:
            return False
        from . import mo_basis

        BasisSetEngine = _mo_engine().BasisSetEngine

        data = self._orbitals
        try:
            shells, perm = mo_basis.build_shells(
                data["method"], data["numbers"], data["positions_angstrom"])
            engine = BasisSetEngine(shells)
            deviation = mo_basis.verify_against_overlap(
                engine, data["numbers"], perm, data["overlap"])
        except Exception as exc:  # noqa: BLE001 - shown to the user, plots blocked
            logger.warning("Orbital basis rejected: %s", exc)
            self._basis_error = str(exc)
            self.lbl_status.setText(
                "Orbitals cannot be plotted: " + self._basis_error
                + "\nPlotting is blocked rather than drawing a wrong orbital.")
            self._update_buttons()
            return False
        logger.debug("Orbital basis matches tblite's overlap to %.1e", deviation)
        self._engine, self._perm = engine, perm
        return True

    def basis_ok(self) -> bool:
        """True once the rebuilt basis has passed the overlap check."""
        return self._prepare_engine()

    def coefficients(self, channel: int, index: int) -> np.ndarray:
        """MO coefficients of one orbital, in the engine's canonical AO order."""
        coeffs = self._orbitals["coefficients"]
        channel = min(channel, coeffs.shape[0] - 1)
        return coeffs[channel][:, index][self._perm]

    # -- generation ----------------------------------------------------------

    def _cube_key(self, row):
        return (self._rows[row], self.spin_points.value(), round(self.spin_margin.value(), 3))

    def show_selected(self):
        row = self.selected_orbital()
        if row is not None:
            self._request(row, "show")

    def save_selected(self):
        row = self.selected_orbital()
        if row is None or not self._prepare_engine():
            return
        method = (self._orbitals or {}).get("method", "tblite").replace("-", "")
        default = f"{method}_MO{self._labels[row]}.cube"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save cube file", default, "Gaussian cube (*.cube *.cub)")
        if path:
            self._request(row, "save", path)

    def _request(self, row, action, save_path=None):
        if self._worker is not None or not self._prepare_engine():
            return
        key = self._cube_key(row)
        cached = self._cubes.get(key)
        if cached and os.path.exists(cached):
            self._finish(cached, action, save_path, row)
            return
        CalcWorker = _mo_engine().CalcWorker

        if self._cube_dir is None:
            self._cube_dir = tempfile.mkdtemp(prefix="tblite_mo_")
        channel, index = self._rows[row]
        path = os.path.join(
            self._cube_dir, f"mo_{channel}_{index}_{key[1]}_{key[2]}.cube")
        data = self._orbitals
        mo_id = f"{index}_{'beta' if channel else 'alpha'}" if (
            data["coefficients"].shape[0] == 2) else index
        self._worker = CalcWorker(
            self._engine, mo_id, self.spin_points.value(), self.spin_margin.value(),
            data["numbers"], data["positions_angstrom"],
            self.coefficients(channel, index), path,
        )
        self._pending = (key, action, save_path, row)
        # Bound methods, not lambdas: PySide runs a lambda slot in the
        # emitting (worker) thread, a QObject's method in its own thread.
        self._worker.progress_sig.connect(self._on_progress)
        self._worker.finished_sig.connect(self._on_generated)
        self._worker.start()
        self._update_buttons()

    def _on_progress(self, pct: int):
        if self._pending is not None and self.sender() is self._worker:
            label = self._labels[self._pending[3]]
            self.lbl_status.setText(f"Evaluating orbital {label}… {pct}%")

    def _on_generated(self, ok: bool, message: str):
        # A cancelled worker still reports (queued) after cancel(); by then
        # a new one may be running, which must not be taken for finished.
        sender = self.sender()
        if sender in self._retired:
            self._retired.remove(sender)
            return
        if sender is not None and sender is not self._worker:
            return
        worker, self._worker = self._worker, None
        pending, self._pending = self._pending, None
        if worker is not None:
            worker.wait()
        self._update_buttons()
        if pending is None:
            return
        if not ok:
            self.lbl_status.setText(f"Orbital not generated: {message}")
            return
        key, action, save_path, row = pending
        self._cubes[key] = message
        self._finish(message, action, save_path, row)

    def _finish(self, cube, action, save_path, row):
        if action == "save":
            try:
                shutil.copyfile(cube, save_path)
            except OSError as exc:
                QMessageBox.warning(self, "Save cube", f"Could not save the cube file:\n{exc}")
                return
            self.lbl_status.setText(f"Saved {os.path.basename(save_path)}.")
            return
        if self._draw(cube):
            self._last_cube = cube
            self.lbl_status.setText(f"Showing orbital {self._labels[row]}.")
        self._update_buttons()

    # -- 3D view ---------------------------------------------------------------

    def _editor_problem(self) -> str | None:
        """Why the orbital does not belong to what the 3D view shows, or None."""
        mol = getattr(self.context, "current_mol", None)
        if mol is None or [a.GetAtomicNum() for a in mol.GetAtoms()] != self._orbitals["numbers"]:
            return ("The editor holds a different molecule now, so the orbital is "
                    "not drawn over it. Run the calculation again.")
        try:
            current = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
        except (RuntimeError, ValueError):
            return "The editor molecule has no 3D coordinates."
        run = np.asarray(self._orbitals["positions_angstrom"], dtype=float)
        if np.abs(current - run).max() > POSITION_TOLERANCE:
            return ("The structure in the editor has moved since the calculation, "
                    "so the orbital is not drawn over it. Run it again.")
        return None

    def _plotter(self):
        try:
            return getattr(self.context, "plotter", None)
        except Exception:  # noqa: BLE001 - host without a 3D view
            return None

    def _draw(self, cube) -> bool:
        plotter = self._plotter()
        if plotter is None:
            self.lbl_status.setText("No 3D view to draw the orbital in.")
            return False
        problem = self._editor_problem()
        if problem is not None:
            self.lbl_status.setText(problem)
            return False
        try:
            from .vis import CubeVisualizer
        except ImportError as exc:
            self.lbl_status.setText(f"Orbital plots need pyvista: {exc}")
            return False
        vis = self._vis
        if vis is None or vis.plotter is not plotter or cube != self._last_cube:
            # Parse a cube once: isovalue / colour / opacity changes only
            # re-contour the grid already in memory.
            vis = CubeVisualizer(types.SimpleNamespace(plotter=plotter))
            if not vis.load_file(cube):
                # The orbital shown before must not pass for this one, and the
                # next Show has to calculate the cube again.
                self.hide_surfaces()
                self._cubes = {k: c for k, c in self._cubes.items() if c != cube}
                self.lbl_status.setText(
                    "Could not read the cube file. Press Show to calculate it again.")
                return False
            self._vis = vis
        vis.show_iso(
            self.spin_iso.value(), color_p=self._colors["p"], color_n=self._colors["n"],
            opacity=self.spin_opacity.value(), name_prefix=ACTOR_PREFIX,
        )
        return True

    def _surfaces_present(self) -> bool:
        """False once the host's redraw (plotter.clear()) removed the lobes.

        The 3D view is rebuilt from scratch on edits, File > New, applied
        optimisation coordinates and every vibration animation frame.
        """
        actors = getattr(self._plotter(), "actors", None)
        if actors is None:
            return True  # cannot tell; assume they are still there
        names = (f"{ACTOR_PREFIX}_p", f"{ACTOR_PREFIX}_n")
        try:
            return any(name in actors for name in names)
        except TypeError:
            return True

    def _forget_surfaces(self):
        self._last_cube = None
        self._vis = None
        self._update_buttons()

    def _redraw(self):
        if not (self._last_cube and os.path.exists(self._last_cube)):
            return
        if not self._surfaces_present():
            # Do not bring an orbital back over a view that has moved on
            # (possibly to another molecule).
            self._forget_surfaces()
            self.lbl_status.setText(
                "The 3D view was redrawn, which removed the orbital. "
                "Press Show to draw it again.")
            return
        self._draw(self._last_cube)

    def hide_surfaces(self):
        """Remove the orbital isosurfaces from the 3D view."""
        if self._last_cube is None:
            return
        self._last_cube = None
        self._vis = None
        plotter = self._plotter()
        if plotter is not None:
            try:
                plotter.remove_actor(f"{ACTOR_PREFIX}_p")
                plotter.remove_actor(f"{ACTOR_PREFIX}_n")
                plotter.render()
            except Exception:  # noqa: BLE001 - view already gone
                logger.debug("Could not remove orbital actors", exc_info=True)
        self._update_buttons()

    # -- lifecycle -------------------------------------------------------------

    def cancel(self):
        """Stop a running evaluation and wait for its thread."""
        worker, self._worker = self._worker, None
        self._pending = None
        if worker is not None:
            worker.cancel()
            worker.wait()
            self._retired.append(worker)

    def _remove_cube_dir(self):
        if self._cube_dir:
            shutil.rmtree(self._cube_dir, ignore_errors=True)
            self._cube_dir = None

    def shutdown(self):
        """Dialog closing or app quitting: stop work, remove surfaces and cubes."""
        try:
            self.cancel()
            self.hide_surfaces()
        except RuntimeError:  # widget already deleted at application exit
            logger.debug("Orbital panel shutdown after deletion", exc_info=True)
        self._remove_cube_dir()
        app = QApplication.instance()
        if app is not None:
            try:
                app.aboutToQuit.disconnect(self.shutdown)
            except (RuntimeError, TypeError):
                pass
