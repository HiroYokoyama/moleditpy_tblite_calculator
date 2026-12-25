"""Tblite Calculator plugin for MoleditPy.

GFN-xTB calculations through the tblite library: GFN2-xTB / GFN1-xTB /
IPEA1-xTB energies, forces, Mulliken charges, dipole and quadrupole
moments, orbital energies, Wiberg bond orders, molecular orbital plots,
ALPB / GBSA implicit solvation, electric fields, spin polarisation, and
vertical IP / EA (IPEA1-xTB).

With ASE installed it also optimises the geometry (LBFGS / BFGS / FIRE,
coordinates written back with an undo step) and computes harmonic
frequencies with ZPE and IR intensities, shown as an animation in the
3D view and as a spectrum.
"""

from __future__ import annotations

import logging

import os

from PySide6.QtWidgets import QMessageBox

from .gui import TbliteCalculatorDialog

PLUGIN_NAME = "Tblite Calculator"
PLUGIN_VERSION = "0.5.4"
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"
PLUGIN_SUPPORTED_PYTHON_VERSION = ">=3.9, <3.15"
PLUGIN_LICENSE = "LGPL-3.0-or-later"
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = (
    "GFN-xTB calculations via the tblite package: GFN2-xTB, GFN1-xTB and "
    "IPEA1-xTB energies, forces, Mulliken charges, dipole, orbital energies "
    "and Wiberg bond orders, molecular orbital plots (isosurfaces and cube "
    "files), with ALPB / GBSA solvation and vertical IP / EA, "
    "results saved as a text report, orbital CSV, Molden file and a "
    ".pmetbl file that reopens the run, plots as PNG/SVG/CSV, mode GIFs, "
    "plus geometry optimisation and vibrational frequencies (IR spectrum, "
    "mode animation) when ASE is installed. On Windows, install tblite "
    "from conda-forge (mamba install -c conda-forge tblite-python) -- "
    "PyPI ships no Windows wheels."
)
PLUGIN_TAGS = ["Analysis"]
PLUGIN_DEPENDENCIES = ["tblite"]
PLUGIN_OPTIONAL_DEPENDENCIES = ["ase"]

logger = logging.getLogger(__name__)

_launch_fn = None


def run_plugin(context):
    """Open (or raise) the Tblite Calculator dialog."""
    mw = context.get_main_window()

    if not context.current_mol:
        QMessageBox.warning(mw, PLUGIN_NAME, "No molecule loaded.")
        return

    win = context.get_window("main_panel")
    if win:
        win.show()
        win.raise_()
        win.activateWindow()
        return

    dialog = TbliteCalculatorDialog(context, parent=mw)
    context.register_window("main_panel", dialog)
    dialog.show()


def open_results_file(context, path):
    """Open a .pmetbl file: its molecule into the editor, its run in the dialog.

    False when the user kept the open document (unsaved changes, Cancel).
    """
    from . import export

    mw = context.get_main_window()
    try:
        doc = export.load_result_json(path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        QMessageBox.warning(mw, PLUGIN_NAME, f"Could not open {path}:\n{exc}")
        return True  # ours, but broken: no other loader should try it
    dialog = context.get_window("main_panel")
    is_new = not dialog
    if is_new:
        dialog = TbliteCalculatorDialog(context, parent=mw)
        context.register_window("main_panel", dialog)
    elif dialog._worker is not None and dialog._worker.isRunning():
        QMessageBox.information(mw, PLUGIN_NAME,
                                "A calculation is running; open the file when it finishes.")
        return True
    dialog.show()
    dialog.raise_()
    if dialog._show_loaded(doc, os.path.basename(path), open_molecule=True):
        return True
    if is_new:
        dialog.done(0)
    return False


def _drop(context, path):
    from .export import RESULT_EXTENSION

    if not str(path).lower().endswith(RESULT_EXTENSION):
        return False
    open_results_file(context, path)
    return True  # ours, also when the user cancelled


def initialize(context):
    """Register the menu entry and the .pmetbl opener / drop handler."""
    global _launch_fn
    from .export import RESULT_EXTENSION

    _launch_fn = lambda: run_plugin(context)  # noqa: E731
    context.add_menu_action("Extensions/Tblite Calculator...", _launch_fn)
    if hasattr(context, "register_file_opener"):
        context.register_file_opener(
            RESULT_EXTENSION, lambda path: open_results_file(context, path))
    if hasattr(context, "register_drop_handler"):
        context.register_drop_handler(lambda path: _drop(context, path), priority=10)


def run(mw):
    """Legacy entry point (Plugins menu auto-registration)."""
    if hasattr(mw, "host"):
        mw = mw.host
    if _launch_fn:
        _launch_fn()
