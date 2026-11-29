"""Tblite Calculator plugin for MoleditPy.

Single-point calculations with the GFN-xTB Hamiltonians through the
tblite library: GFN2-xTB / GFN1-xTB / IPEA1-xTB energies, forces,
Mulliken charges, dipole and quadrupole moments, orbital energies,
Wiberg bond orders, ALPB / GBSA implicit solvation, electric fields,
spin polarisation, and vertical IP / EA (IPEA1-xTB).

Geometry optimisation with the same engine lives in the separate
xTB Optimizer plugin; this plugin never moves the atoms.
"""

from __future__ import annotations

import logging

from PySide6.QtWidgets import QMessageBox

from .gui import TbliteCalculatorDialog

PLUGIN_NAME = "Tblite Calculator"
PLUGIN_VERSION = "0.1.2"
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"
PLUGIN_SUPPORTED_PYTHON_VERSION = ">=3.9, <3.15"
PLUGIN_LICENSE = "LGPL-3.0-or-later"
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = (
    "Single-point GFN-xTB calculations via the tblite package: GFN2-xTB, "
    "GFN1-xTB and IPEA1-xTB energies, forces, Mulliken charges, dipole, "
    "orbital energies and Wiberg bond orders, with ALPB / GBSA solvation "
    "and vertical IP / EA. On Windows, install tblite from conda-forge "
    "(mamba install -c conda-forge tblite-python) -- PyPI ships no "
    "Windows wheels."
)
PLUGIN_TAGS = ["Analysis"]
PLUGIN_DEPENDENCIES = ["tblite"]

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


def initialize(context):
    """Register the plugin in the Extensions menu."""
    global _launch_fn
    _launch_fn = lambda: run_plugin(context)  # noqa: E731
    context.add_menu_action("Extensions/Tblite Calculator...", _launch_fn)


def run(mw):
    """Legacy entry point (Plugins menu auto-registration)."""
    if hasattr(mw, "host"):
        mw = mw.host
    if _launch_fn:
        _launch_fn()
