"""Background worker for the Tblite Calculator plugin."""

from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

from . import core

logger = logging.getLogger(__name__)


class TbliteWorker(QThread):
    """Runs one calculation (single point or IP/EA) off the UI thread.

    Signals
    -------
    result_ready(dict)
        The summarised result dictionary from :mod:`.core`.
    failed(str)
        A human-readable error message.
    """

    result_ready = Signal(dict)
    failed = Signal(str)

    def __init__(self, numbers, positions, settings: dict, parent=None):
        super().__init__(parent)
        self._numbers = numbers
        self._positions = positions  # Angstrom
        self._settings = settings

    def run(self):
        try:
            settings = self._settings
            common = dict(
                charge=settings["charge"],
                multiplicity=settings["multiplicity"],
                solvation=settings["solvation"],
                accuracy=settings["accuracy"],
                electronic_temperature=settings["electronic_temperature"],
                max_iterations=settings["max_iterations"],
            )
            if settings["mode"] == "ip_ea":
                result = core.run_ip_ea(
                    self._numbers, self._positions, **common
                )
            else:
                result = core.run_singlepoint(
                    self._numbers, self._positions,
                    method=settings["method"],
                    electric_field=settings["electric_field"],
                    spin_polarization=settings["spin_polarization"],
                    **common,
                )
            self.result_ready.emit(result)
        except ImportError as exc:
            self.failed.emit(
                f"Missing dependency: {exc}\n"
                "Install tblite:\n"
                "  mamba install -c conda-forge tblite-python\n"
                "  (or: pip install tblite -- Linux / macOS only)"
            )
        except Exception as exc:  # noqa: BLE001 - report, never crash the UI
            logger.exception("TbliteWorker: calculation failed")
            self.failed.emit(str(exc))
