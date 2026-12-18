"""Background worker for the Tblite Calculator plugin."""

from __future__ import annotations

import logging

from PySide6.QtCore import QThread, Signal

from . import core

logger = logging.getLogger(__name__)


MODES = ("singlepoint", "ip_ea", "optimization", "frequencies", "opt_freq")


class TbliteWorker(QThread):
    """Runs one calculation off the UI thread.

    Signals
    -------
    step_update(int, float, float)
        Optimisation step, energy (eV), largest force (eV/A).
    result_ready(dict)
        The summarised result dictionary from :mod:`.core` / :mod:`.geometry`.
    failed(str)
        A human-readable error message ("Cancelled by user." on Cancel).
    """

    step_update = Signal(int, float, float)
    result_ready = Signal(dict)
    failed = Signal(str)

    def __init__(self, numbers, positions, settings: dict, parent=None):
        super().__init__(parent)
        self._numbers = numbers
        self._positions = positions  # Angstrom
        self._settings = settings
        self._cancelled = False

    def cancel(self):
        """Stop at the next optimisation step or Hessian displacement.

        A single tblite SCF cannot be interrupted, so a single point (or
        IP/EA) always runs to the end.
        """
        self._cancelled = True

    def _should_stop(self) -> bool:
        return self._cancelled

    def run(self):
        try:
            settings = self._settings
            mode = settings["mode"]
            if mode not in MODES:
                raise ValueError(f"Unknown mode: {mode!r}")
            common = dict(
                charge=settings["charge"],
                multiplicity=settings["multiplicity"],
                solvation=settings["solvation"],
                accuracy=settings["accuracy"],
                electronic_temperature=settings["electronic_temperature"],
                max_iterations=settings["max_iterations"],
            )
            if mode == "ip_ea":
                result = core.run_ip_ea(
                    self._numbers, self._positions, **common
                )
            else:
                common.update(
                    method=settings["method"],
                    electric_field=settings["electric_field"],
                    spin_polarization=settings["spin_polarization"],
                )
                if mode == "singlepoint":
                    result = core.run_singlepoint(
                        self._numbers, self._positions, **common
                    )
                else:
                    result = self._run_geometry(mode, common)
            self.result_ready.emit(result)
        except ImportError as exc:
            name = getattr(exc, "name", None) or ""
            if name.split(".")[0] == "ase" or "No module named 'ase" in str(exc):
                hint = ("Optimization and frequencies need ASE:\n"
                        "  pip install ase   (or: mamba install -c conda-forge ase)")
            else:
                hint = ("Install tblite:\n"
                        "  mamba install -c conda-forge tblite-python\n"
                        "  (or: pip install tblite -- Linux / macOS only)")
            self.failed.emit(f"Missing dependency: {exc}\n{hint}")
        except Exception as exc:  # noqa: BLE001 - report, never crash the UI
            if type(exc).__name__ == "CalculationCancelled":
                self.failed.emit("Cancelled by user.")
                return
            logger.exception("TbliteWorker: calculation failed")
            self.failed.emit(str(exc))

    def _run_geometry(self, mode: str, common: dict) -> dict:
        from . import geometry  # imports ASE

        settings = self._settings
        positions = self._positions
        result = None
        if mode in ("optimization", "opt_freq"):
            result = geometry.run_optimization(
                self._numbers, positions, common,
                fmax=settings["fmax"], max_steps=settings["max_steps"],
                optimizer=settings["optimizer"],
                on_step=self.step_update.emit, should_stop=self._should_stop,
            )
            positions = result["positions"]
        if mode in ("frequencies", "opt_freq"):
            if self._cancelled:
                raise geometry.CalculationCancelled("Cancelled by user.")
            freq = geometry.run_frequencies(
                self._numbers, positions, common, should_stop=self._should_stop,
            )
            if result is not None:
                freq.update({k: result[k] for k in (
                    "converged", "steps", "energies_ev", "fmaxes", "optimizer",
                    "fmax_threshold")})
            result = freq
        result["mode"] = mode
        return result
