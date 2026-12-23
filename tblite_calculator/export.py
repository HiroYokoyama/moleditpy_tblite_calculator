"""Results written to disk: a text report, an orbital CSV and a Molden file.

tblite runs inside MoleditPy and writes nothing by itself, so this is
the plugin's only record of a run. Qt-free; the dialog collects the
pieces and calls :func:`write_results`.

The Molden file carries the rebuilt basis (:mod:`.mo_basis`) and the
MO coefficients, so other programs (Molden Analyzer, Jmol, Avogadro,
Multiwfn, PySCF) can draw the orbitals. tblite's own ``Result.save``
format is an npz file only tblite reads, so it is not offered.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os

import numpy as np

from . import core, mo_basis

BOHR_PER_ANGSTROM = core.BOHR_PER_ANGSTROM
SHELL_LETTERS = "spdfg"


# --- orbital rows -------------------------------------------------------

def orbital_table(result: dict):
    """(spin, index 1-based, energy eV, occupation, marker) per orbital."""
    from .orbitals import orbital_rows  # Qt import, only when needed

    spins = result.get("orbital_spins") or [None] * len(result["orbital_energies_ev"])
    out = []
    for (_label, energy, occ, marker, (_, index)), spin in zip(orbital_rows(result), spins):
        out.append((spin or "", index + 1, float(energy), float(occ),
                    marker.replace(" α", "").replace(" β", "")))
    return out


def orbitals_csv(result: dict) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    spin_polarized = bool(result.get("orbital_spins"))
    header = (["spin"] if spin_polarized else []) + [
        "orbital", "energy_eV", "energy_Eh", "occupation", "label"]
    writer.writerow(header)
    for spin, index, energy, occ, marker in orbital_table(result):
        row = [index, f"{energy:.6f}", f"{energy / core.HARTREE_TO_EV:.8f}",
               f"{occ:.6f}", marker]
        writer.writerow(([spin] if spin_polarized else []) + row)
    return buf.getvalue()


# --- text report --------------------------------------------------------

def _section(title: str) -> list[str]:
    return ["", title, "-" * len(title)]


def text_report(result: dict, *, symbols, positions, summary_text: str,
                settings: dict | None = None, plugin_version: str = "",
                tblite_version: str = "") -> str:
    """A plain-text record of everything the dialog shows for one run."""
    lines = [f"Tblite Calculator {plugin_version} -- {result.get('mode', '')}".rstrip(" -")]
    if tblite_version:
        lines.append(f"tblite {tblite_version}")

    if settings:
        lines += _section("Settings")
        keys = ("method", "charge", "multiplicity", "solvation", "electric_field",
                "spin_polarization", "accuracy", "electronic_temperature",
                "max_iterations", "optimizer", "fmax", "max_steps")
        for key in keys:
            if key in settings:
                lines.append(f"{key:24s}{settings[key]}")

    lines += _section("Summary")
    lines += summary_text.splitlines()

    if "charges" in result:
        lines += _section("Atoms (Mulliken charge, atom energy, force)")
        lines.append(f"{'#':>4} {'El':<3}{'charge (e)':>12}{'E_atom (eV)':>14}"
                     f"{'Fx':>11}{'Fy':>11}{'Fz':>11}  (eV/A)")
        forces = result.get("forces_ev_per_angstrom") or [[0.0] * 3] * len(result["charges"])
        for i, (q, e, f) in enumerate(zip(result["charges"], result["atom_energies_ev"], forces)):
            sym = symbols[i] if i < len(symbols) else "?"
            lines.append(f"{i + 1:>4} {sym:<3}{q:>+12.5f}{e:>14.5f}"
                         f"{f[0]:>+11.5f}{f[1]:>+11.5f}{f[2]:>+11.5f}")

    if result.get("orbital_energies_ev"):
        lines += _section("Orbitals")
        lines.append(f"{'spin':<6}{'#':>5}{'E (eV)':>13}{'E (Eh)':>14}{'occ':>8}")
        for spin, index, energy, occ, marker in orbital_table(result):
            lines.append(f"{spin:<6}{index:>5}{energy:>13.5f}"
                         f"{energy / core.HARTREE_TO_EV:>14.7f}{occ:>8.4f}  {marker}".rstrip())

    if result.get("bond_orders"):
        lines += _section("Wiberg bond orders (>= 0.05)")
        for i, j, order in result["bond_orders"]:
            si = symbols[i] if i < len(symbols) else "?"
            sj = symbols[j] if j < len(symbols) else "?"
            lines.append(f"{si}{i + 1:<5}{sj}{j + 1:<5}{order:>8.3f}")

    if result.get("energies_ev"):
        lines += _section("Optimization steps")
        lines.append(f"{'step':>5}{'E (eV)':>18}")
        for step, energy in enumerate(result["energies_ev"]):
            lines.append(f"{step:>5}{energy:>18.6f}")

    if result.get("frequencies_cm1"):
        lines += _section("Vibrational frequencies (negative = imaginary)")
        lines.append(f"{'mode':>5}{'cm-1':>12}{'IR (km/mol)':>14}")
        ir = result.get("ir_intensities_km_mol") or [None] * len(result["frequencies_cm1"])
        for k, (freq, inten) in enumerate(zip(result["frequencies_cm1"], ir)):
            tail = f"{inten:>14.3f}" if inten is not None else ""
            lines.append(f"{k + 1:>5}{freq:>12.2f}{tail}")

    if positions is not None and len(positions):
        lines += _section("Geometry (Angstrom)")
        lines.append(str(len(positions)))
        lines.append(f"{result.get('method', '')} E = {result.get('energy_hartree', 0.0):.10f} Eh")
        for i, (x, y, z) in enumerate(positions):
            sym = symbols[i] if i < len(symbols) else "X"
            lines.append(f"{sym:<3}{x:>15.8f}{y:>15.8f}{z:>15.8f}")
    return "\n".join(lines) + "\n"


# --- Molden -------------------------------------------------------------

def _shell_norm(exps, coeffs, l: int) -> float:
    """sqrt(<phi|phi>) of a contraction over normalized primitives."""
    a = np.asarray(exps, dtype=float)
    c = np.asarray(coeffs, dtype=float)
    s = (2.0 * np.sqrt(np.outer(a, a)) / (a[:, None] + a[None, :])) ** (l + 1.5)
    return math.sqrt(float(c @ s @ c))


def molden_text(result: dict, symbols) -> str:
    """Molden file of the run's orbitals (spherical d, [5D]).

    tblite's STO-nG contractions are normalised only to about 1e-3, and
    Molden readers differ in whether they renormalise contracted
    functions. Each shell is therefore written normalised and its MO
    coefficients scaled to match, which represents the same orbitals
    either way. Component order is Molden's: p x, y, z; d 0, +1, -1, +2, -2
    -- the engine's canonical order, so only tblite's order is undone.
    """
    data = result.get("orbitals")
    if data is None:
        raise ValueError("This run has no orbital coefficients.")
    numbers = data["numbers"]
    positions = data["positions_angstrom"]
    shells, perm = mo_basis.build_shells(data["method"], numbers, positions)

    scale = []  # per canonical AO: multiply the MO coefficient
    lines = ["[Molden Format]", "[Title]",
             f"Tblite Calculator {data['method']}", "[Atoms] Angs"]
    for i, (z, (x, y, zc)) in enumerate(zip(numbers, positions)):
        sym = symbols[i] if i < len(symbols) else str(z)
        lines.append(f"{sym:<3}{i + 1:>5}{int(z):>4}{x:>18.10f}{y:>18.10f}{zc:>18.10f}")
    lines.append("[GTO]")
    by_atom: dict[int, list] = {}
    for sh in shells:
        by_atom.setdefault(sh["atom"], []).append(sh)
    for atom in range(len(numbers)):
        lines.append(f"{atom + 1:>4} 0")
        for sh in by_atom.get(atom, []):
            l = sh["type"]
            norm = _shell_norm(sh["exps"], sh["coeffs"], l)
            coeffs = np.asarray(sh["coeffs"]) / norm
            scale.extend([norm] * (2 * l + 1))
            lines.append(f" {SHELL_LETTERS[l]}{len(sh['exps']):>5} 1.00")
            for a, c in zip(sh["exps"], coeffs):
                lines.append(f"{a:>22.12E}{c:>22.12E}")
        lines.append("")
    lines += ["[5D]", "[MO]"]

    coeffs = np.asarray(data["coefficients"], dtype=float)
    scale = np.asarray(scale)
    energies = np.asarray(result["orbital_energies_ev"], dtype=float) / core.HARTREE_TO_EV
    occupations = np.asarray(result["orbital_occupations"], dtype=float)
    n_channels, nao, nmo = coeffs.shape
    energies = energies.reshape(n_channels, nmo)
    occupations = occupations.reshape(n_channels, nmo)
    for channel in range(n_channels):
        spin = "Beta" if channel == 1 else "Alpha"
        for k in range(nmo):
            vec = coeffs[channel][:, k][perm] * scale
            lines += [" Sym= a", f" Ene= {energies[channel, k]:.10f}",
                      f" Spin= {spin}", f" Occup= {occupations[channel, k]:.6f}"]
            lines += [f"{i + 1:>5}{c:>22.12E}" for i, c in enumerate(vec)]
    return "\n".join(lines) + "\n"


# --- the whole run as JSON (Load results) --------------------------------

RESULT_FORMAT = "tblite_calculator_results"
RESULT_EXTENSION = ".pmetbl"  # JSON inside; MoleditPy opens it with this plugin
RESULT_FORMAT_VERSION = 1


def _plain(value):
    """numpy values to JSON types."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def result_json(result: dict, *, symbols, positions, settings=None,
                plugin_version: str = "", tblite_version: str = "",
                molblock: str = "") -> str:
    """Everything Load results needs to show the run again.

    ``molblock`` is the calculated molecule (bonds included) at the final
    geometry, so opening the file can put it back into the editor.
    """
    doc = {
        "format": RESULT_FORMAT,
        "format_version": RESULT_FORMAT_VERSION,
        "plugin_version": plugin_version,
        "tblite_version": tblite_version,
        "symbols": list(symbols),
        "positions_angstrom": _plain(positions),
        "settings": _plain(settings or {}),
        "molblock": molblock,
        "result": _plain(result),
    }
    return json.dumps(doc, indent=1)


def load_result_json(path: str) -> dict:
    """Read a file written by :func:`result_json`; arrays come back as numpy."""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict) or doc.get("format") != RESULT_FORMAT:
        raise ValueError("This is not a Tblite Calculator results file.")
    if int(doc.get("format_version", 0)) > RESULT_FORMAT_VERSION:
        raise ValueError("This results file is from a newer Tblite Calculator.")
    result = doc["result"]
    for key in ("energy_hartree", "energy_ev", "method", "mode"):
        if key not in result:
            raise ValueError(f"The results file has no {key!r}.")
    orbitals = result.get("orbitals")
    if orbitals:
        orbitals["coefficients"] = np.asarray(orbitals["coefficients"], dtype=float)
        orbitals["overlap"] = np.asarray(orbitals["overlap"], dtype=float)
        orbitals["numbers"] = [int(z) for z in orbitals["numbers"]]
    if result.get("bond_orders"):
        result["bond_orders"] = [(int(i), int(j), float(o)) for i, j, o in result["bond_orders"]]
    if result.get("solvation"):
        result["solvation"] = tuple(result["solvation"])
    return doc


def molecule_from_doc(doc: dict):
    """The saved molecule as an RDKit Mol with 3D coordinates, or None."""
    from rdkit import Chem

    block = doc.get("molblock")
    if block:
        # A molecule from an unchecked XYZ must come back unchecked, or RDKit
        # adds hydrogens to its distance-based single bonds.
        unchecked = bool((doc.get("settings") or {}).get("unchecked_xyz"))
        mol = Chem.MolFromMolBlock(block, removeHs=False, sanitize=not unchecked)
        if mol is not None:
            if unchecked:
                mol.SetIntProp("_xyz_skip_checks", 1)
            return mol
    symbols = doc.get("symbols") or []
    positions = doc["result"].get("positions") or doc.get("positions_angstrom")
    if not symbols or positions is None or len(positions) != len(symbols):
        return None
    from rdkit.Chem import rdDetermineBonds

    rw = Chem.RWMol()
    for sym in symbols:
        rw.AddAtom(Chem.Atom(sym))
    conf = Chem.Conformer(len(symbols))
    for i, (x, y, z) in enumerate(positions):
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))
    rw.AddConformer(conf, assignId=True)
    mol = rw.GetMol()
    try:
        rdDetermineBonds.DetermineConnectivity(mol)
    except (ValueError, RuntimeError):
        pass  # atoms only
    mol.SetIntProp("_xyz_skip_checks", 1)  # distance bonds, as from an XYZ file
    return mol


def same_bonds(mol, doc: dict) -> bool:
    """False when ``mol`` joins other atom pairs than the saved molecule.

    True as well when the file holds no bonds to compare with.
    """
    if not doc.get("molblock"):
        return True
    from rdkit import Chem

    saved = Chem.MolFromMolBlock(doc["molblock"], removeHs=False, sanitize=False)
    if saved is None:
        return True

    def pairs(m):
        return {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in m.GetBonds()}

    return pairs(mol) == pairs(saved)


# --- all files at once --------------------------------------------------

def write_results(base_path: str, result: dict, *, symbols, positions,
                  summary_text: str, settings=None, plugin_version="",
                  tblite_version="", molden: bool = True,
                  molblock: str = "", parts=("pmetbl", "logs"),
                  confirm=None) -> list[str]:
    """Write the run's files under ``base_path``; return the paths written.

    ``parts`` picks what: "pmetbl" is <base>.pmetbl, the run as JSON that
    Load results and MoleditPy's File > Open read; "logs" are <base>.txt
    (report), <base>_orbitals.csv and <base>.molden.

    ``molden=False`` skips the Molden file (no orbitals, or a basis that
    failed the overlap check).  ``confirm(paths)`` is asked before files
    other than ``base_path`` itself are replaced; nothing is written when it
    returns False.
    """
    root, ext = os.path.splitext(base_path)
    if ext.lower() not in (".txt", ".molden", ".csv", RESULT_EXTENSION):
        root = base_path
    report = text_report(result, symbols=symbols, positions=positions,
                         summary_text=summary_text, settings=settings,
                         plugin_version=plugin_version, tblite_version=tblite_version)
    outputs = []
    if "logs" in parts:
        outputs.append((root + ".txt", report))
    if "pmetbl" in parts:
        outputs.append((root + RESULT_EXTENSION,
                        result_json(result, symbols=symbols, positions=positions,
                                    settings=settings, plugin_version=plugin_version,
                                    tblite_version=tblite_version, molblock=molblock)))
    if "logs" in parts and result.get("orbital_energies_ev"):
        outputs.append((root + "_orbitals.csv", orbitals_csv(result)))
    if "logs" in parts and molden and result.get("orbitals") is not None:
        outputs.append((root + ".molden", molden_text(result, symbols)))
    # The save dialog has only asked about the path chosen in it.
    chosen = os.path.normcase(os.path.abspath(base_path))
    existing = [path for path, _ in outputs if os.path.exists(path)
                and os.path.normcase(os.path.abspath(path)) != chosen]
    if existing and confirm is not None and not confirm(existing):
        return []
    written = []
    for path, text in outputs:
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        written.append(path)
    return written
