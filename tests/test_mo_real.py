"""Molecular orbitals against real tblite (skipped where tblite is missing).

CI installs tblite, so these run on every push: they are what keeps the
rebuilt basis honest against the tblite release in use.

- the whole rebuilt overlap matrix equals tblite's, for all three
  methods and elements with s, p, d, shared-exponent 4sp/5sp and 6s
  shells, on geometries without symmetry;
- every p and d component's sign is checked on its own against a probe
  atom placed off every axis (a flipped component, the kind of sign
  convention difference ORCA output needs converting for, would show up
  here and nowhere in an energy);
- orbitals evaluated on a grid by the engine are orthonormal, so the
  coefficient order really matches the rebuilt functions;
- the dialog's Orbitals tab writes a cube of the selected orbital.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("tblite.interface")
pytest.importorskip("PySide6")

from tblite.interface import Calculator  # noqa: E402

from tblite_calculator import core, mo_basis  # noqa: E402
from tblite_calculator.mo_engine import BasisSetEngine  # noqa: E402

B = mo_basis.BOHR_PER_ANGSTROM
METHODS = ["GFN2-xTB", "GFN1-xTB", "IPEA1-xTB"]

MOLECULES = {
    "water": ([8, 1, 1], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]),
    "SF6": ([16, 9, 9, 9, 9, 9, 9], [[0, 0, 0], [1.6, 0, 0], [-1.6, 0, 0], [0, 1.6, 0],
                                     [0, -1.6, 0], [0, 0, 1.6], [0, 0, -1.6]]),
    "TiCl4": ([22, 17, 17, 17, 17], [[0, 0, 0], [1.25, 1.25, 1.25], [-1.25, -1.25, 1.25],
                                     [-1.25, 1.25, -1.25], [1.25, -1.25, -1.25]]),
    "CsI": ([55, 53], [[0, 0, 0], [3.3, 0.1, 0.2]]),
    "BaBr2Kr": ([56, 35, 35, 36], [[0, 0, 0], [2.9, 0, 0], [-2.9, 0.3, 0], [0, 3.5, 1]]),
    "FeCH3": ([26, 6, 1, 1, 1], [[0, 0, 0], [2.0, 0, 0], [2.4, 1.0, 0], [2.4, -0.5, 0.87],
                                 [2.4, -0.5, -0.87]]),
}


def _tblite(method, numbers, positions, **kw):
    calc = Calculator(method, np.array(numbers), np.asarray(positions, dtype=float) * B,
                      uhf=sum(numbers) % 2, **kw)
    calc.set("verbosity", 0)
    calc.set("save-integrals", 1)
    return calc.singlepoint()


def _rebuilt(method, numbers, positions):
    shells, perm = mo_basis.build_shells(method, numbers, positions)
    return BasisSetEngine(shells), perm


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name", sorted(MOLECULES))
def test_rebuilt_overlap_equals_tblite(method, name):
    numbers, positions = MOLECULES[name]
    # Break every symmetry, so no overlap vanishes by accident.
    rng = np.random.default_rng(len(name))
    positions = np.asarray(positions, dtype=float) + rng.normal(0, 0.05, (len(numbers), 3))
    res = _tblite(method, numbers, positions)
    engine, perm = _rebuilt(method, numbers, positions)
    S_tblite = np.asarray(res.get("overlap-matrix"))[np.ix_(perm, perm)]
    S_mine = mo_basis.overlap_matrix(engine.shells, range(len(engine.shells)))
    assert np.abs(S_mine - S_tblite).max() < 1e-8
    assert mo_basis.verify_against_overlap(
        engine, numbers, perm, res.get("overlap-matrix")) < 1e-8


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("z", [6, 8, 16, 17, 22, 26, 35, 53, 55, 56, 79])
def test_every_component_sign_matches_tblite(method, z):
    """Probe each p / d component of element z with an H 1s off every axis."""
    direction = np.array([1.0, 0.62, 0.37])
    positions = [[0.0, 0.0, 0.0], (direction / np.linalg.norm(direction) * 2.0).tolist()]
    res = _tblite(method, [z, 1], positions)
    engine, perm = _rebuilt(method, [z, 1], positions)
    S_tblite = np.asarray(res.get("overlap-matrix"))[np.ix_(perm, perm)]
    S_mine = mo_basis.overlap_matrix(engine.shells, range(len(engine.shells)))
    n_heavy = sum(len(sh["basis_data"]) for sh in engine.shells if sh["atom"] == 0)
    for k in range(n_heavy):
        probe_tb, probe_mine = S_tblite[k, n_heavy:], S_mine[k, n_heavy:]
        strongest = int(np.argmax(np.abs(probe_tb)))
        # Each component must overlap the probe clearly, or its sign is untested.
        assert abs(probe_tb[strongest]) > 1e-3, (z, k)
        assert np.sign(probe_mine[strongest]) == np.sign(probe_tb[strongest]), (z, k)
        assert probe_mine == pytest.approx(probe_tb, abs=1e-8)


def _grid(positions, spacing=0.2, margin=12.0):
    # Wide margin: IPEA1 adds diffuse s shells (exponents down to ~0.4 /
    # bohr) that its virtual orbitals spread into.
    coords = np.asarray(positions, dtype=float) * B
    axes = [np.arange(lo - margin, hi + margin, spacing)
            for lo, hi in zip(coords.min(axis=0), coords.max(axis=0))]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]), spacing ** 3


@pytest.mark.parametrize("method", METHODS)
def test_orbitals_on_a_grid_are_orthonormal(method):
    numbers, positions = MOLECULES["water"]
    result = core.run_singlepoint(numbers, positions, method=method)
    orbitals = result["orbitals"]
    engine, perm = _rebuilt(method, numbers, positions)
    points, dv = _grid(positions)
    occupied = [i for i, o in enumerate(result["orbital_occupations"]) if o > 0.5]
    picks = [occupied[0], occupied[-1], occupied[-1] + 1]  # O 2s-like, HOMO, LUMO
    values = [engine.evaluate_mo_on_grid(i, points, orbitals["coefficients"][0][:, i][perm])
              for i in picks]
    gram = np.array([[np.dot(a, b) * dv for b in values] for a in values])
    assert gram == pytest.approx(np.eye(len(picks)), abs=2e-2)


def test_spin_polarized_run_keeps_both_channels():
    positions = [[0, 0, 0], [1.08, 0, 0], [-0.54, 0.93, 0], [-0.54, -0.93, 0.05]]
    result = core.run_singlepoint([6, 1, 1, 1], positions, multiplicity=2,
                                  spin_polarization=1.0)
    coeffs = result["orbitals"]["coefficients"]
    assert coeffs.shape == (2, 7, 7)  # C: s + 3 p, 3 x H: s
    assert not np.allclose(coeffs[0], coeffs[1])


def test_orbitals_follow_the_editor_coordinates():
    """Cubes must line up with the molecule as drawn, not the recentred frame."""
    numbers, positions = MOLECULES["water"]
    shifted = (np.asarray(positions, dtype=float) + [5.0, -3.0, 2.0]).tolist()
    result = core.run_singlepoint(numbers, shifted)
    assert result["orbitals"]["positions_angstrom"] == shifted
    assert result["orbitals"]["method"] == "GFN2-xTB"


def test_orbital_tab_writes_the_selected_orbital_cube(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from tblite_calculator import mo_engine
    from tblite_calculator.orbitals import OrbitalPanel

    app = QApplication.instance() or QApplication([])
    numbers, positions = MOLECULES["water"]
    result = core.run_singlepoint(numbers, positions)

    class Context:
        plotter = None

    panel = OrbitalPanel(Context())
    panel.set_result(result)
    row = panel.selected_orbital()
    assert panel.table.item(row, 3).text() == "HOMO"
    assert panel.btn_show.isEnabled() and panel.btn_save.isEnabled()

    target = tmp_path / "homo.cube"
    panel.spin_points.setValue(20)
    panel._request(row, "save", str(target))
    worker = panel._worker
    assert worker is not None
    worker.wait(60000)
    app.processEvents()
    assert panel._worker is None
    assert target.exists()

    lines = target.read_text().splitlines()
    assert int(lines[2].split()[0]) == 3  # atoms
    assert [int(lines[k].split()[0]) for k in (3, 4, 5)] == [20, 20, 20]
    values = np.array(" ".join(lines[9:]).split(), dtype=float)
    assert values.size == 20 ** 3 and np.abs(values).max() > 0.05
    # Branded as this plugin, not the engine's generic "Result Analyzer".
    assert lines[0] == "Tblite Calculator Cube File: MO 4"  # HOMO: 8 valence electrons
    assert "Generated by MoleditPy Tblite Calculator v" in lines[1]
    assert mo_engine.ANALYZER_NAME == "Tblite Calculator"
    panel.shutdown()
    assert panel._cube_dir is None


class Plotter:
    """Records actors like pyvista's; clear() is the host's full redraw."""

    def __init__(self):
        self.actors = {}
        self.meshes = 0

    def add_mesh(self, mesh, name=None, **kw):
        self.meshes += 1
        self.actors[name] = (mesh.n_points, kw["color"])

    def remove_actor(self, name):
        self.actors.pop(name, None)

    def clear(self):
        self.actors.clear()

    def render(self):
        pass


def _editor_molecule(numbers, positions):
    from rdkit import Chem

    rw = Chem.RWMol()
    conf = Chem.Conformer(len(numbers))
    for i, (z, xyz) in enumerate(zip(numbers, positions)):
        rw.AddAtom(Chem.Atom(int(z)))
        conf.SetAtomPosition(i, [float(v) for v in xyz])
    rw.AddConformer(conf)
    return rw.GetMol()


def _shown_panel(points=30):
    """An OrbitalPanel showing water's HOMO in a recording plotter."""
    pytest.importorskip("pyvista")
    from PySide6.QtWidgets import QApplication

    from tblite_calculator.orbitals import OrbitalPanel

    app = QApplication.instance() or QApplication([])

    numbers, positions = MOLECULES["water"]

    class Context:
        plotter = Plotter()
        current_mol = _editor_molecule(numbers, positions)

    panel = OrbitalPanel(Context())
    panel.set_result(core.run_singlepoint(numbers, positions))
    panel.spin_points.setValue(points)
    panel.show_selected()
    panel._worker.wait(60000)
    app.processEvents()
    return panel, Context.plotter, app


def test_show_draws_both_lobes_and_hide_removes_them():
    from tblite_calculator.orbitals import ACTOR_PREFIX

    panel, plotter, _ = _shown_panel()
    actors = plotter.actors
    assert set(actors) == {f"{ACTOR_PREFIX}_p", f"{ACTOR_PREFIX}_n"}
    assert actors[f"{ACTOR_PREFIX}_p"][1] == "#ff0000"
    assert all(n > 0 for n, _ in actors.values())
    assert "Showing orbital" in panel.lbl_status.text()

    # A second Show of the same orbital reuses the cube: no new worker.
    panel.show_selected()
    assert panel._worker is None

    panel.hide_surfaces()
    assert actors == {}
    panel.shutdown()


def test_settings_changes_recontour_without_rereading_the_cube(monkeypatch):
    """Regression: every isovalue step re-parsed the cube in the GUI thread
    (4 s at 200 points per axis)."""
    from tblite_calculator import vis

    panel, plotter, _ = _shown_panel()
    loads = []
    original = vis.CubeVisualizer.load_file
    monkeypatch.setattr(vis.CubeVisualizer, "load_file",
                        lambda self, f: loads.append(f) or original(self, f))
    before = plotter.meshes
    panel.spin_iso.setValue(0.05)
    panel.spin_opacity.setValue(0.8)
    assert plotter.meshes > before  # redrawn
    assert loads == []  # from the grid already in memory
    panel.shutdown()


def test_unreadable_cube_clears_the_view_and_is_calculated_again():
    """Regression: the orbital shown before stayed, and the broken cube was
    taken from the cache at every Show."""
    panel, plotter, app = _shown_panel()
    cube = panel._last_cube
    panel.hide_surfaces()
    with open(cube, encoding="utf-8") as handle:
        good = handle.read()
    panel.show_selected()
    assert plotter.actors
    panel._last_cube = "another orbital"  # what is on screen is not this one
    with open(cube, "w", encoding="utf-8") as handle:
        handle.write(good.rstrip() + "-1.00000E-100\n")

    panel.show_selected()
    assert plotter.actors == {}
    assert "Could not read" in panel.lbl_status.text()
    assert not panel.btn_hide.isEnabled()

    panel.show_selected()
    assert panel._worker is not None
    panel._worker.wait(60000)
    app.processEvents()
    assert plotter.actors
    assert "Showing orbital" in panel.lbl_status.text()
    panel.shutdown()


def test_host_redraw_is_not_undone_by_a_settings_change():
    """Regression: plotter.clear() (an edit, File > New, a vibration frame)
    removed the lobes, and the next isovalue change brought them back."""
    panel, plotter, _ = _shown_panel()
    assert plotter.actors
    plotter.clear()
    panel.spin_iso.setValue(0.05)
    assert plotter.actors == {}
    assert not panel.btn_hide.isEnabled()
    assert "Press Show" in panel.lbl_status.text()
    panel.show_selected()  # the cached cube draws again on request
    assert plotter.actors
    panel.shutdown()


def test_cancelled_worker_is_not_taken_for_the_new_one():
    """A cancelled worker's queued finished signal must not end the next run."""
    panel, _, app = _shown_panel()
    panel.spin_points.setValue(60)  # not cached: needs a worker
    panel.show_selected()
    first = panel._worker
    panel.cancel()
    panel.spin_points.setValue(61)
    panel.show_selected()
    second = panel._worker
    assert second is not None and second is not first
    app.processEvents()  # delivers the cancelled worker's signal
    assert panel._worker is second
    second.wait(60000)
    app.processEvents()
    assert panel._worker is None and panel._retired == []
    assert "Showing orbital" in panel.lbl_status.text()
    panel.shutdown()


def test_application_quit_stops_the_worker_and_removes_cubes():
    """Regression: the host never closes plugin dialogs on exit, so a
    running worker thread was destroyed mid-run and the cubes leaked."""
    from PySide6.QtWidgets import QApplication

    panel, _, _ = _shown_panel()
    cube_dir = panel._cube_dir
    assert cube_dir and os.path.isdir(cube_dir)
    panel.spin_points.setValue(80)
    panel.show_selected()
    assert panel._worker is not None
    QApplication.instance().aboutToQuit.emit()
    assert panel._worker is None
    assert not os.path.exists(cube_dir)


def test_save_checks_the_basis_before_asking_for_a_file(monkeypatch):
    from tblite_calculator import orbitals

    asked = []
    monkeypatch.setattr(orbitals.QFileDialog, "getSaveFileName",
                        lambda *a, **k: asked.append(a) or ("", ""))
    numbers, positions = MOLECULES["water"]
    result = core.run_singlepoint(numbers, positions)
    result["orbitals"]["overlap"] = result["orbitals"]["overlap"] * 0.5

    class Context:
        plotter = None

    panel = orbitals.OrbitalPanel(Context())
    panel.set_result(result)
    panel.save_selected()
    assert asked == []
    assert "cannot be plotted" in panel.lbl_status.text()
    assert not panel.btn_save.isEnabled()
    panel.shutdown()
