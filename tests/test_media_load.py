"""Save plot / Save GIF / Load results, on the fake tblite."""

import json
import os
import time
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget
from rdkit import Chem
from rdkit.Chem import AllChem

import fake_tblite
import tblite_calculator.gui as gui_mod
from tblite_calculator import core, export, media
from tblite_calculator.gui import TbliteCalculatorDialog

pytest.importorskip("ase")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    fake_tblite.CALLS.clear()
    monkeypatch.setattr(core, "_make_calculator", fake_tblite.make_fake)


@pytest.fixture()
def boxes(monkeypatch):
    calls = []
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(gui_mod.QMessageBox, name,
                            staticmethod(lambda *a, **k: calls.append(a[2])))
    return calls


class Plotter:
    """Screenshots record where the atoms were when they were taken."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.shots = []
        self.actors = {}

    def render(self):
        pass

    def screenshot(self, transparent_background=False, return_img=False):
        pos = self.ctx.drawn
        self.shots.append(pos.copy())
        img = np.zeros((24, 32, 4 if transparent_background else 3), dtype=np.uint8)
        img[..., 0] = int(abs(pos[1, 1]) * 100) % 255
        if transparent_background:
            img[:12, :, 3] = 255
        return img

    def add_arrows(self, *a, **k):
        self.actors[k.get("name")] = a

    def remove_actor(self, name):
        self.actors.pop(name, None)


class Context:
    def __init__(self, mol):
        self.current_mol = mol
        self._windows = {}
        self.plotter = Plotter(self)
        self.drawn = None
        self.window = None
        self.calls = []

    def get_main_window(self):
        return self.window

    def enter_3d_viewer_mode(self):
        self.calls.append("viewer")

    def reset_3d_camera(self):
        pass

    def get_window(self, name):
        return self._windows.get(name)

    def register_window(self, name, window):
        self._windows[name] = window

    def show_status_message(self, *a):
        pass

    def push_undo_checkpoint(self):
        self.calls.append("undo")

    def refresh_3d_view(self):
        self.draw_molecule_3d(self.current_mol)

    def draw_molecule_3d(self, mol):
        self.drawn = mol.GetConformer().GetPositions().copy()


class HostWindow(QWidget):
    """The parts of the main window that opening a document uses."""

    def __init__(self, ctx, may_replace):
        super().__init__()
        self.is_xyz_derived = None
        self.state_manager = types.SimpleNamespace(
            check_unsaved_changes=lambda: ctx.calls.append("ask") or may_replace)
        self.edit_actions_manager = types.SimpleNamespace(
            clear_all=lambda skip_check=False: ctx.calls.append("clear"))


def _water(seed=42):
    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    return mol


def _opt_freq(app, mol):
    ctx = Context(mol)
    dialog = TbliteCalculatorDialog(ctx)
    dialog.combo_mode.setCurrentIndex(dialog.combo_mode.findData("opt_freq"))
    dialog.spin_fmax.setValue(0.001)
    dialog._on_run()
    end = time.time() + 60
    while dialog._worker is not None and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    assert dialog._worker is None
    return dialog, ctx


def test_optimization_records_fmax_per_step(app, boxes):
    dialog, _ = _opt_freq(app, _water())
    result = dialog._result
    assert len(result["fmaxes"]) == len(result["energies_ev"]) > 1
    assert result["fmaxes"][-1] <= 0.001
    dialog.done(0)


def test_save_plot_png_svg_csv(app, boxes, tmp_path, monkeypatch):
    dialog, _ = _opt_freq(app, _water())
    dialog.resize(1100, 700)
    dialog.show()
    app.processEvents()
    for tab, name in ((dialog.opt_tab, "opt"), (dialog.vibrations, "ir")):
        dialog.tabs.setCurrentWidget(tab)
        assert dialog.btn_save_plot.isEnabled()
        for ext in ("png", "svg", "csv"):
            target = tmp_path / f"{name}.{ext}"
            monkeypatch.setattr(gui_mod.QFileDialog, "getSaveFileName",
                                lambda *a, t=target, **k: (str(t), ""))
            dialog.save_plot()
            assert target.stat().st_size > 60, target
    assert not boxes
    assert (tmp_path / "opt.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert b"<svg" in (tmp_path / "ir.svg").read_bytes()[:400]
    opt_rows = (tmp_path / "opt.csv").read_text().splitlines()
    assert opt_rows[0] == "step,energy_eV,energy_rel_kcal_mol,fmax_eV_per_A"
    assert len(opt_rows) - 1 == len(dialog._result["energies_ev"])
    ir_rows = (tmp_path / "ir.csv").read_text().splitlines()
    assert ir_rows[0] == "mode,wavenumber_cm-1,ir_km_mol" and len(ir_rows) == 4
    dialog.tabs.setCurrentWidget(dialog.tbl_charges)
    assert not dialog.btn_save_plot.isEnabled() and not dialog.btn_save_gif.isEnabled()
    dialog.done(0)


@pytest.mark.parametrize("transparent", [True, False])
@pytest.mark.parametrize("high_quality", [True, False])
def test_save_gif_one_cycle_and_atoms_put_back(app, boxes, tmp_path, monkeypatch,
                                               transparent, high_quality):
    from PIL import Image

    mol = _water()
    dialog, ctx = _opt_freq(app, mol)
    panel = dialog.vibrations
    panel.select_mode(1)
    assert dialog.btn_save_gif.isEnabled()
    before = mol.GetConformer().GetPositions().copy()

    monkeypatch.setattr(media.GifOptionsDialog, "exec",
                        lambda self: gui_mod.QDialog.DialogCode.Accepted)
    monkeypatch.setattr(media.GifOptionsDialog, "options", lambda self: {
        "fps": 10, "transparent": transparent, "high_quality": high_quality})
    target = tmp_path / "mode"
    monkeypatch.setattr(gui_mod.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(target), ""))
    dialog.save_gif()
    assert not boxes
    shots = ctx.plotter.shots
    assert len(shots) == gui_mod.FRAMES_PER_GIF
    # The frames go through the mode: the first is the rest geometry,
    # a quarter cycle in the atoms are displaced by the amplitude.
    assert np.allclose(shots[0], before)
    quarter = shots[gui_mod.FRAMES_PER_GIF // 4] - before
    largest = np.linalg.norm(quarter, axis=1).max()
    assert largest == pytest.approx(panel.spin_amp.value(), rel=1e-6)
    assert np.allclose(mol.GetConformer().GetPositions(), before)  # put back
    assert "calculator_mode_arrows" in ctx.plotter.actors  # arrows back too

    gif = Image.open(tmp_path / "mode.gif")
    assert gif.n_frames == gui_mod.FRAMES_PER_GIF
    assert gif.info["duration"] == 100 and gif.info["loop"] == 0
    assert ("transparency" in gif.info) == transparent
    dialog.done(0)


def test_gif_refused_without_a_matching_molecule(app, boxes):
    mol = _water()
    dialog, ctx = _opt_freq(app, mol)
    dialog.vibrations.select_mode(0)
    ctx.current_mol = _water(seed=7)
    dialog.save_gif()
    assert boxes and "different molecule" in boxes[0]
    assert not ctx.plotter.shots
    dialog.done(0)


def test_load_results_restores_every_tab(app, boxes, tmp_path, monkeypatch):
    mol = _water()
    dialog, _ = _opt_freq(app, mol)
    monkeypatch.setattr(gui_mod.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(tmp_path / "run.txt"), ""))
    dialog.save_results()
    assert (tmp_path / "run.pmetbl").exists()
    saved = dialog._result
    summary = dialog.summary.plain_text()
    dialog.done(0)

    # A fresh dialog on the same molecule (already at the optimised geometry).
    ctx = Context(mol)
    fresh = TbliteCalculatorDialog(ctx)
    monkeypatch.setattr(gui_mod.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(tmp_path / "run.pmetbl"), ""))
    fresh.load_results()
    assert not boxes
    assert fresh.summary.plain_text() == summary
    assert fresh.tbl_charges.rowCount() == 3
    assert fresh.tbl_steps.rowCount() == len(saved["energies_ev"])
    assert fresh.conv_plot.fmaxes == pytest.approx(saved["fmaxes"])
    assert fresh.vibrations.freqs == pytest.approx(saved["frequencies_cm1"])
    fresh.vibrations.select_mode(0)
    assert fresh.vibrations.animation_problem() is None  # animates again
    assert fresh.btn_save.isEnabled()
    assert "Loaded run.pmetbl." in fresh.lbl_status.text()
    fresh.done(0)


def test_load_offers_the_saved_geometry(app, boxes, tmp_path, monkeypatch):
    mol = _water()
    dialog, _ = _opt_freq(app, mol)
    text = export.result_json(dialog._result, symbols=dialog._symbols,
                              positions=dialog._positions)
    dialog.done(0)
    (tmp_path / "run.pmetbl").write_text(text)
    monkeypatch.setattr(gui_mod.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(tmp_path / "run.pmetbl"), ""))

    for answer, animates in ((QMessageBox.StandardButton.No, False),
                             (QMessageBox.StandardButton.Yes, True)):
        other = _water(seed=3)  # same atoms, different geometry
        ctx = Context(other)
        fresh = TbliteCalculatorDialog(ctx)
        monkeypatch.setattr(gui_mod.QMessageBox, "question",
                            staticmethod(lambda *a, r=answer, **k: r))
        fresh.load_results()
        fresh.vibrations.select_mode(0)
        assert (fresh.vibrations.animation_problem() is None) == animates
        fresh.done(0)
    assert not boxes


def test_load_rejects_other_files(app, boxes, tmp_path, monkeypatch):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"hello": 1}))
    dialog = TbliteCalculatorDialog(Context(_water()))
    monkeypatch.setattr(gui_mod.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(bad), ""))
    dialog.load_results()
    assert boxes and "not a Tblite Calculator results file" in boxes[0]
    assert dialog._result is None
    dialog.done(0)


def test_load_on_a_different_molecule_shows_results_only(app, boxes, tmp_path, monkeypatch):
    dialog, _ = _opt_freq(app, _water())
    (tmp_path / "run.pmetbl").write_text(export.result_json(
        dialog._result, symbols=dialog._symbols, positions=dialog._positions))
    dialog.done(0)
    methane = Chem.AddHs(Chem.MolFromSmiles("C"))
    AllChem.EmbedMolecule(methane, randomSeed=1)
    fresh = TbliteCalculatorDialog(Context(methane))
    monkeypatch.setattr(gui_mod.QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.StandardButton.No))
    monkeypatch.setattr(gui_mod.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(tmp_path / "run.pmetbl"), ""))
    fresh.load_results()
    assert fresh.tbl_charges.rowCount() == 3
    assert "different molecule" in fresh.lbl_status.text()
    fresh.vibrations.select_mode(0)
    assert fresh.vibrations.animation_problem() is not None
    fresh.done(0)


def test_load_can_open_the_saved_molecule(app, boxes, tmp_path, monkeypatch):
    dialog, _ = _opt_freq(app, _water())
    (tmp_path / "run.pmetbl").write_text(export.result_json(
        dialog._result, symbols=dialog._symbols, positions=dialog._positions,
        molblock=dialog._final_molblock()))
    dialog.done(0)
    methane = Chem.AddHs(Chem.MolFromSmiles("C"))
    AllChem.EmbedMolecule(methane, randomSeed=1)
    ctx = Context(methane)
    fresh = TbliteCalculatorDialog(ctx)
    monkeypatch.setattr(gui_mod.QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    monkeypatch.setattr(gui_mod.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(tmp_path / "run.pmetbl"), ""))
    fresh.load_results()
    assert [a.GetSymbol() for a in ctx.current_mol.GetAtoms()] == ["O", "H", "H"]
    assert ctx.current_mol.GetNumBonds() == 2  # bonds from the stored molblock
    fresh.vibrations.select_mode(0)
    assert fresh.vibrations.animation_problem() is None
    fresh.done(0)


class PluginContext(Context):
    """What initialize() registers."""

    def __init__(self, mol):
        super().__init__(mol)
        self.openers, self.drops, self.menus = {}, [], []

    def add_menu_action(self, path, callback):
        self.menus.append(path)

    def register_file_opener(self, ext, callback, priority=0):
        self.openers[ext] = callback

    def register_drop_handler(self, callback, priority=0):
        self.drops.append(callback)


def test_file_open_and_drop_put_molecule_and_run_back(app, boxes, tmp_path):
    import tblite_calculator as plugin

    dialog, _ = _opt_freq(app, _water())
    path = tmp_path / "water.pmetbl"
    path.write_text(export.result_json(
        dialog._result, symbols=dialog._symbols, positions=dialog._positions,
        molblock=dialog._final_molblock()))
    saved = dialog._result
    dialog.done(0)

    for how in ("open", "drop"):
        ctx = PluginContext(None)  # empty editor
        plugin.initialize(ctx)
        assert set(ctx.openers) == {".pmetbl"} and len(ctx.drops) == 1
        if how == "open":
            assert ctx.openers[".pmetbl"](str(path)) is True
        else:
            assert ctx.drops[0](str(tmp_path / "other.xyz")) is False
            assert ctx.drops[0](str(path)) is True
        assert ctx.current_mol is not None and ctx.current_mol.GetNumAtoms() == 3
        assert np.allclose(ctx.current_mol.GetConformer().GetPositions(),
                           saved["positions"], atol=1e-4)
        shown = ctx.get_window("main_panel")
        assert shown is not None and shown.isVisible()
        assert shown.vibrations.freqs == pytest.approx(saved["frequencies_cm1"])
        shown.vibrations.select_mode(0)
        assert shown.vibrations.animation_problem() is None
        shown.done(0)
    assert not boxes


def test_opening_a_broken_file_is_reported_not_passed_on(app, boxes, tmp_path):
    import tblite_calculator as plugin

    bad = tmp_path / "bad.pmetbl"
    bad.write_text("{not json")
    ctx = PluginContext(None)
    plugin.initialize(ctx)
    assert ctx.openers[".pmetbl"](str(bad)) is True
    assert boxes and "Could not open" in boxes[0]


def test_save_menu_writes_pmetbl_or_logs(app, boxes, tmp_path, monkeypatch):
    dialog, _ = _opt_freq(app, _water())
    menu = dialog.btn_save.menu()
    assert [a.text() for a in menu.actions()] == [
        "Results file (.pmetbl)…", "Logs (report, orbital CSV, Molden)…"]

    seen = []

    def chooser(target):
        def pick(parent, title, name, filt):
            seen.append((title, name, filt))
            return str(target), ""
        return pick

    monkeypatch.setattr(gui_mod.QFileDialog, "getSaveFileName",
                        staticmethod(chooser(tmp_path / "a" / "run.pmetbl")))
    (tmp_path / "a").mkdir()
    dialog.act_save_pmetbl.trigger()
    assert os.listdir(tmp_path / "a") == ["run.pmetbl"]
    assert seen[-1][1].endswith(".pmetbl") and "*.pmetbl" in seen[-1][2]

    monkeypatch.setattr(gui_mod.QFileDialog, "getSaveFileName",
                        staticmethod(chooser(tmp_path / "b" / "run.txt")))
    (tmp_path / "b").mkdir()
    dialog.act_save_logs.trigger()
    assert sorted(os.listdir(tmp_path / "b")) == ["run.txt", "run_orbitals.csv"]  # fake: no MO
    assert seen[-1][1].endswith(".txt")
    assert not boxes
    dialog.done(0)


def _embedded(smiles, seed=42):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    return mol


def _saved_doc(app):
    """A finished run of water as Load results reads it."""
    dialog, _ = _opt_freq(app, _water())
    doc = json.loads(export.result_json(
        dialog._result, symbols=dialog._symbols, positions=dialog._positions,
        settings=dialog._settings, molblock=dialog._final_molblock()))
    dialog.done(0)
    return doc


@pytest.mark.parametrize("may_replace", [True, False])
def test_opening_the_saved_molecule_starts_a_new_document(app, boxes, may_replace):
    doc = _saved_doc(app)
    old = _embedded("C")
    ctx = Context(old)
    ctx.window = HostWindow(ctx, may_replace)
    dialog = TbliteCalculatorDialog(ctx)
    assert dialog._show_loaded(doc, "run", open_molecule=True) is may_replace
    if may_replace:
        assert ctx.calls == ["ask", "clear", "viewer", "undo"]
        assert ctx.current_mol.GetNumAtoms() == 3
        assert ctx.window.is_xyz_derived is False
    else:
        assert ctx.calls == ["ask"] and ctx.current_mol is old
        assert dialog._result is None and "cancelled" in dialog.lbl_status.text()
    dialog.done(0)


def test_loading_while_a_mode_plays_keeps_the_loaded_geometry(app, boxes, monkeypatch):
    doc = _saved_doc(app)
    dialog, ctx = _opt_freq(app, _water())
    dialog.vibrations.select_mode(0)
    dialog.vibrations.play()
    dialog.vibrations._next_frame()
    saved = np.asarray(doc["result"]["positions"]) + [1.0, 0.0, 0.0]
    doc["result"]["positions"] = saved.tolist()
    monkeypatch.setattr(gui_mod.QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    dialog._show_loaded(doc)
    assert not dialog.vibrations.timer.isActive()
    np.testing.assert_allclose(ctx.current_mol.GetConformer().GetPositions(), saved)
    np.testing.assert_allclose(ctx.drawn, saved)
    dialog.done(0)


def test_isomer_with_the_same_element_order_is_a_different_molecule(app, boxes, monkeypatch):
    ortho, meta = _embedded("Cc1c(C)cccc1"), _embedded("Cc1cc(C)ccc1")
    symbols = [a.GetSymbol() for a in ortho.GetAtoms()]
    assert symbols == [a.GetSymbol() for a in meta.GetAtoms()]
    before = meta.GetConformer().GetPositions().copy()
    doc = dict(_saved_doc(app), symbols=symbols, molblock=Chem.MolToMolBlock(ortho))
    doc["result"]["positions"] = ortho.GetConformer().GetPositions().tolist()
    asked = []
    monkeypatch.setattr(gui_mod.QMessageBox, "question", staticmethod(
        lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.No))
    dialog = TbliteCalculatorDialog(Context(meta))
    dialog._show_loaded(doc)
    assert len(asked) == 1 and "different molecule" in asked[0]
    np.testing.assert_allclose(meta.GetConformer().GetPositions(), before)
    assert export.same_bonds(ortho, doc) and not export.same_bonds(meta, doc)
    dialog.done(0)


def test_save_asks_before_replacing_a_file_not_chosen(app, boxes, tmp_path, monkeypatch):
    dialog, _ = _opt_freq(app, _water())
    (tmp_path / "run.pmetbl").write_text("older run")
    (tmp_path / "run.txt").write_text("older report")  # the save dialog asks for this one
    monkeypatch.setattr(gui_mod.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(tmp_path / "run.txt"), ""))
    asked = []
    for answer in (QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes):
        monkeypatch.setattr(gui_mod.QMessageBox, "question", staticmethod(
            lambda *a, r=answer, **k: asked.append(a[2]) or r))
        dialog.save_results()
        replaced = answer == QMessageBox.StandardButton.Yes
        assert ((tmp_path / "run.pmetbl").read_bytes() != b"older run") == replaced
        assert ((tmp_path / "run.txt").read_bytes() != b"older report") == replaced
    assert len(asked) == 2 and "run.pmetbl" in asked[0] and "run.txt" not in asked[0]
    dialog.done(0)


@pytest.mark.parametrize("how", ["open", "drop"])
def test_opening_a_file_can_be_cancelled_at_the_unsaved_changes_question(
        app, boxes, tmp_path, how):
    import tblite_calculator as plugin

    path = tmp_path / "water.pmetbl"
    path.write_text(json.dumps(_saved_doc(app)))
    old = _embedded("C")
    ctx = PluginContext(old)
    ctx.window = HostWindow(ctx, may_replace=False)
    plugin.initialize(ctx)
    # False keeps the host from taking the file as the current one; a drop
    # must not be offered to other loaders.
    handled = (ctx.openers[".pmetbl"] if how == "open" else ctx.drops[0])(str(path))
    assert handled is (how == "drop")
    assert ctx.current_mol is old and ctx.calls == ["ask"]
    assert not ctx.get_window("main_panel") and not boxes
