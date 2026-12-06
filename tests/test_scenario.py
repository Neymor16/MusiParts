"""Scénario complet de l'interface avec les vrais modèles (lent : ~5 min).

Lancé seulement si MUSIPARTS_SCENARIO=<chemin d'un morceau> est défini. Captures d'écran dans
MUSIPARTS_SHOTS (facultatif)."""
import os
import time
from pathlib import Path

import pytest

SONG = os.environ.get("MUSIPARTS_SCENARIO")
pytestmark = pytest.mark.skipif(not SONG, reason="scénario lourd : définir MUSIPARTS_SCENARIO")
SHOTS = os.environ.get("MUSIPARTS_SHOTS")


def pump(app, cond=lambda: False, timeout=900.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    raise TimeoutError("délai dépassé")


def on_modal(app, fn, delay=200):
    """Pilote la prochaine fenêtre modale qui s'ouvre."""
    from PySide6.QtCore import QTimer

    def tick():
        w = app.activeModalWidget()
        if w is None:
            QTimer.singleShot(100, tick)
            return
        fn(w)
    QTimer.singleShot(delay, tick)


def shot(w, name):
    if SHOTS:
        Path(SHOTS).mkdir(parents=True, exist_ok=True)
        w.grab().save(str(Path(SHOTS) / f"{name}.png"))


def test_full_scenario(tmp_path, monkeypatch):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    monkeypatch.setenv("MUSIPARTS_PROJECTS", str(tmp_path / "projects"))
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

    from musiparts.gui import theme

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(theme.QSS)
    from musiparts.core.project import Project
    from musiparts.gui import dialogs
    from musiparts.gui.main_window import MainWindow

    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: (_ for _ in ()).throw(
        AssertionError(f"Erreur affichée : {a[2] if len(a) > 2 else a}"))))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(tmp_path / "export")))
    (tmp_path / "export").mkdir()

    w = MainWindow()
    w.resize(1280, 820)
    w.show()
    idle = lambda: not w.busy  # noqa: E731

    # 1. import automatique + séparation
    w.start_import(SONG, "fast", False)
    pump(app, lambda: idle() and w.project is not None)
    p = w.project
    assert p.visible(), "aucune piste"
    shot(w, "01_pistes")

    # 2. zones douteuses : vérifier la première
    n0 = sum(len(v) for v in p.doubts.values())
    if n0:
        w.tracks.goto_next_doubt()
        pump(app, timeout=0.3) if False else app.processEvents()
        shot(w, "02_zone_douteuse")
        w.tracks._review("ok")
        assert sum(len(v) for v in w.project.doubts.values()) == n0 - 1
        assert w.log.stats()["reviews"] >= 1

    # 3. signaler une fuite sur la première piste et garder la première proposition
    key = p.visible()[0]
    other = [k for k in p.visible() if k != key][0]

    def drive_flag(dlg):
        dlg.related.setCurrentIndex(max(0, dlg.related.findData(other)))
        dlg._search()
        pump(app, lambda: dlg.worker is not None and not dlg.worker.isRunning(), 600)
        pump(app, timeout=0.5) if False else app.processEvents()
        shot(dlg, "03_propositions")
        cards = [dlg.cards.itemAt(i).widget() for i in range(dlg.cards.count() - 1)]
        assert cards, "aucune proposition"
        dlg._keep(cards[0].payload)
    on_modal(app, drive_flag)
    w.flag_separation(key, 2.0, 4.0)
    pump(app, idle)
    assert w.project.stems[key].corrections >= 1

    # 4. renommer « Autres » via le signalement « pas le bon instrument »
    tgt = "other" if "other" in w.project.visible() else w.project.visible()[-1]

    def drive_flag_rename(dlg):
        for b in dlg.err_group.buttons():
            if b.property("key") == "rename":
                b.setChecked(True)
        on_modal(app, lambda d: (d.combo.setCurrentIndex(d.combo.findData("violin")), d.accept()), 300)
        dlg._search()
    on_modal(app, drive_flag_rename)
    w.flag_separation(tgt, 1.0, 3.0)
    pump(app, lambda: idle() and app.activeModalWidget() is None, 30)
    assert w.project.stems[tgt].inst == "violin"
    assert w.log.stats()["renames"] >= 1

    # 5. diviser cette piste (grave / aigu)
    def drive_split(dlg):
        dlg._compute()
        pump(app, lambda: dlg.parts is not None, 300)
        shot(dlg, "04_diviser")
        dlg.accept()
    on_modal(app, drive_split)
    before = len(w.project.stems)
    w.stem_action(tgt, "split", "")
    pump(app, idle)
    assert len(w.project.stems) >= before + 1
    shot(w, "05_apres_division")

    # 6. fusionner deux pistes puis remettre une piste écartée
    vis = w.project.visible()
    w.stem_action(vis[-1], "merge", vis[-2])
    pump(app, idle)
    assert vis[-1] not in w.project.stems
    hidden = [k for k, s in w.project.stems.items() if s.hidden]
    if hidden:
        w.stem_action(hidden[0], "unhide", "")
        assert not w.project.stems[hidden[0]].hidden

    # 7. partitions : tout transcrire, réglages, zones douteuses, export
    w._go(2)
    w.scores._transcribe_all()
    pump(app, idle)
    pump(app, lambda: idle() and bool(w.scores.svgs), 120)
    shot(w, "06_partition")
    old = w.project.tempo
    w.scores.tempo.setValue(round(old * 2))
    pump(app, lambda: idle() and bool(w.scores.svgs), 120)
    assert abs(w.project.tempo - round(old * 2)) < 1
    w.scores.timesig.setCurrentText("3/4")
    pump(app, lambda: idle() and bool(w.scores.svgs), 120)
    w.scores.keysig.setCurrentIndex(w.scores.keysig.findData(2))
    pump(app, lambda: idle() and bool(w.scores.svgs), 120)
    xml = w.scores.files["musicxml"].read_text(encoding="utf-8")
    assert "<beats>3</beats>" in xml
    w.scores.tabs.setCurrentIndex(1)
    if w.scores._zones:
        w.scores._next_doubt()
        app.processEvents()
        shot(w, "07_notes_douteuses")
        w.scores._review("ok")
    # correction de partition dans une zone
    w.scores.roll.sel = (2.0, 6.0)
    w.scores._on_roll_sel(2.0, 6.0)

    def drive_tr(dlg):
        for b in dlg.err_group.buttons():
            if b.property("key") == "extra":
                b.setChecked(True)
        dlg._search()
        pump(app, lambda: dlg.worker is not None and not dlg.worker.isRunning(), 60)
        app.processEvents()
        cards = [dlg.cards.itemAt(i).widget() for i in range(dlg.cards.count() - 1)]
        dlg._keep(cards[0].payload)
    on_modal(app, drive_tr)
    w.scores._flag()
    pump(app, lambda: idle() and bool(w.scores.svgs), 120)
    assert w.log.stats()["tr_fixed"] >= 1
    for kind in ("pdf", "musicxml", "midi"):
        w.scores._export(kind)
    exported = sorted(x.suffix for x in (tmp_path / "export").iterdir())
    assert exported == [".mid", ".musicxml", ".pdf"]

    # 8. journal
    w._go(3)
    shot(w, "08_journal")
    w.log.export(tmp_path / "journal.zip")
    assert (tmp_path / "journal.zip").stat().st_size > 1000

    # 9. mode manuel
    def drive_pick(dlg):
        for k, b in dlg.boxes.items():
            b.setChecked(k in ("drums", "bass", "violin", "cello"))
        shot(dlg, "09_mode_manuel")
        dlg.accept()
    on_modal(app, drive_pick, 500)
    w.start_import(SONG, "fast", True)
    pump(app, lambda: idle() and w.project is not None and w.project.mode.endswith("manuel"), 900)
    insts = {s.inst for s in w.project.stems.values()}
    assert {"violin", "cello"} <= insts, insts
    assert "vocals" not in w.project.stems and "guitar" not in w.project.stems
    shot(w, "10_manuel_pistes")

    # 10. le projet se recharge depuis le disque
    q = Project.load(w.project.folder)
    assert q.stems.keys() == w.project.stems.keys()
    w.close()
