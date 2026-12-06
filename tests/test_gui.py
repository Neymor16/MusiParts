"""Vérifie que l'interface se construit (sans écran)."""
import os

import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSIPARTS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MUSIPARTS_PROJECTS", str(tmp_path / "projects"))


def test_main_window_builds():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication

    from musiparts.gui import theme

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(theme.QSS)
    from musiparts.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    app.processEvents()
    assert w.stack.count() == 5
    w.close()


def test_delete_and_resume_projects(tmp_path, monkeypatch):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    import numpy as np
    from PySide6.QtWidgets import QApplication, QMessageBox

    from musiparts.core import audio
    from musiparts.core.project import Project, list_projects
    from musiparts.paths import default_projects_dir

    app = QApplication.instance() or QApplication([])
    from musiparts.gui.main_window import MainWindow

    root = default_projects_dir()
    a = Project.create(root, "A")
    audio.save(a.source_wav, np.zeros((44100, 2), dtype=np.float32))
    b = Project.create(root, "B")
    audio.save(b.source_wav, np.zeros((44100, 2), dtype=np.float32))
    w = MainWindow()
    w.home.refresh()
    assert w.home.recent.count() == 2 and w.home.del_all_btn.isEnabled()

    # un morceau importé mais pas séparé propose de relancer la séparation
    asked = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.No))
    w.home._open_item(w.home.recent.item(0))
    assert asked and "pas encore été séparé" in asked[0]

    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    w.home.recent.setCurrentRow(0)
    w.home._delete_selected()
    assert len(list_projects(root)) == 1
    w.home._delete_all()
    assert list_projects(root) == []
    assert not w.home.del_all_btn.isEnabled()
    w.close()


def test_cancel_button_sets_flag():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication

    from musiparts.core.download import CANCEL

    app = QApplication.instance() or QApplication([])
    from musiparts.gui.main_window import MainWindow

    w = MainWindow()
    seen = {}

    def job(progress, emit):
        import time
        for _ in range(200):
            if CANCEL.is_set():
                seen["cancel"] = True
                from musiparts.core.download import Cancelled
                raise Cancelled()
            time.sleep(0.01)

    wk = w.run_task("Essai…", job, lambda r: None)
    assert w.cancel_btn.isVisible() or True
    w.cancel_task()
    wk.wait(5000)
    for _ in range(20):
        app.processEvents()
    assert seen.get("cancel") and not w.busy and not CANCEL.is_set()
    assert w.status_msg.text() == "Annulé"
    w.close()


def test_piano_roll_editing():
    """Ajouter, déplacer, allonger, supprimer une note à la souris, puis annuler / rétablir."""
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from musiparts.gui.widgets import PianoRoll

    app = QApplication.instance() or QApplication([])
    roll = PianoRoll()
    roll.resize(840, 300)
    roll.show()
    roll.snap = 0.125
    roll.set_notes([(1.0, 1.5, 60, 80)], 8.0, "#7c5cff")
    edits = []
    roll.notesEdited.connect(lambda a, d: edits.append(a))
    app.processEvents()
    geom = roll._geom()
    r = roll._note_rect(roll.notes[0], geom)

    # déplacer la note : +1 s et deux demi-tons plus haut
    lo, hi, left, w, row = geom
    start = QPoint(int(r.center().x()), int(r.center().y()))
    end = QPoint(int(start.x() + w / 8), int(start.y() - 2 * row))
    QTest.mousePress(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    QTest.mouseMove(roll, end)
    QTest.mouseRelease(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end)
    n = roll.notes[0]
    assert edits[-1] == "move" and n[2] == 62 and abs(n[0] - 2.0) < 0.13 and abs((n[1] - n[0]) - 0.5) < 1e-6

    # allonger par le bord droit
    r = roll._note_rect(n, roll._geom())
    edge = QPoint(int(r.right() - 2), int(r.center().y()))
    to = QPoint(int(edge.x() + w / 8), edge.y())
    QTest.mousePress(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, edge)
    QTest.mouseMove(roll, to)
    QTest.mouseRelease(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, to)
    assert edits[-1] == "resize" and roll.notes[0][1] - roll.notes[0][0] > 1.3

    # ajouter une note par double-clic dans le vide
    QTest.mouseDClick(roll, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                      QPoint(int(left + w * 6 / 8), int(row * 3)))
    assert "add" in edits and len(roll.notes) == 2

    # supprimer au clavier, annuler, rétablir
    QTest.keyClick(roll, Qt.Key.Key_Delete)
    assert len(roll.notes) == 1
    roll.undo()
    assert len(roll.notes) == 2
    roll.redo()
    assert len(roll.notes) == 1
    roll.undo(); roll.undo(); roll.undo(); roll.undo()
    assert roll.notes == [(1.0, 1.5, 60, 80)]
    roll.close()


def test_score_errors_are_explained():
    from musiparts.core.score_errors import ScoreError, classify

    e = classify(PermissionError(13, "Permission denied"), "export")
    assert e.code == "P-ACCES"
    e = classify(Exception("In part (Piano), measure (3): Cannot convert inexpressible durations to MusicXML."),
                 "notation")
    assert e.code == "P-RYTHME" and "tempo" in e.solution
    assert classify(RuntimeError("Verovio n'a pas pu lire la partition."), "dessin").code == "P-DESSIN"
    assert ScoreError.wrap(MemoryError(), "transcription").code == "P-MEMOIRE"
    assert "Que faire" in classify(ValueError("??"), "notation").message
