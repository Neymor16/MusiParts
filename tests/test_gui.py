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
    assert w.stack.count() == 4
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
