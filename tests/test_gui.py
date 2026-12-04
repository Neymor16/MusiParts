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
