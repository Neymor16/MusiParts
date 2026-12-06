"""Point d'entrée de l'interface graphique."""
from __future__ import annotations

import os
import sys


def run() -> int:
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    from PySide6.QtGui import QFont, QIcon
    from PySide6.QtWidgets import QApplication

    from musiparts.gui import theme
    from musiparts.paths import bundle_dir, ffmpeg_exe

    app = QApplication(sys.argv)
    app.setApplicationName("MusiParts")
    app.setOrganizationName("MusiParts")
    app.setStyle("Fusion")
    app.setStyleSheet(theme.QSS)
    icon = bundle_dir() / "packaging" / "icon.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    f = QFont()
    f.setPointSizeF(10)
    app.setFont(f)
    try:
        from musiparts.core import settings

        settings.apply_power()
    except Exception:  # noqa: BLE001
        pass
    try:
        ffmpeg_exe()
    except Exception:  # signalé plus tard, à l'import d'un fichier
        pass

    from musiparts.gui.main_window import MainWindow

    w = MainWindow()
    w.show()
    return app.exec()
