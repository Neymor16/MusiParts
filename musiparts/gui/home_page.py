"""Page d'accueil : importer un morceau (lien ou fichier) et ouvrir les projets récents."""
from __future__ import annotations

import time

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QHBoxLayout, QLineEdit, QListWidget,
                               QListWidgetItem, QPushButton, QVBoxLayout, QWidget)

from musiparts.core.project import Project, list_projects
from musiparts.core.separator import MODES
from musiparts.gui.widgets import DropZone, card, label


class HomePage(QWidget):
    startRequested = Signal(str, str, bool)  # source, mode, manuel
    openRequested = Signal(object)           # Project

    def __init__(self, projects_root, parent=None):
        super().__init__(parent)
        self.setObjectName("Page")
        self.projects_root = projects_root
        root = QVBoxLayout(self)
        root.setContentsMargins(36, 30, 36, 24)
        root.setSpacing(16)

        root.addWidget(label("Nouveau morceau", "H1"))
        root.addWidget(label("Colle un lien (YouTube, Instagram, TikTok, SoundCloud, Spotify…) ou dépose un fichier. "
                             "MusiParts sépare chaque instrument, tu écoutes, tu corriges, puis tu obtiens les partitions.",
                             "Dim", wrap=True))

        url_row = QHBoxLayout()
        self.url = QLineEdit()
        self.url.setObjectName("Big")
        self.url.setPlaceholderText("https://…  (lien d'une vidéo ou d'un titre)")
        self.url.returnPressed.connect(self._start_url)
        paste = QPushButton("Coller")
        paste.clicked.connect(lambda: self.url.setText(QGuiApplication.clipboard().text().strip()))
        url_row.addWidget(self.url, 1)
        url_row.addWidget(paste)
        root.addLayout(url_row)

        self.drop = DropZone()
        self.drop.fileDropped.connect(self._start_file)
        self.drop.clicked.connect(self._browse)
        root.addWidget(self.drop)

        modes = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        for i, (key, (name, desc)) in enumerate(MODES.items()):
            b = QPushButton(f"{name}\n{desc}")
            b.setObjectName("Segment")
            b.setCheckable(True)
            b.setProperty("mode", key)
            b.setMinimumHeight(64)
            self.mode_group.addButton(b, i)
            modes.addWidget(b, 1)
            if key == "fast":
                b.setChecked(True)
        root.addLayout(modes)
        from PySide6.QtWidgets import QCheckBox

        self.manual = QCheckBox("Je choisis moi-même les instruments présents (mode manuel, pré-rempli par la reconnaissance)")
        root.addWidget(self.manual)

        go = QHBoxLayout()
        go.addStretch(1)
        self.go_btn = QPushButton("Séparer les pistes")
        self.go_btn.setObjectName("Primary")
        self.go_btn.clicked.connect(self._start_url)
        go.addWidget(self.go_btn)
        root.addLayout(go)

        root.addWidget(label("Projets récents", "H2"))
        self.recent = QListWidget()
        self.recent.itemActivated.connect(self._open_item)
        self.recent.itemClicked.connect(self._open_item)
        root.addWidget(self.recent, 1)

        root.addWidget(label("Télécharger depuis ces plateformes peut aller contre leurs conditions d'utilisation. "
                             "Utilise MusiParts pour un usage personnel, sur des morceaux que tu as le droit d'utiliser.",
                             "Small", wrap=True))
        self.refresh()

    def mode(self) -> str:
        b = self.mode_group.checkedButton()
        return b.property("mode") if b else "fast"

    def set_busy(self, busy: bool) -> None:
        self.go_btn.setEnabled(not busy)
        self.drop.setEnabled(not busy)

    def refresh(self) -> None:
        self.recent.clear()
        for p in list_projects(self.projects_root)[:30]:
            stems = ", ".join(p.stems[k].label for k in p.visible()) or "pas encore séparé"
            date = time.strftime("%d/%m/%Y %H:%M", time.localtime(p.created))
            it = QListWidgetItem(f"{p.title}\n{date} · {stems}")
            it.setData(Qt.ItemDataRole.UserRole, str(p.folder))
            self.recent.addItem(it)
        if not self.recent.count():
            it = QListWidgetItem("Aucun projet pour l'instant.")
            it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.recent.addItem(it)

    def _open_item(self, it: QListWidgetItem) -> None:
        folder = it.data(Qt.ItemDataRole.UserRole)
        if folder:
            from pathlib import Path

            proj = Project.load(Path(folder))
            if proj.stems:
                self.openRequested.emit(proj)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choisir un morceau", "",
                                              "Audio/vidéo (*.mp3 *.wav *.flac *.ogg *.m4a *.aac *.opus *.wma "
                                              "*.aif *.aiff *.mp4 *.mkv *.webm *.mov);;Tous les fichiers (*)")
        if path:
            self._start_file(path)

    def _start_file(self, path: str) -> None:
        self.startRequested.emit(path, self.mode(), self.manual.isChecked())

    def _start_url(self) -> None:
        text = self.url.text().strip()
        if text:
            self.startRequested.emit(text, self.mode(), self.manual.isChecked())
        else:
            self._browse()
