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
    resumeRequested = Signal(object)         # Project importé mais pas encore séparé
    deleteRequested = Signal(list)           # dossiers de projets à supprimer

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

        self.manual = QCheckBox("Ajouter des instruments à la main (seulement s'il en manque : MusiParts cherche déjà tous les instruments)")
        root.addWidget(self.manual)
        self.device_lab = label("", "Small")
        root.addWidget(self.device_lab)
        from PySide6.QtCore import QTimer

        QTimer.singleShot(300, self._show_device)

        go = QHBoxLayout()
        go.addStretch(1)
        self.go_btn = QPushButton("Séparer les pistes")
        self.go_btn.setObjectName("Primary")
        self.go_btn.clicked.connect(self._start_url)
        go.addWidget(self.go_btn)
        root.addLayout(go)

        head = QHBoxLayout()
        head.addWidget(label("Projets récents", "H2"))
        head.addStretch(1)
        self.del_btn = QPushButton("Supprimer")
        self.del_btn.setToolTip("Supprimer le projet sélectionné (pistes, corrections et partitions)")
        self.del_btn.clicked.connect(self._delete_selected)
        self.del_all_btn = QPushButton("Tout supprimer")
        self.del_all_btn.setToolTip("Supprimer tous les projets (le journal d'apprentissage est gardé)")
        self.del_all_btn.clicked.connect(self._delete_all)
        self.open_btn = QPushButton("Ouvrir")
        self.open_btn.setObjectName("Primary")
        self.open_btn.clicked.connect(lambda: self.recent.currentItem() and self._open_item(self.recent.currentItem()))
        head.addWidget(self.open_btn)
        head.addWidget(self.del_btn)
        head.addWidget(self.del_all_btn)
        root.addLayout(head)
        self.recent = QListWidget()
        self.recent.itemActivated.connect(self._open_item)
        self.recent.itemSelectionChanged.connect(self._sel_changed)
        root.addWidget(self.recent, 1)

        root.addWidget(label("Télécharger depuis ces plateformes peut aller contre leurs conditions d'utilisation. "
                             "Utilise MusiParts pour un usage personnel, sur des morceaux que tu as le droit d'utiliser.",
                             "Small", wrap=True))
        self.refresh()

    def _show_device(self) -> None:
        try:
            from musiparts.core.separator import compute_device

            kind, desc = compute_device()
        except Exception:  # noqa: BLE001
            return
        tip = "" if kind != "cpu" else (" — sans carte graphique reconnue, la Haute qualité est lente "
                                        "(≈ 4 min par minute de musique)")
        self.device_lab.setText(f"Calcul sur : {desc}{tip}")

    def mode(self) -> str:
        b = self.mode_group.checkedButton()
        return b.property("mode") if b else "fast"

    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.go_btn.setEnabled(not busy)
        self.drop.setEnabled(not busy)
        self.del_all_btn.setEnabled(not busy and self._has_projects())
        self._sel_changed()

    def _has_projects(self) -> bool:
        return any(self.recent.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.recent.count()))

    def _sel_changed(self) -> None:
        it = self.recent.currentItem()
        ok = bool(it and it.isSelected() and it.data(Qt.ItemDataRole.UserRole))
        self.del_btn.setEnabled(not getattr(self, "busy", False) and ok)
        self.open_btn.setEnabled(not getattr(self, "busy", False) and ok)

    def _delete_selected(self) -> None:
        it = self.recent.currentItem()
        if it and it.data(Qt.ItemDataRole.UserRole):
            self.deleteRequested.emit([it.data(Qt.ItemDataRole.UserRole)])

    def _delete_all(self) -> None:
        folders = [self.recent.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.recent.count())]
        folders = [f for f in folders if f]
        if folders:
            self.deleteRequested.emit(folders)

    def refresh(self) -> None:
        self.recent.clear()
        for p in list_projects(self.projects_root):
            stems = ", ".join(p.stems[k].label for k in p.visible()) or "pas encore séparé (clique pour lancer la séparation)"
            date = time.strftime("%d/%m/%Y %H:%M", time.localtime(p.created))
            it = QListWidgetItem(f"{p.title}\n{date} · {stems}")
            it.setToolTip("Double-clic pour ouvrir")
            it.setData(Qt.ItemDataRole.UserRole, str(p.folder))
            self.recent.addItem(it)
        if not self.recent.count():
            it = QListWidgetItem("Aucun projet pour l'instant.")
            it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.recent.addItem(it)
        self.del_all_btn.setEnabled(not getattr(self, "busy", False) and self._has_projects())
        self._sel_changed()

    def _open_item(self, it: QListWidgetItem) -> None:
        folder = it.data(Qt.ItemDataRole.UserRole)
        if folder:
            from pathlib import Path

            if getattr(self, "busy", False):
                return
            try:
                proj = Project.load(Path(folder))
            except Exception:  # noqa: BLE001  projet abîmé : on peut au moins le supprimer
                return
            if proj.stems:
                self.openRequested.emit(proj)
            elif proj.source_wav.exists():
                self.resumeRequested.emit(proj)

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
