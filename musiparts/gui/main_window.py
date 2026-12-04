"""Fenêtre principale : barre latérale, pages, barre de progression des traitements."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QMainWindow, QMessageBox, QProgressBar,
                               QPushButton, QStackedWidget, QVBoxLayout, QWidget)

from musiparts import __version__
from musiparts.core import audio
from musiparts.core.feedback import FeedbackLog
from musiparts.core.importer import import_source, is_url
from musiparts.core.project import Project
from musiparts.core.separator import SeparationEngine, apply_candidate
from musiparts.gui.dialogs import SeparationFlagDialog
from musiparts.gui.home_page import HomePage
from musiparts.gui.journal_page import JournalPage
from musiparts.gui.player import Player
from musiparts.gui.scores_page import ScoresPage
from musiparts.gui.tracks_page import TracksPage
from musiparts.gui.widgets import label
from musiparts.gui.workers import Worker
from musiparts.paths import default_projects_dir


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MusiParts")
        self.resize(1280, 820)
        self.setMinimumSize(1000, 680)
        self.log = FeedbackLog()
        self.engine = SeparationEngine()
        self.project: Project | None = None
        self.workers: list[Worker] = []
        self.busy = False

        self.tracks_player = Player(self)
        self.scores_player = Player(self)

        root = QWidget()
        root.setObjectName("Root")
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        # ---- barre latérale
        side = QWidget()
        side.setObjectName("Sidebar")
        side.setFixedWidth(210)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(14, 20, 14, 16)
        sl.setSpacing(4)
        sl.addWidget(label("MusiParts", "Logo"))
        sl.addWidget(label("pistes · partitions", "LogoSub"))
        sl.addSpacing(22)
        self.nav = QButtonGroup(self)
        self.nav_btns = {}
        for i, (key, txt) in enumerate((("home", "⌂   Importer"), ("tracks", "≋   Pistes"),
                                        ("scores", "♪   Partitions"), ("journal", "◷   Journal"))):
            b = QPushButton(txt)
            b.setObjectName("Nav")
            b.setCheckable(True)
            self.nav.addButton(b, i)
            sl.addWidget(b)
            self.nav_btns[key] = b
        sl.addStretch(1)
        sl.addWidget(label(f"Version {__version__}", "Small"))
        h.addWidget(side)

        # ---- contenu + barre de progression
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        self.stack = QStackedWidget()
        self.home = HomePage(default_projects_dir())
        self.tracks = TracksPage(self.tracks_player)
        self.scores = ScoresPage(self.scores_player, self.log, self.run_task)
        self.journal = JournalPage(self.log)
        for w in (self.home, self.tracks, self.scores, self.journal):
            self.stack.addWidget(w)
        right.addWidget(self.stack, 1)

        self.status_bar = QWidget()
        self.status_bar.setStyleSheet("background:#0b0d12; border-top:1px solid #2a2f3d;")
        sb = QHBoxLayout(self.status_bar)
        sb.setContentsMargins(20, 8, 20, 8)
        self.status_msg = label("Prêt", "Dim")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFixedWidth(320)
        self.progress.setVisible(False)
        self.pct = label("", "Dim")
        sb.addWidget(self.status_msg, 1)
        sb.addWidget(self.pct)
        sb.addWidget(self.progress)
        right.addWidget(self.status_bar)
        h.addLayout(right, 1)
        self.setCentralWidget(root)

        self.nav.idClicked.connect(self._go)
        self.home.startRequested.connect(self.start_import)
        self.home.openRequested.connect(self.open_project)
        self.tracks.flagRequested.connect(self.flag_separation)
        self.tracks.undoRequested.connect(self.undo_stem)
        self.tracks.goScores.connect(lambda: self._go(2))
        self._go(0)
        self._update_nav()

    # ------------------------------------------------------------------ navigation
    def _go(self, idx: int) -> None:
        if idx in (1, 2) and not self.project:
            idx = 0
        self.nav.button(idx).setChecked(True)
        if idx != 1:
            self.tracks_player.pause()
        if idx != 2:
            self.scores_player.pause()
        if idx == 0:
            self.home.refresh()
        if idx == 3:
            self.journal.refresh()
        self.stack.setCurrentIndex(idx)

    def _update_nav(self) -> None:
        has = self.project is not None and bool(self.project.stems)
        self.nav_btns["tracks"].setEnabled(has)
        self.nav_btns["scores"].setEnabled(has)

    # ------------------------------------------------------------------ tâches de fond
    def run_task(self, title: str, fn, on_done, on_item=None, on_fail=None) -> Worker | None:
        if self.busy:
            QMessageBox.information(self, "Patiente un instant", "Un traitement est déjà en cours.")
            return None
        self.busy = True
        self.home.set_busy(True)
        self.status_msg.setText(title)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.pct.setText("0 %")
        w = Worker(fn)
        w.progress.connect(self._on_progress)
        if on_item:
            w.item.connect(on_item)

        def finish():
            self.busy = False
            self.home.set_busy(False)
            self.progress.setVisible(False)
            self.pct.setText("")
            if w in self.workers:
                self.workers.remove(w)

        def ok(res):
            finish()
            self.status_msg.setText("Terminé")
            on_done(res)

        def ko(msg):
            finish()
            self.status_msg.setText("Échec")
            if on_fail:
                on_fail(msg)
            QMessageBox.warning(self, "Un problème est survenu", msg)

        w.done.connect(ok)
        w.failed.connect(ko)
        self.workers.append(w)
        w.start()
        return w

    def _on_progress(self, p: float, msg: str) -> None:
        self.progress.setValue(int(p * 1000))
        self.pct.setText(f"{int(p * 100)} %")
        if msg:
            self.status_msg.setText(msg)

    # ------------------------------------------------------------------ import + séparation
    def start_import(self, source: str, mode: str) -> None:
        engine = self.engine

        def job(progress, emit):
            title = "Import" if is_url(source) else source
            proj = Project.create(default_projects_dir(), title.split("/")[-1].split("\\")[-1].rsplit(".", 1)[0])
            res = import_source(source, proj.source_wav, lambda p, m: progress(p * 0.15, m))
            proj.title, proj.source = res.title, res.source
            proj.save()
            engine.separate(proj, mode, lambda p, m: progress(0.15 + p * 0.85, m))
            return proj

        self.run_task("Import du morceau…", job, self.open_project)

    def open_project(self, project: Project) -> None:
        self.project = project
        tracks = {k: project.load_stem(k) for k in project.stems}
        self.tracks_player.set_tracks(tracks)
        self.tracks.load(project, tracks)
        self.scores.load(project)
        self._update_nav()
        self._go(1)

    # ------------------------------------------------------------------ corrections
    def flag_separation(self, stem: str, start: float, end: float) -> None:
        if not self.project:
            return
        if self.busy:
            QMessageBox.information(self, "Patiente un instant", "Un traitement est déjà en cours.")
            return
        self.tracks_player.pause()
        dlg = SeparationFlagDialog(self.project, stem, start, end, self.engine, self.log, self.tracks_player, self)
        if dlg.exec() and dlg.chosen is not None:
            cand = dlg.chosen
            project = self.project

            def job(progress, emit):
                progress(0.3, "Application de la correction…")
                apply_candidate(project, cand)
                return {k: project.load_stem(k) for k in cand.changes}

            def done(updated):
                for k, data in updated.items():
                    self.tracks_player.update_track(k, data)
                    self.project.stems[k].active_ratio = round(audio.active_ratio(data), 3)
                    self.tracks.refresh_track(k, data)
                    self.tracks.mark(k, start, end, "#3ddc9733")
                self.project.save()
                self.scores.load(self.project)
                self.status_msg.setText("Correction appliquée et mémorisée")

            self.run_task("Application de la correction…", job, done)
        elif dlg.flag_id:
            self.tracks.mark(stem, start, end, "#ff5c7a33")

    def undo_stem(self, stem: str) -> None:
        if self.project and self.project.undo_stem(stem):
            data = self.project.load_stem(stem)
            self.tracks_player.update_track(stem, data)
            self.tracks.refresh_track(stem, data)
            self.status_msg.setText("Dernière correction annulée")
        else:
            self.status_msg.setText("Rien à annuler sur cette piste")

    def closeEvent(self, e):  # noqa: N802
        self.tracks_player.pause()
        self.scores_player.pause()
        for w in list(self.workers):
            w.wait(2000)
        super().closeEvent(e)
