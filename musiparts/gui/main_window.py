"""Fenêtre principale : barre latérale, pages, barre de progression des traitements."""
from __future__ import annotations

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QMainWindow, QMessageBox, QProgressBar,
                               QPushButton, QStackedWidget, QVBoxLayout, QWidget)

from musiparts import __version__
from musiparts.core import audio
from musiparts.core.feedback import FeedbackLog
from musiparts.core.importer import import_source, is_url
from musiparts.core.project import Project
from musiparts.core import actions
from musiparts.core import doubts as D
from musiparts.core.separator import SeparationEngine, apply_candidate, detect_instruments, suggested_instruments
from musiparts.gui.dialogs import InstrumentPickerDialog, RenameDialog, SeparationFlagDialog, SplitDialog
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
        # ordre affiché : Partitions avant Pistes (les numéros des pages ne changent pas)
        for i, key, txt in ((0, "home", "⌂   Importer"), (2, "scores", "♪   Partitions"),
                            (1, "tracks", "≋   Pistes"), (3, "journal", "◷   Journal"),
                            (4, "settings", "⚙   Paramètres")):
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
        from musiparts.gui.settings_page import SettingsPage

        self.settings_page = SettingsPage()
        self.settings_page.projectsDirChanged.connect(self._projects_dir_changed)
        self.settings_page.reportRequested.connect(self.report_problem)
        self.settings_page.shareRequested.connect(self.share_corrections)
        for w in (self.home, self.tracks, self.scores, self.journal, self.settings_page):
            self.stack.addWidget(w)
        right.addWidget(self.stack, 1)

        self.status_bar = QWidget()
        # Sélecteur explicite : sans lui, la bordure s'appliquait aussi aux enfants (le libellé vide du
        # pourcentage dessinait un petit trait en bas à droite).
        self.status_bar.setObjectName("StatusBar")
        self.status_bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.status_bar.setStyleSheet("QWidget#StatusBar { background:#0b0d12; border-top:1px solid #2a2f3d; }")
        sb = QHBoxLayout(self.status_bar)
        sb.setContentsMargins(20, 8, 20, 8)
        self.status_msg = label("Prêt", "Dim")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFixedWidth(320)
        self.progress.setVisible(False)
        self.pct = label("", "Dim")
        self.cancel_btn = QPushButton("Annuler")
        self.cancel_btn.setToolTip("Arrêter le traitement en cours (un téléchargement reprendra où il s'est arrêté)")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self.cancel_task)
        sb.addWidget(self.status_msg, 1)
        sb.addWidget(self.pct)
        sb.addWidget(self.progress)
        sb.addWidget(self.cancel_btn)
        right.addWidget(self.status_bar)
        h.addLayout(right, 1)
        self.setCentralWidget(root)

        self.nav.idClicked.connect(self._go)
        self.home.startRequested.connect(self.request_import)
        self.home.openRequested.connect(self.open_project)
        self.home.resumeRequested.connect(self.resume_project)
        self.home.deleteRequested.connect(self.delete_projects)
        self.tracks.flagRequested.connect(self.flag_separation)
        self.tracks.undoRequested.connect(self.undo_stem)
        self.tracks.goScores.connect(lambda: self._go(2))
        self.tracks.actionRequested.connect(self.stem_action)
        self.tracks.reviewDone.connect(self.review_done)
        self.scores.renameRequested.connect(lambda k: self.stem_action(k, "rename", ""))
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
        if idx == 4:
            self.settings_page.refresh()
        self.stack.setCurrentIndex(idx)

    def _projects_dir_changed(self, d: str) -> None:
        from pathlib import Path

        self.home.projects_root = Path(d)
        self.home.refresh()

    def report_problem(self) -> None:
        from musiparts.core.report import issue_url

        QDesktopServices.openUrl(QUrl(issue_url(self.status_msg.text())))

    def share_corrections(self) -> None:
        from musiparts.gui.share import share_dialog

        share_dialog(self, self.log)

    def _update_nav(self) -> None:
        has = self.project is not None and bool(self.project.stems)
        self.nav_btns["tracks"].setEnabled(has)
        self.nav_btns["scores"].setEnabled(has)

    # ------------------------------------------------------------------ tâches de fond
    def run_task(self, title: str, fn, on_done, on_item=None, on_fail=None) -> Worker | None:
        if self.busy:
            QMessageBox.information(self, "Traitement en cours", "Un traitement est déjà en cours. Attendez qu'il se termine ou annulez-le.")
            return None
        from musiparts.core.download import CANCEL

        CANCEL.clear()
        self.busy = True
        self.home.set_busy(True)
        self.status_msg.setText(title)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.cancel_btn.setEnabled(True)
        self.cancel_btn.setText("Annuler")
        self.cancel_btn.setVisible(True)
        self.pct.setText("0 %")
        w = Worker(fn)
        w.progress.connect(self._on_progress)
        if on_item:
            w.item.connect(on_item)

        def finish():
            self.busy = False
            self.home.set_busy(False)
            self.progress.setVisible(False)
            self.cancel_btn.setVisible(False)
            from musiparts.core.download import CANCEL
            CANCEL.clear()
            self.pct.setText("")
            if w in self.workers:
                self.workers.remove(w)

        def ok(res):
            finish()
            self.status_msg.setText("Terminé")
            on_done(res)

        def ko(msg):
            from musiparts.core.download import CANCEL

            cancelled = CANCEL.is_set()
            finish()
            self.status_msg.setText("Annulé" if cancelled else "Échec")
            if on_fail:
                on_fail(msg)
            if not cancelled:
                QMessageBox.warning(self, "Un problème est survenu", msg)

        w.done.connect(ok)
        w.failed.connect(ko)
        self.workers.append(w)
        w.start()
        return w

    def cancel_task(self) -> None:
        from musiparts.core.download import CANCEL

        CANCEL.set()
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setText("Annulation…")
        self.status_msg.setText("Annulation en cours…")

    def _on_progress(self, p: float, msg: str) -> None:
        self.progress.setValue(int(p * 1000))
        self.pct.setText(f"{int(p * 100)} %")
        if msg:
            self.status_msg.setText(msg)

    # ------------------------------------------------------------------ import + séparation
    def resume_project(self, project: Project) -> None:
        """Morceau importé mais pas séparé (traitement annulé) : on relance la séparation."""
        r = QMessageBox.question(self, "Reprendre ce morceau",
                                 f"« {project.title} » n'a pas encore été séparé.\n\n"
                                 "Lancer la séparation avec le mode sélectionné ?")
        if r == QMessageBox.StandardButton.Yes:
            self.request_import("", self.home.mode(), False, existing=project)

    def delete_projects(self, folders: list) -> None:
        import shutil
        from pathlib import Path

        n = len(folders)
        what = "ce projet" if n == 1 else f"ces {n} projets"
        r = QMessageBox.question(self, "Supprimer", f"Supprimer définitivement {what} (pistes, corrections et "
                                 "partitions) ?\n\nLe journal d'apprentissage est gardé.")
        if r != QMessageBox.StandardButton.Yes:
            return
        failed = []
        for f in folders:
            f = Path(f)
            if self.project is not None and Path(self.project.folder).resolve() == f.resolve():
                self.tracks_player.stop()
                self.scores_player.pause()
                self.project = None
                self._update_nav()
            shutil.rmtree(f, ignore_errors=True)
            if f.exists():
                failed.append(f.name)
        self.home.refresh()
        if failed:
            QMessageBox.warning(self, "Suppression incomplète",
                                "Certains fichiers sont encore utilisés et n'ont pas pu être supprimés :\n"
                                + "\n".join(failed[:10]) + "\n\nFermez MusiParts puis réessayez.")
        else:
            self.status_msg.setText(f"{n} projet(s) supprimé(s)")

    def request_import(self, source: str, mode: str, manual: bool = False, existing: Project | None = None) -> None:
        """Haute qualité : on demande d'abord le choix des instruments et le nombre de pistes."""
        target = 0
        if mode in ("quality", "max"):
            from musiparts.gui.dialogs import QualityOptionsDialog

            dlg = QualityOptionsDialog(0, bool(self.log.get_pref("last_manual", False)), self)
            if not dlg.exec():
                return
            manual, target = dlg.values()
            self.log.set_pref("last_target_tracks", target)
            self.log.set_pref("last_manual", manual)
        self.start_import(source, mode, manual, existing=existing, target=target)

    def start_import(self, source: str, mode: str, manual: bool = False, existing: Project | None = None,
                     target: int = 0) -> None:
        engine, log = self.engine, self.log

        def import_job(progress, emit):
            if existing is not None:
                proj = existing
            else:
                title = "Import" if is_url(source) else source
                proj = Project.create(default_projects_dir(), title.split("/")[-1].split("\\")[-1].rsplit(".", 1)[0])
                res = import_source(source, proj.source_wav, lambda p, m: progress(p * (0.6 if manual else 0.15), m))
                proj.title, proj.source = res.title, res.source
                from musiparts.core.audio import source_quality

                proj.quality_note = source_quality(proj.source_wav)[1]
                proj.save()
            if manual:
                detect_instruments(proj, lambda p, m: progress(0.6 + p * 0.4, m))
                return proj
            separate(proj, None, progress, 0.15)
            return proj

        def separate(proj, selected, progress, lo):
            engine.separate(proj, mode, lambda p, m: progress(lo + p * (0.97 - lo), m), selected=selected,
                            feedback=log, target_tracks=target or None)
            progress(0.97, "Recherche des zones douteuses…")
            D.compute_project_doubts(proj, log.doubt_threshold("separation"))
            progress(1.0, "Terminé")

        def failed(_msg):
            self.home.refresh()     # le morceau importé reste dans la liste : un clic relance la séparation

        if not manual:
            self.run_task("Import du morceau…", import_job, self.open_project, on_fail=failed)
            return

        def picked(proj):
            dlg = InstrumentPickerDialog(proj.detected, suggested_instruments(proj.detected), self)
            if not dlg.exec():
                self.status_msg.setText("Séparation annulée (le morceau est gardé dans les projets récents)")
                return
            sel = dlg.selected()
            log.set_pref("last_manual_selection", sel)
            self.run_task("Séparation avec les instruments choisis…",
                          lambda progress, emit: (separate(proj, sel, progress, 0.0), proj)[1], self.open_project,
                          on_fail=failed)

        self.run_task("Import et reconnaissance des instruments…", import_job, picked, on_fail=failed)

    def open_project(self, project: Project, page: int = 2) -> None:
        self.project = project
        if getattr(project, "quality_note", ""):
            from PySide6.QtCore import QTimer

            QTimer.singleShot(0, lambda: self.status_msg.setText("⚠ " + project.quality_note))
        tracks = {k: project.load_stem(k) for k in project.visible()}
        self.tracks_player.set_tracks(tracks)
        self.tracks.load(project, tracks)
        self.scores.load(project)
        self._update_nav()
        self._go(page)

    def reload_project(self) -> None:
        if self.project:
            self.open_project(Project.load(self.project.folder), self.stack.currentIndex())

    # ------------------------------------------------------------------ actions sur les pistes
    def stem_action(self, key: str, action: str, arg: str) -> None:
        if not self.project or key not in self.project.stems:
            return
        p, log, engine = self.project, self.log, self.engine
        self.tracks_player.pause()
        if action == "rename":
            dlg = RenameDialog(p.stems[key], self)
            if dlg.exec():
                inst, name = dlg.result_values()
                actions.rename_stem(p, key, inst, name, log)
                self.reload_project()
                self.status_msg.setText("Piste renommée")
        elif action == "split":
            dlg = SplitDialog(p, key, self.tracks_player, self)
            if dlg.exec() and dlg.parts:
                lo, hi = dlg.choice()
                parts = dlg.parts
                self.run_task("Division de la piste…",
                              lambda progress, emit: actions.apply_split(p, key, parts, lo, hi, feedback=log),
                              lambda _r: self._after_structure_change("Piste divisée en deux"))
        elif action == "merge":
            actions.merge_stems(p, key, arg, log)
            self._after_structure_change("Pistes fusionnées")
        elif action == "unhide":
            actions.unhide_stem(p, key, log)
            self._after_structure_change("Piste remise")
        elif action == "lead_backing":
            if QMessageBox.question(self, "Voix principale et chœurs",
                                    "Ce calcul est lent sur processeur (plusieurs minutes par minute de musique) et "
                                    "télécharge environ 900 Mo la première fois. Continuer ?") != QMessageBox.StandardButton.Yes:
                return
            self.run_task("Voix principale / chœurs…",
                          lambda progress, emit: actions.split_lead_backing(p, key, engine, progress),
                          lambda r: self._after_structure_change("Chœurs séparés" if r else
                                                                 "Pas de chœurs trouvés dans cette piste"))
        elif action == "drum_detail":
            if QMessageBox.question(self, "Batterie détaillée",
                                    "Ce calcul est lent sur processeur (2 à 3 minutes par minute de musique) et "
                                    "télécharge environ 440 Mo la première fois. Il améliore la partition de "
                                    "batterie. Continuer ?") != QMessageBox.StandardButton.Yes:
                return
            self.run_task("Batterie détaillée…",
                          lambda progress, emit: actions.detail_drums(p, key, engine, progress),
                          lambda r: self._after_structure_change(
                              f"Batterie détaillée : {len(r)} éléments. Retranscris la batterie pour en profiter."))
        elif action == "export":
            from PySide6.QtWidgets import QFileDialog

            path, _ = QFileDialog.getSaveFileName(self, "Exporter la piste",
                                                  f"{p.title} - {p.stems[key].label}.wav", "WAV (*.wav)")
            if path:
                audio.save(__import__("pathlib").Path(path), p.load_stem(key))
                self.status_msg.setText(f"Piste exportée : {path}")

    def _after_structure_change(self, msg: str) -> None:
        if self.project:
            self.project.doubts = {k: v for k, v in self.project.doubts.items() if k in self.project.stems}
            self.project.save()
        self.reload_project()
        self.status_msg.setText(msg)

    def review_done(self, key: str, a: float, b: float, score: float, verdict: str) -> None:
        if not self.project:
            return
        self.log.add_review(self.project.title, "separation", key, a, b, score, verdict)
        self.project.doubts[key] = D.remove_zone(self.project.doubts.get(key, []), a, b)
        self.project.save()
        self.tracks.refresh_doubts()
        self.status_msg.setText("Vérification enregistrée" if verdict == "ok" else "Correction enregistrée")

    # ------------------------------------------------------------------ corrections
    def flag_separation(self, stem: str, start: float, end: float) -> None:
        if not self.project:
            return
        if self.busy:
            QMessageBox.information(self, "Traitement en cours", "Un traitement est déjà en cours. Attendez qu'il se termine ou annulez-le.")
            return
        self.tracks_player.pause()
        dlg = SeparationFlagDialog(self.project, stem, start, end, self.engine, self.log, self.tracks_player, self)
        ok = dlg.exec()
        if ok and dlg.special:
            self.stem_action(stem, "split" if dlg.special == "mixed" else "rename", "")
            return
        if ok and dlg.chosen is not None:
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
                cur = self.tracks._current_doubt
                if cur and cur[0] == stem and cur[1][0] == start:
                    self.review_done(stem, start, end, cur[1][2], "corrected")
                    self.tracks._current_doubt = None
                    self.tracks.review_bar.setVisible(False)
                for k in updated:
                    self.project.doubts[k] = D.remove_zone(self.project.doubts.get(k, []), start, end)
                self.project.save()
                self.tracks.refresh_doubts()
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
