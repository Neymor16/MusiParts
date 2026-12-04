"""Page « Partitions » : transcrire chaque piste, voir la partition, corriger les notes, exporter."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from PySide6.QtCore import QByteArray, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QHBoxLayout, QListWidget, QListWidgetItem,
                               QMessageBox, QPushButton, QScrollArea, QTabWidget, QVBoxLayout, QWidget)

from musiparts.core import synth
from musiparts.core.audio import SR
from musiparts.core.project import Project, stem_color, stem_label
from musiparts.core.transcriber import (Transcription, export_score, learned_params, preset_for,
                                        transcribe)
from musiparts.gui.dialogs import TranscriptionFlagDialog
from musiparts.gui.widgets import PianoRoll, fmt_time, label
from musiparts.paths import musescore_exe

NOTES_KEY = "__notes__"


def _dot_icon(color: str):
    from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap

    pm = QPixmap(14, 14)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(1, 1, 12, 12)
    p.end()
    return QIcon(pm)


class ScoresPage(QWidget):
    def __init__(self, player, log, runner, parent=None):
        super().__init__(parent)
        self.setObjectName("Page")
        self.player = player
        self.log = log
        self.run = runner                 # runner(titre, fonction, on_done)
        self.project: Project | None = None
        self.stem: str | None = None
        self.tr: Transcription | None = None
        self.files: dict[str, Path] = {}
        self.svgs: list[str] = []
        self._stem_audio: np.ndarray | None = None

        root = QHBoxLayout(self)
        root.setContentsMargins(36, 30, 36, 20)
        root.setSpacing(18)

        # ---- colonne gauche : pistes
        left = QVBoxLayout()
        left.addWidget(label("Partitions", "H1"))
        left.addWidget(label("Choisis une piste à transcrire.", "Dim"))
        self.list = QListWidget()
        self.list.setFixedWidth(250)
        self.list.currentItemChanged.connect(self._on_select)
        left.addWidget(self.list, 1)
        self.all_btn = QPushButton("Tout transcrire")
        self.all_btn.clicked.connect(self._transcribe_all)
        left.addWidget(self.all_btn)
        root.addLayout(left)

        # ---- zone principale
        main = QVBoxLayout()
        main.setSpacing(10)
        head = QHBoxLayout()
        titles = QVBoxLayout()
        self.title = label("—", "H2")
        self.info = label("", "Small")
        titles.addWidget(self.title)
        titles.addWidget(self.info)
        head.addLayout(titles, 1)
        self.tr_btn = QPushButton("Transcrire")
        self.tr_btn.setObjectName("Primary")
        self.tr_btn.clicked.connect(self._transcribe_current)
        head.addWidget(self.tr_btn)
        main.addLayout(head)

        bar = QHBoxLayout()
        self.play_btn = QPushButton("▶")
        self.play_btn.setObjectName("Play")
        self.play_btn.clicked.connect(self.player.toggle)
        self.time = label("0:00.0", "Dim")
        self.hear_track = QCheckBox("Piste")
        self.hear_track.setChecked(True)
        self.hear_track.toggled.connect(self._audible)
        self.hear_notes = QCheckBox("Notes transcrites")
        self.hear_notes.setChecked(True)
        self.hear_notes.toggled.connect(self._audible)
        self.flag_btn = QPushButton("⚑ Signaler une erreur")
        self.flag_btn.setObjectName("Flag")
        self.flag_btn.setEnabled(False)
        self.flag_btn.setToolTip("Sélectionne une zone dans l'onglet Notes")
        self.flag_btn.clicked.connect(self._flag)
        bar.addWidget(self.play_btn)
        bar.addWidget(self.time)
        bar.addSpacing(10)
        bar.addWidget(label("Écouter :", "Dim"))
        bar.addWidget(self.hear_track)
        bar.addWidget(self.hear_notes)
        bar.addStretch(1)
        bar.addWidget(self.flag_btn)
        main.addLayout(bar)

        self.tabs = QTabWidget()
        # onglet partition
        self.score_scroll = QScrollArea()
        self.score_scroll.setWidgetResizable(True)
        self.score_host = QWidget()
        self.score_host.setStyleSheet("background: #f4f2ec; border-radius: 10px;")
        self.score_lay = QVBoxLayout(self.score_host)
        self.score_lay.setSpacing(16)
        self.score_scroll.setWidget(self.score_host)
        self.tabs.addTab(self.score_scroll, "Partition")
        # onglet notes
        notes_tab = QWidget()
        nl = QVBoxLayout(notes_tab)
        nl.addWidget(label("Glisse pour sélectionner une zone puis « ⚑ Signaler ». Clique une note pour la choisir : "
                           "Suppr l'efface, ↑/↓ la déplace d'un demi-ton, Maj+↑/↓ d'une octave.", "Small", wrap=True))
        self.roll = PianoRoll()
        self.roll.selectionChanged.connect(self._on_roll_sel)
        self.roll.seekRequested.connect(self.player.seek)
        self.roll.notesEdited.connect(self._on_edit)
        nl.addWidget(self.roll, 1)
        self.tabs.addTab(notes_tab, "Notes (édition)")
        main.addWidget(self.tabs, 1)

        exp = QHBoxLayout()
        exp.addWidget(label("Exporter :", "Dim"))
        self.exp_btns = []
        for txt, kind in (("PDF", "pdf"), ("MusicXML", "musicxml"), ("MIDI", "midi")):
            b = QPushButton(txt)
            b.clicked.connect(lambda _=False, k=kind: self._export(k))
            exp.addWidget(b)
            self.exp_btns.append(b)
        self.mscore_btn = QPushButton("Ouvrir dans MuseScore")
        self.mscore_btn.clicked.connect(self._open_musescore)
        exp.addWidget(self.mscore_btn)
        exp.addStretch(1)
        main.addLayout(exp)
        root.addLayout(main, 1)

        self.player.positionChanged.connect(self._on_pos)
        self.player.stateChanged.connect(lambda p: self.play_btn.setText("❚❚" if p else "▶"))
        self._sel = (0.0, 0.0)
        self._set_enabled(False)

    # ------------------------------------------------------------------ chargement
    def load(self, project: Project) -> None:
        self.project = project
        self.list.blockSignals(True)
        self.list.clear()
        for key in project.stems:
            it = QListWidgetItem()
            it.setData(Qt.ItemDataRole.UserRole, key)
            self.list.addItem(it)
        self.list.blockSignals(False)
        self._refresh_list()
        if self.list.count():
            self.list.setCurrentRow(0)

    def _refresh_list(self) -> None:
        if not self.project:
            return
        for i in range(self.list.count()):
            it = self.list.item(i)
            key = it.data(Qt.ItemDataRole.UserRole)
            sc = self.project.scores.get(key)
            status = f"{sc['notes']} notes" if sc else "pas encore transcrit"
            it.setText(f"{stem_label(key)}\n{status}")
            it.setIcon(_dot_icon(stem_color(key)))

    def _on_select(self, cur: QListWidgetItem | None, _prev=None) -> None:
        if not cur or not self.project:
            return
        self.player.stop()
        self.stem = cur.data(Qt.ItemDataRole.UserRole)
        name = preset_for(self.stem).name
        self.title.setText(stem_label(self.stem) if name == stem_label(self.stem)
                           else f"{stem_label(self.stem)}  ·  transcrit comme {name.lower()}")
        self._stem_audio = self.project.load_stem(self.stem)
        self.tr = Transcription.load(self.project, self.stem)
        self.tr_btn.setText("Refaire la transcription" if self.tr else "Transcrire")
        self._show()

    def _show(self) -> None:
        self._clear_score()
        dur = len(self._stem_audio) / SR if self._stem_audio is not None else 1.0
        if not self.tr:
            self.info.setText("Clique sur « Transcrire » pour créer la partition de cette piste.")
            self.roll.set_notes([], dur, stem_color(self.stem or ""))
            self.player.set_tracks({self.stem: self._stem_audio} if self.stem else {})
            self._set_enabled(False)
            return
        p = self.tr.params
        tempo = (self.project.tempo or 120) * p.tempo_factor
        self.info.setText(f"{len(self.tr.notes)} notes · tempo ≈ {tempo:.0f} BPM · "
                          f"grille {['', 'noire', 'croche', 'triolet', 'double croche'][min(p.grid, 4)]}")
        self.roll.set_notes(self.tr.notes, dur, stem_color(self.stem), drums=self.stem == "drums")
        self._load_player()
        self._set_enabled(True)
        self._render_score()

    def _load_player(self) -> None:
        n = len(self._stem_audio)
        notes_audio = synth.render_notes(self.tr.notes, n, drums=self.stem == "drums")
        self.player.set_tracks({self.stem: self._stem_audio, NOTES_KEY: notes_audio})
        self._audible()

    def synth_segment(self, notes, s: int, e: int) -> np.ndarray:
        shifted = [(a - s / SR, b - s / SR, p, v) for a, b, p, v in notes]
        return synth.render_notes(shifted, e - s, drums=self.stem == "drums")

    def _audible(self, *_a) -> None:
        self.player.muted = set()
        if not self.hear_track.isChecked() and self.stem:
            self.player.muted.add(self.stem)
        if not self.hear_notes.isChecked():
            self.player.muted.add(NOTES_KEY)

    def _set_enabled(self, on: bool) -> None:
        for b in self.exp_btns:
            b.setEnabled(on)
        self.mscore_btn.setEnabled(on and musescore_exe() is not None)
        self.mscore_btn.setToolTip("" if musescore_exe() else "MuseScore (gratuit) n'est pas installé")

    # ------------------------------------------------------------------ partition
    def _clear_score(self) -> None:
        while self.score_lay.count():
            w = self.score_lay.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.svgs = []

    def _render_score(self) -> None:
        project, tr = self.project, self.tr
        stem = self.stem

        def job(progress, emit):
            from musiparts.core.render import musicxml_to_svgs

            progress(0.2, "Mise en page de la partition…")
            files = export_score(project, tr)
            progress(0.7, "Dessin de la partition…")
            return stem, files, musicxml_to_svgs(files["musicxml"])

        self.run("Mise en page de la partition…", job, self._on_rendered)

    def _on_rendered(self, res) -> None:
        stem, files, svgs = res
        if stem != self.stem:
            return
        self._clear_score()
        self.files, self.svgs = files, svgs
        width = max(500, self.score_scroll.viewport().width() - 40)
        for svg in svgs:
            w = QSvgWidget()
            w.load(QByteArray(svg.encode("utf-8")))
            w.setFixedSize(width, int(width * 1.414))
            self.score_lay.addWidget(w, 0, Qt.AlignmentFlag.AlignHCenter)
        if not svgs:
            self.score_lay.addWidget(label("La partition est vide.", "Dim"))

    # ------------------------------------------------------------------ transcription
    def _transcribe_current(self) -> None:
        if not self.project or not self.stem:
            return
        project, stem, log = self.project, self.stem, self.log
        self.run(f"Transcription : {stem_label(stem)}…",
                 lambda progress, emit: transcribe(project, stem, learned_params(stem, log), progress),
                 self._after_transcribe)

    def _after_transcribe(self, tr: Transcription) -> None:
        self._refresh_list()
        if tr.stem == self.stem:
            self.tr = tr
            self.tr_btn.setText("Refaire la transcription")
            self._show()

    def _transcribe_all(self) -> None:
        if not self.project:
            return
        project, log = self.project, self.log
        keys = list(project.stems)

        def job(progress, emit):
            out = None
            for i, k in enumerate(keys):
                def sub(p, m, i=i, k=k):
                    progress((i + p) / len(keys), f"{stem_label(k)} : {m}" if m else "")
                out = transcribe(project, k, learned_params(k, log), sub)
                emit(out)
            return out

        self.run("Transcription de toutes les pistes…", job, lambda _r: self._on_select(self.list.currentItem()),
                 on_item=lambda _t: self._refresh_list())

    # ------------------------------------------------------------------ corrections
    def _on_roll_sel(self, a: float, b: float) -> None:
        self._sel = (a, b)
        self.flag_btn.setEnabled(b > a and self.tr is not None)

    def _flag(self) -> None:
        if not self.tr:
            return
        a, b = self._sel
        self.player.pause()
        dlg = TranscriptionFlagDialog(self.project, self.tr, a, b, self.log, self.player, self.synth_segment, self)
        dlg.previewNotes.connect(self._preview_ghost)
        if dlg.exec() and dlg.chosen:
            lab, params, octave, notes = dlg.chosen
            if lab.startswith(("Grille", "Tempo")):
                self.tr.params = params           # réglage global de mise en partition
            self.tr.notes = notes
            self.tr.save(self.project)
            self._refresh_list()
            self._show()
        self.roll.ghost = []
        self.roll.update()

    def _preview_ghost(self, notes: list) -> None:
        a, b = self._sel
        self.roll.ghost = [n for n in notes if a <= n[0] < b]
        self.roll.update()

    def _on_edit(self, action: str, detail: dict) -> None:
        if not self.tr:
            return
        self.tr.notes = sorted(self.roll.notes)
        self.tr.save(self.project)
        self.log.add_manual_edit(self.project.title, self.stem, self.stem, action, detail)
        self._load_player()
        self._refresh_list()
        self.info.setText(f"{len(self.tr.notes)} notes · modifié à la main")
        self._render_score()

    # ------------------------------------------------------------------ export
    def _export(self, kind: str) -> None:
        if not self.files:
            return
        dest = QFileDialog.getExistingDirectory(self, "Dossier d'export", str(Path.home()))
        if not dest:
            return
        src = self.files["musicxml"]
        if kind == "pdf":
            from musiparts.core.render import svgs_to_pdf

            out = Path(dest) / src.with_suffix(".pdf").name
            svgs_to_pdf(self.svgs, out)
        else:
            out = Path(dest) / self.files[kind].name
            shutil.copy2(self.files[kind], out)
        QMessageBox.information(self, "Export terminé", f"Fichier enregistré :\n{out}")
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(dest))))

    def _open_musescore(self) -> None:
        exe = musescore_exe()
        if exe and self.files.get("musicxml"):
            import subprocess

            subprocess.Popen([exe, str(self.files["musicxml"])])

    def _on_pos(self, t: float) -> None:
        self.time.setText(fmt_time(t))
        self.roll.playhead = t
        self.roll.update()
