"""Page « Partitions » : transcrire chaque piste, voir la partition, corriger les notes, exporter."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from PySide6.QtCore import QByteArray, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QHBoxLayout, QListWidget, QListWidgetItem,
                               QMessageBox, QPushButton, QScrollArea, QTabWidget, QVBoxLayout, QWidget)

from musiparts.core import synth
from musiparts.core.audio import SR
from musiparts.core import doubts as D
from musiparts.core.project import Project
from musiparts.core.transcriber import (Transcription, export_score, learn_tempo_change, learned_params,
                                        load_raw, note_confidence, preset_for, transcribe)
from musiparts.gui.dialogs import TranscriptionFlagDialog
from musiparts.gui.player import NotePreview
from musiparts.gui.widgets import PianoRoll, fmt_time, label
from musiparts.paths import musescore_exe

NOTES_KEY = "__notes__"


class ScorePageView(QSvgWidget):
    """Une page de partition, avec la ligne rouge de lecture et la zone sélectionnée par-dessus.

    Clic maintenu puis glisser : sélectionne un passage (signaux en fraction de la page)."""

    pressed = Signal(object, float, float)
    dragged = Signal(object, float, float)
    released = Signal(object, float, float)

    def __init__(self, svg: str, parent=None):
        super().__init__(parent)
        self.load(QByteArray(svg.encode("utf-8")))
        self.line = None            # (x, haut, bas) en fraction de la page
        self.sel_rects: list = []   # [(x0, x1, haut, bas)] en fraction de la page
        self.setCursor(Qt.CursorShape.IBeamCursor)

    def set_sel(self, rects: list) -> None:
        if rects != self.sel_rects:
            self.sel_rects = rects
            self.update()

    def _frac(self, ev):
        pos = ev.position()
        return pos.x() / max(1, self.width()), pos.y() / max(1, self.height())

    def mousePressEvent(self, ev) -> None:  # noqa: N802
        if ev.button() == Qt.MouseButton.LeftButton:
            self.pressed.emit(self, *self._frac(ev))

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802
        if ev.buttons() & Qt.MouseButton.LeftButton:
            self.dragged.emit(self, *self._frac(ev))

    def mouseReleaseEvent(self, ev) -> None:  # noqa: N802
        if ev.button() == Qt.MouseButton.LeftButton:
            self.released.emit(self, *self._frac(ev))

    def set_line(self, line) -> None:
        if line != self.line:
            self.line = line
            self.update()

    def paintEvent(self, ev) -> None:  # noqa: N802
        super().paintEvent(ev)
        if not self.line and not self.sel_rects:
            return
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QColor, QPainter, QPen

        W, H = self.width(), self.height()
        if self.sel_rects:
            p = QPainter(self)
            p.setPen(QPen(QColor(124, 92, 255, 200), 1.2))
            p.setBrush(QColor(124, 92, 255, 55))
            for x0, x1, top, bot in self.sel_rects:
                p.drawRoundedRect(QRectF(x0 * W, top * H, (x1 - x0) * W, (bot - top) * H), 4, 4)
            p.end()
        if not self.line:
            return
        x, top, bot = self.line
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(220, 30, 40, 220), 2.2))
        X = x * self.width()
        p.drawLine(int(X), int(top * self.height()), int(X), int(bot * self.height()))
        p.end()


def _clean_summary(before: list, after: list, zone) -> str:
    """Résumé lisible de ce que le Nettoyeur a changé."""
    b, a = set(before), set(after)
    gone, new = b - a, a - b
    moved = 0
    for n in list(new):          # même attaque : note corrigée (hauteur ou durée), pas ajoutée
        twin = next((o for o in gone if abs(o[0] - n[0]) < 1e-6), None)
        if twin is not None:
            gone.discard(twin)
            new.discard(n)
            moved += 1
    parts = []
    if gone:
        parts.append(f"{len(gone)} note(s) parasite(s) retirée(s)")
    if new:
        parts.append(f"{len(new)} note(s) oubliée(s) ajoutée(s)")
    if moved:
        parts.append(f"{moved} note(s) corrigée(s)")
    where = "passage nettoyé" if zone else "partition nettoyée"
    return f"{where} : " + (", ".join(parts) if parts else "rien à corriger") + "  (↶ pour revenir en arrière)"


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


KEYS = [(None, "Tonalité : auto")] + [
    (n, f"{maj} majeur / {mi} mineur ({abs(n)}{'♯' if n > 0 else '♭' if n < 0 else ''})")
    for n, maj, mi in [(-7, "Do♭", "la♭"), (-6, "Sol♭", "mi♭"), (-5, "Ré♭", "si♭"), (-4, "La♭", "fa"),
                       (-3, "Mi♭", "do"), (-2, "Si♭", "sol"), (-1, "Fa", "ré"), (0, "Do", "la"), (1, "Sol", "mi"),
                       (2, "Ré", "si"), (3, "La", "fa♯"), (4, "Mi", "do♯"), (5, "Si", "sol♯"), (6, "Fa♯", "ré♯"),
                       (7, "Do♯", "la♯")]]
TIME_SIGS = ["4/4", "3/4", "2/4", "6/8", "12/8", "5/4", "7/8", "2/2"]


def _safe_transcribe(project, stem, params, progress, log):
    from musiparts.core.score_errors import ScoreError

    try:
        return transcribe(project, stem, params, progress, log)
    except Exception as exc:  # noqa: BLE001
        raise ScoreError.wrap(exc, "transcription") from exc


class ScoresPage(QWidget):
    renameRequested = Signal(str)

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
        self.pages: list = []
        self._cursor, self._tmap = [], None
        self._stem_audio: np.ndarray | None = None

        root = QHBoxLayout(self)
        root.setContentsMargins(36, 30, 36, 20)
        root.setSpacing(18)

        # ---- colonne gauche : pistes
        left = QVBoxLayout()
        left.addWidget(label("Partitions", "H1"))
        left.addWidget(label("Pistes du morceau", "Dim"))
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
        self.inst_btn = QPushButton("Changer d'instrument")
        self.inst_btn.setToolTip("Corriger l'instrument : la clé et la transposition s'adaptent")
        self.inst_btn.clicked.connect(lambda: self.stem and self.renameRequested.emit(self.stem))
        head.addWidget(self.inst_btn)
        self.tr_btn = QPushButton("Transcrire")
        self.tr_btn.setObjectName("Primary")
        self.tr_btn.clicked.connect(self._transcribe_current)
        head.addWidget(self.tr_btn)
        main.addLayout(head)

        # réglages de la partition (tempo, mesure, tonalité)
        from PySide6.QtWidgets import QComboBox, QDoubleSpinBox

        sr = QHBoxLayout()
        sr.addWidget(label("Tempo", "Dim"))
        self.tempo = QDoubleSpinBox()
        self.tempo.setRange(30, 300)
        self.tempo.setDecimals(0)
        self.tempo.setSuffix(" BPM")
        self.tempo.setKeyboardTracking(False)
        self.tempo.valueChanged.connect(self._tempo_changed)
        sr.addWidget(self.tempo)
        for txt, f in (("×2", 2.0), ("÷2", 0.5)):
            b = QPushButton(txt)
            b.setObjectName("Tool")
            b.setFixedWidth(46)
            b.clicked.connect(lambda _=False, f=f: self.tempo.setValue(round(self.tempo.value() * f)))
            sr.addWidget(b)
        sr.addSpacing(10)
        sr.addWidget(label("Mesure", "Dim"))
        self.timesig = QComboBox()
        self.timesig.addItems(TIME_SIGS)
        self.timesig.currentTextChanged.connect(self._settings_changed)
        sr.addWidget(self.timesig)
        self.keysig = QComboBox()
        for n, txt in KEYS:
            self.keysig.addItem(txt, n)
        self.keysig.currentIndexChanged.connect(self._settings_changed)
        sr.addWidget(self.keysig)
        self.downbeat = QPushButton("Caler le 1er temps")
        self.downbeat.setToolTip("Cale les barres de mesure sur la position de lecture actuelle")
        self.downbeat.clicked.connect(self._set_downbeat)
        sr.addWidget(self.downbeat)
        sr.addStretch(1)
        main.addLayout(sr)
        self._loading_settings = False

        bar = QHBoxLayout()
        self.play_btn = QPushButton("▶")
        self.play_btn.setObjectName("Play")
        self.play_btn.clicked.connect(self.player.toggle)
        self.time = label("0:00.0", "Dim")
        self.hear_track = QCheckBox("Enregistrement")
        self.hear_track.setToolTip("La piste séparée, telle qu'elle a été extraite du morceau")
        self.hear_track.setChecked(True)
        self.hear_track.toggled.connect(self._audible)
        self.hear_notes = QCheckBox("Partition")
        self.hear_notes.setToolTip("La partition jouée avec le son de l'instrument")
        self.hear_notes.setChecked(True)
        self.hear_notes.toggled.connect(self._audible)
        self.clean_btn = QPushButton("🧹  Nettoyeur")
        self.clean_btn.setObjectName("Primary")
        self.clean_btn.setToolTip("Compare la partition à l'enregistrement et la met au propre : notes parasites,\n"
                                  "notes oubliées, octaves, tonalité, petits silences inutiles.\n"
                                  "Agit sur le passage sélectionné (clic maintenu sur la partition),\n"
                                  "ou sur toute la partition si rien n'est sélectionné.")
        self.clean_btn.clicked.connect(self._clean)
        self.back_btn = QPushButton("↶")
        self.back_btn.setToolTip("Revenir en arrière (annule la dernière modification, Ctrl+Z)")
        self.back_btn.setEnabled(False)
        self.clean_msg = label("", "Small")
        self.clean_msg.setWordWrap(True)
        self.flag_btn = QPushButton("⚑  Signaler")
        self.flag_btn.setObjectName("Flag")
        self.flag_btn.setEnabled(False)
        self.flag_btn.setToolTip("Signaler une erreur sur le passage sélectionné (clic maintenu sur la partition)")
        self.flag_btn.clicked.connect(self._flag)
        bar.addWidget(self.play_btn)
        bar.addWidget(self.time)
        bar.addSpacing(10)
        bar.addWidget(label("Écouter", "Dim"))
        bar.addWidget(self.hear_track)
        bar.addWidget(self.hear_notes)
        bar.addStretch(1)
        bar.addWidget(self.clean_btn)
        bar.addWidget(self.back_btn)
        bar.addSpacing(6)
        bar.addWidget(self.flag_btn)
        for btn, longest in ((self.clean_btn, "🧹  Nettoyer la zone"), (self.flag_btn, "⚑  Signaler")):
            btn.setMinimumWidth(btn.fontMetrics().horizontalAdvance(longest) + 44)
        main.addLayout(bar)
        main.addWidget(self.clean_msg)
        self.clean_msg.setVisible(False)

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
        # onglet édition
        notes_tab = QWidget()
        nl = QVBoxLayout(notes_tab)
        nl.setSpacing(8)
        tools = QHBoxLayout()
        tools.setSpacing(6)
        self.tool_select = QPushButton("Sélection")
        self.tool_draw = QPushButton("Crayon")
        for b, mode, tip in ((self.tool_select, "select", "Choisir, déplacer et allonger les notes"),
                             (self.tool_draw, "draw", "Cliquer pour ajouter une note")):
            b.setCheckable(True)
            b.setObjectName("Tool")
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, m=mode: self._set_tool(m))
            tools.addWidget(b)
        self.tool_select.setChecked(True)
        tools.addSpacing(12)
        self.undo_btn = QPushButton("↶")
        self.undo_btn.setToolTip("Annuler la dernière modification (Ctrl+Z)")
        self.redo_btn = QPushButton("↷")
        self.redo_btn.setToolTip("Rétablir (Ctrl+Y)")
        for b in (self.undo_btn, self.redo_btn):
            b.setObjectName("Tool")
            b.setFixedWidth(38)
            tools.addWidget(b)
        tools.addSpacing(12)
        self.del_btn = QPushButton("Supprimer")
        self.del_btn.setToolTip("Supprimer la note choisie (Suppr)")
        self.oct_down = QPushButton("Octave −")
        self.oct_up = QPushButton("Octave +")
        self.oct_down.setToolTip("Descendre la note d'une octave (Maj+↓)")
        self.oct_up.setToolTip("Monter la note d'une octave (Maj+↑)")
        for b in (self.del_btn, self.oct_down, self.oct_up):
            b.setObjectName("Tool")
            tools.addWidget(b)
        tools.addStretch(1)
        self.note_lab = label("", "Dim")
        tools.addWidget(self.note_lab)
        nl.addLayout(tools)
        self.zoom_out = QPushButton("−")
        self.zoom_in = QPushButton("+")
        self.zoom_fit = QPushButton("Ajuster")
        for b in (self.zoom_out, self.zoom_in):
            b.setFixedWidth(34)
        self.zoom_out.setToolTip("Dézoomer (Ctrl + molette)")
        self.zoom_in.setToolTip("Zoomer (Ctrl + molette)")
        self.zoom_fit.setToolTip("Afficher toute la piste")
        for b in (self.zoom_out, self.zoom_in, self.zoom_fit):
            b.setObjectName("Tool")

        self.roll = PianoRoll()
        self.roll.setToolTip("")
        self.roll.selectionChanged.connect(self._on_roll_sel)
        self.roll.seekRequested.connect(self.player.seek)
        self.roll.notesEdited.connect(self._on_edit)
        self.roll.notePreview.connect(self._preview_note)
        self.roll.noteSelected.connect(self._on_note_selected)
        self.roll.historyChanged.connect(self._on_history)
        self.undo_btn.clicked.connect(self.roll.undo)
        self.back_btn.clicked.connect(self.roll.undo)
        self.redo_btn.clicked.connect(self.roll.redo)
        self.del_btn.clicked.connect(self.roll.delete_selected)
        self.oct_down.clicked.connect(lambda: self.roll.transpose_selected(-12))
        self.oct_up.clicked.connect(lambda: self.roll.transpose_selected(12))
        self.zoom_in.clicked.connect(lambda: self._zoom(1.5))
        self.zoom_out.clicked.connect(lambda: self._zoom(1 / 1.5))
        self.zoom_fit.clicked.connect(lambda: self.roll.set_zoom(0))
        self.roll_scroll = QScrollArea()
        self.roll_scroll.setWidgetResizable(True)
        self.roll_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.roll_scroll.setWidget(self.roll)
        nl.addWidget(self.roll_scroll, 1)

        foot = QHBoxLayout()
        foot.addWidget(label("Zoom", "Dim"))
        foot.addWidget(self.zoom_out)
        foot.addWidget(self.zoom_in)
        foot.addWidget(self.zoom_fit)
        foot.addStretch(1)
        self.doubt_info = label("", "Dim")
        self.ok_doubt = QPushButton("Valider ce passage")
        self.ok_doubt.setToolTip("La transcription de ce passage est correcte")
        self.ok_doubt.clicked.connect(lambda: self._review("ok"))
        self.ok_doubt.setVisible(False)
        self.next_doubt = QPushButton("Passage à vérifier suivant")
        self.next_doubt.clicked.connect(self._next_doubt)
        foot.addWidget(self.doubt_info)
        foot.addWidget(self.ok_doubt)
        foot.addWidget(self.next_doubt)
        nl.addLayout(foot)
        self._update_note_tools()
        self.tabs.addTab(notes_tab, "Modifier les notes")
        main.addWidget(self.tabs, 1)

        exp = QHBoxLayout()
        exp.addWidget(label("Exporter", "Dim"))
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
        self._zones: list = []
        self._zone_i = -1
        self._current_zone = None
        self._note_preview = NotePreview(self)
        from PySide6.QtCore import QTimer

        self._edit_timer = QTimer(self)
        self._edit_timer.setSingleShot(True)
        self._edit_timer.setInterval(700)
        self._edit_timer.timeout.connect(self._apply_edits)
        self._render_worker = None
        self._render_again = False
        self._set_enabled(False)

    # ------------------------------------------------------------------ chargement
    def load(self, project: Project) -> None:
        self.project = project
        self.list.blockSignals(True)
        self.list.clear()
        for key in project.visible():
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
            status = f"{sc['notes']} notes" if sc else "non transcrite"
            st = self.project.stems.get(key)
            if not st:
                continue
            it.setText(f"{st.label}\n{status}")
            it.setIcon(_dot_icon(st.color))

    def _on_select(self, cur: QListWidgetItem | None, _prev=None) -> None:
        if not cur or not self.project:
            return
        self.player.stop()
        self.clean_msg.setVisible(False)
        self._sel = (0.0, 0.0)
        self.roll.sel = None
        self.stem = cur.data(Qt.ItemDataRole.UserRole)
        st = self.project.stems[self.stem]
        name = preset_for(st.inst).name
        self.title.setText(st.label if name == st.label else f"{st.label}  ·  partition de {name.lower()}")
        self._load_settings()
        self._stem_audio = self.project.load_stem(self.stem)
        self.tr = Transcription.load(self.project, self.stem)
        self.tr_btn.setText("Refaire la transcription" if self.tr else "Transcrire")
        self._show()

    def _show(self) -> None:
        self._clear_score()
        dur = len(self._stem_audio) / SR if self._stem_audio is not None else 1.0
        if not self.tr:
            self.info.setText("Pas encore transcrite")
            self.roll.set_notes([], dur, self.project.stems[self.stem].color if self.stem else "#888")
            self.roll.doubtful = set()
            self.roll.zones = []
            self.doubt_info.setText("")
            self.next_doubt.setVisible(False)
            self.player.set_tracks({self.stem: self._stem_audio} if self.stem else {})
            self._set_enabled(False)
            return
        self.info.setText(self._info_text())
        self.roll.set_notes(self.tr.notes, dur, self.project.stems[self.stem].color, drums=self.tr.inst == "drums")
        self._apply_grid()
        self._on_note_selected(None)
        self._compute_doubts()
        self._load_player()
        self._set_enabled(True)
        if not self.tr.notes:
            from musiparts.core.score_errors import empty_notes_error

            self._on_render_failed(empty_notes_error().message)
            return
        self._render_score()

    def _load_player(self) -> None:
        n = len(self._stem_audio)
        notes_audio = synth.render_notes(self.tr.notes, n, drums=self.tr.inst == "drums", program=self._program())
        self.player.set_tracks({self.stem: self._stem_audio, NOTES_KEY: notes_audio})
        self._audible()

    def synth_segment(self, notes, s: int, e: int) -> np.ndarray:
        shifted = [(a - s / SR, b - s / SR, p, v) for a, b, p, v in notes]
        return synth.render_notes(shifted, e - s, drums=bool(self.tr and self.tr.inst == "drums"),
                                  program=self._program())

    def _program(self) -> int:
        from musiparts.core import instruments as I

        inst = self.project.stems[self.stem].inst if self.project and self.stem in self.project.stems else "piano"
        return I.get(inst).program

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
        self.mscore_btn.setToolTip("" if musescore_exe() else "MuseScore n'est pas installé sur cet ordinateur")

    # ------------------------------------------------------------------ partition
    def _clear_score(self) -> None:
        while self.score_lay.count():
            w = self.score_lay.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.svgs = []
        self.pages = []
        self._cursor, self._tmap = [], None

    def _render_score(self, quiet: bool = False) -> None:
        """Met en page la partition. `quiet` : après une modification, en arrière-plan sans bloquer."""
        project, tr = self.project, self.tr
        stem = self.stem

        def job(progress, emit):
            from musiparts.core.render import musicxml_render
            from musiparts.core.score_errors import ScoreError
            from musiparts.core.transcriber import score_time_map

            progress(0.2, "Mise en page de la partition…")
            files = export_score(project, tr)
            progress(0.7, "Dessin de la partition…")
            try:
                svgs, cursor = musicxml_render(files["musicxml"])
            except Exception as exc:  # noqa: BLE001
                raise ScoreError.wrap(exc, "dessin") from exc
            try:
                tmap = None if files.get("simplified") else score_time_map(project, tr)
            except Exception:  # noqa: BLE001
                tmap = None
            return stem, files, svgs, (cursor, tmap)

        if not quiet:
            self.run("Mise en page de la partition…", job, self._on_rendered, on_fail=self._on_render_failed)
            return
        if self._render_worker is not None and self._render_worker.isRunning():
            self._render_again = True
            return
        from musiparts.gui.workers import Worker

        w = Worker(job)
        w.done.connect(self._on_rendered)
        w.failed.connect(self._on_render_failed)
        w.finished.connect(self._render_finished)
        self._render_worker = w
        self.info.setText(f"{len(tr.notes)} notes  ·  mise à jour de la partition…")
        w.start()

    def _on_rendered(self, res) -> None:
        stem, files, svgs, (cursor, tmap) = res
        if stem != self.stem:
            return
        self._clear_score()
        self.files, self.svgs = files, svgs
        self._cursor, self._tmap = cursor, tmap
        width = max(500, self.score_scroll.viewport().width() - 40)
        if files.get("simplified"):
            note = label("Partition écrite en version simplifiée : le rythme exact ne pouvait pas être noté. "
                         "Vérifiez le tempo et la mesure.", "Small", wrap=True)
            note.setStyleSheet("color: #7a5a14; padding: 8px 14px;")
            self.score_lay.addWidget(note)
        for svg in svgs:
            w = ScorePageView(svg)
            w.pressed.connect(self._page_pressed)
            w.dragged.connect(self._page_dragged)
            w.released.connect(self._page_released)
            w.setFixedSize(width, int(width * 1.414))
            self.score_lay.addWidget(w, 0, Qt.AlignmentFlag.AlignHCenter)
            self.pages.append(w)
        self._update_score_line(self.player.position)
        self._show_score_sel()
        self._update_clean_btn()
        if self.tr:
            self.info.setText(self._info_text())

    def _update_score_line(self, t: float) -> None:
        """Ligne rouge sur la partition, au même rythme que la lecture ; la page suit."""
        if not self.pages:
            return
        hit = None
        if self._cursor and self._tmap is not None and len(self._tmap[0]) and t > 0:
            from musiparts.core.render import cursor_at

            ts, qs = self._tmap
            if ts[0] - 0.05 <= t <= ts[-1] + 0.5:
                hit = cursor_at(self._cursor, float(np.interp(t, ts, qs)))
        for i, w in enumerate(self.pages):
            w.set_line(hit[1:] if hit and hit[0] == i else None)
        if hit and self.player.playing and self.tabs.currentIndex() == 0 and hit[0] < len(self.pages):
            w = self.pages[hit[0]]
            y = int(w.y() + (hit[2] + hit[3]) / 2 * w.height())
            self.score_scroll.ensureVisible(int(w.x() + hit[1] * w.width()), y, 40,
                                            self.score_scroll.viewport().height() // 3)

    def _info_text(self) -> str:
        p = self.tr.params
        tempo = (self.project.tempo or 120) * p.tempo_factor
        grid = ["", "noire", "croche", "triolet", "double croche"][min(p.grid, 4)]
        return f"{len(self.tr.notes)} notes  ·  {tempo:.0f} BPM  ·  rythme à la {grid}"

    def _render_finished(self) -> None:
        self._render_worker = None
        if self._render_again:
            self._render_again = False
            self._render_score(quiet=True)

    def _on_render_failed(self, msg: str) -> None:
        """Affiche l'erreur dans la zone de la partition (cause + solution), pas seulement dans une fenêtre."""
        self._clear_score()
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(30, 30, 30, 30)
        title, _, rest = msg.partition("\n")
        t = label(title, "H2")
        t.setStyleSheet("color: #2b2b2b;")
        lay.addWidget(t)
        body = label(rest.strip(), "", wrap=True)
        body.setStyleSheet("color: #3a3a3a;")
        lay.addWidget(body)
        lay.addStretch(1)
        self.score_lay.addWidget(box)
        if self.tr:
            self.info.setText(f"{len(self.tr.notes)} notes  ·  partition non générée")

    # ------------------------------------------------------------------ transcription
    def _transcribe_current(self) -> None:
        if not self.project or not self.stem:
            return
        project, stem, log = self.project, self.stem, self.log
        inst = project.stems[stem].inst
        self.run(f"Transcription : {project.stems[stem].label}…",
                 lambda progress, emit: _safe_transcribe(project, stem, learned_params(inst, log), progress, log),
                 self._after_transcribe)

    def _after_transcribe(self, tr: Transcription) -> None:
        self._raw_key = None
        self._refresh_list()
        if tr.stem == self.stem:
            self.tr = tr
            self.tr_btn.setText("Refaire la transcription")
            self._show()

    def _transcribe_all(self) -> None:
        if not self.project:
            return
        project, log = self.project, self.log
        keys = project.visible()

        def job(progress, emit):
            out = None
            for i, k in enumerate(keys):
                lab = project.stems[k].label

                def sub(p, m, i=i, lab=lab):
                    progress((i + p) / len(keys), f"{lab} : {m}" if m else "")
                out = _safe_transcribe(project, k, learned_params(project.stems[k].inst, log), sub, log)
                emit(out)
            return out

        self.run("Transcription de toutes les pistes…", job, lambda _r: self._on_select(self.list.currentItem()),
                 on_item=lambda _t: self._refresh_list())

    # ------------------------------------------------------------------ corrections
    def _on_roll_sel(self, a: float, b: float) -> None:
        self._sel = (a, b)
        self.flag_btn.setEnabled(b > a and self.tr is not None)
        self._show_score_sel()
        self._update_clean_btn()

    def _update_clean_btn(self) -> None:
        a, b = self._sel
        self.clean_btn.setText("🧹  Nettoyer la zone" if b > a else "🧹  Nettoyeur")
        self.clean_btn.setEnabled(self.tr is not None)

    # ------------------------------------------------------------------ sélection sur la partition
    def _systems(self, page: int) -> list[list[tuple]]:
        """Repères de la page regroupés par ligne (système), dans l'ordre de lecture."""
        rows: dict[tuple, list] = {}
        for c in self._cursor:
            if c[1] == page:
                rows.setdefault((round(c[3], 4), round(c[4], 4)), []).append(c)
        return [sorted(v, key=lambda c: c[0]) for _k, v in sorted(rows.items())]

    def _point_to_q(self, page: int, fx: float, fy: float) -> float | None:
        rows = self._systems(page)
        if not rows:
            return None
        row = min(rows, key=lambda r: 0.0 if r[0][3] <= fy <= r[0][4] else min(abs(fy - r[0][3]), abs(fy - r[0][4])))
        xs = [c[2] for c in row]
        qs = [c[0] for c in row]
        if fx <= xs[0]:
            return qs[0]
        if fx >= xs[-1]:
            after = [c[0] for c in self._cursor if c[0] > qs[-1]]
            return min(after) if after else qs[-1] + 1.0
        return float(np.interp(fx, xs, qs))

    def _q_to_t(self, q: float) -> float:
        ts, qs = self._tmap
        return float(np.interp(q, qs, ts))

    def _t_to_q(self, t: float) -> float:
        ts, qs = self._tmap
        return float(np.interp(t, ts, qs))

    def _score_ready(self) -> bool:
        return bool(self.pages and self._cursor and self._tmap is not None and len(self._tmap[0]))

    def _page_pressed(self, w, fx: float, fy: float) -> None:
        if not self._score_ready() or w not in self.pages:
            return
        q = self._point_to_q(self.pages.index(w), fx, fy)
        self._drag = (q, q) if q is not None else None

    def _page_dragged(self, w, fx: float, fy: float) -> None:
        if not getattr(self, "_drag", None) or w not in self.pages:
            return
        q = self._point_to_q(self.pages.index(w), fx, fy)
        if q is None:
            return
        self._drag = (self._drag[0], q)
        a, b = sorted(self._drag)
        self._set_sel_times(self._q_to_t(a), self._q_to_t(b))

    def _page_released(self, w, fx: float, fy: float) -> None:
        d = getattr(self, "_drag", None)
        self._drag = None
        if not d:
            return
        a, b = sorted(d)
        if b - a < 0.25:                 # simple clic : on efface la sélection et la lecture part de là
            self._set_sel_times(0.0, 0.0)
            self.player.seek(self._q_to_t(a))
            return
        self._set_sel_times(self._q_to_t(a), self._q_to_t(b))

    def _set_sel_times(self, a: float, b: float) -> None:
        self.roll.sel = (a, b) if b > a else None
        self.roll.update()
        self._on_roll_sel(a, b)

    def _show_score_sel(self) -> None:
        a, b = getattr(self, "_sel", (0.0, 0.0))
        if not self._score_ready() or b <= a:
            for w in self.pages:
                w.set_sel([])
            return
        qa, qb = self._t_to_q(a), self._t_to_q(b)
        for pi, w in enumerate(self.pages):
            rects = []
            for row in self._systems(pi):
                inside = [c for c in row if qa - 1e-6 <= c[0] < qb]
                if not inside:
                    continue
                later = [c for c in row if c[0] >= qb]
                x0 = inside[0][2] - 0.012
                x1 = (later[0][2] - 0.006) if later else max(c[2] for c in row) + 0.03
                rects.append((max(0.0, x0), min(1.0, x1), inside[0][3], inside[0][4]))
            w.set_sel(rects)

    # ------------------------------------------------------------------ nettoyeur
    def _clean(self) -> None:
        from musiparts.core.transcriber import auto_clean

        if not self.tr or not self.project or not self.stem:
            return
        if self.tr.inst == "drums":
            QMessageBox.information(self, "Nettoyeur", "Le Nettoyeur ne s'applique pas à la batterie.")
            return
        raw = self._raw()
        if raw is None:
            QMessageBox.information(self, "Nettoyeur", "L'analyse de l'enregistrement est introuvable pour cette "
                                    "piste : cliquez sur « Refaire la transcription », puis relancez le Nettoyeur.")
            return
        a, b = self._sel
        whole = b <= a
        if whole:
            r = QMessageBox.question(
                self, "Nettoyer toute la partition ?",
                "Aucun passage n'est sélectionné : le Nettoyeur va analyser et mettre au propre toute la "
                "partition.\n\nVous pourrez revenir en arrière avec la flèche ↶.\n\n"
                "Astuce : pour ne nettoyer qu'un passage, maintenez le clic sur la partition et glissez.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes)
            if r != QMessageBox.StandardButton.Yes:
                return
        before = [tuple(n) for n in self.roll.notes]
        cleaned, _report = auto_clean(self.project, before, raw, self.tr.inst, self.tr.params)
        cleaned = [tuple(n) for n in cleaned]
        if not whole:
            inside = lambda n: a <= n[0] < b  # noqa: E731
            cleaned = [n for n in before if not inside(n)] + [n for n in cleaned if inside(n)]
        msg = _clean_summary(before, cleaned, None if whole else (a, b))
        self.clean_msg.setVisible(True)
        if sorted(cleaned) == sorted(before):
            self.clean_msg.setText("🧹 Nettoyeur : " + ("ce passage" if not whole else "la partition")
                                   + " est déjà propre, rien à corriger.")
            return
        self.roll._push_undo(before)
        self.roll.notes = sorted(cleaned)
        self.roll._after_history("nettoyage")
        self.clean_msg.setText("🧹 " + msg[0].upper() + msg[1:])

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
            if self._current_zone and self._current_zone[0] <= a < self._current_zone[1] + 0.01:
                self._review("corrected")
            self._refresh_list()
            self._show()
        self.roll.ghost = []
        self.roll.update()

    # ------------------------------------------------------------------ réglages de partition
    def _load_settings(self) -> None:
        self._loading_settings = True
        p = self.project
        self.tempo.setValue(p.tempo or 120)
        self.timesig.setCurrentText(p.time_sig or "4/4")
        self.keysig.setCurrentIndex(max(0, self.keysig.findData(p.key_sharps)))
        self._loading_settings = False

    def _tempo_changed(self, v: float) -> None:
        if self._loading_settings or not self.project or abs(v - (self.project.tempo or 0)) < 0.5:
            return
        old = self.project.tempo
        self.project.tempo = float(v)
        learn_tempo_change(self.log, self.project.tempo_detected or old, float(v))
        self.log.add_manual_edit(self.project.title, self.stem or "", "", "tempo", {"from": old, "to": v})
        self._settings_changed()

    def _settings_changed(self, *_a) -> None:
        if self._loading_settings or not self.project:
            return
        if self.project.time_sig != self.timesig.currentText():
            self.project.time_sig_user = True
        self.project.time_sig = self.timesig.currentText()
        self.project.key_sharps = self.keysig.currentData()
        self.project.save()
        if self.tr:
            self._show()

    def _set_downbeat(self) -> None:
        if not self.project:
            return
        self.project.beat_offset = float(self.player.position)
        if self.project.beats:          # tempo variable : ce temps devient le premier de la mesure
            import numpy as np

            self.project.downbeat = int(np.argmin(np.abs(np.asarray(self.project.beats) - self.player.position)))
        self.project.save()
        self.log.add_manual_edit(self.project.title, self.stem or "", "", "downbeat",
                                 {"at": self.project.beat_offset})
        if self.tr:
            self._show()

    # ------------------------------------------------------------------ zones douteuses
    def _compute_doubts(self) -> None:
        raw = load_raw(self.project, self.stem) if self.tr.inst != "drums" else None
        conf = note_confidence(raw, self.tr.notes) if raw is not None else [1.0] * len(self.tr.notes)
        thr = self.log.doubt_threshold("transcription")
        idx, zones = D.transcription_doubts(self.tr.notes, conf, self.tr.params.frame, raw, thr)
        reviewed = set(map(tuple, self.project.scores.get(self.stem, {}).get("reviewed", [])))
        zones = [z for z in zones if (z[0], z[1]) not in reviewed]
        self._zones, self._zone_i = zones, -1
        self.roll.doubtful = set(idx)
        self.roll.zones = zones
        self.doubt_info.setText(f"{len(zones)} passage(s) à vérifier" if zones else "")
        self.next_doubt.setVisible(bool(zones))
        self.ok_doubt.setVisible(False)

    def _next_doubt(self) -> None:
        if not self._zones:
            return
        self._zone_i = (self._zone_i + 1) % len(self._zones)
        z = self._zones[self._zone_i]
        self._current_zone = z
        self.tabs.setCurrentIndex(1)
        self.roll.sel = (z[0], z[1])
        self._on_roll_sel(z[0], z[1])
        self.roll.update()
        self.ok_doubt.setVisible(True)
        self.player.set_loop(z[0], z[1])
        self.player.seek(z[0])
        self.player.play()

    def _review(self, verdict: str) -> None:
        z = self._current_zone
        if not z or not self.project:
            return
        self.log.add_review(self.project.title, "transcription", self.stem, z[0], z[1], z[2], verdict)
        sc = self.project.scores.setdefault(self.stem, {})
        sc.setdefault("reviewed", []).append([z[0], z[1]])
        self.project.save()
        if verdict == "ok" and self.tr:
            from musiparts.core import learning

            self._learn(learning.record_validated_zone, self.project, self.stem, self.tr.inst, z[0], z[1],
                        list(self.roll.notes), self._raw())
        self._current_zone = None
        self.player.pause()
        self.player.set_loop(None, None)
        self._compute_doubts()
        self.roll.update()

    def _preview_ghost(self, notes: list) -> None:
        a, b = self._sel
        self.roll.ghost = [n for n in notes if a <= n[0] < b]
        self.roll.update()

    def _raw(self):
        if getattr(self, "_raw_key", None) != (self.project, self.stem):
            self._raw_key = (self.project, self.stem)
            try:
                self._raw_cache = load_raw(self.project, self.stem)
            except Exception:  # noqa: BLE001
                self._raw_cache = None
        return self._raw_cache

    def _learn(self, fn, *args) -> None:
        """Apprentissage en arrière-plan : il ne doit jamais ralentir ni bloquer l'éditeur."""
        import threading

        def run():
            try:
                fn(*args)
            except Exception:  # noqa: BLE001
                pass

        threading.Thread(target=run, daemon=True).start()

    def _on_edit(self, action: str, detail: dict) -> None:
        if not self.tr:
            return
        self.tr.notes = sorted(self.roll.notes)
        self.tr.save(self.project)
        if action not in ("nettoyage", "undo", "redo"):
            self.project.scores.setdefault(self.stem, {})["edited"] = True
            self.project.save()
        if action in ("delete", "add", "transpose") and detail.get("note"):
            from musiparts.core import learning

            self._learn(learning.record_edit, self.project, self.stem, self.tr.inst, action, dict(detail),
                        self._raw(), list(self.roll.notes))
        self.log.add_manual_edit(self.project.title, self.stem, self.stem, action, detail)
        self._refresh_list()
        self.info.setText(f"{len(self.tr.notes)} notes  ·  modifiée à la main")
        self._update_note_tools()
        self._edit_timer.start()          # son et partition recalculés quand on fait une pause

    def _apply_edits(self) -> None:
        if not self.tr or not self.project:
            return
        pos, playing = self.player.position, self.player.playing
        self._load_player()
        if pos:
            self.player.seek(pos)
            if playing:
                self.player.play()
        self._render_score(quiet=True)

    # ------------------------------------------------------------------ outils d'édition
    def _set_tool(self, mode: str) -> None:
        self.roll.tool = mode
        self.tool_select.setChecked(mode == "select")
        self.tool_draw.setChecked(mode == "draw")

    def _zoom(self, f: float) -> None:
        cur = self.roll.px_per_s or max(1.0, (self.roll_scroll.viewport().width() - self.roll.LEFT)
                                         / self.roll.duration)
        self.roll.set_zoom(float(np.clip(cur * f, 5, 800)))

    def _preview_note(self, pitch: int) -> None:
        if not self.tr:
            return
        self._note_preview.play(synth.render_one(pitch, self._program(), drums=self.tr.inst == "drums"))

    def _on_note_selected(self, n) -> None:
        if n is None:
            self.note_lab.setText("Double-clic pour ajouter une note  ·  clic droit pour les options")
        else:
            from musiparts.gui.widgets import note_name

            name = "" if self.tr and self.tr.inst == "drums" else f"{note_name(int(n[2]))}  ·  "
            self.note_lab.setText(f"{name}{fmt_time(n[0])}  ·  durée {n[1] - n[0]:.2f} s")
        self._update_note_tools()

    def _on_history(self, can_undo: bool, can_redo: bool) -> None:
        self.back_btn.setEnabled(can_undo)
        self.undo_btn.setEnabled(can_undo)
        self.redo_btn.setEnabled(can_redo)

    def _update_note_tools(self) -> None:
        has = self.roll.selected_note is not None
        for b in (self.del_btn, self.oct_down, self.oct_up):
            b.setEnabled(has)
        drums = bool(self.tr and self.tr.inst == "drums")
        self.oct_down.setVisible(not drums)
        self.oct_up.setVisible(not drums)
        self.undo_btn.setEnabled(bool(self.roll._undo))
        self.redo_btn.setEnabled(bool(self.roll._redo))
        self.back_btn.setEnabled(bool(self.roll._undo))

    def _apply_grid(self) -> None:
        """Aimante l'édition sur la grille rythmique de la partition (double croche)."""
        if not self.project or not self.tr:
            self.roll.snap = 0.0
            return
        tempo = (self.project.tempo or 120) * self.tr.params.tempo_factor
        self.roll.snap = 60.0 / max(20.0, tempo) / 4
        self.roll.snap_origin = float(self.project.beat_offset or 0.0)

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
        self._update_score_line(t)
