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


KEYS = [(None, "Tonalité : auto")] + [
    (n, f"{maj} majeur / {mi} mineur ({abs(n)}{'♯' if n > 0 else '♭' if n < 0 else ''})")
    for n, maj, mi in [(-7, "Do♭", "la♭"), (-6, "Sol♭", "mi♭"), (-5, "Ré♭", "si♭"), (-4, "La♭", "fa"),
                       (-3, "Mi♭", "do"), (-2, "Si♭", "sol"), (-1, "Fa", "ré"), (0, "Do", "la"), (1, "Sol", "mi"),
                       (2, "Ré", "si"), (3, "La", "fa♯"), (4, "Mi", "do♯"), (5, "Si", "sol♯"), (6, "Fa♯", "ré♯"),
                       (7, "Do♯", "la♯")]]
TIME_SIGS = ["4/4", "3/4", "2/4", "6/8", "12/8", "5/4", "7/8", "2/2"]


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
        self.inst_btn = QPushButton("Changer d'instrument")
        self.inst_btn.setToolTip("Ce n'est pas le bon instrument ? La partition s'adapte (clé, transposition…)")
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
            b.setFixedWidth(40)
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
        self.downbeat = QPushButton("1er temps ici")
        self.downbeat.setToolTip("Place la tête de lecture sur un premier temps de mesure, puis clique : "
                                 "les barres de mesure seront calées dessus")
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
                           "Suppr l'efface, ↑/↓ la déplace d'un demi-ton, Maj+↑/↓ d'une octave. Les notes cerclées "
                           "d'orange et les bandes orange sont les endroits où MusiParts doute.", "Small", wrap=True))
        drow = QHBoxLayout()
        self.doubt_info = label("", "Dim")
        self.next_doubt = QPushButton("Zone douteuse suivante ›")
        self.next_doubt.clicked.connect(self._next_doubt)
        self.ok_doubt = QPushButton("✓ C'est bon")
        self.ok_doubt.clicked.connect(lambda: self._review("ok"))
        self.ok_doubt.setVisible(False)
        drow.addWidget(self.doubt_info)
        drow.addStretch(1)
        drow.addWidget(self.ok_doubt)
        drow.addWidget(self.next_doubt)
        nl.addLayout(drow)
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
        self._zones: list = []
        self._zone_i = -1
        self._current_zone = None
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
            status = f"{sc['notes']} notes" if sc else "pas encore transcrit"
            st = self.project.stems.get(key)
            if not st:
                continue
            it.setText(f"{st.label}\n{status}")
            it.setIcon(_dot_icon(st.color))

    def _on_select(self, cur: QListWidgetItem | None, _prev=None) -> None:
        if not cur or not self.project:
            return
        self.player.stop()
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
            self.info.setText("Clique sur « Transcrire » pour créer la partition de cette piste.")
            self.roll.set_notes([], dur, self.project.stems[self.stem].color if self.stem else "#888")
            self.roll.doubtful = set()
            self.roll.zones = []
            self.doubt_info.setText("")
            self.next_doubt.setEnabled(False)
            self.player.set_tracks({self.stem: self._stem_audio} if self.stem else {})
            self._set_enabled(False)
            return
        p = self.tr.params
        tempo = (self.project.tempo or 120) * p.tempo_factor
        self.info.setText(f"{len(self.tr.notes)} notes · tempo ≈ {tempo:.0f} BPM · "
                          f"grille {['', 'noire', 'croche', 'triolet', 'double croche'][min(p.grid, 4)]}")
        self.roll.set_notes(self.tr.notes, dur, self.project.stems[self.stem].color, drums=self.tr.inst == "drums")
        self._compute_doubts()
        self._load_player()
        self._set_enabled(True)
        self._render_score()

    def _load_player(self) -> None:
        n = len(self._stem_audio)
        notes_audio = synth.render_notes(self.tr.notes, n, drums=self.tr.inst == "drums")
        self.player.set_tracks({self.stem: self._stem_audio, NOTES_KEY: notes_audio})
        self._audible()

    def synth_segment(self, notes, s: int, e: int) -> np.ndarray:
        shifted = [(a - s / SR, b - s / SR, p, v) for a, b, p, v in notes]
        return synth.render_notes(shifted, e - s, drums=bool(self.tr and self.tr.inst == "drums"))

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
        inst = project.stems[stem].inst
        self.run(f"Transcription : {project.stems[stem].label}…",
                 lambda progress, emit: transcribe(project, stem, learned_params(inst, log), progress, log),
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
        keys = project.visible()

        def job(progress, emit):
            out = None
            for i, k in enumerate(keys):
                lab = project.stems[k].label

                def sub(p, m, i=i, lab=lab):
                    progress((i + p) / len(keys), f"{lab} : {m}" if m else "")
                out = transcribe(project, k, learned_params(project.stems[k].inst, log), sub, log)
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
        self.project.time_sig = self.timesig.currentText()
        self.project.key_sharps = self.keysig.currentData()
        self.project.save()
        if self.tr:
            self._show()

    def _set_downbeat(self) -> None:
        if not self.project:
            return
        self.project.beat_offset = float(self.player.position)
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
        self.doubt_info.setText(f"{len(zones)} zone(s) douteuse(s) · {len(idx)} note(s) incertaine(s)"
                                if zones or idx else "Aucun doute ✓")
        self.next_doubt.setEnabled(bool(zones))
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
        self._current_zone = None
        self.player.pause()
        self.player.set_loop(None, None)
        self._compute_doubts()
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
