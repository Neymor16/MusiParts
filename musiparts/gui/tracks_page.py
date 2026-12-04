"""Page « Pistes » : écouter chaque piste séparée, la régler, signaler et corriger les erreurs."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QSlider, QVBoxLayout, QWidget)

from musiparts.core.project import Project
from musiparts.gui.widgets import Waveform, fmt_time, label


class TrackRow(QFrame):
    flagRequested = Signal(str, float, float)
    undoRequested = Signal(str)
    selected = Signal(str)

    def __init__(self, key: str, name: str, color: str, info: str, player, parent=None):
        super().__init__(parent)
        self.setObjectName("TrackRow")
        self.key = key
        self.player = player
        self.sel = (0.0, 0.0)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(6)
        head = QHBoxLayout()
        dot = QLabel()
        dot.setFixedSize(10, 10)
        dot.setStyleSheet(f"background:{color}; border-radius:5px;")
        head.addWidget(dot)
        head.addWidget(label(name, "H2"))
        head.addStretch(1)
        left.addLayout(head)
        self.info = label(info, "Small")
        left.addWidget(self.info)

        ctr = QHBoxLayout()
        ctr.setSpacing(6)
        self.mute = QPushButton("M")
        self.mute.setObjectName("Toggle")
        self.mute.setCheckable(True)
        self.mute.setToolTip("Couper cette piste")
        self.mute.toggled.connect(self._mute)
        self.solo = QPushButton("S")
        self.solo.setObjectName("Toggle")
        self.solo.setProperty("class", "solo")
        self.solo.setStyleSheet("QPushButton:checked{background:#ffb547;color:#1a1300;border:none;}")
        self.solo.setCheckable(True)
        self.solo.setToolTip("Écouter cette piste seule")
        self.solo.toggled.connect(self._solo)
        self.vol = QSlider(Qt.Orientation.Horizontal)
        self.vol.setRange(0, 150)
        self.vol.setValue(100)
        self.vol.setFixedWidth(90)
        self.vol.setToolTip("Volume")
        self.vol.valueChanged.connect(lambda v: self.player.gain.__setitem__(self.key, v / 100))
        ctr.addWidget(self.mute)
        ctr.addWidget(self.solo)
        ctr.addWidget(self.vol)
        left.addLayout(ctr)

        act = QHBoxLayout()
        act.setSpacing(6)
        self.flag = QPushButton("⚑ Signaler")
        self.flag.setObjectName("Flag")
        self.flag.setEnabled(False)
        self.flag.setToolTip("Sélectionne d'abord une zone sur la forme d'onde")
        self.flag.clicked.connect(lambda: self.flagRequested.emit(self.key, *self.sel))
        self.undo = QPushButton("↶")
        self.undo.setToolTip("Annuler la dernière correction de cette piste")
        self.undo.setFixedWidth(36)
        self.undo.clicked.connect(lambda: self.undoRequested.emit(self.key))
        act.addWidget(self.flag)
        act.addWidget(self.undo)
        left.addLayout(act)

        holder = QWidget()
        holder.setLayout(left)
        holder.setFixedWidth(210)
        lay.addWidget(holder)

        self.wave = Waveform(color)
        self.wave.setMinimumHeight(92)
        self.wave.selectionChanged.connect(self._on_sel)
        self.wave.seekRequested.connect(self.player.seek)
        lay.addWidget(self.wave, 1)

    def _mute(self, on: bool) -> None:
        (self.player.muted.add if on else self.player.muted.discard)(self.key)

    def _solo(self, on: bool) -> None:
        (self.player.solo.add if on else self.player.solo.discard)(self.key)

    def _on_sel(self, a: float, b: float) -> None:
        self.sel = (a, b)
        has = b > a
        self.flag.setEnabled(has)
        self.flag.setToolTip(f"Signaler une erreur entre {fmt_time(a)} et {fmt_time(b)}" if has
                             else "Sélectionne d'abord une zone sur la forme d'onde")
        if has:
            self.selected.emit(self.key)


class TracksPage(QWidget):
    flagRequested = Signal(str, float, float)
    undoRequested = Signal(str)
    goScores = Signal()

    def __init__(self, player, parent=None):
        super().__init__(parent)
        self.setObjectName("Page")
        self.player = player
        self.project: Project | None = None
        self.rows: dict[str, TrackRow] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(36, 30, 36, 20)
        root.setSpacing(14)

        top = QHBoxLayout()
        titles = QVBoxLayout()
        self.title = label("Pistes", "H1")
        self.subtitle = label("", "Dim")
        titles.addWidget(self.title)
        titles.addWidget(self.subtitle)
        top.addLayout(titles, 1)
        self.open_btn = QPushButton("Ouvrir le dossier")
        self.open_btn.clicked.connect(self._open_folder)
        self.next_btn = QPushButton("Partitions →")
        self.next_btn.setObjectName("Primary")
        self.next_btn.clicked.connect(self.goScores.emit)
        top.addWidget(self.open_btn)
        top.addWidget(self.next_btn)
        root.addLayout(top)

        transport = QHBoxLayout()
        transport.setSpacing(12)
        self.play_btn = QPushButton("▶")
        self.play_btn.setObjectName("Play")
        self.play_btn.setToolTip("Lecture / pause (Espace)")
        self.play_btn.clicked.connect(self.player.toggle)
        stop = QPushButton("■")
        stop.setToolTip("Revenir au début")
        stop.clicked.connect(self.player.stop)
        self.time = label("0:00.0 / 0:00.0", "H2")
        self.loop = QCheckBox("Boucler sur la sélection")
        self.loop.toggled.connect(self._apply_loop)
        transport.addWidget(self.play_btn)
        transport.addWidget(stop)
        transport.addWidget(self.time)
        transport.addStretch(1)
        transport.addWidget(self.loop)
        root.addLayout(transport)

        root.addWidget(label("Astuce : clique sur une forme d'onde pour te placer, glisse pour sélectionner une zone, "
                             "puis « ⚑ Signaler » si quelque chose ne va pas (fuite d'un autre instrument, son manquant…). "
                             "S = écouter seule, M = couper.", "Small", wrap=True))

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.list_host = QWidget()
        self.list_lay = QVBoxLayout(self.list_host)
        self.list_lay.setContentsMargins(0, 0, 6, 0)
        self.list_lay.setSpacing(10)
        self.list_lay.addStretch(1)
        self.scroll.setWidget(self.list_host)
        root.addWidget(self.scroll, 1)

        self.player.positionChanged.connect(self._on_pos)
        self.player.stateChanged.connect(lambda p: self.play_btn.setText("❚❚" if p else "▶"))
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self.player.toggle)
        self._last_sel: tuple[str, float, float] | None = None

    def load(self, project: Project, tracks: dict) -> None:
        self.project = project
        self.title.setText(project.title)
        mode = {"fast": "Rapide", "quality": "Haute qualité"}.get(project.mode, project.mode)
        self.subtitle.setText(f"{len(project.stems)} pistes détectées · mode {mode}")
        for r in self.rows.values():
            r.setParent(None)
            r.deleteLater()
        self.rows = {}
        for key, st in project.stems.items():
            info = f"Joue {int(st.active_ratio * 100)} % du temps"
            if st.corrections:
                info += f" · {st.corrections} correction(s)"
            row = TrackRow(key, st.label, st.color, info, self.player)
            row.wave.set_audio(tracks[key])
            row.flagRequested.connect(self.flagRequested.emit)
            row.undoRequested.connect(self.undoRequested.emit)
            row.selected.connect(self._row_selected)
            self.list_lay.insertWidget(self.list_lay.count() - 1, row)
            self.rows[key] = row
        self._on_pos(0.0)

    def refresh_track(self, key: str, data) -> None:
        row = self.rows.get(key)
        if row and self.project:
            st = self.project.stems[key]
            row.wave.set_audio(data)
            info = f"Joue {int(st.active_ratio * 100)} % du temps"
            if st.corrections:
                info += f" · {st.corrections} correction(s)"
            row.info.setText(info)

    def mark(self, key: str, a: float, b: float, color: str) -> None:
        row = self.rows.get(key)
        if row:
            row.wave.marks.append((a, b, color))
            row.wave.update()

    def _row_selected(self, key: str) -> None:
        for k, r in self.rows.items():
            if k != key:
                r.wave.clear_selection()
                r._on_sel(0.0, 0.0)
            r.setProperty("selected", "true" if k == key else "false")
            r.style().unpolish(r)
            r.style().polish(r)
        row = self.rows[key]
        self._last_sel = (key, *row.sel)
        self._apply_loop(self.loop.isChecked())

    def _apply_loop(self, on: bool) -> None:
        if on and self._last_sel and self._last_sel[2] > self._last_sel[1]:
            self.player.set_loop(self._last_sel[1], self._last_sel[2])
            self.player.seek(self._last_sel[1])
        else:
            self.player.set_loop(None, None)

    def _on_pos(self, t: float) -> None:
        self.time.setText(f"{fmt_time(t)} / {fmt_time(self.player.duration)}")
        for r in self.rows.values():
            r.wave.set_playhead(t)

    def _open_folder(self) -> None:
        if self.project:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.project.folder) / "stems")))
