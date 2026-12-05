"""Page « Pistes » : écouter chaque piste séparée, la régler, signaler et corriger les erreurs."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QSlider, QVBoxLayout, QWidget)

from musiparts.core.project import Project
from musiparts.gui.widgets import Waveform, fmt_time, label

DOUBT_COLOR = "#ffb54740"


class TrackRow(QFrame):
    flagRequested = Signal(str, float, float)
    undoRequested = Signal(str)
    selected = Signal(str)
    actionRequested = Signal(str, str, str)      # piste, action, argument

    def set_check(self, text: str, status: str, tooltip: str = "") -> None:
        color = {"warn": "#ffb547", "renamed": "#7cc4ff", "ok": "#3ddc97"}.get(status, "#a0a8c0")
        self.check_lab.setText(text)
        self.check_lab.setStyleSheet(f"color:{color};")
        self.check_lab.setToolTip(tooltip)
        self.check_lab.setVisible(bool(text))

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
        self.name_lab = label(name, "H2")
        self.name_lab.setToolTip(name)
        head.addWidget(self.name_lab, 1)
        self.menu_btn = QPushButton("•••")
        self.menu_btn.setFixedWidth(44)
        self.menu_btn.setStyleSheet("padding: 4px 2px; font-weight: 700; letter-spacing: 1px;")
        self.menu_btn.setToolTip("Renommer, diviser, fusionner, détailler, exporter…")
        self.menu_btn.clicked.connect(self._menu)
        head.addWidget(self.menu_btn)
        left.addLayout(head)
        self.info = label(info, "Small")
        left.addWidget(self.info)
        self.check_lab = label("", "Small", wrap=True)
        self.check_lab.setMaximumWidth(200)
        self.check_lab.setVisible(False)
        left.addWidget(self.check_lab)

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

    def _menu(self) -> None:
        from PySide6.QtWidgets import QMenu

        m = QMenu(self)
        m.addAction("Renommer / changer d'instrument…", lambda: self.actionRequested.emit(self.key, "rename", ""))
        m.addAction("Diviser (instruments mélangés)…", lambda: self.actionRequested.emit(self.key, "split", ""))
        inst = self.player_project_inst()
        if inst == "vocals":
            m.addAction("Séparer voix principale et chœurs (lent)",
                        lambda: self.actionRequested.emit(self.key, "lead_backing", ""))
        if inst == "drums":
            m.addAction("Détailler la batterie pour la partition (lent)",
                        lambda: self.actionRequested.emit(self.key, "drum_detail", ""))
        sub = m.addMenu("Fusionner avec…")
        for k, lab in self.others:
            sub.addAction(lab, lambda k=k: self.actionRequested.emit(self.key, "merge", k))
        m.addSeparator()
        m.addAction("Exporter cette piste (WAV)…", lambda: self.actionRequested.emit(self.key, "export", ""))
        m.exec(self.menu_btn.mapToGlobal(self.menu_btn.rect().bottomLeft()))

    def player_project_inst(self) -> str:
        return getattr(self, "inst", "")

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
    actionRequested = Signal(str, str, str)
    reviewDone = Signal(str, float, float, float, str)    # piste, début, fin, score, verdict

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
                             "puis « ⚑ Signaler » si quelque chose ne va pas. Les bandes orange sont les zones où "
                             "MusiParts doute : vérifie-les avec « Zone douteuse suivante ». ••• = renommer, diviser, "
                             "fusionner. S = écouter seule, M = couper.", "Small", wrap=True))

        # barre de vérification des zones douteuses
        rv = QHBoxLayout()
        self.doubt_info = label("", "Dim")
        self.next_doubt = QPushButton("Zone douteuse suivante ›")
        self.next_doubt.clicked.connect(self.goto_next_doubt)
        rv.addWidget(self.doubt_info)
        rv.addStretch(1)
        rv.addWidget(self.next_doubt)
        root.addLayout(rv)
        self.review_bar = QFrame()
        self.review_bar.setObjectName("Card")
        rb = QHBoxLayout(self.review_bar)
        rb.setContentsMargins(14, 8, 14, 8)
        self.review_text = label("", "")
        ok = QPushButton("✓ C'est bon")
        ok.clicked.connect(lambda: self._review("ok"))
        fix = QPushButton("⚑ Corriger")
        fix.setObjectName("Flag")
        fix.clicked.connect(self._review_fix)
        skip = QPushButton("Passer")
        skip.clicked.connect(self.goto_next_doubt)
        rb.addWidget(self.review_text, 1)
        rb.addWidget(ok)
        rb.addWidget(fix)
        rb.addWidget(skip)
        self.review_bar.setVisible(False)
        root.addWidget(self.review_bar)
        self._current_doubt: tuple[str, list] | None = None
        self._doubt_cursor = -1

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.list_host = QWidget()
        self.list_lay = QVBoxLayout(self.list_host)
        self.list_lay.setContentsMargins(0, 0, 6, 0)
        self.list_lay.setSpacing(10)
        self.list_lay.addStretch(1)
        self.scroll.setWidget(self.list_host)
        root.addWidget(self.scroll, 1)
        self.hidden_host = QWidget()
        self.hidden_bar = QHBoxLayout(self.hidden_host)
        self.hidden_bar.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.hidden_host)

        self.player.positionChanged.connect(self._on_pos)
        self.player.stateChanged.connect(lambda p: self.play_btn.setText("❚❚" if p else "▶"))
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self.player.toggle)
        self._last_sel: tuple[str, float, float] | None = None

    def load(self, project: Project, tracks: dict) -> None:
        self.project = project
        self.title.setText(project.title)
        base, _, manual = project.mode.partition("+")
        mode = {"fast": "Rapide", "quality": "Haute qualité"}.get(base, base)
        if manual:
            mode += ", instruments choisis à la main"
        sub = f"{len(project.visible())} pistes · mode {mode}"
        moved = getattr(project, "moved_to_other", []) or []
        if moved:
            sub += " · joué(s) moins de 10 % du temps, rangé(s) dans « Autres » : " + ", ".join(moved)
        self.subtitle.setText(sub)
        for r in self.rows.values():
            r.setParent(None)
            r.deleteLater()
        self.rows = {}
        vis = project.visible()
        for key in vis:
            st = project.stems[key]
            row = TrackRow(key, st.label, st.color, self._info(st), self.player)
            self._apply_check(row, st)
            row.inst = st.inst
            row.others = [(k, project.stems[k].label) for k in vis if k != key]
            row.wave.set_audio(tracks[key])
            row.flagRequested.connect(self.flagRequested.emit)
            row.undoRequested.connect(self.undoRequested.emit)
            row.selected.connect(self._row_selected)
            row.actionRequested.connect(self.actionRequested.emit)
            self.list_lay.insertWidget(self.list_lay.count() - 1, row)
            self.rows[key] = row
        self._fill_hidden()
        self.refresh_doubts()
        self.review_bar.setVisible(False)
        self._on_pos(0.0)

    @staticmethod
    def _apply_check(row, st) -> None:
        from musiparts.core import verify as V

        text = V.describe(st)
        status = ("warn" if st.check == "unknown" or st.check.startswith("mismatch:") else "renamed" if st.check.startswith("renamed:")
                  else "ok" if st.check == "ok" else "")
        tip = V.presence_text(st)
        row.set_check(text, status, ("Où on les entend :\n" + tip) if tip else "")

    @staticmethod
    def _info(st) -> str:
        info = f"Joue {int(st.active_ratio * 100)} % du temps"
        if st.corrections:
            info += f" · {st.corrections} correction(s)"
        return info

    def _fill_hidden(self) -> None:
        while self.hidden_bar.count():
            w = self.hidden_bar.takeAt(0).widget()
            if w:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        hidden = [k for k, s in self.project.stems.items() if s.hidden]
        self.hidden_host.setVisible(bool(hidden))
        if not hidden:
            return
        self.hidden_bar.addWidget(label("Pistes écartées (probablement vides) :", "Small"))
        for k in hidden:
            b = QPushButton(f"+ {self.project.stems[k].label}")
            b.setToolTip("Je me suis trompé : remettre cette piste")
            b.clicked.connect(lambda _=False, k=k: self.actionRequested.emit(k, "unhide", ""))
            self.hidden_bar.addWidget(b)
        self.hidden_bar.addStretch(1)

    # ---------------------------------------------------------------- zones douteuses
    def _doubt_list(self) -> list[tuple[str, list]]:
        if not self.project:
            return []
        out = []
        for k in self.project.visible():
            for z in self.project.doubts.get(k, []):
                out.append((k, z))
        return out

    def refresh_doubts(self) -> None:
        zones = self._doubt_list()
        for k, row in self.rows.items():
            row.wave.marks = [m for m in row.wave.marks if m[2] != DOUBT_COLOR]
            for z in (self.project.doubts.get(k, []) if self.project else []):
                row.wave.marks.append((z[0], z[1], DOUBT_COLOR))
            row.wave.update()
        n = len(zones)
        txt = f"{n} zone(s) douteuse(s) à vérifier" if n else "Aucune zone douteuse ✓"
        fixed = len(getattr(self.project, "autofixed", []) or []) if self.project else 0
        if fixed:
            txt += f" · {fixed} passage(s) déjà nettoyé(s) automatiquement (↶ sur une piste pour revenir en arrière)"
        self.doubt_info.setText(txt)
        self.next_doubt.setEnabled(n > 0)

    def goto_next_doubt(self) -> None:
        zones = self._doubt_list()
        if not zones:
            self.review_bar.setVisible(False)
            return
        self._doubt_cursor = (self._doubt_cursor + 1) % len(zones)
        key, z = zones[self._doubt_cursor]
        self._current_doubt = (key, z)
        row = self.rows[key]
        row.wave.sel = (z[0], z[1])
        row._on_sel(z[0], z[1])
        self.scroll.ensureWidgetVisible(row)
        self.review_text.setText(f"<b>{self.project.stems[key].label}</b> de {fmt_time(z[0])} à {fmt_time(z[1])} : "
                                 f"son partagé avec d'autres pistes (doute {int(z[2] * 100)} %). "
                                 "Écoute en solo : est-ce bien séparé ?")
        self.review_bar.setVisible(True)
        self.player.solo = {key}
        for r in self.rows.values():
            r.solo.blockSignals(True)
            r.solo.setChecked(r.key == key)
            r.solo.blockSignals(False)
        self.player.set_loop(z[0], z[1])
        self.player.seek(z[0])
        self.player.play()

    def _review(self, verdict: str) -> None:
        if not self._current_doubt:
            return
        key, z = self._current_doubt
        self.reviewDone.emit(key, z[0], z[1], z[2], verdict)
        self._current_doubt = None
        self.review_bar.setVisible(False)
        self.player.pause()
        self.player.set_loop(None, None)
        self._doubt_cursor -= 1
        self.refresh_doubts()

    def _review_fix(self) -> None:
        if not self._current_doubt:
            return
        key, z = self._current_doubt
        self.player.pause()
        self.flagRequested.emit(key, z[0], z[1])

    def refresh_track(self, key: str, data) -> None:
        row = self.rows.get(key)
        if row and self.project and key in self.project.stems:
            row.wave.set_audio(data)
            row.info.setText(self._info(self.project.stems[key]))
            self._apply_check(row, self.project.stems[key])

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
