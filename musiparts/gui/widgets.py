"""Widgets graphiques : forme d'onde, piano roll, zone de dépôt, cartes."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from musiparts.core.audio import SR
from musiparts.gui import theme


def fmt_time(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 60)}:{t % 60:04.1f}"


def rgba(color: str) -> QColor:
    """« #RRGGBBAA » (format web). Qt lit 8 chiffres comme #AARRGGBB, d'où cette conversion."""
    if len(color) == 9 and color.startswith("#"):
        r, g, b, a = (int(color[i:i + 2], 16) for i in (1, 3, 5, 7))
        return QColor(r, g, b, a)
    return QColor(color)


def card(parent=None) -> QFrame:
    f = QFrame(parent)
    f.setObjectName("Card")
    return f


def label(text: str, kind: str = "", wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if kind:
        lab.setObjectName(kind)
    lab.setWordWrap(wrap)
    return lab


# ---------------------------------------------------------------------- forme d'onde
class Waveform(QWidget):
    """Affiche une piste, la tête de lecture et une zone sélectionnable à la souris."""

    selectionChanged = Signal(float, float)   # en secondes (début == fin : pas de sélection)
    seekRequested = Signal(float)

    BLOCK = 256

    def __init__(self, color: str, parent=None):
        super().__init__(parent)
        self.color = QColor(color)
        self.peaks = np.zeros((0, 2), dtype=np.float32)
        self.duration = 0.0
        self.playhead = 0.0
        self.sel: tuple[float, float] | None = None
        self.marks: list[tuple[float, float, str]] = []   # zones déjà signalées/corrigées
        self._drag_start: float | None = None
        self.setMinimumHeight(64)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.IBeamCursor)

    def set_audio(self, data: np.ndarray) -> None:
        mono = data.mean(axis=1) if data.ndim == 2 else data
        n = len(mono) // self.BLOCK
        blocks = mono[: n * self.BLOCK].reshape(n, self.BLOCK) if n else np.zeros((0, self.BLOCK))
        self.peaks = np.stack([blocks.min(axis=1), blocks.max(axis=1)], axis=1) if n else np.zeros((0, 2))
        peak = float(np.max(np.abs(self.peaks))) if n else 1.0
        if peak > 0:
            self.peaks = self.peaks / max(peak, 0.05)   # normalisé pour bien voir les pistes faibles
        self.duration = len(mono) / SR
        self.update()

    def set_playhead(self, t: float) -> None:
        self.playhead = t
        self.update()

    def clear_selection(self) -> None:
        self.sel = None
        self.update()

    def _x_to_t(self, x: float) -> float:
        return float(np.clip(x / max(1, self.width()) * self.duration, 0, self.duration))

    def _t_to_x(self, t: float) -> float:
        return t / self.duration * self.width() if self.duration else 0

    def mousePressEvent(self, e):  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag_start = self._x_to_t(e.position().x())
            self.sel = None
            self.update()

    def mouseMoveEvent(self, e):  # noqa: N802
        if self._drag_start is not None:
            t = self._x_to_t(e.position().x())
            a, b = sorted((self._drag_start, t))
            self.sel = (a, b)
            self.update()

    def mouseReleaseEvent(self, e):  # noqa: N802
        if self._drag_start is None:
            return
        t = self._x_to_t(e.position().x())
        a, b = sorted((self._drag_start, t))
        self._drag_start = None
        if b - a < 0.05:      # simple clic : on déplace la lecture
            self.sel = None
            self.seekRequested.emit(t)
            self.selectionChanged.emit(0.0, 0.0)
        else:
            self.sel = (a, b)
            self.selectionChanged.emit(a, b)
        self.update()

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()
        mid = h / 2
        p.fillRect(self.rect(), QColor(theme.SURFACE_2))
        for a, b, col in self.marks:
            p.fillRect(QRectF(self._t_to_x(a), 0, max(2, self._t_to_x(b) - self._t_to_x(a)), h), rgba(col))
        if len(self.peaks):
            idx = np.linspace(0, len(self.peaks), w + 1).astype(int)
            col = QColor(self.color)
            p.setPen(QPen(col, 1))
            for x in range(w):
                a, b = idx[x], max(idx[x] + 1, idx[x + 1])
                seg = self.peaks[a:b]
                if not len(seg):
                    continue
                lo, hi = float(seg[:, 0].min()), float(seg[:, 1].max())
                p.drawLine(QPointF(x, mid - hi * (mid - 3)), QPointF(x, mid - lo * (mid - 3)))
        if self.sel:
            x0, x1 = self._t_to_x(self.sel[0]), self._t_to_x(self.sel[1])
            sel_col = QColor(theme.ACCENT)
            sel_col.setAlpha(70)
            p.fillRect(QRectF(x0, 0, x1 - x0, h), sel_col)
            p.setPen(QPen(QColor(theme.ACCENT), 1))
            p.drawLine(QPointF(x0, 0), QPointF(x0, h))
            p.drawLine(QPointF(x1, 0), QPointF(x1, h))
        if self.duration:
            x = self._t_to_x(self.playhead)
            p.setPen(QPen(QColor("white"), 1.5))
            p.drawLine(QPointF(x, 0), QPointF(x, h))
        p.end()


# ---------------------------------------------------------------------- piano roll
class PianoRoll(QWidget):
    """Affiche et permet de modifier les notes : clic = sélectionner, Suppr = effacer,
    flèches = déplacer d'un demi-ton (Maj + flèche = une octave), glisser = sélectionner une zone."""

    selectionChanged = Signal(float, float)
    notesEdited = Signal(str, dict)          # action, détail
    seekRequested = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.notes: list[tuple] = []
        self.ghost: list[tuple] = []          # notes proposées (aperçu d'une correction)
        self.doubtful: set[int] = set()        # indices des notes incertaines
        self.zones: list = []                  # zones douteuses [début, fin, score]
        self.duration = 1.0
        self.playhead = 0.0
        self.sel: tuple[float, float] | None = None
        self.selected_note: int | None = None
        self.color = QColor(theme.ACCENT)
        self.drums = False
        self._drag: float | None = None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumHeight(260)

    def set_notes(self, notes: list[tuple], duration: float, color: str, drums: bool = False) -> None:
        self.notes = list(notes)
        self.duration = max(duration, 1.0)
        self.color = QColor(color)
        self.drums = drums
        self.selected_note = None
        self.ghost = []
        self.doubtful = set()
        self.zones = []
        self.update()

    def _range(self) -> tuple[int, int]:
        pitches = [n[2] for n in self.notes + self.ghost] or [60]
        lo, hi = min(pitches) - 2, max(pitches) + 2
        if hi - lo < 24:
            c = (hi + lo) // 2
            lo, hi = c - 12, c + 12
        return lo, hi

    def _geom(self):
        lo, hi = self._range()
        left = 34
        w = max(1, self.width() - left)
        row = self.height() / (hi - lo + 1)
        return lo, hi, left, w, row

    def _note_rect(self, n, geom) -> QRectF:
        lo, hi, left, w, row = geom
        x0 = left + n[0] / self.duration * w
        x1 = left + n[1] / self.duration * w
        y = (hi - n[2]) * row
        return QRectF(x0, y, max(2.0, x1 - x0), max(2.0, row - 1))

    def mousePressEvent(self, e):  # noqa: N802
        self.setFocus()
        geom = self._geom()
        pos = e.position()
        for i, n in enumerate(self.notes):
            if self._note_rect(n, geom).adjusted(-2, -2, 2, 2).contains(pos):
                self.selected_note = i
                self.update()
                return
        self.selected_note = None
        self._drag = self._x_to_t(pos.x())
        self.sel = None
        self.update()

    def mouseMoveEvent(self, e):  # noqa: N802
        if self._drag is not None:
            t = self._x_to_t(e.position().x())
            self.sel = tuple(sorted((self._drag, t)))
            self.update()

    def mouseReleaseEvent(self, e):  # noqa: N802
        if self._drag is None:
            return
        t = self._x_to_t(e.position().x())
        a, b = sorted((self._drag, t))
        self._drag = None
        if b - a < 0.05:
            self.sel = None
            self.seekRequested.emit(t)
            self.selectionChanged.emit(0.0, 0.0)
        else:
            self.sel = (a, b)
            self.selectionChanged.emit(a, b)
        self.update()

    def _x_to_t(self, x: float) -> float:
        lo, hi, left, w, row = self._geom()
        return float(np.clip((x - left) / w * self.duration, 0, self.duration))

    def keyPressEvent(self, e):  # noqa: N802
        i = self.selected_note
        if i is None or i >= len(self.notes):
            return super().keyPressEvent(e)
        n = self.notes[i]
        if e.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            del self.notes[i]
            self.selected_note = None
            self.doubtful = {j - (j > i) for j in self.doubtful if j != i}
            self.notesEdited.emit("delete", {"note": list(n)})
        elif e.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down) and not self.drums:
            step = 12 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
            step = step if e.key() == Qt.Key.Key_Up else -step
            new = (n[0], n[1], int(np.clip(n[2] + step, 0, 127)), n[3])
            self.notes[i] = new
            self.notesEdited.emit("transpose", {"note": list(n), "semitones": step})
        else:
            return super().keyPressEvent(e)
        self.update()

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor(theme.SURFACE))
        geom = self._geom()
        lo, hi, left, w, row = geom
        small = QFont(self.font())
        small.setPointSizeF(7)
        p.setFont(small)
        names = ["Do", "Do#", "Ré", "Ré#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si"]
        for pitch in range(lo, hi + 1):
            y = (hi - pitch) * row
            black = pitch % 12 in (1, 3, 6, 8, 10)
            p.fillRect(QRectF(left, y, w, row), QColor("#141720" if black else theme.SURFACE))
            if pitch % 12 == 0:
                p.setPen(QPen(QColor(theme.BORDER), 1))
                p.drawLine(QPointF(left, y + row), QPointF(left + w, y + row))
                p.setPen(QColor(theme.TEXT_DIM))
                p.drawText(QRectF(0, y, left - 4, row), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                           f"{names[0]}{pitch // 12 - 1}")
        for z in self.zones:
            x0 = left + z[0] / self.duration * w
            x1 = left + z[1] / self.duration * w
            p.fillRect(QRectF(x0, 0, x1 - x0, 6), QColor(theme.WARNING))
            c = QColor(theme.WARNING)
            c.setAlpha(28)
            p.fillRect(QRectF(x0, 6, x1 - x0, self.height() - 6), c)
        if self.sel:
            x0 = left + self.sel[0] / self.duration * w
            x1 = left + self.sel[1] / self.duration * w
            c = QColor(theme.ACCENT)
            c.setAlpha(50)
            p.fillRect(QRectF(x0, 0, x1 - x0, self.height()), c)
        hide_in_sel = bool(self.ghost) and self.sel is not None
        for i, n in enumerate(self.notes):
            if hide_in_sel and self.sel[0] <= n[0] < self.sel[1]:
                continue
            r = self._note_rect(n, geom)
            col = QColor(self.color)
            col.setAlpha(110 + int(n[3] / 127 * 145))
            if i == self.selected_note:
                p.setPen(QPen(QColor("white"), 1.5))
            elif i in self.doubtful:
                p.setPen(QPen(QColor(theme.WARNING), 1.5))
            else:
                p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(r, 2, 2)
        for n in self.ghost:
            r = self._note_rect(n, geom)
            p.setPen(QPen(QColor(theme.WARNING), 1))
            c = QColor(theme.WARNING)
            c.setAlpha(120)
            p.setBrush(c)
            p.drawRoundedRect(r, 2, 2)
        x = left + self.playhead / self.duration * w
        p.setPen(QPen(QColor("white"), 1.2))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.end()


# ---------------------------------------------------------------------- zone de dépôt
class DropZone(QFrame):
    fileDropped = Signal(str)
    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(150)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon = _NoteIcon()
        lay.addWidget(icon, 0, Qt.AlignmentFlag.AlignHCenter)
        t = label("Glisse un fichier audio ici", "H2")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        s = label("ou clique pour parcourir · MP3, WAV, FLAC, M4A, OGG, vidéo…", "Dim")
        s.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)
        lay.addWidget(s)

    def _set_hover(self, on: bool) -> None:
        self.setProperty("hover", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, e):  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self._set_hover(True)

    def dragLeaveEvent(self, _e):  # noqa: N802
        self._set_hover(False)

    def dropEvent(self, e):  # noqa: N802
        self._set_hover(False)
        urls = e.mimeData().urls()
        if urls:
            self.fileDropped.emit(urls[0].toLocalFile() or urls[0].toString())

    def mouseReleaseEvent(self, _e):  # noqa: N802
        self.clicked.emit()


class _NoteIcon(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(54, 54)

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#231f3d"))
        p.drawEllipse(self.rect())
        p.setBrush(QColor(theme.ACCENT))
        p.drawEllipse(QRectF(15, 30, 12, 10))
        p.drawEllipse(QRectF(29, 27, 12, 10))
        p.setPen(QPen(QColor(theme.ACCENT), 2.5))
        p.drawLine(QPointF(26, 35), QPointF(26, 15))
        p.drawLine(QPointF(40, 32), QPointF(40, 12))
        path = QPainterPath(QPointF(26, 15))
        path.lineTo(40, 12)
        p.drawPath(path)
        p.end()
