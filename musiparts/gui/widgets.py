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
NOTE_NAMES = ["Do", "Do♯", "Ré", "Ré♯", "Mi", "Fa", "Fa♯", "Sol", "Sol♯", "La", "La♯", "Si"]


def note_name(pitch: int) -> str:
    return f"{NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}"


class PianoRoll(QWidget):
    """Éditeur de notes.

    Outil « Sélection » : clic = choisir une note, glisser une note = la déplacer (temps et hauteur),
    glisser son bord droit = changer sa durée, glisser dans le vide = choisir une zone,
    double-clic dans le vide = ajouter une note, clic droit = menu.
    Outil « Crayon » : clic dans le vide = ajouter une note (glisser pour régler sa durée).
    Clavier : Suppr, ↑/↓ (Maj = octave), ←/→, Ctrl+Z / Ctrl+Y. Alt pendant un glisser = sans aimantation.
    """

    selectionChanged = Signal(float, float)
    notesEdited = Signal(str, dict)          # action, détail
    seekRequested = Signal(float)
    notePreview = Signal(int)                 # hauteur à faire entendre
    noteSelected = Signal(object)             # note choisie (ou None)
    historyChanged = Signal(bool, bool)       # annuler possible, rétablir possible

    EDGE = 6          # px : zone de prise du bord droit
    LEFT = 40         # px : colonne des noms de notes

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
        self.tool = "select"                   # « select » ou « draw »
        self.snap = 0.0                        # pas de la grille (s), 0 = libre
        self.snap_origin = 0.0
        self.px_per_s = 0.0                    # 0 = toute la piste dans la largeur
        self._drag: float | None = None
        self._mode: str | None = None          # zone / move / resize
        self._press = None                     # (t, hauteur, note d'origine)
        self._before: list | None = None
        self._frozen: tuple[int, int] | None = None
        self._undo: list[list] = []
        self._redo: list[list] = []
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumHeight(260)

    # ------------------------------------------------------------------ données
    def set_notes(self, notes: list[tuple], duration: float, color: str, drums: bool = False) -> None:
        self.notes = [tuple(n) for n in notes]
        self.duration = max(duration, 1.0)
        self.color = QColor(color)
        self.drums = drums
        self.selected_note = None
        self.ghost = []
        self.doubtful = set()
        self.zones = []
        self._undo, self._redo = [], []
        self.historyChanged.emit(False, False)
        self._fit_width()
        self.update()

    def set_zoom(self, px_per_s: float) -> None:
        self.px_per_s = max(0.0, px_per_s)
        self._fit_width()
        self.update()

    def _fit_width(self) -> None:
        if self.px_per_s > 0:
            self.setMinimumWidth(int(self.LEFT + self.duration * self.px_per_s))
        else:
            self.setMinimumWidth(0)

    def _range(self) -> tuple[int, int]:
        if self._frozen:
            return self._frozen
        pitches = [n[2] for n in self.notes + self.ghost] or [60]
        lo, hi = min(pitches) - 3, max(pitches) + 3
        if hi - lo < 24:
            c = (hi + lo) // 2
            lo, hi = c - 12, c + 12
        return max(0, lo), min(127, hi)

    def _geom(self):
        lo, hi = self._range()
        left = self.LEFT
        w = max(1, self.width() - left)
        row = self.height() / (hi - lo + 1)
        return lo, hi, left, w, row

    def _note_rect(self, n, geom) -> QRectF:
        lo, hi, left, w, row = geom
        x0 = left + n[0] / self.duration * w
        x1 = left + n[1] / self.duration * w
        y = (hi - n[2]) * row
        return QRectF(x0, y + 0.5, max(3.0, x1 - x0), max(2.0, row - 1))

    def _x_to_t(self, x: float) -> float:
        lo, hi, left, w, row = self._geom()
        return float(np.clip((x - left) / w * self.duration, 0, self.duration))

    def t_to_x(self, t: float) -> float:
        lo, hi, left, w, row = self._geom()
        return left + t / self.duration * w

    def _y_to_pitch(self, y: float) -> int:
        lo, hi, left, w, row = self._geom()
        return int(np.clip(hi - int(y // row), lo, hi))

    def _snap(self, t: float, free: bool = False) -> float:
        if free or self.snap <= 0:
            return t
        return self.snap_origin + round((t - self.snap_origin) / self.snap) * self.snap

    def _hit(self, pos) -> tuple[int | None, bool]:
        """(indice de la note sous la souris, sur son bord droit ?)"""
        geom = self._geom()
        for i in range(len(self.notes) - 1, -1, -1):
            r = self._note_rect(self.notes[i], geom)
            if r.adjusted(-2, -1, 3, 1).contains(pos):
                return i, pos.x() >= r.right() - self.EDGE and r.width() > 8
        return None, False

    # ------------------------------------------------------------------ historique
    def _push_undo(self, before: list) -> None:
        self._undo.append(before)
        self._undo = self._undo[-200:]
        self._redo.clear()
        self.historyChanged.emit(True, False)

    def undo(self) -> None:
        if not self._undo:
            return
        self._redo.append(list(self.notes))
        self.notes = self._undo.pop()
        self._after_history("undo")

    def redo(self) -> None:
        if not self._redo:
            return
        self._undo.append(list(self.notes))
        self.notes = self._redo.pop()
        self._after_history("redo")

    def _after_history(self, action: str) -> None:
        self.selected_note = None
        self.doubtful = set()
        self.noteSelected.emit(None)
        self.historyChanged.emit(bool(self._undo), bool(self._redo))
        self.notesEdited.emit(action, {"notes": len(self.notes)})
        self.update()

    # ------------------------------------------------------------------ actions publiques
    def select(self, i: int | None) -> None:
        self.selected_note = i
        self.noteSelected.emit(self.notes[i] if i is not None else None)
        self.update()

    def delete_selected(self) -> None:
        i = self.selected_note
        if i is None or i >= len(self.notes):
            return
        self._push_undo(list(self.notes))
        n = self.notes.pop(i)
        self.doubtful = {j - (j > i) for j in self.doubtful if j != i}
        self.select(None)
        self.notesEdited.emit("delete", {"note": list(n)})

    def transpose_selected(self, step: int) -> None:
        i = self.selected_note
        if i is None or i >= len(self.notes):
            return
        n = self.notes[i]
        p = int(np.clip(n[2] + step, 0, 127))
        if p == n[2]:
            return
        self._push_undo(list(self.notes))
        self.notes[i] = (n[0], n[1], p, n[3])
        self.doubtful.discard(i)
        self.select(i)
        self.notePreview.emit(p)
        self.notesEdited.emit("transpose", {"note": list(n), "semitones": step})

    def shift_selected(self, dt: float) -> None:
        i = self.selected_note
        if i is None or i >= len(self.notes):
            return
        n = self.notes[i]
        dt = max(-n[0], min(dt, self.duration - n[1]))
        if abs(dt) < 1e-6:
            return
        self._push_undo(list(self.notes))
        self.notes[i] = (n[0] + dt, n[1] + dt, n[2], n[3])
        self.select(i)
        self.notesEdited.emit("move", {"note": list(n), "dt": round(dt, 3), "dp": 0})

    def add_note(self, t: float, pitch: int, length: float | None = None) -> int:
        length = length or (self.snap * 4 if self.snap > 0 else 0.5)
        t = max(0.0, min(t, self.duration - 0.05))
        self._push_undo(list(self.notes))
        self.notes.append((t, min(self.duration, t + length), int(pitch), 90))
        i = len(self.notes) - 1
        self.select(i)
        self.notePreview.emit(int(pitch))
        self.notesEdited.emit("add", {"note": list(self.notes[i])})
        return i

    # ------------------------------------------------------------------ souris
    def mousePressEvent(self, e):  # noqa: N802
        self.setFocus()
        pos = e.position()
        i, edge = self._hit(pos)
        if e.button() == Qt.MouseButton.RightButton:
            if i is not None:
                self.select(i)
                self._context_menu(e.globalPosition().toPoint())
            return
        if e.button() != Qt.MouseButton.LeftButton:
            return
        if i is not None:
            self.select(i)
            self.notePreview.emit(self.notes[i][2])
            self._frozen = self._range()
            self._before = list(self.notes)
            self._press = (self._x_to_t(pos.x()), self._y_to_pitch(pos.y()), self.notes[i])
            self._mode = "resize" if edge else "move"
            self.sel = None
            return
        if self.tool == "draw":
            self._start_draw(pos)
            return
        self.select(None)
        self._mode = "zone"
        self._drag = self._x_to_t(pos.x())
        self.sel = None
        self.update()

    def mouseDoubleClickEvent(self, e):  # noqa: N802
        if e.button() != Qt.MouseButton.LeftButton:
            return
        i, _ = self._hit(e.position())
        if i is None:
            self._mode = None
            self._drag = None
            self.sel = None
            self.selectionChanged.emit(0.0, 0.0)
            self._start_draw(e.position())

    def _start_draw(self, pos) -> None:
        free = bool(self.snap <= 0)
        t = self._snap(self._x_to_t(pos.x()), free)
        if self.snap > 0 and t > self._x_to_t(pos.x()):
            t -= self.snap          # la note commence sur la case cliquée
        self._frozen = self._range()
        before = list(self.notes)
        i = self.add_note(max(0.0, t), self._y_to_pitch(pos.y()))
        # le glisser qui suit règle la durée de la nouvelle note (déjà dans l'historique)
        self._before = None
        self._press = (self._x_to_t(pos.x()), self.notes[i][2], self.notes[i])
        self._mode = "resize"
        self._undo[-1] = before

    def mouseMoveEvent(self, e):  # noqa: N802
        pos = e.position()
        free = bool(e.modifiers() & Qt.KeyboardModifier.AltModifier)
        if self._mode == "zone" and self._drag is not None:
            t = self._x_to_t(pos.x())
            self.sel = tuple(sorted((self._drag, t)))
            self.update()
            return
        if self._mode in ("move", "resize") and self._press and self.selected_note is not None:
            t0, p0, orig = self._press
            i = self.selected_note
            t = self._x_to_t(pos.x())
            if self._mode == "move":
                start = self._snap(orig[0] + (t - t0), free)
                length = orig[1] - orig[0]
                start = float(np.clip(start, 0, self.duration - length))
                pitch = int(np.clip(orig[2] + self._y_to_pitch(pos.y()) - p0, 0, 127))
                if pitch != self.notes[i][2]:
                    self.notePreview.emit(pitch)
                self.notes[i] = (start, start + length, pitch, orig[3])
            else:
                minlen = max(0.03, self.snap / 2 if self.snap > 0 else 0.03)
                end = max(orig[0] + minlen, min(self.duration, self._snap(t, free)))
                self.notes[i] = (orig[0], end, orig[2], orig[3])
            self.noteSelected.emit(self.notes[i])
            self.update()
            return
        # survol : curseur adapté
        i, edge = self._hit(pos)
        if i is not None:
            self.setCursor(Qt.CursorShape.SizeHorCursor if edge else Qt.CursorShape.OpenHandCursor)
            self.setToolTip(note_name(self.notes[i][2]) if not self.drums else "")
        else:
            self.setCursor(Qt.CursorShape.CrossCursor if self.tool == "draw" else Qt.CursorShape.ArrowCursor)
            self.setToolTip("")

    def mouseReleaseEvent(self, e):  # noqa: N802
        mode, self._mode = self._mode, None
        self._frozen = None
        if mode == "zone" and self._drag is not None:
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
            return
        if mode in ("move", "resize") and self._press and self.selected_note is not None:
            orig = self._press[2]
            i = self.selected_note
            new = self.notes[i]
            self._press = None
            if self._before is not None and new != orig:
                self._push_undo(self._before)
                self.doubtful.discard(i)
                if mode == "move":
                    self.notesEdited.emit("move", {"note": list(orig), "dt": round(new[0] - orig[0], 3),
                                                   "dp": new[2] - orig[2]})
                else:
                    self.notesEdited.emit("resize", {"note": list(orig), "end": round(new[1], 3)})
            elif self._before is None and new != orig:
                self.notesEdited.emit("resize", {"note": list(orig), "end": round(new[1], 3)})
            self._before = None
            self.update()

    def wheelEvent(self, e):  # noqa: N802
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            cur = self.px_per_s or max(1.0, (self.width() - self.LEFT) / self.duration)
            f = 1.25 if e.angleDelta().y() > 0 else 0.8
            self.set_zoom(float(np.clip(cur * f, 5, 800)))
            e.accept()
            return
        super().wheelEvent(e)

    def _context_menu(self, at) -> None:
        from PySide6.QtWidgets import QMenu

        m = QMenu(self)
        m.addAction("Supprimer la note", self.delete_selected)
        if not self.drums:
            m.addSeparator()
            m.addAction("Monter d'un demi-ton", lambda: self.transpose_selected(1))
            m.addAction("Descendre d'un demi-ton", lambda: self.transpose_selected(-1))
            m.addAction("Monter d'une octave", lambda: self.transpose_selected(12))
            m.addAction("Descendre d'une octave", lambda: self.transpose_selected(-12))
        m.exec(at)

    # ------------------------------------------------------------------ clavier
    def keyPressEvent(self, e):  # noqa: N802
        ctrl = e.modifiers() & Qt.KeyboardModifier.ControlModifier
        shift = e.modifiers() & Qt.KeyboardModifier.ShiftModifier
        k = e.key()
        if ctrl and k == Qt.Key.Key_Z:
            self.redo() if shift else self.undo()
            return
        if ctrl and k == Qt.Key.Key_Y:
            self.redo()
            return
        i = self.selected_note
        if i is None or i >= len(self.notes):
            return super().keyPressEvent(e)
        if k in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selected()
        elif k in (Qt.Key.Key_Up, Qt.Key.Key_Down) and not self.drums:
            step = 12 if shift else 1
            self.transpose_selected(step if k == Qt.Key.Key_Up else -step)
        elif k in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            dt = self.snap if self.snap > 0 else 0.05
            self.shift_selected(dt if k == Qt.Key.Key_Right else -dt)
        elif k == Qt.Key.Key_Escape:
            self.select(None)
        else:
            return super().keyPressEvent(e)

    # ------------------------------------------------------------------ dessin
    def paintEvent(self, e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor(theme.SURFACE))
        geom = self._geom()
        lo, hi, left, w, row = geom
        vis = self.visibleRegion().boundingRect()
        vx0 = max(0, vis.left())
        small = QFont(self.font())
        small.setPointSizeF(7.5)
        p.setFont(small)
        for pitch in range(lo, hi + 1):
            y = (hi - pitch) * row
            black = pitch % 12 in (1, 3, 6, 8, 10)
            p.fillRect(QRectF(left, y, w, row), QColor("#13161e" if black else theme.SURFACE))
            if pitch % 12 == 0:
                p.setPen(QPen(QColor(theme.BORDER), 1))
                p.drawLine(QPointF(left, y + row), QPointF(left + w, y + row))
        # grille de temps (mesures/temps) quand on est assez zoomé
        if self.snap > 0:
            beat = self.snap * 4
            px_beat = beat / self.duration * w
            if px_beat >= 14:
                t = self.snap_origin % beat
                k = 0
                pen_b = QPen(QColor(255, 255, 255, 18), 1)
                pen_s = QPen(QColor(255, 255, 255, 8), 1)
                step = self.snap if px_beat >= 60 else beat
                while t < self.duration:
                    x = left + t / self.duration * w
                    on_beat = abs(((t - self.snap_origin) / beat) - round((t - self.snap_origin) / beat)) < 1e-3
                    p.setPen(pen_b if on_beat else pen_s)
                    p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
                    t += step
                    k += 1
                    if k > 20000:
                        break
        for z in self.zones:
            x0 = left + z[0] / self.duration * w
            x1 = left + z[1] / self.duration * w
            p.fillRect(QRectF(x0, 0, x1 - x0, 4), QColor(theme.WARNING))
            c = QColor(theme.WARNING)
            c.setAlpha(22)
            p.fillRect(QRectF(x0, 4, x1 - x0, self.height() - 4), c)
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
            col.setAlpha(130 + int(n[3] / 127 * 125))
            if i == self.selected_note:
                col = col.lighter(135)
                p.setPen(QPen(QColor("white"), 1.6))
            elif i in self.doubtful:
                p.setPen(QPen(QColor(theme.WARNING), 1.4))
            else:
                p.setPen(QPen(col.darker(160), 1))
            p.setBrush(col)
            p.drawRoundedRect(r, 3, 3)
            if r.width() > 34 and row >= 11 and not self.drums:
                p.setPen(QColor(0, 0, 0, 170))
                p.drawText(r.adjusted(4, 0, -2, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                           note_name(n[2]))
        for n in self.ghost:
            r = self._note_rect(n, geom)
            p.setPen(QPen(QColor(theme.WARNING), 1))
            c = QColor(theme.WARNING)
            c.setAlpha(120)
            p.setBrush(c)
            p.drawRoundedRect(r, 3, 3)
        x = left + self.playhead / self.duration * w
        p.setPen(QPen(QColor("white"), 1.2))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        # colonne des notes (toujours visible, même en défilant)
        p.fillRect(QRectF(vx0, 0, left, self.height()), QColor(theme.BG))
        for pitch in range(lo, hi + 1):
            y = (hi - pitch) * row
            black = pitch % 12 in (1, 3, 6, 8, 10)
            key = QRectF(vx0 + left - 12, y, 12, row)
            p.fillRect(key, QColor("#2a2d36" if black else "#d9d6cf"))
            if pitch % 12 == 0 and row * 12 > 40:
                p.setPen(QColor(theme.TEXT_DIM))
                p.drawText(QRectF(vx0, y - row, left - 15, row * 2),
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, note_name(pitch))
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
        t = label("Déposez un fichier audio ici", "H2")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        s = label("ou cliquez pour parcourir  ·  MP3, WAV, FLAC, M4A, OGG, vidéo", "Dim")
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
