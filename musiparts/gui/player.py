"""Lecteur multi-pistes : mélange en temps réel avec volume, muet, solo, boucle et pré-écoute."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QIODevice, QObject, QTimer, Signal

try:  # sous Linux, QtMultimedia dépend de bibliothèques système (libva, PulseAudio…)
    from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices
    AUDIO_ERROR = ""
except ImportError as exc:  # l'application reste utilisable, sans lecture audio
    QAudioFormat = QAudioSink = QMediaDevices = None
    AUDIO_ERROR = str(exc)

from musiparts.core.audio import SR


class _MixSource(QIODevice):
    def __init__(self, player: "Player"):
        super().__init__()
        self.player = player

    def readData(self, maxlen: int) -> bytes:  # noqa: N802 (API Qt)
        frames = max(0, maxlen // 4)
        return self.player._render(frames).tobytes()

    def writeData(self, data) -> int:  # noqa: N802
        return 0

    def bytesAvailable(self) -> int:  # noqa: N802
        return 1 << 20

    def isSequential(self) -> bool:  # noqa: N802
        return True


class Player(QObject):
    positionChanged = Signal(float)
    stateChanged = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tracks: dict[str, np.ndarray] = {}
        self.gain: dict[str, float] = {}
        self.muted: set[str] = set()
        self.solo: set[str] = set()
        self.length = 0
        self.pos = 0
        self.loop: tuple[int, int] | None = None
        self.preview: dict[str, tuple[int, np.ndarray]] = {}   # piste -> (début, segment de remplacement)
        self.playing = False
        self._fmt = None
        if QAudioFormat is not None:
            fmt = QAudioFormat()
            fmt.setSampleRate(SR)
            fmt.setChannelCount(2)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            self._fmt = fmt
        self._sink: QAudioSink | None = None
        self._src = _MixSource(self)
        self._timer = QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(lambda: self.positionChanged.emit(self.position))

    # ------------------------------------------------------------- contenu
    def set_tracks(self, tracks: dict[str, np.ndarray]) -> None:
        self.stop()
        self.tracks = dict(tracks)
        self.gain = {k: self.gain.get(k, 1.0) for k in tracks}
        self.muted &= set(tracks)
        self.solo &= set(tracks)
        self.length = max((len(v) for v in tracks.values()), default=0)
        self.pos = 0
        self.preview = {}
        self.loop = None
        self.positionChanged.emit(0.0)

    def update_track(self, key: str, data: np.ndarray) -> None:
        self.tracks[key] = data
        self.length = max((len(v) for v in self.tracks.values()), default=0)

    @property
    def position(self) -> float:
        return self.pos / SR

    @property
    def duration(self) -> float:
        return self.length / SR

    def seek(self, seconds: float) -> None:
        self.pos = int(np.clip(seconds * SR, 0, max(0, self.length - 1)))
        self.positionChanged.emit(self.position)

    def set_loop(self, start: float | None, end: float | None) -> None:
        self.loop = None if start is None or end is None or end <= start else (int(start * SR), int(end * SR))

    # ------------------------------------------------------------- transport
    def play(self) -> None:
        if not self.tracks or self.playing or self._fmt is None:
            return
        if self.pos >= self.length - 1:
            self.pos = self.loop[0] if self.loop else 0
        if self._sink is None:
            dev = QMediaDevices.defaultAudioOutput()
            self._sink = QAudioSink(dev, self._fmt, self)
            self._sink.setBufferSize(SR // 5 * 4)   # ~200 ms : réactif et sans craquements
        self._src.open(QIODevice.OpenModeFlag.ReadOnly)
        self._sink.start(self._src)
        self.playing = True
        self._timer.start()
        self.stateChanged.emit(True)

    def pause(self) -> None:
        if not self.playing:
            return
        if self._sink:
            self._sink.stop()
        self._src.close()
        self.playing = False
        self._timer.stop()
        self.stateChanged.emit(False)
        self.positionChanged.emit(self.position)

    def toggle(self) -> None:
        self.pause() if self.playing else self.play()

    def stop(self) -> None:
        self.pause()
        self.pos = self.loop[0] if self.loop else 0
        self.positionChanged.emit(self.position)

    # ------------------------------------------------------------- mixage
    def audible(self) -> list[str]:
        if self.solo:
            return [k for k in self.tracks if k in self.solo]
        return [k for k in self.tracks if k not in self.muted]

    def _render(self, frames: int) -> np.ndarray:
        out = np.zeros((frames, 2), dtype=np.float32)
        written = 0
        while written < frames:
            end_limit = self.loop[1] if self.loop else self.length
            if self.pos >= end_limit:
                if self.loop:
                    self.pos = self.loop[0]
                else:
                    break
            n = min(frames - written, end_limit - self.pos)
            if n <= 0:
                break
            for k in self.audible():
                data = self.tracks[k]
                seg = data[self.pos:self.pos + n]
                if k in self.preview:
                    seg = self._apply_preview(k, seg, self.pos, n)
                g = self.gain.get(k, 1.0)
                out[written:written + len(seg)] += seg * g
            self.pos += n
            written += n
        if written < frames and not self.loop:
            QTimer.singleShot(0, self.pause)
        return (np.clip(out, -1, 1) * 32767).astype(np.int16)

    def _apply_preview(self, key: str, seg: np.ndarray, pos: int, n: int) -> np.ndarray:
        start, rep = self.preview[key]
        a, b = max(pos, start), min(pos + n, start + len(rep))
        if a >= b:
            return seg
        seg = seg.copy()
        seg[a - pos:b - pos] = rep[a - start:b - start]
        return seg


class NotePreview(QObject):
    """Joue un court son (une note qu'on vient de toucher dans l'éditeur), indépendamment du lecteur."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._sink = None
        self._buf = None

    def play(self, audio: np.ndarray) -> None:
        if QAudioFormat is None or audio is None or not len(audio):
            return
        from PySide6.QtCore import QBuffer, QByteArray

        try:
            if self._sink is not None:
                self._sink.stop()
            fmt = QAudioFormat()
            fmt.setSampleRate(SR)
            fmt.setChannelCount(2)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            data = audio if audio.ndim == 2 else np.stack([audio, audio], 1)
            pcm = (np.clip(data, -1, 1) * 32767).astype(np.int16).tobytes()
            self._buf = QBuffer(self)
            self._buf.setData(QByteArray(pcm))
            self._buf.open(QIODevice.OpenModeFlag.ReadOnly)
            self._sink = QAudioSink(QMediaDevices.defaultAudioOutput(), fmt, self)
            self._sink.start(self._buf)
        except Exception:  # noqa: BLE001 - un aperçu sonore raté ne doit rien bloquer
            pass
