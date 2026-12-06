"""Rythme : temps, premiers temps de mesure et tempo variable.

On détecte la position de chaque temps (et pas seulement un tempo moyen) : les notes sont ensuite
placées par rapport aux temps réels, ce qui garde des barres de mesure justes même quand le musicien
accélère ou ralentit.

Moteur : Beat This! (CPJKU, licence MIT) quand son modèle est disponible, sinon librosa.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BEAT_THIS_URL = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"
BEAT_THIS_FILE = "beat_this_final0.ckpt"


@dataclass
class Rhythm:
    beats: list = field(default_factory=list)      # instants des temps (s)
    downbeat: int = 0                              # indice du premier « premier temps » dans beats
    beats_per_bar: int = 4
    tempo: float = 120.0                           # tempo médian (BPM)
    engine: str = ""

    @property
    def offset(self) -> float:
        return float(self.beats[self.downbeat]) if self.beats else 0.0


def beat_this_checkpoint() -> Path | None:
    from musiparts.paths import bundle_dir, models_dir

    for d in (bundle_dir() / "models", bundle_dir() / "packaging" / "models", models_dir()):
        p = d / BEAT_THIS_FILE
        if p.exists() and p.stat().st_size > 1_000_000:
            return p
    return None


def _ensure_beat_this(download: bool = True) -> Path | None:
    ck = beat_this_checkpoint()
    if ck is not None or not download:
        return ck
    try:
        from musiparts.core.download import download as dl
        from musiparts.paths import models_dir

        dest = models_dir() / BEAT_THIS_FILE
        dl(BEAT_THIS_URL, dest)
        return dest if dest.exists() else None
    except Exception:  # noqa: BLE001  pas de réseau : on se contente de librosa
        return None


def _beat_this(y: np.ndarray, sr: int, ckpt: Path):
    from musiparts._shims import ensure_torchaudio

    ensure_torchaudio()
    import torch
    from beat_this.inference import File2Beats  # noqa: F401  (vérifie l'installation)
    from beat_this.inference import Audio2Beats

    from musiparts.core import settings

    dev = "cuda" if torch.cuda.is_available() and settings.get("device") != "cpu" else "cpu"
    a2b = Audio2Beats(checkpoint_path=str(ckpt), device=dev, dbn=False)
    beats, downbeats = a2b(y.astype(np.float32), sr)
    return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)


def _librosa_beats(y: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512, aggregate=np.median)
    tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=512, units="time",
                                           tightness=60)
    return np.asarray(beats, dtype=float)


def normalize_tempo(beats: np.ndarray) -> np.ndarray:
    """Ramène le tempo dans une zone lisible (≈ 70–170 BPM) en doublant ou en divisant les temps."""
    if len(beats) < 4:
        return beats
    for _ in range(3):
        bpm = 60.0 / float(np.median(np.diff(beats)))
        if bpm < 68:
            mids = (beats[:-1] + beats[1:]) / 2
            beats = np.sort(np.concatenate([beats, mids]))
        elif bpm > 180:
            beats = beats[::2]
        else:
            break
    return beats


def accents(y: np.ndarray, sr: int, beats: np.ndarray) -> np.ndarray:
    """Force de chaque temps, pour trouver les premiers temps de mesure : les notes longues et appuyées
    (énergie qui suit le temps) et les attaques dans le grave. Réglé sur le banc d'essai."""
    import librosa

    hop = 512
    low = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, fmax=200, n_mels=64)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    fr = np.clip(librosa.time_to_frames(beats, sr=sr, hop_length=hop), 0, len(low) - 1)
    lo = np.array([low[max(0, f - 2):f + 3].max(initial=0) for f in fr])
    en = np.array([rms[f:fr[i + 1]].mean() if i + 1 < len(fr) and fr[i + 1] > f else rms[f:f + 20].mean()
                   for i, f in enumerate(fr)])
    a = en / (en.max() + 1e-9) + 0.5 * lo / (lo.max() + 1e-9)
    if len(a) > 2:
        a[0] = float(np.median(a))      # la toute première attaque sort du silence : elle ne dit rien
    return a


def meter_accents(y: np.ndarray, sr: int, beats: np.ndarray) -> np.ndarray:
    """Accents utilisés pour choisir 2, 3 ou 4 temps par mesure (attaques + changements d'harmonie)."""
    import librosa

    hop = 512
    low = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, fmax=250, n_mels=64)
    full = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    fr = np.clip(librosa.time_to_frames(beats, sr=sr, hop_length=hop), 0, len(full) - 1)
    a = np.zeros(len(beats))
    for i, f in enumerate(fr):
        win = slice(max(0, f - 2), f + 3)
        a[i] = low[win].max(initial=0) / (low.max() + 1e-9) + 0.5 * full[win].max(initial=0) / (full.max() + 1e-9)
        if i > 0:
            c0 = chroma[:, max(0, fr[i - 1]):max(fr[i - 1] + 1, f)].mean(axis=1)
            c1 = chroma[:, f:max(f + 1, fr[i + 1] if i + 1 < len(fr) else f + 8)].mean(axis=1)
            a[i] += 0.8 * float(np.linalg.norm(c1 - c0) / (np.linalg.norm(c0) + np.linalg.norm(c1) + 1e-9))
    if len(a) > 2:
        a[0] = float(np.median(a))
    return a


def best_phase(acc: np.ndarray, bpb: int) -> int:
    best = (-1e9, 0)
    for ph in range(bpb):
        sel = acc[ph::bpb]
        rest = np.delete(acc, np.arange(ph, len(acc), bpb))
        if len(sel) and len(rest) and sel.mean() - rest.mean() > best[0]:
            best = (float(sel.mean() - rest.mean()), ph)
    return best[1]


def guess_meter(acc: np.ndarray) -> tuple[int, int]:
    """(temps par mesure, phase du premier temps) d'après la régularité des accents."""
    best = (4, 0, -1.0)
    for bpb in (4, 3, 2):
        for ph in range(bpb):
            sel = acc[ph::bpb]
            rest = np.delete(acc, np.arange(ph, len(acc), bpb))
            if not len(sel) or not len(rest):
                continue
            contrast = float(sel.mean() - rest.mean())
            # léger avantage au 4/4, le plus courant
            score = contrast + (0.02 if bpb == 4 else 0.0)
            if score > best[2]:
                best = (bpb, ph, score)
    return best[0], best[1]


LAST_ERROR = ""      # dernière raison du repli sur librosa (affichée par l'autotest)


def analyze(path: Path, use_model: bool = True) -> Rhythm:
    import librosa

    y, sr = librosa.load(str(path), sr=22050, mono=True)
    beats = downs = None
    engine = "librosa"
    if use_model:
        ck = _ensure_beat_this()
        if ck is not None:
            try:
                beats, downs = _beat_this(y, sr, ck)
                engine = "beat-this"
            except Exception as exc:  # noqa: BLE001
                global LAST_ERROR
                LAST_ERROR = f"{exc.__class__.__name__}: {exc}"[:200]
                beats = downs = None
    if beats is None or len(beats) < 4:
        beats = _librosa_beats(y, sr)
    if len(beats) < 4:
        return Rhythm([], 0, 4, 120.0, engine)
    raw = beats
    beats = normalize_tempo(beats)
    if downs is not None and len(downs) >= 2 and len(beats) == len(raw):
        idx = [int(np.argmin(np.abs(beats - d))) for d in downs]
        gaps = np.diff(idx)
        bpb = int(np.bincount(gaps[gaps > 0]).argmax()) if len(gaps) else 4
        bpb = bpb if bpb in (2, 3, 4, 6) else 4
        phase = idx[0] % bpb
    else:
        bpb, _ = guess_meter(meter_accents(y, sr, beats))
        phase = best_phase(accents(y, sr, beats), bpb)
    tempo = 60.0 / float(np.median(np.diff(beats)))
    return Rhythm([float(b) for b in beats], int(phase), int(bpb), round(tempo, 1), engine)


def time_to_beats(t: np.ndarray | float, beats: list, downbeat: int) -> np.ndarray:
    """Convertit des secondes en temps comptés depuis le premier « premier temps » (interpolation entre
    les temps détectés, prolongée au tempo des bords)."""
    b = np.asarray(beats, dtype=float)
    idx = np.arange(len(b), dtype=float) - downbeat
    t = np.asarray(t, dtype=float)
    out = np.interp(t, b, idx)
    p0 = (b[1] - b[0]) if len(b) > 1 else 0.5
    p1 = (b[-1] - b[-2]) if len(b) > 1 else 0.5
    out = np.where(t < b[0], idx[0] - (b[0] - t) / p0, out)
    out = np.where(t > b[-1], idx[-1] + (t - b[-1]) / p1, out)
    return out


def scale_beats(beats: list, factor: float) -> list:
    """Applique ×2 / ÷2 au découpage en temps."""
    b = np.asarray(beats, dtype=float)
    if len(b) < 2 or abs(factor - 1) < 1e-6:
        return list(b)
    if factor > 1:
        k = int(round(factor))
        out = []
        for a, c in zip(b[:-1], b[1:]):
            out.extend(a + (c - a) * j / k for j in range(k))
        out.append(b[-1])
        return out
    k = int(round(1 / factor))
    return list(b[::k])
