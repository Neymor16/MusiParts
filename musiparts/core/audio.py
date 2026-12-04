"""Lecture/écriture audio. Toute l'application travaille en 44,1 kHz stéréo float32."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from musiparts.paths import ffmpeg_exe

SR = 44100

_NO_WINDOW = 0x08000000 if hasattr(subprocess, "STARTUPINFO") else 0  # CREATE_NO_WINDOW


def run_quiet(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, creationflags=_NO_WINDOW)


def convert_to_wav(src: Path, dst: Path) -> Path:
    """Convertit n'importe quel format (mp3, m4a, webm, flac…) en WAV 44,1 kHz stéréo."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    res = run_quiet([ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
                     "-vn", "-ac", "2", "-ar", str(SR), "-c:a", "pcm_s16le", str(dst)])
    if res.returncode != 0 or not dst.exists():
        raise RuntimeError(f"Conversion audio impossible : {res.stderr.strip()[-400:]}")
    return dst


def load(path: Path) -> np.ndarray:
    """Charge un fichier en tableau (échantillons, 2) float32 à 44,1 kHz."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR:
        import librosa

        data = librosa.resample(data.T, orig_sr=sr, target_sr=SR).T.astype(np.float32)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    return np.ascontiguousarray(data[:, :2])


def save(path: Path, data: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "FLAC" if path.suffix.lower() == ".flac" else "WAV"
    sf.write(str(path), np.clip(data, -1.0, 1.0), SR, format=fmt, subtype="PCM_16" if fmt == "WAV" else "PCM_24")
    return path


def rms_db(data: np.ndarray) -> float:
    if data.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))
    return 20 * np.log10(max(rms, 1e-6))


def active_ratio(data: np.ndarray, threshold_db: float = -45.0, win: int = SR // 10) -> float:
    """Part du temps où la piste joue vraiment (fenêtres de 100 ms au-dessus du seuil)."""
    mono = data.mean(axis=1) if data.ndim == 2 else data
    n = len(mono) // win
    if n == 0:
        return 0.0
    frames = mono[: n * win].reshape(n, win)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    return float(np.mean(20 * np.log10(np.maximum(rms, 1e-6)) > threshold_db))


def crossfade_replace(dst: np.ndarray, src: np.ndarray, start: int, end: int, fade: int = 2048) -> np.ndarray:
    """Remplace dst[start:end] par src[start:end] avec un fondu enchaîné aux bords."""
    out = dst.copy()
    start, end = max(0, start), min(len(dst), end)
    if end <= start:
        return out
    seg_len = end - start
    fade = min(fade, seg_len // 2)
    w = np.ones(seg_len, dtype=np.float32)
    if fade > 0:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        w[:fade] = ramp
        w[-fade:] = ramp[::-1]
    w = w[:, None]
    out[start:end] = dst[start:end] * (1 - w) + src[start:end] * w
    return out
