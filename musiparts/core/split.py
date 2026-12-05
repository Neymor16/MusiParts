"""Diviser une piste qui mélange deux instruments, selon leur registre (grave / aigu).

On repère les notes jouées (Basic Pitch), puis on attribue à chaque note ses harmoniques
dans le spectrogramme. Les notes sous la limite vont dans la partie grave, les autres dans
la partie aiguë. Ce qui n'appartient à aucune note (bruits, souffle) forme un reste.
La somme grave + aigu + reste redonne exactement la piste d'origine.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from musiparts.core import audio
from musiparts.core.audio import SR

N_FFT = 4096
HOP = 1024


def detect_notes(data: np.ndarray) -> list[tuple]:
    from musiparts.core.transcriber import TrParams, notes_from_raw, run_basic_pitch

    with tempfile.TemporaryDirectory(prefix="musiparts_split_") as d:
        wav = audio.save(Path(d) / "x.wav", data)
        raw = run_basic_pitch(wav)
    return notes_from_raw(raw, TrParams(onset=0.4, frame=0.25, min_ms=60, fmin=27, fmax=4200))


def auto_split_pitch(notes: list[tuple]) -> int:
    """Limite grave/aigu : coupure entre deux groupes de hauteurs (k-moyennes à 2 groupes)."""
    if not notes:
        return 60
    p = np.array([n[2] for n in notes], dtype=float)
    w = np.array([max(0.05, n[1] - n[0]) for n in notes])
    lo, hi = np.percentile(p, 20), np.percentile(p, 80)
    for _ in range(20):
        a = np.abs(p - lo) <= np.abs(p - hi)
        if a.all() or (~a).all():
            break
        lo, hi = np.average(p[a], weights=w[a]), np.average(p[~a], weights=w[~a])
    return int(round((lo + hi) / 2))


def split_by_register(data: np.ndarray, split_pitch: int, notes: list[tuple] | None = None,
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import librosa
    from scipy.ndimage import uniform_filter

    notes = detect_notes(data) if notes is None else notes
    n = len(data)
    S = np.stack([librosa.stft(data[:, c], n_fft=N_FFT, hop_length=HOP) for c in range(data.shape[1])])
    n_bins, n_frames = S.shape[1], S.shape[2]
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    low = np.zeros((n_bins, n_frames), dtype=np.float32)
    high = np.zeros_like(low)
    for s, e, p, v in notes:
        f0 = 440.0 * 2 ** ((p - 69) / 12)
        a = max(0, int(s * SR / HOP) - 1)
        b = min(n_frames, int((e + 0.15) * SR / HOP) + 1)
        target = low if p < split_pitch else high
        h = 1
        while h * f0 < min(16000, SR / 2) and h <= 40:
            f = h * f0
            tol = max(freqs[1] * 1.5, f * 0.03)
            k0, k1 = np.searchsorted(freqs, [f - tol, f + tol])
            target[k0:k1 + 1, a:b] += 1.0 / np.sqrt(h)
            h += 1
    low = uniform_filter(low, size=(3, 3))
    high = uniform_filter(high, size=(3, 3))
    total = low + high
    covered = total > 1e-3
    m_low = np.where(covered, low / np.maximum(total, 1e-9), 0.0)
    m_high = np.where(covered, high / np.maximum(total, 1e-9), 0.0)
    out_low = np.stack([librosa.istft(S[c] * m_low, hop_length=HOP, length=n) for c in range(S.shape[0])], 1)
    out_high = np.stack([librosa.istft(S[c] * m_high, hop_length=HOP, length=n) for c in range(S.shape[0])], 1)
    out_low, out_high = out_low.astype(np.float32), out_high.astype(np.float32)
    rest = (data - out_low - out_high).astype(np.float32)
    return out_low, out_high, rest
