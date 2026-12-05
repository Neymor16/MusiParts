"""Correction automatique des passages douteux.

Un passage est douteux quand plusieurs pistes se partagent le même son (même fréquence au même moment) :
c'est le signe qu'un instrument « bave » sur une autre piste. Sur ces passages, on redistribue le son
entre les pistes avec des masques plus tranchés (chaque case temps-fréquence va surtout à la piste qui y
domine). La somme des pistes ne change pas, et chaque piste modifiée garde une copie dans l'historique
(bouton ↶ pour revenir en arrière).
"""
from __future__ import annotations

import numpy as np

from musiparts.core import audio
from musiparts.core.audio import SR

DEFAULT_POWER = 2.0
PAD_S = 0.5
N_FFT, HOP = 4096, 1024


def sharpen(segments: dict[str, np.ndarray], power: float = DEFAULT_POWER) -> dict[str, np.ndarray]:
    """Redistribue la somme des `segments` avec des masques de Wiener « durcis » (puissance `power`)."""
    import librosa
    from scipy.ndimage import uniform_filter

    keys = list(segments)
    n = min(len(v) for v in segments.values())
    total = sum(segments[k][:n] for k in keys)
    out = {k: np.zeros((n, total.shape[1]), dtype=np.float32) for k in keys}
    for c in range(total.shape[1]):
        T = librosa.stft(total[:, c], n_fft=N_FFT, hop_length=HOP)
        P = np.stack([np.abs(librosa.stft(segments[k][:n, c], n_fft=N_FFT, hop_length=HOP)) ** 2 for k in keys])
        P = uniform_filter(P, size=(1, 3, 3)) ** power        # lissé : moins de son « métallique »
        M = P / (P.sum(axis=0, keepdims=True) + 1e-20)
        for i, k in enumerate(keys):
            out[k][:, c] = librosa.istft(T * M[i], hop_length=HOP, length=n)
    # ce que la transformée n'a pas restitué exactement est rendu à la piste la plus forte (somme exacte)
    resid = total - sum(out.values())
    loud = max(keys, key=lambda k: float(np.abs(segments[k][:n]).mean()))
    out[loud] = out[loud] + resid.astype(np.float32)
    return out


def _union(zones: list[list[float]], gap: float = 0.3) -> list[list[float]]:
    zs = sorted([list(z[:2]) for z in zones])
    out: list[list[float]] = []
    for a, b in zs:
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def autofix_project(project, feedback=None, threshold: float | None = None, power: float | None = None,
                    max_zones: int = 40) -> list[list[float]]:
    """Nettoie automatiquement les passages douteux de toutes les pistes visibles. Renvoie les passages."""
    from musiparts.core import doubts as D

    keys = project.visible()
    if len(keys) < 2:
        return []
    if threshold is None:
        threshold = feedback.doubt_threshold("separation") if feedback is not None else D.DEFAULT_SEP_THRESHOLD
    if power is None:
        power = float(feedback.get_pref("autofix.power", DEFAULT_POWER) or DEFAULT_POWER) if feedback else DEFAULT_POWER
    tracks = {k: project.load_stem(k) for k in keys}
    found = D.separation_doubts(tracks, threshold, max_zones=max_zones)
    zones = _union([z for zs in found.values() for z in zs])
    if not zones:
        project.autofixed = []
        return []
    n = min(len(v) for v in tracks.values())
    new = {k: tracks[k][:n].copy() for k in keys}
    pad = int(PAD_S * SR)
    for a, b in zones:
        s, e = max(0, int(a * SR) - pad), min(n, int(b * SR) + pad)
        if e - s < SR // 4:
            continue
        fixed = sharpen({k: new[k][s:e] for k in keys}, power)
        for k in keys:
            full = new[k].copy()
            full[s:e] = fixed[k][: e - s]
            new[k] = audio.crossfade_replace(new[k], full, s, e, fade=min(2048, (e - s) // 4))
    for k in keys:
        if not np.array_equal(new[k], tracks[k][:n]):
            project.write_stem(k, new[k])
    project.autofixed = [[round(a, 2), round(b, 2)] for a, b in zones]
    project.save()
    return project.autofixed
