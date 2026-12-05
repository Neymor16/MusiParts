"""Zones incertaines : là où le logiciel hésite, pour que l'utilisateur ne vérifie que là.

Séparation : dans chaque fenêtre d'une seconde, on regarde si l'énergie d'une piste se trouve dans
des zones du spectre où d'autres pistes sont aussi fortes (son partagé = fuite probable).
Partition : notes dont l'activation est proche du seuil, et passages où le modèle « voit »
des notes sans oser les écrire (notes peut-être manquantes).
"""
from __future__ import annotations

import numpy as np

from musiparts.core import audio
from musiparts.core.audio import SR

WIN_S = 1.0
DEFAULT_SEP_THRESHOLD = 0.4
DEFAULT_TR_THRESHOLD = 0.35


def _merge(windows: list[tuple[float, float, float]], gap: float = 0.6, max_len: float = 8.0
           ) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b, s in sorted(windows):
        if out and a - out[-1][1] <= gap and b - out[-1][0] <= max_len:
            out[-1][1] = b
            out[-1][2] = max(out[-1][2], s)
        else:
            out.append([a, b, s])
    return [[round(a, 2), round(b, 2), round(s, 3)] for a, b, s in out]


def separation_doubts(tracks: dict[str, np.ndarray], threshold: float = DEFAULT_SEP_THRESHOLD,
                      max_zones: int = 12) -> dict[str, list[list[float]]]:
    """Calcule les zones douteuses de chaque piste. `tracks` : {clé: audio stéréo 44,1 kHz}."""
    import librosa

    keys = list(tracks)
    if len(keys) < 2:
        return {k: [] for k in keys}
    n = min(len(v) for v in tracks.values())
    chunk = 30 * SR
    hop = 1024
    win_frames = int(WIN_S * SR / hop)
    per_stem: dict[str, list[tuple[float, float, float]]] = {k: [] for k in keys}
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        mags = np.stack([np.abs(librosa.stft(tracks[k][c0:c1].mean(axis=1), n_fft=2048, hop_length=hop)) ** 2
                         for k in keys])                       # [pistes, fréquences, trames]
        total = mags.sum(axis=0) + 1e-10
        share = mags / total                                   # part de chaque piste dans chaque case
        for w0 in range(0, mags.shape[2], win_frames):
            w1 = min(mags.shape[2], w0 + win_frames)
            t0 = (c0 + w0 * hop) / SR
            t1 = (c0 + w1 * hop) / SR
            if w1 - w0 < win_frames // 2:                      # bout de fenêtre en fin de morceau
                continue
            seg_total = total[:, w0:w1].sum()
            for i, k in enumerate(keys):
                e = mags[i, :, w0:w1]
                ek = e.sum()
                if ek <= 1e-8 or ek / seg_total < 0.03:       # piste quasi muette ici : rien à vérifier
                    continue
                if 10 * np.log10(ek / max(1, e.size) + 1e-12) < -75:
                    continue
                u = float((e * (1 - share[i, :, w0:w1])).sum() / ek)
                per_stem[k].append((t0, t1, u))
    out = {}
    for k, wins in per_stem.items():
        if not wins:
            out[k] = []
            continue
        # Seuil absolu (appris) ET relatif : on ne garde que les passages les plus douteux de la piste.
        rel = float(np.percentile([w[2] for w in wins], 85))
        wins = [w for w in wins if w[2] >= max(threshold, rel)]
        zones = _merge(wins)
        zones.sort(key=lambda z: -z[2])
        out[k] = sorted(zones[:max_zones])
    return out


def transcription_doubts(notes: list[tuple], conf: list[float], frame_thresh: float,
                         raw: dict | None = None, threshold: float = DEFAULT_TR_THRESHOLD,
                         max_zones: int = 15) -> tuple[list[int], list[list[float]]]:
    """Renvoie (indices des notes douteuses, zones douteuses)."""
    doubtful = [i for i, c in enumerate(conf) if c < frame_thresh + 0.12]
    if not notes:
        return [], []
    end = max(n[1] for n in notes)
    windows = []
    t = 0.0
    while t < end:
        idx = [i for i, n in enumerate(notes) if t <= n[0] < t + 2.0]
        if idx:
            frac = sum(1 for i in idx if i in set(doubtful)) / len(idx)
            if frac >= threshold:
                windows.append((t, t + 2.0, frac))
        t += 2.0
    if raw is not None and "note" in raw:
        from basic_pitch.note_creation import model_frames_to_time

        act = raw["note"]
        times = model_frames_to_time(act.shape[0])
        peak = act.max(axis=1)
        near = (peak > frame_thresh * 0.6) & (peak < frame_thresh)
        for t0 in np.arange(0, times[-1] if len(times) else 0, 2.0):
            sel = (times >= t0) & (times < t0 + 2.0)
            if sel.any():
                r = float(near[sel].mean())
                if r > 0.25:
                    windows.append((float(t0), float(t0) + 2.0, min(1.0, r)))
    zones = _merge(windows, gap=0.1, max_len=6.0)
    zones.sort(key=lambda z: -z[2])
    return doubtful, sorted(zones[:max_zones])


def compute_project_doubts(project, threshold: float = DEFAULT_SEP_THRESHOLD) -> dict:
    tracks = {k: project.load_stem(k) for k in project.visible()}
    project.doubts = separation_doubts(tracks, threshold)
    project.save()
    return project.doubts


def remove_zone(zones: list, a: float, b: float) -> list:
    return [z for z in zones if z[1] <= a or z[0] >= b]


def level_db(x: np.ndarray) -> float:
    return audio.rms_db(x)
