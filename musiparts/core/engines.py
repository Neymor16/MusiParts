"""Moteurs de transcription spécialisés, choisis selon l'instrument.

- « mono » : instruments qui jouent une note à la fois (flûte, voix, violoncelle, trompette, basse…).
  Suivi de hauteur CREPE (très précis, y compris avec vibrato), puis découpage en notes.
- « basic-pitch » : modèle généraliste polyphonique (piano, guitare, « Autres »…).
- « auto » : le meilleur moteur pour l'instrument selon le banc d'essai.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

Note = tuple  # (début s, fin s, hauteur MIDI, vélocité)

# Instruments monodiques : le moteur « mono » s'applique
MONO = {"flute", "piccolo", "clarinet", "oboe", "bassoon", "saxophone", "trumpet", "trombone", "horn", "tuba",
        "vocals", "violin", "viola", "cello", "contrabass", "bass", "harmonica", "whistle", "recorder"}

# plage de fréquences (Hz) par instrument pour le suivi de hauteur
RANGES = {
    "bass": (30, 500), "contrabass": (30, 500), "tuba": (30, 500), "cello": (60, 1100), "bassoon": (55, 700),
    "trombone": (70, 700), "viola": (120, 1500), "violin": (180, 3600), "flute": (240, 2600),
    "piccolo": (500, 4500), "clarinet": (130, 1800), "oboe": (230, 1700), "saxophone": (100, 1100),
    "trumpet": (160, 1200), "horn": (60, 900), "vocals": (70, 1200),
}

_CREPE_LOADED: dict[str, bool] = {}


def engine_for(inst: str) -> str:
    """Le banc d'essai (tools/banc_essai.py) a montré que Basic Pitch + double vérification des notes
    tenues fait mieux en moyenne que CREPE seul (et 100 fois plus vite) : « mono » reste en option."""
    return "basic-pitch"


def transcribe(path: Path, inst: str, params, engine: str = "auto") -> list[Note]:
    from musiparts.core.transcriber import notes_from_raw, run_basic_pitch

    if engine == "auto":
        engine = engine_for(inst)
    if engine == "mono":
        return transcribe_mono(path, inst, params)
    raw = run_basic_pitch(path)
    notes = notes_from_raw(raw, params)
    if engine in ("clean", "auto+clean"):
        from musiparts.core.cleanup import clean_notes

        notes, _rep = clean_notes(notes, raw, inst, mono=params.mono)
    return notes


# ---------------------------------------------------------------------- monodique (CREPE)
def pitch_track(y: np.ndarray, sr: int, fmin: float, fmax: float, model: str = "full"):
    """Hauteur (MIDI, flottant) et confiance toutes les 10 ms."""
    from musiparts._shims import ensure_torchaudio

    ensure_torchaudio()
    import librosa
    import torch
    import torchcrepe

    from musiparts.core import settings

    y16 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)
    x = torch.from_numpy(y16)[None]
    dev = "cuda" if torch.cuda.is_available() and settings.get("device") != "cpu" else "cpu"
    with torch.inference_mode():
        f0, per = torchcrepe.predict(x, 16000, hop_length=160, fmin=fmin, fmax=fmax, model=model,
                                     decoder=torchcrepe.decode.viterbi, return_periodicity=True,
                                     batch_size=512, device=dev, pad=True)
    f0 = f0[0].cpu().numpy()
    per = per[0].cpu().numpy()
    per = torchcrepe.filter.median(torch.from_numpy(per)[None], 3)[0].numpy()
    midi = 69 + 12 * np.log2(np.maximum(f0, 1.0) / 440.0)
    return midi, per, y16


def segment_notes(midi: np.ndarray, conf: np.ndarray, rms_db: np.ndarray, onset_env: np.ndarray | None,
                  hop: float = 0.01, conf_thr: float = 0.45, min_len: float = 0.06, silence_db: float = -45.0,
                  ) -> list[Note]:
    """Découpe une courbe de hauteur en notes.

    Une note commence quand le son devient « tonal », quand la hauteur change durablement de plus d'un
    demi-ton (le vibrato, plus étroit, ne coupe pas), ou sur une nouvelle attaque (note répétée)."""
    n = len(midi)
    voiced = (conf >= conf_thr) & (rms_db[:n] > silence_db)
    # bouche les micro-trous (≤ 30 ms)
    v = voiced.copy()
    i = 0
    while i < n:
        if not v[i]:
            j = i
            while j < n and not v[j]:
                j += 1
            if 0 < i and j < n and j - i <= 3:
                v[i:j] = True
            i = j
        else:
            i += 1
    notes: list[Note] = []
    onsets = set()
    if onset_env is not None and len(onset_env):
        from scipy.signal import find_peaks

        env = onset_env[:n]
        thr = np.median(env) + 2.0 * np.std(env)
        pk, _ = find_peaks(env, height=thr, distance=6)
        onsets = set(int(p) for p in pk)

    def flush(a: int, b: int) -> None:
        if (b - a) * hop < min_len:
            return
        seg = midi[a:b]
        w = conf[a:b] + 1e-3
        center = float(np.median(seg[len(seg) // 5: max(len(seg) // 5 + 1, 4 * len(seg) // 5)]))
        pitch = int(round(center))
        # vélocité d'après le niveau sonore
        lvl = float(np.mean(rms_db[a:b]))
        vel = int(np.clip(64 + (lvl + 20) * 2.0, 30, 120))
        del w
        notes.append((a * hop, b * hop, pitch, vel))

    i = 0
    while i < n:
        if not v[i]:
            i += 1
            continue
        start = i
        ref = midi[i]
        j = i + 1
        while j < n and v[j]:
            ref = 0.85 * ref + 0.15 * midi[j - 1] if j - start < 8 else ref
            if j - start >= 4:
                # changement de note durable (> 0,7 demi-ton pendant 40 ms)
                if all(abs(midi[k] - ref) > 0.7 for k in range(j, min(n, j + 4)) if v[k]) and j + 3 < n:
                    break
                if j in onsets and j - start >= 6:
                    break
            j += 1
        flush(start, j)
        i = j
    return merge_same(notes)


def merge_same(notes: list[Note], gap: float = 0.03) -> list[Note]:
    """Réunit deux morceaux d'une même note séparés par un trou minuscule."""
    out: list[Note] = []
    for nt in notes:
        if out and nt[2] == out[-1][2] and nt[0] - out[-1][1] <= gap:
            p = out[-1]
            out[-1] = (p[0], nt[1], p[2], max(p[3], nt[3]))
        else:
            out.append(nt)
    return out


def transcribe_mono(path: Path, inst: str, params) -> list[Note]:
    import librosa

    from musiparts.core import audio

    data = audio.load(path)
    y = data.mean(axis=1) if data.ndim == 2 else data
    sr = audio.SR
    fmin, fmax = RANGES.get(inst, (60, 2000))
    midi, conf, y16 = pitch_track(y, sr, fmin, fmax)
    hop = 160
    rms = librosa.feature.rms(y=y16, frame_length=1024, hop_length=hop, center=True)[0]
    rms_db = 20 * np.log10(np.maximum(rms, 1e-6))
    rms_db = rms_db - max(-20.0, float(np.percentile(rms_db, 99)) + 0) - 0  # 0 dB = passage le plus fort
    onset_env = librosa.onset.onset_strength(y=y16, sr=16000, hop_length=hop)
    m = min(len(midi), len(rms_db), len(onset_env))
    notes = segment_notes(midi[:m], conf[:m], rms_db[:m], onset_env[:m],
                          min_len=max(0.05, params.min_ms / 1000 * 0.6))
    lo = 69 + 12 * np.log2(fmin / 440)
    hi = 69 + 12 * np.log2(fmax / 440)
    return [nt for nt in notes if lo - 1 <= nt[2] <= hi + 1]
