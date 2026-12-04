"""Petit synthétiseur pour écouter les notes transcrites par-dessus la piste."""
from __future__ import annotations

import numpy as np

from musiparts.core.audio import SR


def render_notes(notes, length: int, drums: bool = False, gain: float = 0.25) -> np.ndarray:
    out = np.zeros(length, dtype=np.float32)
    for s, e, p, v in notes:
        a = int(s * SR)
        if a >= length:
            continue
        amp = gain * (v / 127.0)
        if drums:
            dur = int(0.12 * SR)
            t = np.arange(min(dur, length - a)) / SR
            if p == 36:
                sig = np.sin(2 * np.pi * (60 + 90 * np.exp(-t * 30)) * t) * np.exp(-t * 18)
            elif p == 38:
                sig = (np.random.randn(len(t)) * 0.6 + np.sin(2 * np.pi * 190 * t)) * np.exp(-t * 25)
            else:
                sig = np.random.randn(len(t)) * np.exp(-t * 60) * 0.5
        else:
            b = min(length, int(e * SR) + int(0.05 * SR))
            t = np.arange(b - a) / SR
            f = 440.0 * 2 ** ((p - 69) / 12)
            sig = (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) + 0.1 * np.sin(6 * np.pi * f * t))
            env = np.minimum(1, t / 0.01) * np.exp(-t * 2.5)
            rel = max(1, int(0.05 * SR))
            env[-rel:] *= np.linspace(1, 0, min(rel, len(env)))
            sig = sig * env
        out[a:a + len(sig)] += (amp * sig).astype(np.float32)
    return np.repeat(out[:, None], 2, axis=1)
