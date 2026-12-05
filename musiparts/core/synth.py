"""Petit synthétiseur pour écouter les notes transcrites par-dessus la piste."""
from __future__ import annotations

import numpy as np

from musiparts.core.audio import SR


_SYNTH = None
_SFID = None


def _soundfont_synth():
    """Synthétiseur General MIDI (TinySoundFont + GeneralUser GS), ou None si indisponible."""
    global _SYNTH, _SFID
    if _SYNTH is None:
        from musiparts.paths import soundfont_path

        sf = soundfont_path()
        if sf is None:
            return None
        try:
            import tinysoundfont

            _SYNTH = tinysoundfont.Synth(samplerate=SR, gain=-3)
            _SFID = _SYNTH.sfload(str(sf))
        except Exception:  # noqa: BLE001
            _SYNTH = False
    return _SYNTH or None


def instrument_sound_available() -> bool:
    return _soundfont_synth() is not None


def render_notes(notes, length: int, drums: bool = False, gain: float = 0.25, program: int | None = None,
                 ) -> np.ndarray:
    """Rend les notes en audio stéréo. Avec la banque de sons : le vrai timbre de l'instrument
    (programme General MIDI `program`), sinon un son de synthèse simple."""
    if program is not None or drums:
        syn = _soundfont_synth()
        if syn is not None:
            try:
                return _render_sf(syn, notes, length, drums, program or 0)
            except Exception:  # noqa: BLE001  on retombe sur le son de synthèse
                pass
    return _render_simple(notes, length, drums, gain)


def _render_sf(syn, notes, length: int, drums: bool, program: int) -> np.ndarray:
    syn.notes_off()
    syn.sounds_off()
    ch = 9 if drums else 0
    syn.program_select(ch, _SFID, 128 if drums else 0, 0 if drums else program, is_drums=drums)
    events = []
    for s, e, p, v in notes:
        a = int(max(0.0, s) * SR)
        b = max(a + int(0.03 * SR), int(e * SR))
        if a >= length:
            continue
        events.append((a, 1, int(p), int(max(1, min(127, v)))))
        events.append((min(b, length - 1), 0, int(p), 0))
    events.sort(key=lambda x: (x[0], x[1]))
    out = np.zeros((length, 2), dtype=np.float32)
    pos = 0
    for t, on, p, v in events:
        if t > pos:
            buf = np.frombuffer(syn.generate(t - pos), dtype=np.float32).reshape(-1, 2)
            out[pos:pos + len(buf)] = buf[: length - pos]
            pos = t
        if on:
            syn.noteon(ch, p, v)
        else:
            syn.noteoff(ch, p)
    if pos < length:
        buf = np.frombuffer(syn.generate(length - pos), dtype=np.float32).reshape(-1, 2)
        out[pos:] = buf[: length - pos]
    syn.notes_off()
    peak = float(np.abs(out).max())
    if peak > 0:
        out *= min(4.0, 0.6 / peak)          # niveau comparable à celui des pistes
    return out


def _render_simple(notes, length: int, drums: bool = False, gain: float = 0.25) -> np.ndarray:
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


def render_one(pitch: int, program: int | None = None, drums: bool = False, seconds: float = 0.6) -> np.ndarray:
    """Une seule note (aperçu sonore quand on touche une note dans l'éditeur)."""
    n = int(seconds * SR)
    return render_notes([(0.0, seconds * 0.7, int(pitch), 100)], n, drums=drums,
                        program=program if program is not None else 0)
