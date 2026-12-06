"""Banc d'essai de la transcription : morceaux dont on connaît la partition exacte.

Des œuvres du domaine public (corpus music21 : chorals de Bach…) sont jouées par le synthétiseur General MIDI
avec le timbre de chaque instrument, puis transcrites. On compare les notes trouvées à la partition
d'origine (mir_eval : attaque à ±50 ms et bonne hauteur).

    python tools/banc_essai.py [moteur,moteur…] [nombre de morceaux]

Moteurs : basic-pitch (actuel), auto (choix par instrument), mono, piano…
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from musiparts.core import instruments as I
from musiparts.core import synth
from musiparts.core.audio import SR

# instrument -> (voix du choral jouée, transposition en demi-tons)
CASES = {
    "flute": ("Soprano", 12),
    "violin": ("Soprano", 0),
    "clarinet": ("Alto", 0),
    "cello": ("Bass", 0),
    "bass": ("Bass", -12),
    "vocals": ("Soprano", 0),
    "trumpet": ("Soprano", 0),
    "piano": (None, 0),          # les 4 voix ensemble
}

CHORALES = ["bwv66.6", "bwv269", "bwv347", "bwv153.1", "bwv86.6", "bwv267", "bwv281", "bwv8.6"]


def chorale_notes(name: str, voice: str | None, transpose: int, bpm: float = 84.0) -> list[tuple]:
    import music21 as m21

    s = m21.corpus.parse(f"bach/{name}")
    parts = [p for p in s.parts if voice is None or voice.lower() in (p.partName or p.id or "").lower()]
    if not parts:
        parts = list(s.parts)[:1]
    beat = 60.0 / bpm
    out = []
    for p in parts:
        for n in p.flatten().notes:
            pitches = n.pitches
            for pt in pitches:
                if n.duration.quarterLength <= 0:
                    continue
                st = float(n.offset) * beat + 0.5
                en = st + float(n.duration.quarterLength) * beat * 0.95
                out.append((st, en, int(pt.midi) + transpose, 92))
    return sorted(out)


def render(notes, inst: str) -> np.ndarray:
    length = int((max(n[1] for n in notes) + 1.5) * SR)
    return synth.render_notes(notes, length, program=I.get(inst).program)


def score(ref, est) -> dict:
    import mir_eval

    if not est:
        return {"P": 0.0, "R": 0.0, "F": 0.0, "F_off": 0.0}

    def arr(ns):
        iv = np.array([[n[0], max(n[1], n[0] + 0.02)] for n in ns])
        hz = 440.0 * 2 ** ((np.array([n[2] for n in ns]) - 69) / 12)
        return iv, hz

    ri, rp = arr(ref)
    ei, ep = arr(est)
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, offset_ratio=None)
    _, _, f2, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep)
    return {"P": p, "R": r, "F": f, "F_off": f2}


def transcribe_with(engine: str, wav: Path, inst: str) -> list[tuple]:
    from musiparts.core import transcriber as T

    return T.transcribe_file(wav, inst, engine=engine)


def main() -> None:
    from musiparts.core import audio

    if len(sys.argv) > 1 and sys.argv[1] == "rythme":
        bench_rhythm(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
        return
    engines = (sys.argv[1] if len(sys.argv) > 1 else "basic-pitch").split(",")
    n_pieces = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    insts = sys.argv[3].split(",") if len(sys.argv) > 3 else list(CASES)
    work = Path(tempfile.mkdtemp(prefix="banc_"))
    table: dict[tuple, list] = {}
    for inst in insts:
        voice, tr = CASES[inst]
        for name in CHORALES[:n_pieces]:
            ref = chorale_notes(name, voice, tr)
            wav = audio.save(work / f"{inst}_{name}.wav", render(ref, inst))
            for eng in engines:
                t = time.time()
                try:
                    est = transcribe_with(eng, wav, inst)
                except Exception as exc:  # noqa: BLE001
                    print(f"  {inst:9s} {name:9s} {eng:12s} ÉCHEC {exc!r}", flush=True)
                    continue
                sc = score(ref, est)
                sc["s"] = time.time() - t
                table.setdefault((inst, eng), []).append(sc)
    print(f"\n{'instrument':10s} {'moteur':12s} {'F (attaque)':>11s} {'F (+durée)':>10s} {'P':>6s} {'R':>6s} {'s':>6s}")
    for (inst, eng), rows in table.items():
        m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        print(f"{inst:10s} {eng:12s} {m['F']:11.3f} {m['F_off']:10.3f} {m['P']:6.3f} {m['R']:6.3f} {m['s']:6.1f}")
    allf = {}
    for (inst, eng), rows in table.items():
        allf.setdefault(eng, []).extend(r["F"] for r in rows)
    for eng, v in allf.items():
        print(f"MOYENNE {eng:12s} F = {np.mean(v):.3f}")



# ---------------------------------------------------------------------- rythme
def rubato_notes(name: str, bpm: float, depth: float, seed: int = 0):
    """Choral au piano avec un tempo qui varie (± depth). Renvoie notes, temps réels, 1er temps, mesure."""
    import music21 as m21

    s = m21.corpus.parse(f"bach/{name}")
    ts = s.recurse().getElementsByClass(m21.meter.TimeSignature)
    bpb = ts[0].numerator if ts else 4
    pickup = 0.0
    m1 = s.parts[0].getElementsByClass(m21.stream.Measure)[0]
    if m1.duration.quarterLength < bpb:
        pickup = bpb - m1.duration.quarterLength      # levée
    rng = np.random.default_rng(seed)
    total = float(s.highestTime) + 2
    # tempo local par temps : marche aléatoire lissée
    steps = int(total) + 4
    curve = np.cumsum(rng.normal(0, depth / 3, steps))
    curve = bpm * (1 + np.clip(curve, -depth, depth))
    times = np.concatenate([[0.5], 0.5 + np.cumsum(60.0 / curve)])      # instant de chaque temps

    def at(q):  # q en noires depuis le début de la partition
        i = int(np.floor(q))
        return times[i] + (q - i) * (times[i + 1] - times[i])

    notes = []
    for n in s.flatten().notes:
        for pt in n.pitches:
            q0 = float(n.offset)
            q1 = q0 + float(n.duration.quarterLength) * 0.95
            notes.append((at(q0), at(q1), int(pt.midi), 90, q0 + pickup))
    beat_times = [float(at(q)) for q in np.arange(0, float(s.highestTime))]
    first_down = 0 if pickup == 0 else int(round(bpb - pickup))
    return sorted(notes), beat_times, first_down, bpb, pickup


def bench_rhythm(n_pieces: int = 4) -> None:
    import mir_eval

    from musiparts.core import audio
    from musiparts.core import rhythm as R
    from musiparts.core.transcriber import quantize

    work = Path(tempfile.mkdtemp(prefix="banc_rythme_"))
    rows = []
    for k, name in enumerate(CHORALES[:n_pieces]):
        for depth in (0.0, 0.12):
            notes, bt, down, bpb, pickup = rubato_notes(name, 84, depth, seed=k)
            plain = [n[:4] for n in notes]
            wav = audio.save(work / f"{name}_{depth}.wav", render(plain, "piano"))
            r = R.analyze(wav)
            f = mir_eval.beat.f_measure(np.array(bt), np.array(r.beats)) if r.beats else 0.0
            # position dans la mesure de chaque note : nouvelle méthode (temps réels) / ancienne (tempo fixe)
            truth = np.array([(n[4]) % bpb for n in notes])
            new = quantize(plain, r.tempo, r.offset, 4, (r.beats, r.downbeat, r.beats_per_bar))
            old = quantize(plain, r.tempo, r.offset, 4)
            ok_new = float(np.mean([abs(((q[0]) % bpb) - t) < 1e-6 for q, t in zip(new, truth)]))
            ok_old = float(np.mean([abs(((q[0]) % bpb) - t) < 1e-6 for q, t in zip(old, truth)]))
            rows.append((name, depth, r.engine, f, r.beats_per_bar == bpb, ok_new, ok_old))
            print(f"{name:9s} rubato {depth:.2f} {r.engine:9s} temps F={f:.2f} mesure {r.beats_per_bar}/{bpb} "
                  f"notes bien placées : nouveau {ok_new:.2f} · ancien {ok_old:.2f}", flush=True)
    a = np.array([[x[3], x[4], x[5], x[6]] for x in rows], dtype=float)
    print(f"MOYENNE temps F={a[:, 0].mean():.2f} · mesure juste {a[:, 1].mean():.2f} · "
          f"notes bien placées nouveau {a[:, 2].mean():.2f} / ancien {a[:, 3].mean():.2f}")


if __name__ == "__main__":
    main()
