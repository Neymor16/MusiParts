"""Nettoyage automatique de la partition : on compare chaque note à ce que l'enregistrement contient
vraiment (sortie détaillée de l'analyse) et on applique des règles musicales.

Corrections (chacune comptée dans le rapport) :
- notes hors de la tessiture de l'instrument (ramenées à l'octave juste si le son le confirme, sinon retirées) ;
- erreurs d'octave (le son est nettement plus fort une octave au-dessus ou au-dessous) ;
- notes fantômes (très courtes et à peine entendues) ;
- notes oubliées (son net et durable sans note écrite) ;
- notes hors tonalité à peine entendues alors que la note voisine de la gamme sonne ;
- correction apprise sur ce PC (voir learning.py), si elle existe.
"""
from __future__ import annotations

import numpy as np

from musiparts.core import instruments as I

Note = tuple


def _act(raw):
    from basic_pitch.note_creation import model_frames_to_time

    a = raw["note"]
    return a, model_frames_to_time(a.shape[0])


def support(raw, s: float, e: float, pitch: int) -> float:
    """Force moyenne du son à cette hauteur pendant la note (0..1)."""
    a, t = _act(raw)
    col = pitch - 21
    if not 0 <= col < a.shape[1]:
        return 0.0
    i, j = np.searchsorted(t, [s, max(e, s + 0.03)])
    seg = a[i:max(j, i + 1), col]
    return float(seg.mean()) if len(seg) else 0.0


def midi_range(inst: str) -> tuple[int, int]:
    i = I.get(inst)
    lo = int(np.floor(69 + 12 * np.log2(max(i.fmin, 20) / 440)))
    hi = int(np.ceil(69 + 12 * np.log2(max(i.fmax, 40) / 440)))
    return lo, hi


SCALE = {0: [0, 2, 4, 5, 7, 9, 11]}


def scale_pcs(sharps: int) -> set[int]:
    tonic = (sharps * 7) % 12          # tonique majeure (cycle des quintes)
    return {(tonic + d) % 12 for d in SCALE[0]}


def estimate_key(notes: list[Note]) -> int | None:
    """Armure (nombre de dièses, négatif = bémols) qui couvre le plus de durée de notes."""
    if len(notes) < 8:
        return None
    w = np.zeros(12)
    for s, e, p, _v in notes:
        w[p % 12] += max(0.05, e - s)
    best, best_sc = None, -1.0
    for sh in range(-6, 7):
        sc = sum(w[pc] for pc in scale_pcs(sh)) / (w.sum() + 1e-9)
        if sc > best_sc:
            best, best_sc = sh, sc
    return best if best_sc >= 0.8 else None


def clean_notes(notes: list[Note], raw: dict | None, inst: str, key_sharps: int | None = None,
                mono: bool = False, learned=None, rules: set | None = None, beat: float = 0.5
                ) -> tuple[list[Note], dict]:
    import os

    rules = rules or set((os.environ.get("MUSIPARTS_CLEAN_RULES") or
                          "tessiture,octave,fantome,oubliee,tonalite,silences").split(","))
    report = {"tessiture": 0, "octave": 0, "fantome": 0, "oubliee": 0, "tonalite": 0, "appris": 0,
              "silences": 0}
    if not notes or raw is None or "note" not in raw or inst == "drums":
        return list(notes), report
    lo, hi = midi_range(inst)
    a, t = _act(raw)
    out: list[Note] = []
    for s, e, p, v in notes:
        sup = support(raw, s, e, p)
        # 1. tessiture
        if "tessiture" in rules and (p < lo - 1 or p > hi + 1):
            moved = False
            for q in (p + 12, p - 12, p + 24, p - 24):
                if lo <= q <= hi and support(raw, s, e, q) >= max(0.6 * sup, 0.2):
                    out.append((s, e, q, v))
                    report["tessiture"] += 1
                    moved = True
                    break
            if not moved:
                report["tessiture"] += 1
            continue
        # 2. octave
        best_q, best_sup = p, sup
        busy = {x[2] for x in notes if x[0] < e and x[1] > s and x[2] != p}
        for q in ((p + 12, p - 12) if "octave" in rules else ()):
            if lo <= q <= hi and q not in busy:
                sq = support(raw, s, e, q)
                if sq > 1.6 * best_sup and sq >= 0.35:
                    best_q, best_sup = q, sq
        if best_q != p:
            report["octave"] += 1
            p, sup = best_q, best_sup
        # 2 bis. harmonique prise pour une note : octave au-dessus d'une note qui sonne bien plus fort
        if "octave" in rules and not mono:
            under = [x for x in notes if x[2] == p - 12 and abs(x[0] - s) < 0.05]
            if under and sup < 0.5 * support(raw, under[0][0], under[0][1], p - 12):
                report["octave"] += 1
                continue
        # 3. note fantôme : très courte et à peine entendue
        if "fantome" in rules and e - s < 0.07 and sup < 0.25:
            report["fantome"] += 1
            continue
        out.append((s, e, p, v))
    # 4. notes oubliées : son net et durable sans note écrite
    covered = np.zeros_like(a, dtype=bool)
    for s, e, p, _v in out:
        col = p - 21
        if 0 <= col < a.shape[1]:
            i, j = np.searchsorted(t, [s - 0.05, e + 0.05])
            covered[i:j, col] = True
    strong = (a >= 0.65) & ~covered & ("oubliee" in rules)
    min_frames = max(3, int(0.15 / (t[1] - t[0]))) if len(t) > 1 else 3
    for col in range(a.shape[1]):
        p = col + 21
        if not lo <= p <= hi:
            continue
        run = strong[:, col]
        if not run.any():
            continue
        idx = np.flatnonzero(np.diff(np.concatenate([[0], run.astype(int), [0]])))
        for i0, i1 in zip(idx[::2], idx[1::2]):
            if i1 - i0 >= min_frames:
                if mono and any(x[0] < t[min(i1, len(t) - 1)] and x[1] > t[i0] for x in out):
                    continue        # instrument monodique : la place est déjà prise
                out.append((float(t[i0]), float(t[min(i1, len(t) - 1)]), p, 80))
                report["oubliee"] += 1
    # 5. tonalité
    sharps = key_sharps if key_sharps is not None else estimate_key(out)
    if sharps is not None and "tonalite" in rules:
        pcs = scale_pcs(sharps)
        fixed = []
        for s, e, p, v in out:
            if p % 12 not in pcs and e - s < 0.25:
                sup = support(raw, s, e, p)
                alt = [(support(raw, s, e, q), q) for q in (p - 1, p + 1) if q % 12 in pcs]
                if alt:
                    sq, q = max(alt)
                    if sup < 0.3 and sq >= 1.3 * sup:
                        fixed.append((s, e, q, v))
                        report["tonalite"] += 1
                        continue
            fixed.append((s, e, p, v))
        out = fixed
    # 6. correction apprise sur ce PC
    if learned is not None:
        try:
            keep = learned.keep_mask(out, raw, inst)
            report["appris"] = int(len(out) - int(np.sum(keep)))
            out = [n for n, k in zip(out, keep) if k]
        except Exception:  # noqa: BLE001
            pass
    out.sort()
    if mono:
        from musiparts.core.transcriber import monophonic

        out = monophonic(out)
    # 7. mise au propre du rythme : un trou plus court qu'une double croche entre deux notes est un
    #    défaut d'analyse (il s'écrirait comme un petit silence parasite) : la note est prolongée
    if "silences" in rules and out:
        gap_max = max(0.04, beat / 4)
        starts = sorted({n[0] for n in out})
        tidy = []
        for s, e, p, v in out:
            k = np.searchsorted(starts, e - 1e-6)
            nxt = starts[k] if k < len(starts) else None
            if nxt is not None and 0.0 < nxt - e < gap_max:
                tidy.append((s, nxt, p, v))
                report["silences"] += 1
            else:
                tidy.append((s, e, p, v))
        out = tidy
    return out, report


def describe(report: dict) -> str:
    names = {"tessiture": "hors tessiture", "octave": "octave", "fantome": "notes parasites",
             "oubliee": "notes oubliées", "tonalite": "tonalité", "appris": "corrections apprises",
             "silences": "silences parasites"}
    parts = [f"{v} {names[k]}" for k, v in report.items() if v]
    return ", ".join(parts) if parts else "rien à corriger"
