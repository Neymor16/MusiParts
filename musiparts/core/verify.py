"""Vérification après séparation : chaque piste contient-elle bien l'instrument dont elle porte le nom ?

La reconnaissance d'instruments (EfficientAT, classes AudioSet) est appliquée à chaque piste, seulement là
où elle joue. Pour chaque piste on garde :
- `contains` : les instruments entendus (ex. « Autres » : violon, flûte) ;
- `presence` : où on les entend (pour l'affichage) ;
- `check` : ok, renamed:<ancien nom> (le modèle s'était trompé d'instrument), unknown (rien de net),
  hidden_leak (piste quasi vide qui ne contient que des fuites, écartée).
"""
from __future__ import annotations

import numpy as np

from musiparts.core import audio
from musiparts.core import instruments as I

WIN_S, HOP_S = 5.0, 2.5
ACTIVE_DB = -45.0


def tag_detail(data: np.ndarray):
    """Scores par instrument (piste entière) + scores par fenêtre. Renvoie (scores, starts, per_window)."""
    import librosa

    from musiparts.core import tagger

    mono = librosa.resample(data.mean(axis=1), orig_sr=audio.SR, target_sr=tagger.SR_TAG)
    starts, probs = tagger.tag_windows(mono, WIN_S, HOP_S)
    win = int(WIN_S * tagger.SR_TAG)
    act = np.array([audio.rms_db(mono[int(t * tagger.SR_TAG):int(t * tagger.SR_TAG) + win]) > ACTIVE_DB
                    for t in starts])
    labels = tagger.labels()
    scores = I.detect_scores(probs, labels, act if act.any() else None)
    idx = {n: i for i, n in enumerate(labels)}
    per_window = {}
    for key, inst in I.CATALOG.items():
        cols = [idx[t] for t in inst.tags if t in idx]
        if cols:
            w = probs[:, cols].max(axis=1)
            per_window[key] = np.where(act, w, 0.0) if act.any() else w
    return scores, np.asarray(starts, dtype=float), per_window


def heard(scores: dict[str, float]) -> list[str]:
    """Instruments nettement reconnus, du plus sûr au moins sûr, sans doublon de famille générique."""
    found = [k for k in I.CATALOG if k != "other" and I.present(scores, k)]
    found.sort(key=lambda k: -scores.get(k, 0) / I.get(k).threshold)
    # « Cordes (ensemble) » / « Bois » / « Cuivres » n'apportent rien si un instrument précis de la famille est là
    generic = {"strings", "woodwinds", "brass"}
    out = []
    for k in found:
        if k in generic and any(o in I.family(k) and o not in generic for o in found):
            continue
        out.append(k)
    return out


def presence(starts: np.ndarray, per_window: dict, keys: list[str], duration: float) -> dict[str, list]:
    out = {}
    for k in keys:
        w = per_window.get(k)
        if w is None:
            continue
        thr = I.get(k).threshold
        on = w >= thr
        spans: list[list[float]] = []
        for t, flag in zip(starts, on):
            if not flag:
                continue
            a, b = float(t), float(min(duration, t + WIN_S))
            if spans and a <= spans[-1][1] + 0.5:
                spans[-1][1] = b
            else:
                spans.append([a, b])
        out[k] = [[round(a, 1), round(b, 1)] for a, b in spans]
    return out


def judge(key: str, inst: str, scores: dict[str, float], rms_db: float, is_other: bool) -> tuple[str, str | None]:
    """Décide ce que dit la vérification. Renvoie (check, nouvel instrument ou None)."""
    if not scores:
        return "", None
    found = heard(scores)
    if is_other:
        return "ok", None
    fam = I.family(inst)
    if key == "woodwinds":                 # le modèle « vents » extrait bois et cuivres
        fam = fam | I.WINDS
    own = max((scores.get(k, 0.0) for k in fam), default=0.0)
    thr = I.get(inst).threshold
    rivals = [k for k in found if k not in fam]
    if own >= thr and not (rivals and scores[rivals[0]] >= 3 * own and scores[rivals[0]] >= 2 * I.get(rivals[0]).threshold):
        return "ok", None
    if rivals and scores[rivals[0]] >= 1.3 * own:
        return f"renamed:{I.get(inst).name}", rivals[0]
    if own >= thr * 0.5:
        return "ok", None
    if not found and own < thr * 0.25 and rms_db < -35 and key != "other":
        return "hidden_leak", None
    return "unknown", None


def verify_stem(stem, data: np.ndarray, auto_fix: bool = True, tag=None, respect_choice: bool = False) -> None:
    """Remplit contains / presence / check d'une piste (et la renomme si le modèle s'est trompé)."""
    try:
        scores, starts, per_window = (tag or tag_detail)(data)
    except Exception:  # noqa: BLE001  la vérification est un plus
        return
    is_other = stem.key == "other" or stem.inst == "other"
    check, new_inst = judge(stem.key, stem.inst, scores, audio.rms_db(data), is_other)
    found = heard(scores)
    stem.scores = {a: round(b, 3) for a, b in sorted(scores.items(), key=lambda x: -x[1])[:6]}
    stem.contains = found
    stem.presence = presence(starts, per_window, found, len(data) / audio.SR)
    stem.check = check
    if new_inst and (respect_choice or not auto_fix):
        # instrument choisi par l'utilisateur : on ne le change pas, on prévient
        stem.check = f"mismatch:{new_inst}"
        return
    if not auto_fix:
        return
    if new_inst:
        stem.instrument = new_inst
        stem.name = ""
    elif check == "hidden_leak":
        stem.hidden = True


def winds_name(found: list[str]) -> tuple[str, str]:
    """Piste du modèle « vents » : nom d'après son contenu (instrument, famille ou « Vents »)."""
    winds = [k for k in found if k in I.WINDS]
    if not winds:
        return "", ""
    fams = {I.family_name(k) for k in winds}
    if len(fams) == 1:
        return winds[0], ""
    return "woodwinds", "Vents (bois et cuivres)"


def other_name(found: list[str]) -> tuple[str, str]:
    """« Autres » : nommée d'après son contenu seulement s'il n'y a qu'une famille d'instruments."""
    fams = {I.family_name(k) for k in found}
    if len(fams) == 1:
        return found[0], ""
    return "", ""


def describe(stem) -> str:
    """Texte court pour l'interface."""
    if stem.check.startswith("renamed:"):
        return f"Instrument vérifié : renommée (le modèle l'appelait « {stem.check.split(':', 1)[1]} »)"
    if stem.check.startswith("mismatch:"):
        first = stem.check.split(":", 1)[1]
        others = [k for k in stem.contains if k != first and k not in I.family(stem.inst)][:1]
        names = ", ".join(I.get(k).name.lower() for k in [first, *others])
        return f"⚠ On y entend surtout : {names}. Écoute et renomme si besoin (•••)"
    if (stem.key == "other" or stem.inst == "other") and not stem.contains and stem.check:
        return "Aucun instrument net reconnu (fond, effets, restes)"
    if stem.check == "merged":
        return "✓ Instrument vérifié · réunit deux pistes où on l'entendait"
    if stem.check == "unknown":
        return "⚠ Instrument mal reconnu : écoute et renomme si besoin (•••)"
    if stem.check == "hidden_leak":
        return "Ne contient que des fuites d'autres pistes"
    if (stem.key == "other" or stem.inst == "other") and stem.contains:
        return "Contient : " + ", ".join(I.get(k).name.lower() for k in stem.contains[:6])
    fam = I.family(stem.inst) | (I.WINDS if stem.key == "woodwinds" else set())
    extra = [k for k in stem.contains if k not in fam]
    if stem.key == "woodwinds" and stem.check == "ok" and len(stem.contains) > 1 and not extra:
        return "✓ Instruments vérifiés : " + ", ".join(I.get(k).name.lower() for k in stem.contains[:5])
    if stem.check == "ok" and extra:
        return "✓ Instrument vérifié · on entend aussi : " + ", ".join(I.get(k).name.lower() for k in extra[:3])
    if stem.check == "ok":
        return "✓ Instrument vérifié"
    return ""


def presence_text(stem) -> str:
    lines = []
    for k, spans in stem.presence.items():
        if not spans:
            continue
        parts = ", ".join(f"{_t(a)}–{_t(b)}" for a, b in spans[:6]) + (" …" if len(spans) > 6 else "")
        lines.append(f"{I.get(k).name} : {parts}")
    return "\n".join(lines)


def _t(s: float) -> str:
    return f"{int(s // 60)}:{int(s % 60):02d}"
