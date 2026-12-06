"""Une piste par instrument : quand une piste contient aussi d'autres instruments reconnus, chacun reçoit
sa propre piste et son son est retiré de la piste d'origine.

- Instrument qui a son propre modèle (voix, batterie, basse, guitare, piano, vents) : le modèle est
  repassé sur la piste concernée (bonne qualité).
- Instrument sans modèle (violon, harpe, orgue…) : partage grave / aigu si les deux instruments ont des
  registres différents, sinon on déplace les passages où l'instrument en plus joue seul.
- Garde-fous : la nouvelle piste doit jouer au moins `min_presence` du morceau (sinon c'était une fausse
  détection ou un simple débordement), et le nombre de pistes demandé est respecté.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from musiparts.core import audio
from musiparts.core import instruments as I
from musiparts.core.audio import SR

log = logging.getLogger(__name__)
GENERIC = {"strings", "woodwinds", "brass", "other"}


def extras_of(stem) -> list[str]:
    """Instruments entendus dans la piste qui ne sont pas de la famille de son instrument."""
    own = stem.inst
    fam = I.family(own) | ({own} if own else set())
    if stem.key == "woodwinds":
        fam |= I.WINDS
    if own in ("other", ""):
        return []           # « Autres » est traitée à part (partage grave / aigu)
    return [x for x in stem.contains if x not in fam and x not in GENERIC and x in I.CATALOG]


def _fade_mask(n: int, spans: list, fade: float = 0.15) -> np.ndarray:
    m = np.zeros(n, dtype=np.float32)
    f = int(fade * SR)
    for a, b in spans:
        s, e = max(0, int(a * SR)), min(n, int(b * SR))
        if e <= s:
            continue
        m[s:e] = 1.0
        if f:
            r = np.linspace(0, 1, min(f, e - s), dtype=np.float32)
            m[s:s + len(r)] = np.minimum(m[s:s + len(r)], r)
            m[e - len(r):e] = np.minimum(m[e - len(r):e], r[::-1])
    return m


def _minus(spans: list, other: list) -> list:
    """Intervalles de `spans` privés de ceux de `other`."""
    out = []
    for a, b in spans:
        cur = [[a, b]]
        for c, d in other:
            nxt = []
            for x, y in cur:
                if d <= x or c >= y:
                    nxt.append([x, y])
                    continue
                if c > x:
                    nxt.append([x, c])
                if d < y:
                    nxt.append([d, y])
            cur = nxt
        out += [s for s in cur if s[1] - s[0] >= 1.0]
    return out


def extract_extras(engine, project, stems: dict, mix: np.ndarray, work: Path, mode: str = "fast",
                   progress=lambda p, m: None, min_presence: float = 0.10, target: int | None = None,
                   ) -> list[str]:
    """Crée les pistes dédiées. Modifie `stems` (audio) et `project.stems`. Renvoie les pistes créées."""
    from musiparts.core.download import check_cancel
    from musiparts.core.project import Stem
    from musiparts.core.separator import (MODEL_6S, MODEL_SW, MODEL_WOODWINDS, _fit_length,
                                          presence_ratio, stem_key)

    created: list[str] = []
    n = len(mix)
    todo = []
    for k, st in list(project.stems.items()):
        if st.hidden or k not in stems:
            continue
        for x in extras_of(st):
            todo.append((k, x))
    if not todo:
        return created

    def count() -> int:
        return len([k for k, s in project.stems.items() if not s.hidden])

    for i, (k, x) in enumerate(todo):
        check_cancel()
        if target and count() >= target:
            break
        st = project.stems.get(k)
        if st is None or k not in stems:
            continue
        name = I.get(x).name.lower()
        progress(i / len(todo), f"Piste dédiée : {name} (trouvé dans « {st.label} »)…")
        src = I.get(x).source
        data = stems[k]
        part = None
        try:
            if src in I.MODEL_SOURCES or src == "woodwinds":
                model = MODEL_WOODWINDS if src == "woodwinds" else (MODEL_SW if mode in ("quality", "max") else MODEL_6S)
                wav = audio.save(work / f"x_{k}.wav", data)
                res = engine.run_model(model, wav, work / f"x_{k}_{x}")
                want = "woodwinds" if src == "woodwinds" else src
                for kk, p in res.items():
                    if stem_key(p.name) == want or kk == want:
                        part = _fit_length(audio.load(p), n)
                        break
            else:
                own_spans = (st.presence or {}).get(st.inst, [])
                x_spans = (st.presence or {}).get(x, [])
                reg_gap = abs(I.get(x).register - I.get(st.inst).register)
                if reg_gap >= 8 and x_spans:
                    from musiparts.core.split import split_by_register

                    cut = int(round((I.get(x).register + I.get(st.inst).register) / 2))
                    low, high, _rest = split_by_register(data, cut, None)
                    part = high if I.get(x).register > I.get(st.inst).register else low
                    # seulement là où l'instrument en plus est entendu
                    part = part * _fade_mask(n, x_spans)[:, None]
                else:
                    alone = _minus(x_spans, own_spans)
                    if alone:
                        part = data * _fade_mask(n, alone)[:, None]
        except Exception as exc:  # noqa: BLE001  une extraction ratée ne doit pas tout arrêter
            log.warning("Extraction de %s dans %s impossible : %s", x, k, exc)
            part = None
        if part is None or presence_ratio(part, mix) < min_presence:
            continue
        stems[k] = data - part
        if src == "woodwinds":
            dest = next((kk for kk, s in project.stems.items()
                         if not s.hidden and kk != k and (kk == "woodwinds" or s.inst in I.WINDS)), None)
        else:
            dest = next((kk for kk, s in project.stems.items() if not s.hidden and s.inst == x and kk != k), None)
        if dest is not None and dest in stems:
            stems[dest] = stems[dest] + part
            continue
        key = "woodwinds" if src == "woodwinds" and "woodwinds" not in project.stems else x
        key = key if key not in project.stems else f"{key}_{k}"
        stems[key] = part
        rel = f"stems/{key}.flac"
        project.stems[key] = Stem(key=key, file=rel, model=st.model, instrument="" if key == "woodwinds" else x)
        created.append(key)
    created += split_winds(project, stems, mix, min_presence, target)
    return created


def split_winds(project, stems: dict, mix: np.ndarray, min_presence: float, target: int | None) -> list[str]:
    """La piste « vents » réunit bois et cuivres. Si on y reconnaît deux instruments de registres
    différents (ex. flûte et clarinette), chacun reçoit sa piste (partage grave / aigu)."""
    from musiparts.core.project import Stem
    from musiparts.core.separator import _register_pair, presence_ratio
    from musiparts.core.split import split_by_register

    st = project.stems.get("woodwinds")
    if st is None or st.hidden or "woodwinds" not in stems:
        return []
    winds = [x for x in st.contains if x in I.WINDS and x not in GENERIC]
    pair = _register_pair(winds)
    if not pair:
        return []
    if target and len([k for k, s in project.stems.items() if not s.hidden]) >= target:
        return []
    lo_k, hi_k = pair
    cut = int(round((I.get(lo_k).register + I.get(hi_k).register) / 2))
    low, high, rest = split_by_register(stems["woodwinds"], cut, None)
    if min(presence_ratio(low, mix), presence_ratio(high, mix)) < min_presence:
        return []
    stems["woodwinds"] = high + rest
    st.instrument, st.name = hi_k, ""
    key = lo_k if lo_k not in project.stems else f"{lo_k}_winds"
    stems[key] = low
    project.stems[key] = Stem(key=key, file=f"stems/{key}.flac", model=st.model, instrument=lo_k)
    return [key]
