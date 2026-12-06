"""Apprentissage à partir des corrections de partition.

1. Chaque correction faite à la main (note supprimée, ajoutée, déplacée d'une octave, passage validé)
   est d'abord VÉRIFIÉE en la comparant à l'enregistrement : une note supprimée alors que l'enregistrement
   la fait clairement entendre, par exemple, n'est pas retenue (fausse erreur, clic accidentel…).
2. Les corrections confirmées deviennent des exemples (caractéristiques de la note + bonne réponse).
3. Un petit modèle par instrument (régression logistique) apprend à reconnaître les notes fausses ; il est
   utilisé par le nettoyage automatique (cleanup.py). Il n'est utilisé qu'à partir d'assez d'exemples et
   seulement s'il fait mieux que « tout garder » sur les exemples.

Tout reste sur l'ordinateur. Le partage (volontaire) exporte les exemples confirmés : voir export_shared.
"""
from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

import numpy as np

MIN_SAMPLES = 24
FEATURES = ["support", "duree", "velocite", "hauteur", "attaque", "octave_dessous", "simultanees", "niveau"]


def _dir() -> Path:
    from musiparts.paths import app_data_dir

    d = app_data_dir() / "apprentissage"
    d.mkdir(parents=True, exist_ok=True)
    return d


def features(note, notes, raw) -> list[float]:
    from musiparts.core.cleanup import support

    s, e, p, v = note
    att = 0.0
    if raw is not None and "onset" in raw:
        from basic_pitch.note_creation import model_frames_to_time

        t = model_frames_to_time(raw["onset"].shape[0])
        col = int(p) - 21
        if 0 <= col < raw["onset"].shape[1]:
            i, j = np.searchsorted(t, [s - 0.03, s + 0.05])
            seg = raw["onset"][i:max(j, i + 1), col]
            att = float(seg.max()) if len(seg) else 0.0
    lvl = 0.0
    if raw is not None and "rms" in raw:
        from basic_pitch.note_creation import model_frames_to_time

        t = model_frames_to_time(len(raw["rms"]))
        i, j = np.searchsorted(t, [s, max(e, s + 0.03)])
        seg = raw["rms"][i:max(j, i + 1)]
        lvl = float(seg.mean()) / 60.0 if len(seg) else 0.0
    under = float(any(x[2] == p - 12 and x[0] < e and x[1] > s for x in notes))
    simult = float(sum(1 for x in notes if x[0] < e and x[1] > s)) / 6.0
    sup = support(raw, s, e, int(p)) if raw is not None else 0.5
    return [sup, min(4.0, e - s), v / 127.0, (p - 60) / 24.0, att, under, simult, lvl]


# ---------------------------------------------------------------------- vérification et exemples
def verify_edit(action: str, detail: dict, raw) -> tuple[bool, str]:
    """La correction est-elle confirmée par l'enregistrement ? (confirmée, raison)"""
    from musiparts.core.cleanup import support

    if raw is None:
        return False, "analyse de l'enregistrement absente"
    n = detail.get("note")
    if not n:
        return False, "pas de note"
    s, e, p = float(n[0]), float(n[1]), int(n[2])
    sup = support(raw, s, e, p)
    if action == "delete":
        return (sup < 0.55, "le son de cette note est faible" if sup < 0.55 else
                "l'enregistrement fait bien entendre cette note : suppression non retenue")
    if action == "add":
        return (sup >= 0.15, "un son existe à cette hauteur" if sup >= 0.15 else
                "aucun son à cette hauteur : ajout non retenu")
    if action == "transpose":
        q = p + int(detail.get("semitones", 0))
        sq = support(raw, s, e, q)
        return (sq >= 0.8 * sup, "la nouvelle hauteur est confirmée" if sq >= 0.8 * sup else
                "la nouvelle hauteur sonne moins que l'ancienne : non retenue")
    return False, "action non utilisée pour l'apprentissage"


def record_edit(project, stem: str, inst: str, action: str, detail: dict, raw, notes) -> bool:
    """Enregistre la correction comme exemple si elle est confirmée. Renvoie True si retenue."""
    from musiparts.core import settings

    if not settings.get("local_learning") or inst == "drums":
        return False
    ok, why = verify_edit(action, detail, raw)
    n = detail.get("note")
    label = None
    if ok and action == "delete":
        label = 0
    elif ok and action == "add":
        label = 1
    elif ok and action == "transpose":
        label = 0                       # l'ancienne hauteur était fausse
    row = {"t": time.time(), "inst": inst, "action": action, "verified": bool(ok), "reason": why,
           "label": label, "note": n, "project": getattr(project, "title", ""), "stem": stem,
           "x": features(tuple(n), [tuple(x) for x in notes], raw) if n else None}
    with open(_dir() / "exemples.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if ok and label is not None:
        try:
            train(inst)
        except Exception:  # noqa: BLE001
            pass
    return ok


def record_validated_zone(project, stem: str, inst: str, a: float, b: float, notes, raw) -> int:
    """Passage validé (« Valider ce passage ») : ses notes sont des exemples de notes justes."""
    from musiparts.core import settings

    if not settings.get("local_learning") or raw is None or inst == "drums":
        return 0
    rows = []
    for n in notes:
        if a <= n[0] < b:
            rows.append({"t": time.time(), "inst": inst, "action": "valide", "verified": True,
                         "reason": "passage validé", "label": 1, "note": list(n),
                         "project": getattr(project, "title", ""), "stem": stem,
                         "x": features(tuple(n), [tuple(x) for x in notes], raw)})
    with open(_dir() / "exemples.jsonl", "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if rows:
        try:
            train(inst)
        except Exception:  # noqa: BLE001
            pass
    return len(rows)


def samples(inst: str | None = None, verified_only: bool = True) -> list[dict]:
    p = _dir() / "exemples.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if verified_only and (not r.get("verified") or r.get("label") is None or not r.get("x")):
            continue
        if inst is None or r.get("inst") == inst:
            out.append(r)
    return out


# ---------------------------------------------------------------------- modèle
class NoteModel:
    def __init__(self, coef, intercept, mean, std, threshold: float = 0.25):
        self.coef, self.intercept = np.asarray(coef), float(intercept)
        self.mean, self.std = np.asarray(mean), np.asarray(std)
        self.threshold = threshold

    def proba_ok(self, X: np.ndarray) -> np.ndarray:
        z = ((X - self.mean) / self.std) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    def keep_mask(self, notes, raw, inst) -> np.ndarray:
        if not notes:
            return np.ones(0, dtype=bool)
        X = np.array([features(n, notes, raw) for n in notes])
        return self.proba_ok(X) >= self.threshold


def _fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 60) -> tuple[np.ndarray, float]:
    """Régression logistique à classes équilibrées (Newton, régularisation L2), sans dépendance."""
    n, d = X.shape
    cw = {c: n / (2.0 * max(1, int((y == c).sum()))) for c in (0, 1)}
    sw = np.where(y == 1, cw[1], cw[0])
    A = np.hstack([X, np.ones((n, 1))])
    w = np.zeros(d + 1)
    reg = np.full(d + 1, l2)
    reg[-1] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(A @ w, -30, 30)))
        g = A.T @ (sw * (p - y)) + reg * w
        H = (A * (sw * p * (1 - p))[:, None]).T @ A + np.diag(reg + 1e-9)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w[:-1], float(w[-1])


def _cv_balanced_accuracy(X: np.ndarray, y: np.ndarray, folds: int) -> float:
    """Validation croisée stratifiée : exactitude équilibrée moyenne."""
    rng = np.random.default_rng(0)
    fold = np.empty(len(y), dtype=int)
    for c in (0, 1):
        idx = rng.permutation(np.where(y == c)[0])
        fold[idx] = np.arange(len(idx)) % folds
    scores = []
    for k in range(folds):
        te = fold == k
        coef, b = _fit_logistic(X[~te], y[~te])
        pred = (X[te] @ coef + b) >= 0
        rec = [float((pred[y[te] == c] == bool(c)).mean()) for c in (0, 1) if (y[te] == c).any()]
        scores.append(np.mean(rec))
    return float(np.mean(scores))


def train(inst: str) -> dict | None:
    """Entraîne le modèle de l'instrument. Ne l'active que s'il bat « tout garder » en validation croisée."""
    rows = samples(inst)
    y = np.array([r["label"] for r in rows], dtype=int)
    if len(rows) < MIN_SAMPLES or y.min() == y.max() or min(np.bincount(y)) < 6:
        return None
    X = np.array([r["x"] for r in rows], dtype=float)
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
    Xs = (X - mean) / std
    folds = min(5, int(min(np.bincount(y))))
    acc = _cv_balanced_accuracy(Xs, y, folds)
    coef, intercept = _fit_logistic(Xs, y)
    info = {"inst": inst, "n": int(len(rows)), "balanced_accuracy": round(acc, 3), "active": acc >= 0.65,
            "coef": coef.tolist(), "intercept": float(intercept),
            "mean": mean.tolist(), "std": std.tolist(), "features": FEATURES, "t": time.time()}
    (_dir() / f"modele_{inst}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def load_model(inst: str) -> NoteModel | None:
    p = _dir() / f"modele_{inst}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if not d.get("active"):
        return None
    return NoteModel(d["coef"], d["intercept"], d["mean"], d["std"])


def status() -> list[dict]:
    out = []
    for p in sorted(_dir().glob("modele_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({k: d[k] for k in ("inst", "n", "balanced_accuracy", "active")})
        except Exception:  # noqa: BLE001
            continue
    return out


# ---------------------------------------------------------------------- partage volontaire
def export_shared(dest: Path) -> tuple[Path, int]:
    """Exemples confirmés uniquement : caractéristiques des notes, instrument, action. Pas de titre de
    morceau ni de nom : seulement un identifiant anonyme par morceau."""
    import hashlib

    rows = samples(None)
    clean = []
    for r in rows:
        anon = hashlib.sha1((r.get("project") or "").encode("utf-8")).hexdigest()[:10]
        clean.append({k: r[k] for k in ("inst", "action", "label", "note", "x")} | {"morceau": anon})
    from musiparts import __version__

    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("exemples.json", json.dumps({"version": __version__, "features": FEATURES,
                                                "exemples": clean}, ensure_ascii=False, indent=1))
        z.writestr("LISEZMOI.txt", "Corrections de partition vérifiées, partagées volontairement depuis MusiParts.\n"
                                   "Aucun nom, titre ni fichier audio : seulement les caractéristiques des notes.\n")
    return dest, len(clean)
