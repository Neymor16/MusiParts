"""Journal des erreurs signalées et réglages appris.

Chaque signalement est enregistré (type d'erreur, zone, extrait audio, correction choisie).
Le journal sert à trois choses :
  1. proposer d'abord les corrections qui ont le mieux marché par le passé ;
  2. ajuster automatiquement certains réglages (force du filtre anti-fuite, seuils de transcription) ;
  3. être exporté pour analyser les erreurs récurrentes et améliorer le logiciel.
"""
from __future__ import annotations

import json
import sqlite3
import time
import zipfile
from pathlib import Path
from typing import Any

from musiparts.paths import app_data_dir

SCHEMA = """
CREATE TABLE IF NOT EXISTS separation_flags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL, project TEXT, stem TEXT, start REAL, end REAL,
    error_type TEXT, related_stem TEXT, comment TEXT, model TEXT,
    clip_dir TEXT, candidates TEXT, chosen TEXT, accepted INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS transcription_flags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL, project TEXT, stem TEXT, instrument TEXT, start REAL, end REAL,
    error_type TEXT, comment TEXT, params_before TEXT, chosen TEXT, params_after TEXT,
    notes_before INTEGER, notes_after INTEGER, accepted INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS manual_edits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL, project TEXT, stem TEXT, instrument TEXT, action TEXT, detail TEXT
);
CREATE TABLE IF NOT EXISTS preferences (key TEXT PRIMARY KEY, value TEXT);
"""

SEPARATION_ERRORS = {
    "leak": "Une autre piste s'entend dedans (fuite)",
    "wrong_instrument": "Ce passage appartient à un autre instrument",
    "missing": "Il manque du son / trop faible",
    "artifacts": "Son métallique, grésillements, artefacts",
}

TRANSCRIPTION_ERRORS = {
    "extra": "Notes en trop",
    "missing": "Notes manquantes",
    "pitch": "Mauvaises hauteurs / octave",
    "rhythm": "Rythme approximatif",
}


class FeedbackLog:
    def __init__(self, db_path: Path | None = None):
        self.base = app_data_dir() / "feedback"
        self.base.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path or (self.base / "journal.sqlite")
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    @property
    def clips_dir(self) -> Path:
        d = self.base / "clips"
        d.mkdir(exist_ok=True)
        return d

    # ------------------------------------------------------------------ séparation
    def add_separation_flag(self, **kw: Any) -> int:
        kw.setdefault("ts", time.time())
        for k in ("candidates",):
            if k in kw and not isinstance(kw[k], str):
                kw[k] = json.dumps(kw[k], ensure_ascii=False)
        cols = ",".join(kw)
        cur = self.conn.execute(f"INSERT INTO separation_flags ({cols}) VALUES ({','.join('?' * len(kw))})",
                                list(kw.values()))
        self.conn.commit()
        return int(cur.lastrowid)

    def resolve_separation_flag(self, flag_id: int, chosen: str | None, params: dict | None = None) -> None:
        self.conn.execute("UPDATE separation_flags SET chosen=?, accepted=? WHERE id=?",
                          (json.dumps({"strategy": chosen, "params": params or {}}), 1 if chosen else 0, flag_id))
        self.conn.commit()

    def ranked_strategies(self, stem: str, error_type: str, available: list[str]) -> list[str]:
        """Trie les stratégies de correction selon leur taux de succès passé (lissage de Laplace)."""
        rows = self.conn.execute(
            "SELECT chosen, accepted, candidates FROM separation_flags WHERE stem=? AND error_type=?",
            (stem, error_type)).fetchall()
        wins = {s: 1.0 for s in available}
        shown = {s: 2.0 for s in available}
        for r in rows:
            try:
                cands = json.loads(r["candidates"] or "[]")
            except json.JSONDecodeError:
                cands = []
            for c in cands:
                if c in shown:
                    shown[c] += 1
            if r["accepted"] and r["chosen"]:
                s = json.loads(r["chosen"]).get("strategy")
                if s in wins:
                    wins[s] += 1
        return sorted(available, key=lambda s: -(wins[s] / shown[s]))

    # ------------------------------------------------------------------ transcription
    def add_transcription_flag(self, **kw: Any) -> int:
        kw.setdefault("ts", time.time())
        for k in ("params_before", "params_after", "chosen"):
            if k in kw and not isinstance(kw[k], str):
                kw[k] = json.dumps(kw[k], ensure_ascii=False)
        cols = ",".join(kw)
        cur = self.conn.execute(f"INSERT INTO transcription_flags ({cols}) VALUES ({','.join('?' * len(kw))})",
                                list(kw.values()))
        self.conn.commit()
        return int(cur.lastrowid)

    def resolve_transcription_flag(self, flag_id: int, chosen: str | None, params_after: dict | None,
                                   notes_after: int | None = None) -> None:
        self.conn.execute(
            "UPDATE transcription_flags SET chosen=?, params_after=?, notes_after=?, accepted=? WHERE id=?",
            (json.dumps(chosen), json.dumps(params_after or {}), notes_after, 1 if chosen else 0, flag_id))
        self.conn.commit()

    def add_manual_edit(self, project: str, stem: str, instrument: str, action: str, detail: dict) -> None:
        self.conn.execute("INSERT INTO manual_edits (ts, project, stem, instrument, action, detail) VALUES (?,?,?,?,?,?)",
                          (time.time(), project, stem, instrument, action, json.dumps(detail)))
        self.conn.commit()

    # ------------------------------------------------------------------ préférences apprises
    def get_pref(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value FROM preferences WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def set_pref(self, key: str, value: Any) -> None:
        self.conn.execute("INSERT OR REPLACE INTO preferences (key, value) VALUES (?, ?)",
                          (key, json.dumps(value)))
        self.conn.commit()

    def learn_value(self, key: str, observed: float, rate: float = 0.3, default: float | None = None) -> float:
        """Moyenne glissante : le réglage se rapproche de ce que l'utilisateur valide."""
        cur = self.get_pref(key, default if default is not None else observed)
        new = (1 - rate) * float(cur) + rate * float(observed)
        self.set_pref(key, new)
        return new

    # ------------------------------------------------------------------ lecture / export
    def rows(self, table: str, limit: int = 500) -> list[dict]:
        assert table in ("separation_flags", "transcription_flags", "manual_edits", "preferences")
        order = "" if table == "preferences" else " ORDER BY id DESC"
        return [dict(r) for r in self.conn.execute(f"SELECT * FROM {table}{order} LIMIT ?", (limit,))]

    def stats(self) -> dict:
        def one(q: str) -> int:
            return int(self.conn.execute(q).fetchone()[0] or 0)

        return {
            "sep_total": one("SELECT COUNT(*) FROM separation_flags"),
            "sep_fixed": one("SELECT COUNT(*) FROM separation_flags WHERE accepted=1"),
            "tr_total": one("SELECT COUNT(*) FROM transcription_flags"),
            "tr_fixed": one("SELECT COUNT(*) FROM transcription_flags WHERE accepted=1"),
            "edits": one("SELECT COUNT(*) FROM manual_edits"),
        }

    def export(self, dest_zip: Path, include_clips: bool = True) -> Path:
        """Exporte tout le journal (JSON + extraits audio) dans un .zip à envoyer pour analyse."""
        dump = {t: self.rows(t, limit=100000) for t in
                ("separation_flags", "transcription_flags", "manual_edits", "preferences")}
        from musiparts import __version__

        dump["app_version"] = __version__
        dump["exported_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with zipfile.ZipFile(dest_zip, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("journal.json", json.dumps(dump, indent=2, ensure_ascii=False))
            if include_clips:
                for f in self.clips_dir.rglob("*"):
                    if f.is_file():
                        z.write(f, f"clips/{f.relative_to(self.clips_dir)}")
        return dest_zip
