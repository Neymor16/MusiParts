"""Un projet = un dossier contenant le morceau source, ses pistes séparées et ses partitions."""
from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from musiparts.core import audio

from musiparts.core import instruments


def _base_instrument(key: str) -> str:
    base = key.split("_")[0] if key not in instruments.CATALOG else key
    return base if base in instruments.CATALOG else "other"


def stem_label(key: str) -> str:
    """Nom par défaut d'une piste d'après sa clé (sans projet sous la main)."""
    if key == "vocals_backing":
        return "Chœurs"
    return instruments.get(_base_instrument(key)).name


def stem_color(key: str) -> str:
    return instruments.get(_base_instrument(key)).color


@dataclass
class Stem:
    key: str
    file: str
    model: str = ""
    active_ratio: float = 0.0
    corrections: int = 0
    instrument: str = ""          # clé du catalogue d'instruments (règle aussi la partition)
    name: str = ""                # nom choisi par l'utilisateur
    hidden: bool = False          # piste jugée vide : écartée mais récupérable
    scores: dict = field(default_factory=dict)   # instruments reconnus dans la piste
    contains: list = field(default_factory=list)  # instruments entendus dans la piste (vérification)
    presence: dict = field(default_factory=dict)  # instrument -> [[début, fin], …] en secondes
    check: str = ""               # "" | ok | renamed:<ancien nom> | unknown | hidden_leak

    @property
    def inst(self) -> str:
        return self.instrument or _base_instrument(self.key)

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        if self.key == "vocals_backing":
            return "Chœurs"
        return instruments.get(self.inst).name

    @property
    def color(self) -> str:
        return instruments.get(self.inst).color


@dataclass
class Project:
    folder: Path
    title: str = "Sans titre"
    source: str = ""
    created: float = field(default_factory=time.time)
    mode: str = ""
    tempo: float = 0.0
    tempo_detected: float = 0.0
    beat_offset: float = 0.0
    time_sig: str = "4/4"
    key_sharps: int | None = None          # None : tonalité détectée automatiquement
    detected: dict = field(default_factory=dict)       # instruments reconnus dans le morceau entier
    moved_to_other: list = field(default_factory=list)  # pistes jouées trop peu, rangées dans « Autres »
    autofixed: list = field(default_factory=list)       # passages nettoyés automatiquement [piste, début, fin]
    target_tracks: int = 0                             # nombre de pistes demandé (0 : libre)
    beats: list = field(default_factory=list)          # instants des temps détectés (tempo variable)
    downbeat: int = 0                                  # indice du premier « premier temps » dans beats
    time_sig_user: bool = False                        # mesure choisie à la main
    extracted: list = field(default_factory=list)      # pistes dédiées créées (instruments trouvés en plus)
    quality_note: str = ""                             # avertissement si la source est très compressée
    doubts: dict = field(default_factory=dict)         # piste -> [[début, fin, score], ...]
    stems: dict[str, Stem] = field(default_factory=dict)
    scores: dict[str, dict] = field(default_factory=dict)

    # ---- chemins
    @property
    def source_wav(self) -> Path:
        return self.folder / "source.wav"

    @property
    def stems_dir(self) -> Path:
        return self.folder / "stems"

    @property
    def scores_dir(self) -> Path:
        return self.folder / "scores"

    @property
    def history_dir(self) -> Path:
        return self.folder / "history"

    def stem_path(self, key: str) -> Path:
        return self.folder / self.stems[key].file

    # ---- persistance
    @classmethod
    def create(cls, root: Path, title: str) -> "Project":
        slug = re.sub(r"[^\w\-]+", "_", title, flags=re.UNICODE).strip("_")[:60] or "projet"
        folder = root / f"{time.strftime('%Y%m%d-%H%M%S')}_{slug}"
        folder.mkdir(parents=True, exist_ok=True)
        p = cls(folder=folder, title=title)
        p.save()
        return p

    @classmethod
    def load(cls, folder: Path) -> "Project":
        data = json.loads((folder / "project.json").read_text(encoding="utf-8"))
        stems = {k: Stem(**{f: x for f, x in v.items() if f in Stem.__dataclass_fields__})
                 for k, v in data.pop("stems", {}).items()}
        data = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(folder=folder, stems=stems, **data)

    def save(self) -> None:
        data = asdict(self)
        data.pop("folder")
        tmp = self.folder / "project.json.tmp"
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.folder / "project.json")

    # ---- pistes
    def visible(self) -> list[str]:
        return [k for k, s in self.stems.items() if not s.hidden]

    def new_key(self, base: str) -> str:
        if base not in self.stems:
            return base
        i = 2
        while f"{base}_{i}" in self.stems:
            i += 1
        return f"{base}_{i}"

    def add_stem(self, key: str, data: np.ndarray, **fields) -> Stem:
        rel = f"stems/{key}.flac"
        audio.save(self.folder / rel, data)
        st = Stem(key=key, file=rel, active_ratio=round(audio.active_ratio(data), 3), **fields)
        self.stems[key] = st
        return st

    def remove_stem(self, key: str) -> None:
        st = self.stems.pop(key, None)
        if st:
            self.history_dir.mkdir(exist_ok=True)
            src = self.folder / st.file
            if src.exists():
                shutil.move(str(src), self.history_dir / f"removed_{key}_{int(time.time() * 1000)}{src.suffix}")
        self.scores.pop(key, None)
        self.doubts.pop(key, None)

    def load_stem(self, key: str) -> np.ndarray:
        return audio.load(self.stem_path(key))

    def write_stem(self, key: str, data: np.ndarray, backup: bool = True) -> None:
        """Écrit une piste corrigée en gardant l'ancienne version (annulation possible)."""
        path = self.stem_path(key)
        if backup and path.exists():
            self.history_dir.mkdir(exist_ok=True)
            shutil.copy2(path, self.history_dir / f"{key}_{int(time.time() * 1000)}{path.suffix}")
        audio.save(path, data)
        self.stems[key].corrections += 1
        self.save()

    def undo_stem(self, key: str) -> bool:
        if not self.history_dir.exists():
            return False
        backups = sorted(self.history_dir.glob(f"{key}_*"))
        if not backups:
            return False
        last = backups[-1]
        shutil.move(str(last), self.stem_path(key))
        self.stems[key].corrections = max(0, self.stems[key].corrections - 1)
        self.save()
        return True


def list_projects(root: Path) -> list[Project]:
    out = []
    if not root.exists():
        return out
    for d in sorted(root.iterdir(), reverse=True):
        if (d / "project.json").exists():
            try:
                out.append(Project.load(d))
            except Exception:  # projet abîmé : on l'ignore
                continue
    return out
