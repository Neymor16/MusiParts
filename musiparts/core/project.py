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

STEM_INFO = {
    # clé: (nom affiché, couleur)
    "vocals": ("Voix", "#ff6b9d"),
    "drums": ("Batterie", "#ffb547"),
    "bass": ("Basse", "#7c5cff"),
    "guitar": ("Guitare", "#3ddc97"),
    "piano": ("Piano", "#4cc9f0"),
    "other": ("Autres", "#a0a8c0"),
}


def stem_label(key: str) -> str:
    return STEM_INFO.get(key, (key.capitalize(), "#a0a8c0"))[0]


def stem_color(key: str) -> str:
    return STEM_INFO.get(key, (key, "#a0a8c0"))[1]


@dataclass
class Stem:
    key: str
    file: str
    model: str = ""
    active_ratio: float = 0.0
    corrections: int = 0

    @property
    def label(self) -> str:
        return stem_label(self.key)

    @property
    def color(self) -> str:
        return stem_color(self.key)


@dataclass
class Project:
    folder: Path
    title: str = "Sans titre"
    source: str = ""
    created: float = field(default_factory=time.time)
    mode: str = ""
    tempo: float = 0.0
    beat_offset: float = 0.0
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
        stems = {k: Stem(**v) for k, v in data.pop("stems", {}).items()}
        return cls(folder=folder, stems=stems, **data)

    def save(self) -> None:
        data = asdict(self)
        data.pop("folder")
        tmp = self.folder / "project.json.tmp"
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.folder / "project.json")

    # ---- pistes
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
