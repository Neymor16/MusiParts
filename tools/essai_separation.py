"""Essai de séparation sans interface : importe un morceau, le sépare et affiche ce que contient chaque piste.

    python tools/essai_separation.py <fichier ou lien> [fast|quality] [instruments,cochés]
"""
import sys
import tempfile
import time
from pathlib import Path

from musiparts.core import verify as V
from musiparts.core.importer import import_source
from musiparts.core.project import Project
from musiparts.core.separator import SeparationEngine


def main() -> None:
    src = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "fast"
    sel = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else None
    out = Path(tempfile.mkdtemp(prefix="essai_"))
    proj = Project.create(out, "essai_" + mode)
    res = import_source(src, proj.source_wav)
    print(f"## {res.title} — mode {mode}" + (f", instruments cochés : {sel}" if sel else ""), flush=True)
    t = time.time()
    last = [0.0]

    def progress(p, m):
        if m and time.time() - last[0] > 20:
            last[0] = time.time()
            print(f"   {int(p * 100):3d} % {m}", flush=True)

    SeparationEngine().separate(proj, mode, progress, selected=sel)
    print(f"   rangées dans Autres (moins de 10 %) : {proj.moved_to_other} ; passages nettoyés : {len(proj.autofixed)}")
    print(f"   séparation : {time.time() - t:.0f} s", flush=True)
    for k, st in proj.stems.items():
        state = "ÉCARTÉE" if st.hidden else "visible"
        print(f"- {st.label:36s} [{k}] {state:8s} joue {int(st.active_ratio * 100):3d} % · {V.describe(st)}")
        print(f"      scores : {st.scores}")
        tip = V.presence_text(st)
        if tip:
            print("      " + tip.replace("\n", "\n      "))
    print(f"   dossier : {proj.folder}", flush=True)


if __name__ == "__main__":
    main()
