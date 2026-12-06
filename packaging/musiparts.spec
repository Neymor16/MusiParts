# -*- mode: python ; coding: utf-8 -*-
# Construit MusiParts (interface) et musiparts-cli (ligne de commande) dans un même dossier.
# Utilisation : pyinstaller packaging/musiparts.spec --noconfirm
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).parent
ICON = str(ROOT / "packaging" / ("icon.ico" if sys.platform == "win32" else "icon.png"))

datas = [(str(ROOT / "packaging" / "icon.png"), "packaging")]
binaries = []
hiddenimports = []

for pkg in ("basic_pitch", "audio_separator", "librosa", "resampy", "imageio_ffmpeg", "verovio", "pretty_midi"):
    datas += collect_data_files(pkg)
datas += [(str(ROOT / "musiparts" / "core" / "tagger" / f), "musiparts/core/tagger")
          for f in ("class_labels_indices.csv", "LICENSE_EfficientAT.txt")]
hiddenimports += collect_submodules("musiparts")
hiddenimports += ["musiparts._shims", "musiparts._shims.torchaudio", "musiparts._shims.torchaudio.transforms"]
# banque de sons General MIDI (téléchargée par la CI) : la partition est jouée avec le son de l'instrument
SOUNDS = ROOT / "packaging" / "sounds"
datas += [(str(f), "sounds") for f in SOUNDS.glob("*") if f.suffix in (".sf2", ".txt")]
binaries += collect_dynamic_libs("tinysoundfont")
MODELS = ROOT / "packaging" / "models"
datas += [(str(f), "models") for f in MODELS.glob("*.ckpt")]
try:
    hiddenimports += collect_submodules("beat_this")
except Exception:
    pass
hiddenimports += ["tinysoundfont"]
datas += collect_data_files("music21", excludes=["corpus/**", "**/*.pdf"])
binaries += collect_dynamic_libs("verovio")
if sys.platform == "win32":
    try:  # carte graphique AMD / Intel / NVIDIA via DirectML
        binaries += collect_dynamic_libs("torch_directml")
        datas += collect_data_files("torch_directml")
        hiddenimports += ["torch_directml"]
    except Exception:
        pass
hiddenimports += collect_submodules("audio_separator")
hiddenimports += collect_submodules("music21", filter=lambda n: ".test" not in n and "corpus" not in n)
hiddenimports += ["onnxruntime", "sklearn", "PySide6.QtSvg", "PySide6.QtSvgWidgets", "PySide6.QtMultimedia"]

excludes = ["tensorflow", "tensorboard", "keras", "matplotlib", "tkinter", "IPython", "jupyter", "notebook",
            "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick3D",
            "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs", "pytest", "torchvision"]

a = Analysis([str(ROOT / "packaging" / "launcher.py")], pathex=[str(ROOT)], binaries=binaries, datas=datas,
             hiddenimports=hiddenimports, excludes=excludes, noarchive=False)
b = Analysis([str(ROOT / "packaging" / "cli_launcher.py")], pathex=[str(ROOT)], binaries=[], datas=[],
             hiddenimports=hiddenimports, excludes=excludes, noarchive=False)

pyz_a = PYZ(a.pure)
pyz_b = PYZ(b.pure)

gui = EXE(pyz_a, a.scripts, [], exclude_binaries=True, name="MusiParts", console=False, icon=ICON,
          upx=False, version=None)
cli = EXE(pyz_b, b.scripts, [], exclude_binaries=True, name="musiparts-cli", console=True, icon=ICON, upx=False)

coll = COLLECT(gui, cli, a.binaries, a.datas, b.binaries, b.datas, strip=False, upx=False, name="MusiParts")
