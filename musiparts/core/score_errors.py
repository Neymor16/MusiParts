"""Erreurs de création de partition : chaque cas connu a un code, une cause et une solution.

Les erreurs sont aussi enregistrées (avec le détail technique) dans `journal/erreurs_partition.log`
pour pouvoir corriger les cas qui reviennent dans les prochaines versions.
"""
from __future__ import annotations

import datetime as _dt
import errno
import traceback

STAGES = {
    "transcription": "l'analyse des notes",
    "notation": "l'écriture de la partition",
    "export": "l'enregistrement des fichiers",
    "dessin": "l'affichage de la partition",
}


class ScoreError(Exception):
    def __init__(self, code: str, title: str, cause: str, solution: str, detail: str = ""):
        super().__init__(title)
        self.code, self.title, self.cause, self.solution, self.detail = code, title, cause, solution, detail

    @property
    def message(self) -> str:
        return f"{self.title}\n{self.cause}\n\nQue faire : {self.solution}\n\nCode : {self.code}"

    def __str__(self) -> str:
        return self.message

    @classmethod
    def wrap(cls, exc: BaseException, stage: str) -> "ScoreError":
        if isinstance(exc, ScoreError):
            return exc
        err = classify(exc, stage)
        record(err, exc, stage)
        return err


def _text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def classify(exc: BaseException, stage: str) -> ScoreError:
    low = _text(exc).lower()
    detail = _text(exc)[-400:]
    where = STAGES.get(stage, "la création de la partition")

    if isinstance(exc, MemoryError) or "out of memory" in low or "bad_alloc" in low or "memoryerror" in low:
        return ScoreError("P-MEMOIRE", "Mémoire insuffisante",
                          f"L'ordinateur a manqué de mémoire pendant {where}.",
                          "Fermez les autres logiciels puis réessayez. Pour un morceau très long, "
                          "transcrivez les pistes une par une.", detail)
    if isinstance(exc, PermissionError) or "permission denied" in low or "access is denied" in low \
            or getattr(exc, "errno", None) in (errno.EACCES, errno.EPERM):
        return ScoreError("P-ACCES", "Fichier de partition verrouillé",
                          "Le fichier de la partition est ouvert dans un autre logiciel (MuseScore, lecteur PDF…) "
                          "ou le dossier est protégé (antivirus, synchronisation OneDrive).",
                          "Fermez le fichier dans l'autre logiciel puis réessayez. Si le problème continue, "
                          "choisissez un autre dossier de projets dans les réglages.", detail)
    if getattr(exc, "errno", None) == errno.ENOSPC or "no space left" in low:
        return ScoreError("P-DISQUE", "Disque plein",
                          "Il n'y a plus assez de place sur le disque pour enregistrer la partition.",
                          "Libérez de l'espace (ou supprimez d'anciens morceaux depuis l'accueil) puis réessayez.",
                          detail)
    if stage == "transcription":
        if isinstance(exc, FileNotFoundError) or "no such file" in low:
            return ScoreError("P-PISTE", "Piste audio introuvable",
                              "Le fichier audio de cette piste a été déplacé ou supprimé.",
                              "Rouvrez le morceau depuis l'accueil ou relancez la séparation.", detail)
        if "onnx" in low or "basic_pitch" in low or "basic-pitch" in low or "model" in low:
            return ScoreError("P-MODELE", "Analyse des notes impossible",
                              "Le modèle qui reconnaît les notes n'a pas pu être chargé : "
                              "installation incomplète ou fichier endommagé.",
                              "Réinstallez MusiParts. Vos morceaux sont conservés.", detail)
        if "audio" in low or "soundfile" in low or "libsndfile" in low or "decode" in low:
            return ScoreError("P-AUDIO", "Piste audio illisible",
                              "Le fichier audio de la piste est endommagé ou vide.",
                              "Relancez la séparation de ce morceau.", detail)
    if stage == "dessin":
        if "font" in low or "resource" in low:
            return ScoreError("P-POLICE", "Polices musicales introuvables",
                              "Les fichiers nécessaires pour dessiner les notes sont absents.",
                              "Réinstallez MusiParts. En attendant, l'export MusicXML et MIDI fonctionne.", detail)
        return ScoreError("P-DESSIN", "Affichage de la partition impossible",
                          "La partition a bien été créée mais elle est trop complexe pour être dessinée ici.",
                          "Exportez-la en MusicXML ou ouvrez-la dans MuseScore. Simplifier le rythme "
                          "(« Signaler une erreur » → rythme) aide souvent.", detail)
    if "inexpressible" in low or "duration" in low or "quarterlength" in low or "tuplet" in low \
            or "complex" in low:
        return ScoreError("P-RYTHME", "Rythme impossible à écrire",
                          "Certaines notes ont des durées trop courtes ou trop irrégulières pour être "
                          "écrites en notation musicale, souvent parce que le tempo détecté est faux.",
                          "Vérifiez le tempo (boutons ×2 / ÷2) et la mesure, ou choisissez une grille "
                          "plus simple avec « Signaler une erreur » → rythme.", detail)
    if "timesignature" in low or "meter" in low or "measure" in low or "barline" in low:
        return ScoreError("P-MESURE", "Découpage en mesures impossible",
                          "La mesure choisie ne correspond pas au rythme des notes.",
                          "Essayez une autre mesure (4/4 convient à la plupart des morceaux) et placez "
                          "le premier temps avec « Caler le 1er temps ».", detail)
    if "key" in low or "pitch" in low or "accidental" in low:
        return ScoreError("P-TONALITE", "Tonalité impossible à déterminer",
                          "Les notes ne permettent pas de choisir une armure.",
                          "Choisissez la tonalité à la main dans la liste au-dessus de la partition.", detail)
    if isinstance(exc, RecursionError):
        return ScoreError("P-LONGUEUR", "Partition trop longue",
                          "Le morceau contient trop de notes pour être mis en page d'un seul bloc.",
                          "Exportez en MIDI ou MusicXML et ouvrez le fichier dans MuseScore.", detail)
    return ScoreError("P-INCONNU", "La partition n'a pas pu être créée",
                      f"Un problème inattendu est survenu pendant {where}.",
                      "Réessayez. Si cela se reproduit, envoyez le fichier « erreurs_partition.log » "
                      "(dossier journal de MusiParts) pour que le cas soit corrigé.", detail)


def empty_notes_error() -> ScoreError:
    return ScoreError("P-VIDE", "Aucune note trouvée",
                      "Cette piste est presque silencieuse, ou son contenu ressemble davantage à du bruit "
                      "qu'à des notes (bruitages, ambiance, souffle).",
                      "Écoutez la piste : si elle contient bien de la musique, vérifiez l'instrument "
                      "(« Changer d'instrument ») puis relancez la transcription.")


def log_path():
    from musiparts.paths import app_data_dir

    d = app_data_dir() / "journal"
    d.mkdir(parents=True, exist_ok=True)
    return d / "erreurs_partition.log"


def record(err: ScoreError, exc: BaseException, stage: str) -> None:
    try:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-3000:]
        with open(log_path(), "a", encoding="utf-8") as f:
            f.write(f"=== {_dt.datetime.now():%Y-%m-%d %H:%M:%S} · {err.code} · étape {stage}\n{tb}\n")
    except Exception:  # noqa: BLE001
        pass
