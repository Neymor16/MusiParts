"""Catalogue des instruments : nom, couleur, classes de reconnaissance, réglages de partition,
et comment on obtient leur piste (modèle dédié ou découpage de « Autres »)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Instrument:
    key: str
    name: str
    color: str
    tags: tuple[str, ...] = ()        # classes AudioSet qui signalent sa présence
    source: str = "residual"          # vocals/drums/bass/guitar/piano (HT-Demucs), woodwinds (modèle « vents » :
                                      # bois et cuivres), residual
    program: int = 0                  # instrument General MIDI
    clef: str = "treble"              # treble, bass, alto, treble8vb, bass8vb, grand, percussion
    fmin: float = 30.0
    fmax: float = 4200.0
    mono: bool = False
    transpose: int = 0                # demi-tons entre son réel et note écrite (sax alto : +9)
    register: float = 60.0            # hauteur MIDI typique, pour départager deux instruments mélangés
    threshold: float = 0.2            # seuil de détection


CATALOG: dict[str, Instrument] = {i.key: i for i in [
    Instrument("vocals", "Voix", "#ff6b9d", ("Singing", "Male singing", "Female singing", "Child singing", "Choir",
                                             "Rapping", "Humming", "Yodeling", "Chant", "Vocal music", "A capella"),
               "vocals", 53, "treble", 70, 1100, True, 0, 64, 0.12),
    Instrument("drums", "Batterie", "#ffb547", ("Drum kit", "Drum", "Snare drum", "Bass drum", "Hi-hat", "Cymbal",
                                                "Drum machine", "Drum roll", "Rimshot", "Crash cymbal"),
               "drums", 0, "percussion", 20, 20000, False, 0, 40, 0.15),
    Instrument("bass", "Basse", "#7c5cff", ("Bass guitar", "Double bass"), "bass", 33, "bass", 30, 400, True, 0, 40, 0.1),
    Instrument("guitar", "Guitare", "#3ddc97", ("Guitar", "Electric guitar", "Acoustic guitar", "Steel guitar, slide guitar",
                                                "Plucked string instrument", "Strum", "Distortion"),
               "guitar", 25, "treble8vb", 75, 1400, False, 0, 60, 0.12),
    Instrument("piano", "Piano", "#4cc9f0", ("Piano", "Electric piano", "Keyboard (musical)"),
               "piano", 0, "grand", 27, 4200, False, 0, 60, 0.12),
    # cordes frottées
    Instrument("violin", "Violon", "#e76f51", ("Violin, fiddle", "Pizzicato"),
               "residual", 40, "treble", 190, 3500, True, 0, 76, 0.12),
    Instrument("viola", "Alto (violon alto)", "#d4a373", ("Bowed string instrument",), "residual", 41, "alto",
               130, 1300, True, 0, 64, 0.5),
    Instrument("cello", "Violoncelle", "#b5651d", ("Cello",), "residual", 42, "bass", 64, 1000, True, 0, 50, 0.1),
    Instrument("double_bass", "Contrebasse", "#8d5524", ("Double bass",), "residual", 43, "bass8vb", 40, 300, True, 0, 36, 0.15),
    Instrument("strings", "Cordes (ensemble)", "#f4a261", ("String section", "Orchestra"), "residual", 48, "treble",
               60, 3500, False, 0, 64, 0.15),
    # bois
    Instrument("flute", "Flûte", "#90e0ef", ("Flute",), "woodwinds", 73, "treble", 250, 2500, True, 0, 80, 0.12),
    Instrument("clarinet", "Clarinette (si♭)", "#48cae4", ("Clarinet",), "woodwinds", 71, "treble", 140, 1600, True, 2, 66, 0.12),
    Instrument("sax_alto", "Saxophone alto (mi♭)", "#00b4d8", ("Saxophone", "Alto saxophone"), "woodwinds", 65, "treble",
               130, 900, True, 9, 66, 0.12),
    Instrument("sax_tenor", "Saxophone ténor (si♭)", "#0096c7", ("Saxophone",), "woodwinds", 66, "treble", 100, 700, True, 14, 58, 0.5),
    Instrument("woodwinds", "Bois", "#0077b6", ("Wind instrument, woodwind instrument", "Bagpipes", "Harmonica"),
               "woodwinds", 68, "treble", 100, 2500, True, 0, 70, 0.15),
    # cuivres
    Instrument("trumpet", "Trompette (si♭)", "#ffd166", ("Trumpet",), "woodwinds", 56, "treble", 160, 1100, True, 2, 70, 0.12),
    Instrument("trombone", "Trombone", "#f6bd60", ("Trombone",), "woodwinds", 57, "bass", 70, 600, True, 0, 52, 0.12),
    Instrument("horn", "Cor (fa)", "#e9c46a", ("French horn",), "woodwinds", 60, "treble", 80, 800, True, 7, 58, 0.12),
    Instrument("brass", "Cuivres (ensemble)", "#ffc300", ("Brass instrument",), "woodwinds", 61, "treble", 70, 1100, False,
               0, 62, 0.12),
    # claviers et autres
    Instrument("organ", "Orgue", "#c77dff", ("Organ", "Electronic organ", "Hammond organ"), "residual", 19, "grand",
               30, 4200, False, 0, 60, 0.12),
    Instrument("synth", "Synthétiseur", "#9d4edd", ("Synthesizer",), "residual", 81, "treble", 30, 4200, False, 0, 64, 0.2),
    Instrument("mallets", "Célesta / vibraphone / xylophone", "#80ffdb", ("Vibraphone", "Marimba, xylophone", "Glockenspiel",
                                                              "Mallet percussion"),
               "residual", 11, "treble", 130, 4200, False, 0, 72, 0.03),
    Instrument("harp", "Harpe", "#caffbf", ("Harp",), "residual", 46, "grand", 30, 3500, False, 0, 60, 0.1),
    Instrument("accordion", "Accordéon", "#ffadad", ("Accordion",), "residual", 21, "grand", 40, 2000, False, 0, 62, 0.1),
    Instrument("other", "Autres", "#a0a8c0", (), "residual", 48, "treble", 50, 3000, False, 0, 60, 1.0),
]}

# Ordre d'affichage dans le mode manuel
GROUPS = [
    ("Principaux", ["vocals", "drums", "bass", "guitar", "piano"]),
    ("Cordes", ["violin", "viola", "cello", "double_bass", "strings"]),
    ("Bois", ["flute", "clarinet", "sax_alto", "sax_tenor", "woodwinds"]),
    ("Cuivres", ["trumpet", "trombone", "horn", "brass"]),
    ("Claviers et autres", ["organ", "synth", "mallets", "harp", "accordion"]),
]

MODEL_SOURCES = ("vocals", "drums", "bass", "guitar", "piano")

# Familles : un instrument de la même famille que le nom de la piste ne la contredit pas
FAMILIES = {
    "vocals": {"vocals"},
    "drums": {"drums"},
    "bass": {"bass", "double_bass"},
    "guitar": {"guitar", "harp"},
    "piano": {"piano"},
    "strings": {"violin", "viola", "cello", "double_bass", "strings"},
    "woodwinds": {"flute", "clarinet", "sax_alto", "sax_tenor", "woodwinds"},
    "brass": {"trumpet", "trombone", "horn", "brass"},
    "keys": {"organ", "synth", "accordion"},
    "mallets": {"mallets"},
}


def family(key: str) -> set[str]:
    """Clés « compatibles » avec un instrument (lui-même compris)."""
    out = {key}
    for members in FAMILIES.values():
        if key in members:
            out |= members
    if key == "double_bass":
        out |= {"bass"}
    return out


WINDS = FAMILIES["woodwinds"] | FAMILIES["brass"]   # ce que le modèle « vents » extrait


def family_name(key: str) -> str:
    for fam, members in FAMILIES.items():
        if key in members:
            return fam
    return key


def get(key: str) -> Instrument:
    return CATALOG.get(key, CATALOG["other"])


def detect_scores(probs, labels: list[str], active=None) -> dict[str, float]:
    """Score de présence de chaque instrument à partir des probabilités AudioSet par fenêtre.

    On prend le 90e centile des fenêtres (robuste aux faux positifs ponctuels)."""
    import numpy as np

    idx = {name: i for i, name in enumerate(labels)}
    p = probs if active is None or not np.any(active) else probs[active]
    if len(p) == 0:
        return {k: 0.0 for k in CATALOG}
    out = {}
    for key, inst in CATALOG.items():
        cols = [idx[t] for t in inst.tags if t in idx]
        if not cols:
            out[key] = 0.0
            continue
        per_window = p[:, cols].max(axis=1)
        out[key] = float(np.percentile(per_window, 90))
    return out


def present(scores: dict[str, float], key: str, factor: float = 1.0) -> bool:
    return scores.get(key, 0.0) >= get(key).threshold * factor
