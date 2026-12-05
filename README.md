# MusiParts

Logiciel Windows et Linux qui :

1. **importe un morceau** depuis un lien (YouTube, Instagram, TikTok, SoundCloud, Spotify…) ou un fichier ;
2. **sépare chaque instrument** détectable (voix, batterie, basse, guitare, piano, autres) ;
3. te laisse **écouter chaque piste** (solo, muet, volume, boucle) et **signaler les erreurs** sur une zone ;
4. **propose des corrections** que tu écoutes et compares, puis applique celle que tu gardes ;
5. **transcrit chaque piste en partition** (PDF, MusicXML, MIDI), avec le même principe de signalement et de correction ;
6. garde un **journal d'apprentissage** : les corrections qui marchent sont proposées en premier, les réglages
   s'ajustent, et le journal peut être exporté pour améliorer le logiciel.

Les utilisateurs n'ont **rien à installer** : l'installeur contient tout (Python, modèles de calcul, ffmpeg).

### Nouveautés de la version 1.3

- **Haute qualité** : avant la séparation, on choisit entre la détection automatique et le choix des instruments,
  et on indique le **nombre de pistes** voulu. Les pistes les moins présentes rejoignent « Autres » s'il y en a
  trop ; MusiParts ne crée jamais plus de pistes qu'il ne trouve d'instruments distincts.
- **Lecteur de partition avec le vrai son de l'instrument** (piano, violoncelle, flûte, batterie…), grâce à la
  banque de sons libre GeneralUser GS (embarquée).
- **Éditeur de notes** : double-clic pour ajouter, glisser pour déplacer ou allonger, clic droit pour les options,
  outil crayon, annuler / rétablir, zoom, aimantation sur la grille rythmique, aperçu sonore de chaque note.
- **Erreurs de partition expliquées** : chaque cas (rythme impossible à écrire, fichier verrouillé, mémoire,
  piste vide…) affiche sa cause et la solution, avec un code ; en cas d'échec, une version simplifiée est tentée.
  Corrige aussi l'échec de toutes les partitions quand le dossier Windows contient des accents.
- Interface allégée : textes plus courts, détails dans les infobulles.

### Nouveautés de la version 1.1

- **Reconnaissance des instruments** avant la séparation (violon, violoncelle, flûte, saxophone, trompette, orgue,
  vibraphone… 25 instruments) : plus de piste « Voix » vide sur un morceau instrumental, et « Autres » est
  renommée d'après ce qu'elle contient.
- **Mode manuel** : tu coches les instruments présents (pré-cochés par la reconnaissance) ; ce qui n'est pas
  coché va dans « Autres », et deux instruments coché(s) dans « Autres » sont séparés grave / aigu.
- **Zones douteuses** surlignées en orange sur les pistes et les partitions, avec « Zone douteuse suivante »,
  « ✓ C'est bon » et « ⚑ Corriger » (tes réponses ajustent la sensibilité).
- Nouveaux signalements : **« Des pistes sont mélangées »** (division d'une piste en deux) et **« Ce n'est pas le
  bon instrument »** (renommage) ; la partition s'adapte à l'instrument (clé, transposition).
- Menu ••• sur chaque piste : renommer, diviser, fusionner, séparer voix principale / chœurs, détailler la batterie.
- **Tempo, mesure et tonalité** modifiables à la main sur la page Partitions.
- **Vérification après séparation** : chaque piste repasse par la reconnaissance d'instruments. Une piste mal
  nommée par le modèle est renommée (ex. « Guitare » qui contient des violoncelles), une piste qui ne contient
  que des fuites est écartée, et « Autres » affiche ce qu'elle contient (et où on l'entend).
- **Téléchargement des modèles fiable** : plusieurs connexions, reprise après coupure, progression en Mo avec
  vitesse et temps restant ; bouton **Annuler** pour arrêter n'importe quel traitement.
- **Supprimer** un projet ou tous les projets depuis l'accueil ; un morceau dont la séparation a été annulée
  peut être relancé d'un clic.

![Pistes séparées](docs/pistes.png)

| Partitions | Corrections proposées |
|---|---|
| ![Partitions](docs/partitions.png) | ![Corrections](docs/corrections.png) |

## Télécharger

Les versions prêtes à l'emploi sont dans l'onglet **Releases** du dépôt (ou dans les « Artifacts » de l'onglet
Actions pour la dernière construction) :

- `MusiParts-x.y.z-Windows-Setup.exe` : installeur Windows (pas besoin de droits administrateur) ;
- `MusiParts-x.y.z-Windows-portable.zip` : version sans installation ;
- `MusiParts-x.y.z-Linux-x86_64.tar.gz` : décompresser puis lancer `./install-linux.sh` (ou directement `MusiParts/MusiParts`).

Au premier lancement d'une séparation, le modèle (≈ 55 Mo en mode Rapide, ≈ 700 Mo en Haute qualité)
est téléchargé une fois pour toutes.

## Comment ça marche

| Étape | Outil |
|---|---|
| Import par lien | [yt-dlp](https://github.com/yt-dlp/yt-dlp) + ffmpeg (embarqué). Spotify étant protégé, on lit le titre et l'artiste puis on cherche le morceau sur YouTube. |
| Séparation | [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) : HT-Demucs 6 pistes (mode Rapide), BS-RoFormer SW 6 pistes (Haute qualité), puis modèle « vents » sur « Autres », partage grave / aigu, vérification des instruments et nettoyage automatique des passages mélangés |
| Carte graphique | NVIDIA (CUDA) ou, sous Windows, AMD / Intel / NVIDIA via DirectML ; repli automatique sur le processeur |
| Corrections de séparation | filtre anti-fuite (masque de Wiener entre deux pistes), recalcul de la zone avec un autre modèle, recalcul plus précis, lissage des artefacts, déplacement vers la bonne piste |
| Transcription | [Basic Pitch](https://github.com/spotify/basic-pitch) (modèle ONNX) ; batterie : détection d'attaques + classification grosse caisse / caisse claire / charleston |
| Corrections de partition | recalcul instantané de la zone avec d'autres seuils, octave, une note à la fois, grille rythmique, tempo ×2 / ÷2, édition note par note |
| Partition | [music21](https://github.com/cuthbertLab/music21) (MusicXML, MIDI) et [Verovio](https://www.verovio.org) (affichage et PDF) |
| Interface | PySide6 (Qt), thème sombre |

### Ce que « s'améliorer » veut dire

- **Tout de suite** : la zone signalée est recalculée de plusieurs façons, tu choisis à l'oreille.
- **Au fil des corrections** : MusiParts classe les corrections selon leur taux de succès et rapproche ses réglages
  (force de l'anti-fuite, seuils de transcription, grille) de ceux que tu valides.
- **Par l'analyse du journal** : onglet Journal → « Exporter le journal (.zip) ». Le fichier contient les
  signalements, les choix faits et de courts extraits audio des zones signalées.

Les données sont stockées dans `%APPDATA%\MusiParts` (Windows) ou `~/.local/share/musiparts` (Linux) ;
les projets dans `Documents\MusiParts`.

## Ligne de commande

```
musiparts-cli separer "chanson.mp3" --mode quality --transcrire
musiparts-cli transcrire "<dossier du projet>" --piste vocals --pdf
musiparts-cli journal --export journal.zip
musiparts-cli selftest
```

## Développement

```
python -m venv .venv && . .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install basic-pitch==0.4.0 --no-deps             # sans TensorFlow
python -m musiparts                                   # interface
pytest tests                                          # tests
pip install -r requirements-build.txt && pyinstaller packaging/musiparts.spec --noconfirm
```

Chaque push sur `main` construit automatiquement les versions Windows et Linux (GitHub Actions).
Pour publier une version : créer un tag `v1.0.0` ; les fichiers sont alors joints à une Release.

## Limites connues

- Le calcul se fait sur le processeur : compter 1 à 3 minutes par morceau en mode Rapide, plus en Haute qualité.
- Les recalculs « avec un autre modèle » d'une zone prennent jusqu'à 2 minutes ; les autres corrections sont instantanées.
- La transcription est très bonne pour une mélodie ou un piano, moyenne pour des accords denses ou une guitare saturée.
- Instruments rares (cuivres, cordes…) : regroupés dans « Autres ».
- Télécharger depuis ces plateformes peut aller contre leurs conditions d'utilisation : usage personnel, sur des
  morceaux que tu as le droit d'utiliser.
