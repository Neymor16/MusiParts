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

### Version 1.1

- **Nouveau Nettoyeur** : maintenez le clic sur la partition et glissez pour sélectionner un passage, puis
  cliquez sur « 🧹 Nettoyer la zone ». Sans sélection, le Nettoyeur propose de mettre au propre toute la
  partition (avec un message de confirmation). Il compare la partition à l'enregistrement : notes parasites,
  notes oubliées, octaves, tonalité, et petits silences inutiles qui rendaient la partition illisible.
  La flèche **↶** revient en arrière.
- **Très haute qualité** : troisième mode de séparation, deux modèles (BS-RoFormer et HT-Demucs) combinés.
  Environ deux fois plus long que la Haute qualité.
- **Corrections de pistes refaites** (« Signaler une erreur » sur une piste) :
  - *Garder seulement les notes de l'instrument* : tout ce qui n'est pas à la hauteur des notes jouées (ou de
    leurs harmoniques) est retiré. Sur un test avec fuite de piano dans une flûte : 7,5 → 24,7 dB de propreté ;
  - *Récupérer le son manquant* : reprend dans les autres pistes le son aux hauteurs de l'instrument
    (4,4 → 16,9 dB sur un test) ;
  - *Séparation renforcée* et filtre anti-fuite plus fort ;
  - elles fonctionnent aussi sur les pistes renommées ou créées en plus (Flûte, Violoncelle, pistes divisées).
- Menu : **Partitions** passe avant **Pistes**, et un morceau s'ouvre directement sur ses partitions.
- La partition n'est plus nettoyée automatiquement à la transcription : c'est vous qui choisissez, avec le Nettoyeur.

### Version 1.0 : la première version publique

Les versions 1.1 à 1.3 étaient des préversions de test. La 1.0 rassemble tout et ajoute :

- **Une piste pour chaque instrument entendu** : si la reconnaissance entend un instrument de plus dans une piste
  (une flûte dans la voix, une clarinette dans les cordes…), il reçoit sa propre piste et son son est retiré de
  la piste d'origine. Valable pour tous les instruments, pas seulement les vents.
- **Partitions plus justes**, mesurées sur un banc d'essai (chorals de Bach joués par 8 instruments) :
  - *double vérification des notes tenues* : justesse moyenne des notes 0,81 → 0,88 (flûte 0,62 → 0,91,
    violon 0,39 → 0,60, basse 0,86 → 0,94) ;
  - *rythme* : détection des temps et des premiers temps, tempo variable suivi, mesure 2/4, 3/4 ou 4/4
    reconnue ; notes placées au bon endroit dans la mesure : 2 % → 62 %.
- **Nettoyage automatique** (case dans le lecteur de partition) : la partition est comparée à l'enregistrement
  pour corriger les principales erreurs (notes parasites ou oubliées, octave, tessiture, tonalité). Annulable.
- **Ligne rouge** qui avance sur la partition pendant la lecture ; la page suit.
- **MusiParts apprend de vos corrections** : chaque correction de note est d'abord vérifiée contre
  l'enregistrement (une erreur de clic ne compte pas), puis sert à affiner le nettoyage pour cet instrument
  sur votre ordinateur. Le réglage appris ne s'active que s'il fait mieux que sans lui.
- **Partage volontaire** des corrections vérifiées (Paramètres → « Envoyer mes corrections ») : des mesures sur
  les notes, sans audio ni titre ni nom, pour réentraîner les modèles de la version suivante.
- **Onglet Paramètres** : dossier d'enregistrement des morceaux, calcul sur la carte graphique ou le processeur,
  puissance utilisée (Économie, Équilibré, Maximum).
- **Haute qualité** : le nombre de pistes se choisit avec des boutons de 2 à 16.
- **Avertissement** quand la source est très compressée (aigus coupés), avec le conseil d'utiliser un meilleur fichier.
- **Signaler un problème** en un clic : le rapport (version, matériel, dernière erreur, sans chemin personnel)
  s'ouvre prérempli sur GitHub.
- Corrigé : séparation des vents qui restait longtemps à 99 %, petit trait en bas à droite de la barre d'état.

Déjà présent depuis les préversions : reconnaissance de 25 instruments, mode manuel, zones douteuses, éditeur de
notes à la souris, lecture de la partition avec le vrai son de l'instrument, tempo / mesure / tonalité modifiables,
corrections proposées à l'écoute, erreurs de partition expliquées.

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

## Signaler un problème

Les retours des premiers utilisateurs sont précieux. Dans le logiciel : **Paramètres → « Signaler un problème »**
(le rapport est prérempli), ou directement dans l'onglet [Issues](https://github.com/Neymor16/MusiParts/issues/new/choose).
Pour une partition ou une piste ratée, indiquez le morceau (lien) et le passage (minute:seconde).

## Comment ça marche

| Étape | Outil |
|---|---|
| Import par lien | [yt-dlp](https://github.com/yt-dlp/yt-dlp) + ffmpeg (embarqué). Spotify étant protégé, on lit le titre et l'artiste puis on cherche le morceau sur YouTube. |
| Séparation | [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) : HT-Demucs 6 pistes (mode Rapide), BS-RoFormer SW 6 pistes (Haute qualité), puis modèle « vents » sur « Autres », partage grave / aigu, vérification des instruments et nettoyage automatique des passages mélangés |
| Carte graphique | NVIDIA (CUDA) ou, sous Windows, AMD / Intel / NVIDIA via DirectML ; repli automatique sur le processeur |
| Corrections de séparation | filtre anti-fuite (masque de Wiener entre deux pistes), recalcul de la zone avec un autre modèle, recalcul plus précis, lissage des artefacts, déplacement vers la bonne piste |
| Transcription | [Basic Pitch](https://github.com/spotify/basic-pitch) (modèle ONNX) + double vérification des notes tenues ; batterie : détection d'attaques + classification grosse caisse / caisse claire / charleston |
| Rythme | [Beat This!](https://github.com/CPJKU/beat_this) (temps et premiers temps), repli sur librosa ; tempo variable |
| Nettoyage | comparaison note par note avec l'analyse de l'enregistrement + règles musicales + réglage appris sur vos corrections vérifiées |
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
Pour publier une version : lancer le workflow avec « Publier » (ou créer un tag `v1.0.0`) ; les fichiers sont alors joints à une Release.

## Limites connues

- Sans carte graphique compatible, le calcul se fait sur le processeur : compter 1 à 3 minutes par morceau en
  mode Rapide, plus en Haute qualité.
- Les recalculs « avec un autre modèle » d'une zone prennent jusqu'à 2 minutes ; les autres corrections sont instantanées.
- La transcription est très bonne pour une mélodie ou un piano, moyenne pour des accords denses ou une guitare saturée.
- Deux instruments de la même famille qui jouent exactement en même temps (deux violons à l'unisson) restent
  dans la même piste.
- Les sources très compressées (vidéos, MP3 à bas débit) donnent des résultats moins précis.
- Télécharger depuis ces plateformes peut aller contre leurs conditions d'utilisation : usage personnel, sur des
  morceaux que tu as le droit d'utiliser.

## Soutenir le projet

MusiParts est gratuit. Si le logiciel vous est utile, vous pouvez soutenir son développement :
[☕ Buy Me a Coffee](https://buymeacoffee.com/neymor)
