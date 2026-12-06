## MusiParts 1.0 : première version publique

Sépare chaque instrument d'un morceau (lien YouTube, Spotify, SoundCloud… ou fichier) et écrit la partition de chacun. Rien à installer à part MusiParts.

### Télécharger (Windows)
- **MusiParts-1.0.0-Windows-portable.zip** : sans installation. Décompressez le dossier, puis lancez `MusiParts.exe`.
- **MusiParts-1.0.0-Windows-Setup.exe** : installeur. Pas besoin de droits administrateur.

Linux : `MusiParts-1.0.0-Linux-x86_64.tar.gz`, puis lancez `./install-linux.sh`.

Au premier lancement d'une séparation, le modèle de calcul est téléchargé une seule fois : environ 55 Mo en mode Rapide, environ 700 Mo en Haute qualité.

### Nouveautés
- Chaque instrument entendu en plus dans une piste reçoit sa propre piste, et son son est retiré de la piste d'origine.
- Les partitions sont plus justes. Les notes tenues passent par une double vérification. Les temps et les premiers temps sont détectés, le tempo variable est suivi et la mesure est reconnue.
- Case **Nettoyage automatique** : la partition est comparée à l'enregistrement pour corriger les erreurs principales.
- Une **ligne rouge** suit la lecture sur la partition.
- MusiParts **apprend de vos corrections**. Chaque correction est d'abord vérifiée contre l'enregistrement. Vous pouvez aussi la partager volontairement pour améliorer les modèles de la prochaine version.
- Nouvel onglet **Paramètres** : dossier d'enregistrement, carte graphique ou processeur, puissance utilisée.

### Aidez à améliorer MusiParts
Un problème ? Allez dans **Paramètres → Signaler un problème** dans le logiciel, ou ouvrez une [issue](https://github.com/Neymor16/MusiParts/issues/new/choose). Pour une partition ou une piste ratée, indiquez le lien du morceau et le passage (minute:seconde).

MusiParts est gratuit. Pour le soutenir : [☕ Buy Me a Coffee](https://buymeacoffee.com/neymor)
