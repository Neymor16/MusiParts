#!/usr/bin/env sh
# Installe MusiParts pour l'utilisateur courant (sans droits administrateur).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="$HOME/.local/opt/MusiParts"
mkdir -p "$DEST" "$HOME/.local/bin" "$HOME/.local/share/applications" "$HOME/.local/share/icons/hicolor/512x512/apps"
cp -r "$HERE/MusiParts/." "$DEST/"
ln -sf "$DEST/MusiParts" "$HOME/.local/bin/MusiParts"
cp "$HERE/icon.png" "$HOME/.local/share/icons/hicolor/512x512/apps/musiparts.png"
sed "s|Exec=MusiParts|Exec=$DEST/MusiParts|" "$HERE/musiparts.desktop" > "$HOME/.local/share/applications/musiparts.desktop"
echo "MusiParts est installé. Lance-le depuis le menu des applications ou avec : MusiParts"
