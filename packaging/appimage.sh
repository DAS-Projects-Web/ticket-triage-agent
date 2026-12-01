#!/usr/bin/env bash
# Wrap the PyInstaller output (dist/TicketTriage/) into a single portable AppImage.
# Usage: python packaging/build.py && bash packaging/appimage.sh
set -euo pipefail
cd "$(dirname "$0")/.."
APPDIR=build/AppDir
rm -rf "$APPDIR" && mkdir -p "$APPDIR/usr/bin"
cp -r dist/TicketTriage/. "$APPDIR/usr/bin/"
cp packaging/icon.png "$APPDIR/tickettriage.png"
cat > "$APPDIR/tickettriage.desktop" <<'DESK'
[Desktop Entry]
Type=Application
Name=Ticket Triage Agent
Comment=Triage support tickets with a local AI model, with cited drafts and safe escalation
Exec=TicketTriage
Icon=tickettriage
Categories=Development;
Terminal=false
DESK
cat > "$APPDIR/AppRun" <<'RUN'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/bin/TicketTriage" "$@"
RUN
chmod +x "$APPDIR/AppRun"
TOOL=build/appimagetool
if [ ! -x "$TOOL" ]; then
  curl -fsSL -o "$TOOL" https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage
  chmod +x "$TOOL"
fi
ARCH=x86_64 "$TOOL" --appimage-extract-and-run "$APPDIR" dist/TicketTriage-x86_64.AppImage
echo "Built dist/TicketTriage-x86_64.AppImage"
