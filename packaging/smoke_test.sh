#!/usr/bin/env bash
# Start the AppImage headless, check its API answers, then quit it.
set -u
APP="$1"
chmod +x "$APP"
"$APP" --appimage-extract-and-run --no-browser --port 8811 > /tmp/app.log 2>&1 &
for i in $(seq 1 30); do
  sleep 2
  if curl -fsS http://127.0.0.1:8811/api/state > /dev/null 2>&1; then
    curl -fsS -X POST -d '{}' http://127.0.0.1:8811/api/quit > /dev/null
    echo "AppImage started and answered OK"
    exit 0
  fi
done
cat /tmp/app.log
echo "AppImage did not start" >&2
exit 1
