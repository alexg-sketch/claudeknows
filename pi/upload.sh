#!/usr/bin/env bash
# Send finished days of robot footage to Google Drive (open-world phase 5).
# Copies ~/claudeknows/footage/<date>/ to claudeknows_models/robot_footage/<date>/ in Drive
# (the shared folder on your MAIN Google account, which the Colab account can see),
# then deletes the local copy of days older than 3 days that uploaded fine.
# Today's folder is skipped: it may still be filling up.
# Setup once: see pi/README.md ("rclone config", remote named gdrive).
set -euo pipefail
SRC="$HOME/claudeknows/footage"
DEST="gdrive:claudeknows_models/robot_footage"
TODAY="$(date +%F)"
[ -d "$SRC" ] || { echo "nothing to upload"; exit 0; }
for day in "$SRC"/*/; do
  d="$(basename "$day")"
  [ "$d" = "$TODAY" ] && continue
  echo "uploading $d"
  if rclone copy "$day" "$DEST/$d" --transfers 4; then
    if [ "$(find "$day" -maxdepth 0 -mtime +3)" ]; then rm -rf "$day"; fi
  fi
done
