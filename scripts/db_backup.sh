#!/bin/sh
# Back up the EnviroSense database: a compressed pg_dump (custom format) in runs/backups/, checked by listing it, keeping the newest KEEP (default 14).
#   sh scripts/db_backup.sh            one backup now
# Run it nightly from cron, for example:  30 2 * * *  cd $HOME/envirosense && sh scripts/db_backup.sh >> runs/logs/db_backup.log 2>&1
# Restore into a scratch database to prove it works:  sh scripts/db_restore_check.sh
set -eu
cd "$(dirname "$0")/.."
KEEP="${KEEP:-14}"
URL="$(sed -n 's/^DATABASE_MIGRATE_URL=postgresql+psycopg:/postgresql:/p' .env.db)"
[ -n "$URL" ] || { echo "DATABASE_MIGRATE_URL not found in .env.db"; exit 1; }
mkdir -p runs/backups
OUT="runs/backups/envirosense_$(date -u +%Y%m%d_%H%M%S).dump"
pg_dump --format=custom --no-owner --dbname="$URL" --file="$OUT"
pg_restore --list "$OUT" > /dev/null
chmod 600 "$OUT"
echo "backup $OUT $(du -h "$OUT" | cut -f1), $(pg_restore --list "$OUT" | grep -c 'TABLE DATA') tables with data"
ls -1t runs/backups/envirosense_*.dump | tail -n +$((KEEP + 1)) | xargs -r rm -f
