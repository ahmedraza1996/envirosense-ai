#!/bin/sh
# Prove that the newest backup restores: load it into the TEST database (envirosense_test, which the test suite rebuilds anyway) and compare row counts
# with the live database. Never touches the live database.
set -eu
cd "$(dirname "$0")/.."
LAST="$(ls -1t runs/backups/envirosense_*.dump | head -1)"
[ -n "$LAST" ] || { echo "no backup found"; exit 1; }
LIVE="$(sed -n 's/^DATABASE_MIGRATE_URL=postgresql+psycopg:/postgresql:/p' .env.db)"
TEST="$(sed -n 's/^TEST_DATABASE_MIGRATE_URL=postgresql+psycopg:/postgresql:/p' .env.db)"
echo "restoring $LAST into the test database"
pg_restore --clean --if-exists --no-owner --dbname="$TEST" "$LAST" 2> /dev/null || true
for t in iam.users iam.units ingest.uploads core.assessments core.alerts wf.alert_reviews audit.log sem.model_versions; do
  a="$(psql "$LIVE" -tAc "select count(*) from $t")"; b="$(psql "$TEST" -tAc "select count(*) from $t")"
  [ "$a" = "$b" ] && s=ok || s=DIFFERENT
  echo "$t live=$a restored=$b $s"
done
