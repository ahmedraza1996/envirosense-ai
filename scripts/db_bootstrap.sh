#!/bin/sh
# One-time database set-up for the EnviroSense app. Run on the server as root:  sudo sh scripts/db_bootstrap.sh
# Creates the database `envirosense` (and `envirosense_test` for the test suite), two login roles and the extensions, and writes the connection
# strings to .env.db (mode 600, owned by the project user). Safe to run again: existing roles and the existing .env.db are kept, nothing is dropped.
#   envirosense_owner  owns the schema; used only by migrations (alembic) and backups
#   envirosense_app    the running application; can read and write tables, cannot change the schema
set -eu
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
USER_NAME="${SUDO_USER:-araza}"
HOME_DIR="$(getent passwd "$USER_NAME" | cut -d: -f6)"
ENVF="$HOME_DIR/envirosense/.env.db"
PSQL="sudo -u postgres psql -v ON_ERROR_STOP=1 -qtA"

if [ -f "$ENVF" ]; then
  echo "$ENVF exists: keeping the passwords in it"
  OWNER_PW="$(sed -n 's/^DATABASE_MIGRATE_URL=postgresql+psycopg:\/\/envirosense_owner:\([^@]*\)@.*/\1/p' "$ENVF")"
  APP_PW="$(sed -n 's/^DATABASE_URL=postgresql+psycopg:\/\/envirosense_app:\([^@]*\)@.*/\1/p' "$ENVF")"
else
  OWNER_PW="$(openssl rand -hex 24)"
  APP_PW="$(openssl rand -hex 24)"
fi

$PSQL postgres <<SQL
DO \$\$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'envirosense_owner') THEN CREATE ROLE envirosense_owner LOGIN; END IF;
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'envirosense_app') THEN CREATE ROLE envirosense_app LOGIN; END IF;
END \$\$;
ALTER ROLE envirosense_owner PASSWORD '$OWNER_PW';
ALTER ROLE envirosense_app PASSWORD '$APP_PW';
SQL
$PSQL postgres -c "SELECT 1 FROM pg_database WHERE datname='envirosense'" | grep -q 1 || \
  $PSQL postgres -c "CREATE DATABASE envirosense OWNER envirosense_owner ENCODING 'UTF8' TEMPLATE template0 LC_COLLATE 'C.UTF-8' LC_CTYPE 'C.UTF-8'"
$PSQL envirosense <<SQL
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS pgcrypto;
REVOKE ALL ON DATABASE envirosense FROM PUBLIC;
GRANT CONNECT ON DATABASE envirosense TO envirosense_app;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO envirosense_app;
SQL

for DB in envirosense_test; do
  $PSQL postgres -c "SELECT 1 FROM pg_database WHERE datname='$DB'" | grep -q 1 || \
    $PSQL postgres -c "CREATE DATABASE $DB OWNER envirosense_owner ENCODING 'UTF8' TEMPLATE template0 LC_COLLATE 'C.UTF-8' LC_CTYPE 'C.UTF-8'"
  $PSQL $DB <<SQL
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS pgcrypto;
REVOKE ALL ON DATABASE $DB FROM PUBLIC;
GRANT CONNECT ON DATABASE $DB TO envirosense_app;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO envirosense_app;
SQL
done

umask 077
cat > "$ENVF" <<ENV
DATABASE_URL=postgresql+psycopg://envirosense_app:$APP_PW@127.0.0.1:5432/envirosense
DATABASE_MIGRATE_URL=postgresql+psycopg://envirosense_owner:$OWNER_PW@127.0.0.1:5432/envirosense
TEST_DATABASE_URL=postgresql+psycopg://envirosense_app:$APP_PW@127.0.0.1:5432/envirosense_test
TEST_DATABASE_MIGRATE_URL=postgresql+psycopg://envirosense_owner:$OWNER_PW@127.0.0.1:5432/envirosense_test
ENV
chown "$USER_NAME": "$ENVF"
chmod 600 "$ENVF"
echo "done: databases envirosense and envirosense_test, roles envirosense_owner and envirosense_app; connection strings in $ENVF"
