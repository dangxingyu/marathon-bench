# Sourced by the submit scripts: loads marin/site.env, puts the iris CLI on PATH,
# and checks that the storage location is set (it is forwarded to pods with -e).
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [ -f "$_here/site.env" ]; then set -a; . "$_here/site.env"; set +a; fi
if [ -n "${IRIS_BIN:-}" ]; then export PATH="$IRIS_BIN:$PATH"; fi
command -v iris >/dev/null || { echo "iris CLI not found: set IRIS_BIN in marin/site.env" >&2; exit 2; }
: "${MARATHON_BUCKET:?set MARATHON_BUCKET in marin/site.env}" "${MARATHON_ROOT:?set MARATHON_ROOT in marin/site.env}"
export MARATHON_BUCKET MARATHON_ROOT
