#!/usr/bin/env bash
# The inventory demo: a harder project than the main demo, scored by tests
# the agents never see.
#
#   examples/demo/inventory/run.sh
#
# HCA builds the package described in idea.txt (three modules with an exact
# API, plus tests). Then two test suites run against what it built: the
# agents' own tests, and test_acceptance.py, which checks the spec and is
# never shown to the agents. A run passes when the project completes and
# every acceptance test passes; the agents' own results are reported too.
#
# Needs what examples/demo/run.sh needs, and the hca-sandbox image: the
# agents' code only ever runs there (no network, read-only, no privileges).
# Env: DEMO_CONFIG (default examples/demo/inventory/hca.toml), and the main
# demo's DEMO_TIMEOUT_MIN (default 60 here).
set -euo pipefail

cd "$(dirname "$0")/../../.."
HERE=examples/demo/inventory
IMAGE=hca-sandbox:latest

docker image inspect "$IMAGE" >/dev/null 2>&1 \
  || { echo "error: no $IMAGE image; build it with: docker build -t hca-sandbox -f docker/sandbox.Dockerfile docker" >&2; exit 1; }

run_id=inventory-$(date +%Y%m%d-%H%M%S)
demo_status=0
DEMO_RUN_ID=$run_id DEMO_CONFIG=${DEMO_CONFIG:-$HERE/hca.toml} DEMO_TIMEOUT_MIN=${DEMO_TIMEOUT_MIN:-60} \
  examples/demo/run.sh "$(cat "$HERE/idea.txt")" || demo_status=$?

out=examples/demo/output/$run_id
if [[ ! -d $out/files/inventory ]]; then
  echo "error: the agents wrote no inventory package (see $out)" >&2
  exit 1
fi

# Each suite runs on its own copy, so neither the saved output nor the
# other suite is affected. The acceptance copy holds only the package and
# the hidden test: no agent conftest.py, pytest config or tests.
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
mkdir "$scratch/own" "$scratch/acceptance"
cp -r "$out/files/." "$scratch/own/"
rm -rf "$scratch/own/.pytest_cache"
cp -r "$out/files/inventory" "$scratch/acceptance/"
cp "$HERE/test_acceptance.py" "$scratch/acceptance/"
# The tests run as the sandbox's own user (1000), whoever runs this script.
chmod 755 "$scratch"
chmod -R a+rwX "$scratch/own"
chmod -R a+rX "$scratch/acceptance"

# pytest_in DIR MODE ARGS...: MODE is the mount, ro or rw (the agents'
# tests write scratch files next to themselves).
pytest_in() {
  local dir=$1 mode=$2; shift 2
  # The same limits as HCA's sandbox (crates/hca-sandbox).
  docker run --rm --init --user 1000:1000 --network none --read-only --tmpfs /tmp \
    --cap-drop ALL --security-opt no-new-privileges --pids-limit 256 \
    --memory 1g --memory-swap 1g --cpus 2 \
    -v "$dir:/w:$mode,Z" -w /w -e HOME=/tmp -e PYTHONPATH=/w -e PYTHONDONTWRITEBYTECODE=1 "$IMAGE" \
    timeout 300 python -m pytest -q -p no:cacheprovider "$@"
}

printf '\033[1m==> The agents'"'"' tests\033[0m\n'
own=0
if [[ -d $scratch/own/tests ]]; then
  pytest_in "$scratch/own" rw tests 2>&1 | tail -3 || own=${PIPESTATUS[0]}
else
  echo "(no tests/ folder)"
  own=1
fi

printf '\033[1m==> Acceptance tests (never shown to the agents)\033[0m\n'
acceptance=0
pytest_in "$scratch/acceptance" ro test_acceptance.py 2>&1 | tail -15 || acceptance=${PIPESTATUS[0]}

(( own == 0 )) || printf '\033[1m==> Note: the agents'"'"' own tests did not all pass\033[0m\n'
if (( demo_status == 0 && acceptance == 0 )); then
  printf '\033[1m==> Passed: the project completed and meets the spec\033[0m\n'
  exit 0
fi
printf '\033[1m==> Failed:%s%s\033[0m\n' \
  "$( (( demo_status != 0 )) && echo ' the project did not complete;' || true)" \
  "$( (( acceptance != 0 )) && echo ' acceptance tests failed' || true)"
exit 1
