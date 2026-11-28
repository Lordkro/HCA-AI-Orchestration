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
# every acceptance test passes.
#
# Needs what examples/demo/run.sh needs. The tests run in the hca-sandbox
# image when it exists (no network), otherwise with the local python3 and
# pytest. Env: DEMO_CONFIG (default examples/demo/inventory/hca.toml), and
# the main demo's DEMO_TIMEOUT_MIN (default 60 here).
set -uo pipefail

cd "$(dirname "$0")/../../.."
HERE=examples/demo/inventory

DEMO_CONFIG=${DEMO_CONFIG:-$HERE/hca.toml} DEMO_TIMEOUT_MIN=${DEMO_TIMEOUT_MIN:-60} \
  examples/demo/run.sh "$(cat "$HERE/idea.txt")"
demo_status=$?

out=$(readlink -f examples/demo/output/latest)
files="$out/files"
if [[ ! -d $files/inventory ]]; then
  echo "error: the agents wrote no inventory package (see $out)" >&2
  exit 1
fi

# Score a copy, so the saved output stays as the agents left it.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -r "$files/." "$work/"
rm -rf "$work/.pytest_cache"
cp "$HERE/test_acceptance.py" "$work/"

pytest_in_work() {
  if docker image inspect hca-sandbox:latest >/dev/null 2>&1; then
    docker run --rm --network none -v "$work:/w:Z" -w /w -e PYTHONPATH=/w hca-sandbox:latest \
      timeout 300 python -m pytest -q -p no:cacheprovider "$@"
  else
    (cd "$work" && PYTHONPATH=. timeout 300 python3 -m pytest -q -p no:cacheprovider "$@")
  fi
}

printf '\033[1m==> The agents'"'"' tests\033[0m\n'
if [[ -d $work/tests ]]; then
  pytest_in_work tests 2>&1 | tail -3
else
  echo "(no tests/ folder)"
fi

printf '\033[1m==> Acceptance tests (never shown to the agents)\033[0m\n'
pytest_in_work test_acceptance.py 2>&1 | tail -15
acceptance=${PIPESTATUS[0]}

if (( demo_status == 0 && acceptance == 0 )); then
  printf '\033[1m==> Passed: the project completed and meets the spec\033[0m\n'
  exit 0
fi
printf '\033[1m==> Failed:%s%s\033[0m\n' \
  "$( (( demo_status != 0 )) && echo ' the project did not complete;' )" \
  "$( (( acceptance != 0 )) && echo ' acceptance tests failed' )"
exit 1
