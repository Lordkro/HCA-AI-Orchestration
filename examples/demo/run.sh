#!/usr/bin/env bash
# End-to-end demo: start HCA, submit an idea, follow it until the project
# ends, then save what the agents built.
#
#   examples/demo/run.sh                      # the default idea
#   examples/demo/run.sh "a CLI that ..."     # your own idea
#
# Needs: cargo, curl, jq, Ollama with the models in examples/demo/hca.toml,
# and Docker with the hca-sandbox image (without it, agents can't run tests).
# Env: DEMO_CONFIG (default examples/demo/hca.toml), DEMO_TIMEOUT_MIN (default 90), HCA_DEMO_PORT (default 8090),
# DEMO_RUN_ID (the output folder name; default the start time).
set -euo pipefail

cd "$(dirname "$0")/../.."
DEMO_DIR=examples/demo
CONFIG=${DEMO_CONFIG:-$DEMO_DIR/hca.toml}
IDEA=${1:-"A small Python module, wordfreq.py, with a function top_words(text, n) that returns the n most common words in a text (case-insensitive, punctuation ignored) as (word, count) pairs, plus pytest tests for it."}
PORT=${HCA_DEMO_PORT:-8090}
TIMEOUT_MIN=${DEMO_TIMEOUT_MIN:-90}
BASE="http://127.0.0.1:$PORT"
RUN_ID=${DEMO_RUN_ID:-$(date +%Y%m%d-%H%M%S)}
DATA="$DEMO_DIR/data/$RUN_ID"
OUT="$DEMO_DIR/output/$RUN_ID"

say() { printf '\033[1m==> %s\033[0m\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

[[ -d "$HOME/.cargo/bin" ]] && PATH="$PATH:$HOME/.cargo/bin"
for tool in cargo curl jq; do
  command -v "$tool" >/dev/null || die "$tool is required"
done

OLLAMA_URL=$(sed -n 's/^[[:space:]]*base_url[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$CONFIG" | head -1)
TAGS=$(curl -sf --max-time 10 "$OLLAMA_URL/api/tags") || die "Ollama isn't reachable at $OLLAMA_URL"
while read -r model; do
  jq -e --arg m "$model" '.models | any(.name == $m)' <<<"$TAGS" >/dev/null \
    || die "Ollama doesn't have $model; run: ollama pull $model"
done < <(sed -n 's/^[[:space:]]*model[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$CONFIG" | sort -u)
if ! docker image inspect hca-sandbox:latest >/dev/null 2>&1; then
  echo "note: no hca-sandbox image, so agents can't run tests. Build it with:"
  echo "  docker build -t hca-sandbox -f docker/sandbox.Dockerfile docker"
fi

say "Building HCA"
cargo build --release --locked -p hca

# The sandbox runs agent commands as UID 1000. When that isn't you, let
# HCA make the workspaces writable for it (mode 777 instead of 755).
if [[ $(id -u) != 1000 ]] && grep -q '^[[:space:]]*user[[:space:]]*=[[:space:]]*"1000:1000"' "$CONFIG"; then
  echo "note: you aren't UID 1000, the sandbox's user, so the demo's files are made world-writable"
  umask 000
fi
mkdir -p "$DATA" "$OUT/files"
ln -sfn "$RUN_ID" "$DEMO_DIR/output/latest"
export RUST_LOG=${RUST_LOG:-info,sqlx=warn,hca_agents=debug}
export HCA_CONFIG="$CONFIG" HCA_DATA_DIR="$DATA" HCA_BIND="127.0.0.1:$PORT"
HCA_TOKEN=$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')
(( ${#HCA_TOKEN} == 48 )) || die "couldn't make an access token"
export HCA_TOKEN

say "Starting HCA on $BASE (log: $OUT/hca.log)"
# HCA's startup message holds the access token; keep it out of the log file.
./target/release/hca serve > >(sed -u '/token=/d' >"$OUT/hca.log") 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT

api() { curl -sf --max-time 60 -H "Authorization: Bearer $HCA_TOKEN" -H 'Content-Type: application/json' "$@"; }

for _ in $(seq 60); do
  api --max-time 5 "$BASE/api/health" >/dev/null 2>&1 && break
  kill -0 $SERVER 2>/dev/null || { tail -20 "$OUT/hca.log"; die "HCA exited during startup"; }
  sleep 1
done
api "$BASE/api/health" | jq -c '{version, sandbox}'

say "Submitting the idea"
echo "$IDEA"
PROJECT=$(api -X POST "$BASE/api/projects/" \
  -d "$(jq -n --arg idea "$IDEA" '{name: "Demo", idea: $idea}')" | jq -r .project_id)
echo "project $PROJECT (dashboard: $BASE/#token=$HCA_TOKEN)"

say "Following the project (up to $TIMEOUT_MIN min)"
START=$(date +%s)
LAST=""
STATUS=active
while :; do
  DETAIL=$(api "$BASE/api/projects/$PROJECT")
  STATUS=$(jq -r .project.status <<<"$DETAIL")
  LINE=$(api "$BASE/api/tasks/$PROJECT" | jq -r --arg s "$STATUS" \
    '"[\($s)] " + (if length == 0 then "planning" else map("\(.role // "?"):\(.state)") | join("  ") end)')
  TOKENS=$(jq -r .project.tokens_used <<<"$DETAIL")
  if [[ "$LINE" != "$LAST" ]]; then
    printf '%6ss  %s  (%s tokens)\n' "$(( $(date +%s) - START ))" "$LINE" "$TOKENS"
    LAST=$LINE
  fi
  case $STATUS in completed|failed|cancelled) break ;; esac
  (( $(date +%s) - START > TIMEOUT_MIN * 60 )) && { echo "timed out; cancelling"; api -X POST "$BASE/api/projects/$PROJECT/cancel" >/dev/null || true; STATUS=timed_out; break; }
  kill -0 $SERVER 2>/dev/null || die "HCA exited; see $OUT/hca.log"
  sleep 5
done

say "Result: $STATUS after $(( $(date +%s) - START ))s"
api "$BASE/api/projects/$PROJECT" | jq '{status: .project.status, failure: .project.failure, tokens_used: .project.tokens_used, progress: .progress.by_state}'
api "$BASE/api/tasks/$PROJECT" | jq -r '.[] | "- [\(.state)] \(.role): \(.title) (revisions \(.iteration), retries \(.retries))" + (if .feedback then "\n    feedback: \(.feedback | .[0:300])" else "" end)'

api "$BASE/api/tasks/$PROJECT" >"$OUT/tasks.json"
api "$BASE/api/projects/$PROJECT/messages" >"$OUT/activity.json" || true
api "$BASE/api/projects/$PROJECT/artifacts" >"$OUT/artifacts.json"
jq -r '.[].filename' "$OUT/artifacts.json" | while read -r file; do
  mkdir -p "$OUT/files/$(dirname "$file")"
  jq -j --arg f "$file" '.[] | select(.filename == $f) | .content' "$OUT/artifacts.json" >"$OUT/files/$file"
done
say "Files the agents wrote ($OUT/files):"
(cd "$OUT/files" && find . -type f | sort | sed 's|^\./|  |')

STALLS=$(grep -c "without calling a tool" "$OUT/hca.log" || true)
if (( STALLS > 0 )); then
  say "Agents ended $STALLS turns without calling a tool (details in $OUT/hca.log):"
  grep "without calling a tool" "$OUT/hca.log" | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-400 | tail -5
fi

[[ $STATUS == completed ]]
