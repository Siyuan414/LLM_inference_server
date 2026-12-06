#!/usr/bin/env bash
# Start the server with settings sized for an 8 GB Orin Nano.
#
# Default: Llama-3.2-3B-Instruct INT4 as the target, Llama-3.2-1B-Instruct INT4
# as the speculative draft (K=2). Override from the environment or server.env:
#   DRAFT_DIR= ./run.sh                                  3B INT4, no speculation
#   MODEL_DIR=models/llama-3.2-1b-fp16 DRAFT_DIR= ./run.sh   the original 1B fp16
#   SPEC_K=3 ./run.sh                                    draft 3 tokens per step
#   PORT=9000 KV_MB=768 ./run.sh
# Extra arguments are passed through to serve_chunked:
#   ./run.sh --max-admits-per-step 2
set -euo pipefail
cd "$(dirname "$0")"

# server.env (if present) fills in anything not already set in the environment:
# precedence is  environment > server.env > the defaults below. A variable set
# to empty in the environment (DRAFT_DIR=) counts as set.
if [[ -f server.env ]]; then
  while IFS='=' read -r key val; do
    [[ $key =~ ^[A-Z_][A-Z0-9_]*$ ]] || continue      # skip comments/blanks
    [[ -z "${!key+x}" ]] && export "$key=$val"
  done < server.env
fi

BIN=build/serve_chunked
MODEL_DIR="${MODEL_DIR-models/llama-3.2-3b-int4}"
DRAFT_DIR="${DRAFT_DIR-models/llama-3.2-1b-int4}"     # empty = no speculative decoding
SPEC_K="${SPEC_K:-2}"                                  # draft tokens per step

has_weights() { [[ -f $1/weights/embed_tokens.bin || -f $1/weights/embed_tokens.q4.bin ]]; }
[[ -x $BIN ]] || { echo "$BIN missing — run ./build.sh first"; exit 1; }
has_weights "$MODEL_DIR" || { echo "no weights in $MODEL_DIR/weights"; exit 1; }
if [[ -n $DRAFT_DIR && $SPEC_K != 0 ]]; then
  has_weights "$DRAFT_DIR" || { echo "no draft weights in $DRAFT_DIR/weights"; exit 1; }
  SPEC_ARGS=(--draft "$DRAFT_DIR/weights" --draft-config "$DRAFT_DIR/config.json" --spec-k "$SPEC_K")
else
  DRAFT_DIR=""; SPEC_ARGS=()
fi

PORT="${PORT:-8080}"
MAX_BATCH="${MAX_BATCH:-16}"          # concurrent sequences
KV_MB="${KV_MB:-1024}"                # 3B+1B draft: 147 KB/token -> ~7k tokens
MAX_SEQ="${MAX_SEQ:-2048}"            # prompt + output per request
STEP_TOKENS="${STEP_TOKENS:-256}"     # tokens per forward pass (prefill budget)
MAX_CHUNK="${MAX_CHUNK:-256}"         # largest prefill chunk of one prompt
MODEL_NAME="${MODEL_NAME:-$(basename "$MODEL_DIR")}"
RESERVE_MB="${RESERVE_MB:-1000}"      # memory to leave for the OS / desktop

# ── One server at a time ─────────────────────────────────────────────────────
# A second copy loads all weights BEFORE it finds the port taken; on an 8 GB
# Jetson with no swap, two copies + the desktop hard-freeze the board. The lock
# fd is inherited by serve_chunked (exec below), so it is held exactly as long
# as the server lives — including when systemd started it.
LOCK="/tmp/llm_server.$(id -u).lock"
exec 9>"$LOCK"
if ! flock -n 9 || pgrep -x serve_chunked >/dev/null; then   # pgrep: copies started without the lock
  echo "llm_server is already running (pid $(pgrep -x serve_chunked | head -1))."
  echo "Stop it first:  sudo systemctl stop llm-server   (or: pkill -f build/serve_chunked)"
  exit 1
fi

# ── Enough memory? ───────────────────────────────────────────────────────────
# CPU and GPU share RAM, and GPU allocations cannot swap: if the server takes
# the last of it, the board freezes rather than OOM-killing anything. Measured
# on Orin Nano: process = weights + KV pool + ~350 MB (CUDA context, cuBLAS,
# activations).
if [[ "${SKIP_MEM_CHECK:-0}" != 1 ]]; then
  W_BYTES=$(du -cb "$MODEL_DIR"/weights/*.bin ${DRAFT_DIR:+"$DRAFT_DIR"/weights/*.bin} | tail -1 | cut -f1)
  NEED_MB=$(( W_BYTES / 1000000 + KV_MB + 400 ))
  AVAIL_MB=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1024 ))
  if (( AVAIL_MB < NEED_MB + RESERVE_MB )); then
    echo "Not enough free memory: server needs ~${NEED_MB} MB + ${RESERVE_MB} MB reserve,"
    echo "only ${AVAIL_MB} MB available. Close apps (browser, VS Code, llama-cli),"
    echo "lower KV_MB, or add swap: sudo ./setup_jetson.sh --zram 4"
    echo "(override: SKIP_MEM_CHECK=1 ./run.sh)"
    exit 1
  fi
  echo "Memory: need ~${NEED_MB} MB, ${AVAIL_MB} MB available"
fi
echo "Model:  $MODEL_DIR${DRAFT_DIR:+  + draft $DRAFT_DIR (K=$SPEC_K)}"

exec "$BIN" \
  --weights   "$MODEL_DIR/weights" \
  --tokenizer "$MODEL_DIR/tokenizer.json" \
  --config    "$MODEL_DIR/config.json" \
  --model-name "$MODEL_NAME" \
  --port "$PORT" \
  --max-batch "$MAX_BATCH" \
  --kv-budget-mb "$KV_MB" \
  --max-seq "$MAX_SEQ" \
  --max-batched-tokens "$STEP_TOKENS" \
  --max-chunk "$MAX_CHUNK" \
  "${SPEC_ARGS[@]}" \
  "$@"
