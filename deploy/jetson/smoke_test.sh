#!/usr/bin/env bash
# Stream one completion from a running server.
#   ./smoke_test.sh ["prompt"] [max_tokens]     (HOST/PORT from env)
set -euo pipefail
HOST="${HOST:-127.0.0.1}"; PORT="${PORT:-8080}"
PROMPT="${1:-The key insight about transformers is}"
MAX="${2:-64}"
# JSON-escape the prompt with python so quotes/newlines are safe.
BODY=$(python3 -c 'import json,sys; print(json.dumps({"prompt": sys.argv[1], "max_tokens": int(sys.argv[2]), "stream": True}))' "$PROMPT" "$MAX")

start=$(date +%s.%N)
curl -sN "http://$HOST:$PORT/v1/completions" \
     -H 'Content-Type: application/json' -d "$BODY" \
| python3 -c '
import json, sys
n = 0
for line in sys.stdin:
    line = line.strip()
    if not line.startswith("data:"): continue
    p = line[5:].strip()
    if p == "[DONE]": break
    t = json.loads(p)["choices"][0].get("text", "")
    n += 1
    print(t, end="", flush=True)
print(f"\n\n[{n} chunks]", file=sys.stderr)
'
end=$(date +%s.%N)
python3 -c "print(f'wall time: {$end - $start:.2f} s')"
