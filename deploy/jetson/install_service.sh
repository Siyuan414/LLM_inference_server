#!/usr/bin/env bash
# Install a systemd unit so the server starts at boot.
#   sudo ./install_service.sh            (runs as the user who invoked sudo)
# Settings: edit server.env in this folder (PORT=, KV_MB=, ...), then
#   sudo systemctl restart llm-server
# Logs: journalctl -u llm-server -f
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "run with sudo"; exit 1; }
DIR="$(cd "$(dirname "$0")" && pwd)"
RUN_USER="${SUDO_USER:-$(logname)}"

[[ -x $DIR/build/serve_chunked ]] || { echo "build first: ./build.sh"; exit 1; }
[[ -f $DIR/server.env ]] || cp "$DIR/server.env.example" "$DIR/server.env"
chown "$RUN_USER" "$DIR/server.env"

sed -e "s|@DIR@|$DIR|g" -e "s|@USER@|$RUN_USER|g" \
    "$DIR/llm-server.service" > /etc/systemd/system/llm-server.service
systemctl daemon-reload
systemctl enable --now llm-server
sleep 2
systemctl --no-pager status llm-server | head -15
echo
echo "Logs: journalctl -u llm-server -f"
