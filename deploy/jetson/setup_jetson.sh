#!/usr/bin/env bash
# One-time Jetson setup: build tools, max power mode, clocks.
#   sudo ./setup_jetson.sh [--headless] [--zram 4] [--swap 4]
#     --headless   boot to console (frees ~1 GB of the shared 8 GB)
#     --zram N     N GB of compressed-RAM swap, enabled at every boot. The
#                  recommended safety net: with NO swap, an 8 GB Jetson that
#                  runs out of memory hard-freezes instead of killing a process.
#                  Desktop apps get compressed; the model's GPU memory never swaps.
#     --swap N     an N GB swapfile on disk (slower than zram; same caveat)
set -euo pipefail

if [[ $EUID -ne 0 ]]; then echo "run with sudo"; exit 1; fi

HEADLESS=0; SWAP_GB=0; ZRAM_GB=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --headless) HEADLESS=1; shift ;;
    --swap)     SWAP_GB="$2"; shift 2 ;;
    --zram)     ZRAM_GB="$2"; shift 2 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done

echo "== Platform"
if [[ -f /etc/nv_tegra_release ]]; then head -1 /etc/nv_tegra_release
else echo "WARNING: /etc/nv_tegra_release missing — is this a Jetson?"; fi
[[ "$(uname -m)" == "aarch64" ]] || echo "WARNING: not aarch64"

echo "== CUDA"
if [[ -x /usr/local/cuda/bin/nvcc ]]; then /usr/local/cuda/bin/nvcc --version | tail -1
else
  echo "nvcc not found at /usr/local/cuda/bin — install JetPack's CUDA:"
  echo "  sudo apt-get install -y nvidia-jetpack   (or cuda-toolkit-12-6)"
  exit 1
fi

echo "== Build tools"
apt-get update -qq
apt-get install -y -qq cmake build-essential curl python3 >/dev/null
cmake --version | head -1

echo "== Power mode"
# MAXN_SUPER (JetPack 6.2+) raises memory bandwidth ~68 -> ~102 GB/s, which is
# what decode speed scales with. Pick it by name; mode ids differ per module.
CONF=/etc/nvpmodel.conf
MODE_ID=""
if [[ -f $CONF ]]; then
  MODE_ID=$(grep -oP 'POWER_MODEL ID=\K[0-9]+(?= NAME=MAXN_SUPER)' $CONF | head -1 || true)
  [[ -z "$MODE_ID" ]] && MODE_ID=$(grep -oP 'POWER_MODEL ID=\K[0-9]+(?= NAME=MAXN)' $CONF | head -1 || true)
fi
if [[ -n "$MODE_ID" ]]; then
  nvpmodel -m "$MODE_ID" || true
  echo "nvpmodel mode $MODE_ID (a reboot may be required for it to take effect)"
else
  echo "No MAXN mode found in $CONF — leaving power mode as is. Check: nvpmodel -q"
  echo "(MAXN_SUPER needs JetPack 6.2+; flash it for ~50% more decode speed.)"
fi
nvpmodel -q || true

echo "== Clocks"
jetson_clocks || true    # not persistent; the systemd unit re-applies it at start

if [[ $HEADLESS -eq 1 ]]; then
  echo "== Headless"
  systemctl set-default multi-user.target
  echo "Desktop disabled from next boot (undo: systemctl set-default graphical.target)"
fi

if [[ "$ZRAM_GB" -gt 0 ]]; then
  echo "== zram swap ${ZRAM_GB} GB"
  cat > /etc/systemd/system/llm-zram.service <<EOF
[Unit]
Description=Compressed RAM swap (${ZRAM_GB} GB) for llm_server
Before=llm-server.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/sh -c 'modprobe zram num_devices=1 && echo lz4 > /sys/block/zram0/comp_algorithm 2>/dev/null; echo ${ZRAM_GB}G > /sys/block/zram0/disksize && mkswap /dev/zram0 && swapon -p 100 /dev/zram0'
ExecStop=/bin/sh -c 'swapoff /dev/zram0; echo 1 > /sys/block/zram0/reset'

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable --now llm-zram.service
  swapon --show
fi

if [[ "$SWAP_GB" -gt 0 ]]; then
  echo "== Swap ${SWAP_GB} GB"
  if [[ ! -f /swapfile ]]; then
    fallocate -l "${SWAP_GB}G" /swapfile
    chmod 600 /swapfile
    mkswap /swapfile
    swapon /swapfile
    grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
  else
    echo "/swapfile already exists, skipping"
  fi
fi

echo
echo "Done. Next: ./build.sh && ./run.sh"
