# llm_server on Jetson Orin Nano

A self-contained bundle: server source, weights, and scripts. Built by
`tools/package_jetson.py` in the main repo. Default setup:
**Llama-3.2-3B-Instruct, INT4** as the model, with **Llama-3.2-1B-Instruct,
INT4** as its speculative-decoding draft.

```
models/llama-3.2-3b-int4/   weights/ (2.01 GB, INT4 g32), tokenizer.json, config.json
models/llama-3.2-1b-int4/   weights/ (0.77 GB, INT4 g32)   — the draft
models/llama-3.2-1b-fp16/   optional: the original 1B fp16 (2.47 GB)
server/       CMakeLists.txt, src/, kernels/   — serve_chunked only, no TensorRT
setup_jetson.sh     one-time: build tools, MAXN power mode, clocks, swap
build.sh            compile for sm_87  ->  build/serve_chunked
run.sh              start the server with 8 GB-sized settings
smoke_test.sh       stream one completion
install_service.sh  systemd unit: start at boot, restart on failure
server.env.example  settings for run.sh / the service
```

Build the bundle on a PC (needs the HF checkpoints; a GPU makes the INT4
export take ~1 min instead of many):

```bash
python tools/export_weights.py --model <Llama-3.2-3B-Instruct> --out w3 --int4
python tools/export_weights.py --model <Llama-3.2-1B-Instruct> --out w1 --int4
python tools/package_jetson.py --add llama-3.2-3b-int4 w3 <Llama-3.2-3B-Instruct> \
                               --add llama-3.2-1b-int4 w1 <Llama-3.2-1B-Instruct>
```

## Requirements

- Jetson Orin Nano 8 GB (Orin NX / AGX work too; all are sm_87)
- **JetPack 6.2+** (CUDA 12.6+) for the MAXN_SUPER power mode, which is
  worth ~50% more decode speed. Tested on **L4T R39.2 / CUDA 13.2** (Ubuntu 24.04).
- ~6 GB free disk

## Steps

```bash
# on your PC: copy the folder over (rsync resumes if interrupted)
rsync -avP jetson_deployment/ <user>@<jetson-ip>:~/llm_server/

# on the Jetson
cd ~/llm_server
chmod +x *.sh
sudo ./setup_jetson.sh --headless --zram 4   # once; reboot after if the power mode changed
./build.sh                                   # ~1-2 min
./run.sh                                     # serves on 0.0.0.0:8080
```

In a second terminal:

```bash
./smoke_test.sh "The capital of France is" 32
# or, from any machine on the network:
curl -N http://<jetson-ip>:8080/v1/completions \
     -H 'Content-Type: application/json' \
     -d '{"prompt": "Write a haiku about the ocean.", "max_tokens": 64}'
```

To run at boot: `sudo ./install_service.sh`, then
`journalctl -u llm-server -f` for logs and `sudo systemctl restart llm-server`
after editing `server.env`.

## Choosing the setup

| `server.env` / environment | model | best for |
|---|---|---|
| defaults | 3B INT4 + 1B INT4 draft, K=2 | 1–4 concurrent users (fastest per user) |
| `DRAFT_DIR=` | 3B INT4 alone | 8+ concurrent users (highest throughput) |
| `MODEL_DIR=models/llama-3.2-1b-fp16 DRAFT_DIR=` | 1B fp16 | maximum speed, lower quality |

The draft never changes the output: the 3B verifies every drafted token, so
the text is the 3B's own greedy output. It only changes speed — faster when the
GPU has spare time between tokens (few users), slower when it does not.

## Memory budget (8 GB shared CPU + GPU)

| | 3B + draft | 3B alone |
|---|---:|---:|
| weights (INT4) | 2.78 GB | 2.01 GB |
| KV pool (`KV_MB=1024`) | 1.02 GB | 1.02 GB |
| activations, CUDA context, cuBLAS | ~0.4 GB | ~0.4 GB |
| **server total** | **~4.2 GB** | **~3.4 GB** |

All of it is allocated at startup and does not grow under load. 1 GB of KV
holds ~7,000 tokens with the draft (3B: 112 KB/token, 1B: 32 KB/token) or
~9,000 without. Past that the server preempts the newest request and recomputes
it later (correct, just slower).

## Measured

Orin Nano 8 GB, MAXN_SUPER, default settings, 128-token completions:

| concurrent | 3B + draft | 3B alone |
|---:|---:|---:|
| 1  | 26.2 ms/token (38 tok/s) | 33.2 ms/token (30 tok/s) |
| 4  | 34.7 ms/token | 38.0 ms/token |
| 16 | 93.3 ms/token | 57.9 ms/token (255 tok/s total) |

Full results, the llama.cpp comparison, and quality (perplexity) numbers:
`benchmarks/JETSON_3B.md` in the main repo.

## Troubleshooting: the Jetson freezes or powers off

Almost always **out of memory**. CPU and GPU share the 7.3 GB, the server holds
~4 GB that can never be swapped, and a Jetson with **no swap** hard-freezes
(display dies first, then everything) instead of killing a process. Seen in
practice from:

- **two servers at once**: `./run.sh` while the systemd service already runs
  (or vice versa), or llm_server and llama.cpp together. `run.sh` refuses to
  start a second copy of itself, but cannot see other servers' plans.
- **server + a full desktop session**: logging in starts gnome-software,
  update-manager, etc.; add a browser or VS Code and memory is gone.
  `run.sh` refuses to start without `need + RESERVE_MB` (1000) free, but apps
  opened *after* the server starts can still exhaust memory.

Fixes, best first:
1. `sudo ./setup_jetson.sh --zram 4`: compressed swap, so desktop apps get
   squeezed instead of freezing the board. Do this regardless.
2. Run headless (`--headless`) if the Jetson is only a server.
3. Turn off the draft (`DRAFT_DIR=`, saves 0.8 GB) or lower `KV_MB`.

Check with `free -m` and `swapon --show`; `tegrastats` shows RAM live.
With the service installed, control the server with
`sudo systemctl stop|start llm-server`, not `./run.sh`.

## Notes

- **Prompts are raw text.** `/v1/completions` does not apply the Llama-3 chat
  template; wrap prompts yourself
  (`<|start_header_id|>user<|end_header_id|>\n\n...<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n`)
  for chat-style answers.
- **Greedy decoding only** in this server build.
- **Long prompts are slow to start.** The INT4 kernel is built for decoding
  (a few tokens per weight read); prefill of a 256-token prompt takes ~1.1 s
  vs ~0.3 s in llama.cpp. Known gap, see the benchmark notes.
- `build.sh` targets sm_87; `CUDA_ARCH=... ./build.sh` for anything else.
