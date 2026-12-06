# Jetson Orin Nano 8 GB: llm_server speed

> The current Jetson setup is **Llama-3.2-3B INT4 + 1B INT4 draft**; see
> [JETSON_3B.md](JETSON_3B.md) for its results and the llama.cpp comparison.
> This page is the earlier 1B fp16 deployment.

Llama-3.2-1B-Instruct, fp16, `lm_head` tied. Bundle from `tools/package_jetson.py`,
default `run.sh` settings: max batch 16, KV 512 MB, 256 tokens/step, chunk 256.
L4T R39.2, CUDA 13.2, **MAXN_SUPER**, desktop session logged in, no swap.

Client: `tools/bench_vs_vllm.py` on a Windows PC over the LAN, 128 new tokens
per request. Raw results in [`jetson/`](jetson/).

| prompt | concurrent | throughput | TTFT p50 | TTFT p95 | TPOT p50 | per stream |
|---|---:|---:|---:|---:|---:|---:|
| short (~8 tok) | 1  | 34.5 tok/s  | 133 ms* | 148 ms  | 28.2 ms | 35.5 tok/s |
| short | 4  | 129.6 tok/s | 152 ms* | 175 ms  | 29.8 ms | 33.5 tok/s |
| short | 8  | 244.4 tok/s | 169 ms* | 188 ms  | 31.6 ms | 31.7 tok/s |
| short | 16 | **434.5 tok/s** | 193 ms* | 219 ms  | 35.6 ms | 28.1 tok/s |
| 256 tok | 1  | 30.7 tok/s  | 292 ms* | 303 ms  | 30.3 ms | 33.1 tok/s |
| 256 tok | 16 | 220.2 tok/s | 682 ms  | 2,807 ms | 66.0 ms | 15.1 tok/s |

\* includes ~100 ms of client overhead (Python `requests` on Windows, new
connection per request). Measured **on the Jetson** with curl to localhost,
TTFT for a short prompt is **30 ms**, and 128 tokens take 3.695 s
(28.9 ms/token).

## Reading it

- **Single stream is bandwidth-bound, as predicted.** Each token reads all
  2.47 GB of weights; at MAXN_SUPER's ~102 GB/s that is a 24 ms floor, and
  28.2 ms is 86% of it.
- **Batching is nearly free up to 16.** 16 streams share each weight read, so
  per-token time rises only 26% (28.2 -> 35.6 ms) while throughput rises 12.6x.
- **Long prompts at high concurrency are the weak spot.** 16 x 256-token
  prompts arriving together = 4,096 prefill tokens through a 256-token/step
  budget, and every step that carries a prefill chunk is a compute-heavy step
  for every decoder in it: TPOT doubles to 66 ms and the last-admitted request
  waits 2.8 s for its first token. Orin has ~1/20 of a desktop GPU's compute,
  so prefill costs proportionally more here than on the 5070 Ti.
  Tuning knobs: `STEP_TOKENS` (smaller = smoother TPOT, slower TTFT) and
  `--max-admits-per-step` (staggers prefills).

## Board under load (c=16, short prompts; tegrastats)

| | idle | under load |
|---|---:|---:|
| GPU busy | 0% | 98% avg |
| board input power (VDD_IN) | 6–7 W | 17.7 W avg, 18.9 W peak |
| CPU+GPU rail | — | 6.8 W avg |
| GPU temperature | ~55 °C | 63 °C peak |
| RAM used (system total) | 4.55 GB | 4.55 GB (flat) |

Memory does not grow under load: KV pool, activations and logits are all
allocated at startup. Power and temperature are well inside limits; the earlier
crashes were memory exhaustion (see `deploy/jetson/README.md`, Troubleshooting).
