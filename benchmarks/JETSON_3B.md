# Llama-3.2-3B on a Jetson Orin Nano 8 GB: llm_server INT4 vs llama.cpp Q4_K_M

Same board, same model (Llama-3.2-3B-Instruct, from the same Hugging Face
checkpoint), both 4-bit, both about 2.0 GB, same client, same requests. One
server on the board at a time.

**Summary**

- **1 user: 1.7x faster than llama.cpp.** 26.2 ms/token (38 tok/s) with the
  1B draft model, against 44.4 ms/token (22 tok/s). Without the draft: 1.34x.
- **4–8 users: 1.9–2.8x faster.** llama.cpp slows down sharply at these batch
  sizes (122 ms/token at 8 users, then 56 ms at 16); it was the same in every run.
- **16 users, short prompts: even.** 57.9 vs 56.2 ms/token, 255 vs 268 tok/s.
- **Long prompts: llama.cpp wins.** It reads a 256-token prompt 4x faster
  (first token in 269 ms vs 1,085 ms), and with 16 users sending 256-token
  prompts it delivers 183 tok/s to our 74. Our INT4 kernel is built for
  generating tokens, not for reading prompts. This is the main gap left
  (see "Known gap" below).
- **Quality: within 1%.** Wikitext-2 perplexity 11.32 (ours) vs 11.22
  (Q4_K_M); fp16 is 10.90.
- **Memory: ours is fixed.** 3.35 GB (4.08 GB with the draft), allocated at
  startup and flat under every load. llama.cpp with default settings grew
  from 3.6 GB to 6.3 GB over a sweep because of its RAM prompt cache, enough
  to freeze an 8 GB board with no swap; with `--cache-ram 0` it stays at 3.7 GB.

## Setup

| | |
|---|---|
| Board | Jetson Orin Nano 8 GB (Super), MAXN_SUPER, `jetson_clocks`; L4T R39.2, CUDA 13.2 |
| Board state | desktop session logged in, no swap |
| Client | `tools/bench_vs_vllm.py` on a Windows PC over the LAN; streaming `/v1/completions`, greedy (`temperature: 0`), 128 new tokens per request |
| Prompts | "short" = ~8-token prompts; "256" = 256-token prompts |
| llm_server | this repo, `deploy/jetson/run.sh` defaults: max batch 16, 1 GB KV pool, 256 tokens per step; draft K=2 |
| llama.cpp | commit 571d0d540 (2026-07-18), CUDA build for sm_87, `llama-server -ngl 99 -np 16 -c 8192 --cache-ram 0` (why `--cache-ram 0`: see Memory) |
| llama.cpp + draft | the same plus `--spec-type draft-simple -md Llama-3.2-1B-Instruct-Q4_K_M.gguf -ngld 99` (without `--spec-type` this build loads the draft but never uses it) |

TTFT includes ~100 ms of client overhead (Python `requests` on Windows, a new
connection per request), the same for both servers. Measured with curl on the
board itself, llm_server's TTFT for a short prompt is ~40 ms.

## Models

| | llm_server | llama.cpp |
|---|---|---|
| 3B format | INT4, group 32: 4-bit weights, one fp16 (scale, min) per 32 weights; all matrices 4-bit | Q4_K_M: 4-bit with 6-bit-coded scale/min per 32 weights in 256-weight blocks; some tensors at 6-bit (Q6_K) |
| Bits per weight | 5.0 | ~4.9 |
| 3B size | 2.01 GB | 2.02 GB |
| 1B draft | INT4 g32, 0.77 GB | Q4_K_M, 0.81 GB |

**Quality**, wikitext-2 test set, perplexity (lower is better). llama.cpp's
method (512-token chunks, scoring the second half of each), first 100
chunks. Both are measured on the RTX 5070 Ti; ours by loading the exported
INT4 files back into the HF model, so it checks the exact weights the server
runs:

| | perplexity | vs fp16 |
|---|---:|---:|
| fp16 (HF / llama.cpp F16) | 10.90 / 10.89 | — |
| llama.cpp Q4_K_M | 11.22 | +3.0% |
| **llm_server INT4 g32** | **11.32** | **+3.8%** |
| llm_server INT4 g128, plain min/max rounding (first version) | 12.29 | +12.7% |

The first version used one (scale, min) per 128 weights set from each group's
min and max; perplexity was 12.7% worse, too much. Finer groups (32) plus a
search for each group's (scale, min) (a grid of clipped ranges, each refit by
least squares) brought it to within 1% of Q4_K_M. Neither change touches the
kernel's speed much; g32 is 18% more bytes than g128.

With speculative decoding the text is unchanged: the 3B checks every drafted
token, so the output is the 3B's own greedy output (12/12 prompts identical
with and without the draft).

## Results

Generated with `python benchmarks/jetson_3b/make_table.py`; raw JSON in
[`jetson_3b/`](jetson_3b/).

#### Time per output token, p50 (ms, lower is better)

| concurrent | prompt | llm_server INT4 + 1B draft | llm_server INT4 | llama.cpp Q4_K_M | llama.cpp Q4_K_M + 1B draft |
|---:|---|---:|---:|---:|---:|
| 1 | short | **26.2** | 33.2 | 44.4 | 55.8 |
| 4 | short | **34.7** | 38.0 | 70.6 | 68.0 |
| 8 | short | 54.1 | **44.1** | 122.0 | 110.5 |
| 16 | short | 93.3 | 57.9 | **56.2** | 124.2 |
| 1 | 256 | **33.1** | 39.6 | 44.6 | 55.4 |
| 16 | 256 | 265.4 | 170.0 | **66.5** | 161.2 |

#### Throughput, all requests (tok/s, higher is better)

| concurrent | prompt | llm_server INT4 + 1B draft | llm_server INT4 | llama.cpp Q4_K_M | llama.cpp Q4_K_M + 1B draft |
|---:|---|---:|---:|---:|---:|
| 1 | short | **37** | 29 | 22 | 18 |
| 4 | short | **109** | 102 | 56 | 53 |
| 8 | short | 139 | **172** | 64 | 68 |
| 16 | short | 158 | 255 | **268** | 115 |
| 1 | 256 | **23** | 21 | 22 | 17 |
| 16 | 256 | 48 | 74 | **183** | 86 |

#### Time to first token, p50 (ms, lower is better)

| concurrent | prompt | llm_server INT4 + 1B draft | llm_server INT4 | llama.cpp Q4_K_M | llama.cpp Q4_K_M + 1B draft |
|---:|---|---:|---:|---:|---:|
| 1 | short | 188 | 156 | **90** | 129 |
| 4 | short | 273 | 216 | **193** | 583 |
| 8 | short | 491 | **373** | 388 | 807 |
| 16 | short | 914 | 653 | **483** | 1223 |
| 1 | 256 | 1453 | 1085 | **269** | 361 |
| 16 | 256 | 8054 | 5226 | 3133 | **2053** |

## Reading it

**Generating tokens is bandwidth-bound, and the INT4 kernel uses the bandwidth well.**
Each new token reads every weight once. The kernel
([`kernels/int4_gemm.cuh`](../kernels/int4_gemm.cuh)) stores weights in the
order the tensor cores consume them and unpacks them in registers, so a warp
reads 512 contiguous bytes and never stages weights through shared memory. On
the Orin at batch 1 it moves 68–81 GB/s on the 3B's matrices (the board's peak
is ~102 GB/s), 2.3–2.6x faster than fp16 cuBLAS on the same matrices.
(`tools/test_int4_gemm.cu`, checked against an fp64 reference.)

**Speculative decoding helps only when the GPU has spare time.** The 1B
drafts 2 tokens and the 3B checks them in one pass. With 1 user that is
1.27x (33.2 → 26.2 ms/token); with 4 users 1.10x; at 8 users and up the GPU
is already busy and the extra draft work makes it slower (0.82x at 8, 0.62x
at 16). So the draft is for low concurrency; `DRAFT_DIR=` turns it off.
llama.cpp's draft mode made it slower at every load: 44.4 → 55.8 ms/token
with 1 user, and 268 → 115 tok/s with 16, with 45–58% of drafted tokens
accepted (llama.cpp drafts 3 at a time by default).

**llama.cpp is slow at 4–8 users** (70.6 and 122 ms/token, then 56 ms at 16).
This held in all three runs. It may use a different matrix-multiply path for
small batches; I haven't investigated.

**Known gap: reading prompts.** A 256-token prompt is a 256-column matrix
multiply, which is compute-bound, not bandwidth-bound. Our INT4 kernel runs
it as four 64-column slices and unpacks the weights again for each, so on the
Orin's 8 SMs it is slower than fp16 cuBLAS at 48+ columns (0.6–0.8x).
llama.cpp switches strategy for large batches. The planned fix: for batches
above ~32 tokens, unpack each layer's weights to fp16 once and use cuBLAS.
That should bring prompt reading close to llama.cpp's.

## Memory

#### Memory, sampled every second over each server run (`jetson_3b/mem_*.csv`)

| server | process memory (start → peak) | lowest free memory on the board |
|---|---:|---:|
| llm_server INT4 (16 x 256) | 3,344 → 3,350 MB | 3,300 MB |
| llm_server INT4 + draft (16 x 256) | 4,071 → 4,077 MB | 2,557 MB |
| llama.cpp, `--cache-ram 0` (4 tests) | 3,646 → 3,708 MB | 3,123 MB |
| llama.cpp, defaults (16 x 256 only) | 3,558 → 5,160 MB | 1,537 MB |
| llama.cpp, defaults + `-ub 128` (4 tests) | 3,584 → 6,347 MB | 302 MB (killed) |
| llama.cpp + draft, `--cache-ram 0` (6 tests) | 4,791 → 4,865 MB | 2,065 MB |
| llama.cpp + draft, 4 slots, defaults (3 tests) | 4,135 → 5,080 MB | 1,971 MB |

llm_server allocates its KV pool and buffers at startup and never grows.

llama-server keeps a prompt cache in RAM with a default limit of **8192 MiB**
(`--cache-ram`), larger than the whole board. On a Jetson the CPU and GPU
share that memory and there is no swap by default, so as the cache fills,
the board runs out of memory. In these runs:
- The first sweep (defaults, 16 slots, draft loaded) froze the board; the
  kernel's OOM killer found llama-server at 6.1 GB.
- A later sweep was stopped by a watchdog at 302 MB free.
- With `--cache-ram 0`, the same sweep stayed at 3.7 GB, and the draft setup
  with 16 slots stayed at 4.9 GB.

The llama.cpp numbers above all use `--cache-ram 0`. On an 8 GB Jetson,
llama.cpp users should set it (or a small value) and enable zram swap.

## Reproducing

```bash
# PC: export, package, copy (deploy/jetson/README.md)
python tools/export_weights.py --model <Llama-3.2-3B-Instruct> --out w3 --int4
python tools/export_weights.py --model <Llama-3.2-1B-Instruct> --out w1 --int4
python tools/package_jetson.py --add llama-3.2-3b-int4 w3 <3B> --add llama-3.2-1b-int4 w1 <1B>

# Jetson: ./build.sh && ./run.sh            (DRAFT_DIR= ./run.sh for no draft)
# PC, per configuration:
python tools/bench_vs_vllm.py --url http://<jetson>:8080/v1/completions \
    --name llmserver_3b_int4_spec_c01_short --concurrency 1 --requests 8 \
    --max-tokens 128 --prompt-tokens 0 --out benchmarks/jetson_3b/<name>.json
```

Concurrency/requests per row: 1/8, 4/32, 8/48, 16/64; `--prompt-tokens 256`
for the long-prompt rows. llama.cpp GGUFs: `convert_hf_to_gguf.py --outtype f16`
on the same HF snapshot, then `llama-quantize ... Q4_K_M`.
Raw files: `llamacpp_3b_q4km_plain_*` are default settings (prompt cache on);
the table uses `llamacpp_3b_q4km_plain_cram0_*`. For the draft, the table uses
`llamacpp_3b_q4km_spec16_*` (16 slots, cache off); `llamacpp_3b_q4km_spec_*` is an
earlier 4-slot run.
