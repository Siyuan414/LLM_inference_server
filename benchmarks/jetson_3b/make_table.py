#!/usr/bin/env python3
"""Print the JETSON_3B.md result tables from the JSON files in this folder.
The best value in each row is bolded.

    python benchmarks/jetson_3b/make_table.py
"""
import csv
import json
from pathlib import Path

D = Path(__file__).resolve().parent
SERVERS = [
    ("llmserver_3b_int4_spec", "llm_server INT4 + 1B draft"),
    ("llmserver_3b_int4_plain", "llm_server INT4"),
    ("llamacpp_3b_q4km_plain_cram0", "llama.cpp Q4_K_M"),
    ("llamacpp_3b_q4km_spec16", "llama.cpp Q4_K_M + 1B draft"),
]
CFGS = [("c01_short", "1", "short"), ("c04_short", "4", "short"), ("c08_short", "8", "short"),
        ("c16_short", "16", "short"), ("c01_p256", "1", "256"), ("c16_p256", "16", "256")]
METRICS = [
    ("Time per output token, p50 (ms, lower is better)", "tpot_p50_ms", "{:.1f}", min),
    ("Throughput, all requests (tok/s, higher is better)", "throughput_tok_s", "{:.0f}", max),
    ("Time to first token, p50 (ms, lower is better)", "ttft_p50_ms", "{:.0f}", min),
]


def load(name):
    p = D / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def valid(r):
    return r is not None and not r.get("failed")


def main():
    for title, key, fmt, better in METRICS:
        print(f"\n#### {title}\n")
        print("| concurrent | prompt | " + " | ".join(s[1] for s in SERVERS) + " |")
        print("|---:|---|" + "---:|" * len(SERVERS))
        for cfg, c, p in CFGS:
            rs = [load(f"{s}_{cfg}") for s, _ in SERVERS]
            vals = [r[key] for r in rs if valid(r)]
            best = better(vals) if vals else None
            cells = []
            for r in rs:
                if r is None:
                    cells.append("n/a")
                elif r.get("failed"):
                    cells.append(f"{r['failed']}/{r['requests']} failed")
                else:
                    t = fmt.format(r[key])
                    cells.append(f"**{t}**" if r[key] == best else t)
            print(f"| {c} | {p} | " + " | ".join(cells) + " |")

    print("\n#### Memory, sampled every second over each server run (mem_*.csv)\n")
    print("| server | process memory (start -> peak) | lowest free memory on the board |")
    print("|---|---:|---:|")
    for f in sorted(D.glob("mem_*.csv")):
        rows = [r for r in csv.DictReader(f.open()) if r["server_rss_mb"] not in ("", "0")]
        if rows:
            rss = [int(r["server_rss_mb"]) for r in rows]
            lo = min(int(r["mem_avail_mb"]) for r in rows)
            print(f"| {f.stem[4:]} | {rss[0]} -> {max(rss)} MB | {lo} MB |")


if __name__ == "__main__":
    main()
