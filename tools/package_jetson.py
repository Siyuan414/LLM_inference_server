#!/usr/bin/env python3
"""package_jetson.py — assemble a ready-to-copy Jetson deployment folder.

    python tools/package_jetson.py [--out jetson_deployment]
        [--add NAME WEIGHTS_DIR HF_DIR] ...      # copy an exported model
        [--export NAME HF_DIR [--int4]] ...      # export, then copy

Layout of --out:
    README.md, *.sh, llm-server.service, server.env.example   (from deploy/jetson/)
    server/CMakeLists.txt, server/src/, server/kernels/       (serve_chunked only)
    models/<NAME>/weights/, models/<NAME>/tokenizer.json, models/<NAME>/config.json

run.sh's defaults expect models/llama-3.2-3b-int4 (target) and
models/llama-3.2-1b-int4 (speculative draft):

    python tools/export_weights.py --model <3B> --out w3 --int4
    python tools/export_weights.py --model <1B> --out w1 --int4
    python tools/package_jetson.py --add llama-3.2-3b-int4 w3 <3B> \\
                                   --add llama-3.2-1b-int4 w1 <1B>

Sources and scripts are re-copied on every run, so the bundle never drifts from
the repo. A model directory is only replaced when it is named with --add or
--export; others already in models/ are kept.

Every text file is written with LF line endings: a CRLF checkout on Windows
would otherwise ship scripts that die on the Jetson with "\\r: command not found".
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEPLOY = ROOT / "deploy" / "jetson"


def copy_text(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
    if src.suffix == ".sh":
        dst.chmod(0o755)          # kept by tar/rsync from Linux; README chmods too


def hf_file(hf: str, name: str) -> Path:
    p = Path(hf)
    if p.is_dir():
        return p / name
    from huggingface_hub import hf_hub_download   # hub id
    return Path(hf_hub_download(hf, name))


def install_model(mdir: Path, weights: Path, hf: str) -> None:
    shutil.rmtree(mdir, ignore_errors=True)
    shutil.copytree(weights, mdir / "weights")
    for name in ("tokenizer.json", "config.json"):
        shutil.copy2(hf_file(hf, name), mdir / name)


def describe(mdir: Path) -> str:
    w = mdir / "weights"
    if not ((w / "embed_tokens.bin").exists() or (w / "embed_tokens.q4.bin").exists()):
        return "MISSING weights"
    for f in ("tokenizer.json", "config.json"):
        if not (mdir / f).exists():
            return f"MISSING {f}"
    gb = sum(f.stat().st_size for f in w.glob("*.bin")) / 1e9
    fmt = "INT4 g32" if (w / "embed_tokens.q4.bin").exists() else "fp16"
    tied = "" if (w / "lm_head.bin").exists() or (w / "lm_head.q4.bin").exists() else ", tied lm_head"
    return f"{gb:.2f} GB {fmt}{tied}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "jetson_deployment"))
    ap.add_argument("--add", nargs=3, action="append", default=[],
                    metavar=("NAME", "WEIGHTS_DIR", "HF_DIR"),
                    help="copy export_weights.py output + tokenizer/config from HF_DIR")
    ap.add_argument("--export", nargs=2, action="append", default=[],
                    metavar=("NAME", "HF_DIR"), help="run export_weights.py, then add")
    ap.add_argument("--int4", action="store_true", help="--export as INT4")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # ── scripts + docs ──
    for f in sorted(DEPLOY.iterdir()):
        if f.name == "CMakeLists.txt":
            copy_text(f, out / "server" / "CMakeLists.txt")
        elif f.is_file():
            copy_text(f, out / f.name)

    # ── sources: replaced wholesale so deleted files don't linger ──
    for sub in ("src", "kernels"):
        shutil.rmtree(out / "server" / sub, ignore_errors=True)
    for f in sorted((ROOT / "src").iterdir()):
        if f.suffix in (".h", ".cuh") or f.name == "serve_chunked.cpp":
            copy_text(f, out / "server" / "src" / f.name)
    for f in sorted((ROOT / "kernels").glob("*.cuh")):
        copy_text(f, out / "server" / "kernels" / f.name)
    copy_text(ROOT / "tools" / "spec_server_check.py", out / "tools" / "spec_server_check.py")
    copy_text(ROOT / "tools" / "bench_vs_vllm.py", out / "tools" / "bench_vs_vllm.py")

    # ── models ──
    models = out / "models"
    models.mkdir(exist_ok=True)
    for name, hf in args.export:
        tmp = out / f".export_{name}"
        shutil.rmtree(tmp, ignore_errors=True)
        cmd = [sys.executable, str(ROOT / "tools" / "export_weights.py"),
               "--model", hf, "--out", str(tmp)] + (["--int4"] if args.int4 else [])
        subprocess.run(cmd, check=True)
        install_model(models / name, tmp, hf)
        shutil.rmtree(tmp)
    for name, weights, hf in args.add:
        install_model(models / name, Path(weights), hf)

    # ── report ──
    print(f"Bundle: {out}")
    print(f"  server sources: {len(list((out/'server'/'src').iterdir()))} src, "
          f"{len(list((out/'server'/'kernels').iterdir()))} kernels")
    ok = True
    for m in sorted(p for p in models.iterdir() if p.is_dir()):
        d = describe(m)
        ok &= not d.startswith("MISSING")
        print(f"  models/{m.name}: {d}")
    for need in ("llama-3.2-3b-int4", "llama-3.2-1b-int4"):
        if not (models / need).is_dir():
            print(f"  note: run.sh's default {'model' if '3b' in need else 'draft'} "
                  f"models/{need} is not in the bundle; set MODEL_DIR / DRAFT_DIR")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
