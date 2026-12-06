"""
export_weights.py — dump a LLaMA checkpoint to raw fp16 binaries (S2.7).

The custom decode path needs plain weight matrices, not an ONNX graph. This
writes one .bin per tensor plus a manifest, so C++ can `fread` them with no
parsing.

  weights/
    manifest.json              shapes, dtypes, file names, model dims
    embed_tokens.bin           [vocab, hidden]
    model.norm.bin             [hidden]
    lm_head.bin                [hidden, vocab]   ← TRANSPOSED, see below
                               (UNTIED models only, or --untied-lm-head:
                               a tied model's runtime reads embed_tokens.bin
                               as the head, saving vocab*hidden*2 bytes)
    layer00.input_layernorm.bin        [hidden]
    layer00.q_proj.bin                 [hidden, n_heads*head_dim]     transposed
    layer00.k_proj.bin                 [hidden, n_kv_heads*head_dim]  transposed
    layer00.v_proj.bin                 [hidden, n_kv_heads*head_dim]  transposed
    layer00.o_proj.bin                 [n_heads*head_dim, hidden]     transposed
    layer00.post_attention_layernorm.bin [hidden]
    layer00.gate_proj.bin              [hidden, intermediate]  transposed
    layer00.up_proj.bin                [hidden, intermediate]  transposed
    layer00.down_proj.bin              [intermediate, hidden]  transposed
    ... layer01 ... layer15

── Why the projections are transposed ───────────────────────────────────────
PyTorch stores nn.Linear weight as [out_features, in_features] and computes
y = x @ W.T. cuBLAS is column-major, so a row-major [in, out] matrix is read
directly as a column-major [out, in] one — which is exactly the operand
cublasHgemm wants for y[out] = W[out,in] @ x[in], with no transpose flag and no
runtime copy. Doing the transpose here, once, keeps the hot path free of it.

Run from llm_server/:
    python tools/export_weights.py --model <hf_model_dir> [--out weights]
                                   [--untied-lm-head] [--int4]

── --int4 (S6) ───────────────────────────────────────────────────────────────
Every matrix (projections, embed_tokens, an untied lm_head) is written as
asymmetric INT4, group 32 along `in`, NOT transposed:
    <name>.q4.bin    uint32 [out*in/8]       8 nibbles per word, MMA-tiled
    <name>.q4sm.bin  half   [out, in/32, 2]  (scale, min):  w = q*scale + min
(scale, min) per group come from a small search, not plain min/max: a grid of
clipped ranges, each refit by least squares to its own rounding, keeping the
lowest squared error. On Llama-3.2-3B (wikitext-2, ctx 512) that is PPL 11.35
vs 12.29 for min/max round-to-nearest at group 128 (fp16: 10.90). It runs on
the GPU when there is one (~1 min for 3B), else on the CPU (slow).
Norms stay fp16. The word order is the mma.sync m16n8k16 A-fragment layout
documented in kernels/int4_gemm.cuh (w4::locate is the reference formula), so a
thread loads exactly the 8 weights its tensor-core fragment needs. Use a fresh
--out directory.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def save(t: torch.Tensor, path: Path, transpose: bool) -> list:
    """Write fp16 row-major. Returns the on-disk shape."""
    a = t.detach().to(torch.float16).cpu()
    if transpose:
        a = a.t().contiguous()          # [out, in] -> [in, out]
    arr = a.numpy()
    arr.tofile(path)
    return list(arr.shape)


def pack_mma_tiled(q: torch.Tensor) -> np.ndarray:
    """q [out, in] ints in 0..15 -> uint32 words in w4::locate order.

    Element (r, k) decomposes as
        r = mtile*16 + rowhalf*8 + g
        k = kq*64 + kr*16 + khalf*8 + t*2 + e
    and lives in word ((mtile*KQ + kq)*32 + 4g + t)*4 + kr at nibble slot
    rowhalf + 2*khalf + 4*e. Reshape to those axes, permute to word order with
    the slot axes last as (e, khalf, rowhalf), then pack the 8 slots."""
    o, i = q.shape
    M, KQ = o // 16, i // 64
    x = q.to(torch.int64).reshape(M, 2, 8, KQ, 4, 2, 4, 2)
    #                 axes:      0  1  2   3  4  5  6  7
    #                            M rh  g  KQ kr kh  t  e
    x = x.permute(0, 3, 2, 6, 4, 7, 5, 1).reshape(-1, 8)   # [words, slot]
    shifts = torch.arange(0, 32, 4, dtype=torch.int64)
    return (x << shifts).sum(-1).numpy().astype("<u4")


GROUP = 32          # must match kInt4Group (src/weights.h) / w4::kGroup
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def quantize_groups(g: torch.Tensor, steps: int = 8, refit: int = 2):
    """g [..., GROUP] fp32 -> (q, scale16, min16) minimizing squared error.

    Candidates: [min, max] shrunk from each end by 0..15% of the range (a
    steps x steps grid); for each, assign q, then refit (scale, min) to that
    assignment by least squares `refit` times. Scale and min are rounded to
    fp16 BEFORE scoring, so the winner is the best stored pair, not the best
    fp32 one. steps=1 (no shrink, no refit beyond) ~ plain min/max RTN."""
    mn0, mx0 = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    rng = mx0 - mn0
    best_err = torch.full_like(mn0, float("inf"))
    best_s, best_m = torch.ones_like(mn0), mn0.clone()
    fr = torch.linspace(0, 0.15, steps).tolist() if steps > 1 else [0.0]
    for a in fr:
        for b in fr:
            m = mn0 + a * rng
            s = ((rng * (1 - a - b)) / 15).clamp_min(1e-8)
            for _ in range(refit):
                q = torch.round((g - m) / s).clamp_(0, 15)
                qm, gm = q.mean(-1, keepdim=True), g.mean(-1, keepdim=True)
                var = (q - qm).pow(2).sum(-1, keepdim=True)
                cov = ((q - qm) * (g - gm)).sum(-1, keepdim=True)
                s = torch.where(var > 0, cov / var.clamp_min(1e-12), s).clamp_min(1e-8)
                m = gm - s * qm
            s16 = s.half().float()
            s16 = torch.where(s16 == 0, torch.full_like(s16, 6e-8), s16)
            m16 = m.half().float()
            q = torch.round((g - m16) / s16).clamp_(0, 15)
            err = (q * s16 + m16 - g).pow(2).sum(-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s16, best_s)
            best_m = torch.where(better, m16, best_m)
    q = torch.round((g - best_m) / best_s).clamp_(0, 15)
    return q, best_s[..., 0].half(), best_m[..., 0].half()


def save_int4(t: torch.Tensor, out_dir: Path, name: str) -> tuple:
    """Quantize W [out, in] to int4 g32 and write <name>.q4.bin / .q4sm.bin.
    Returns (shape, relative RMS error of the reconstruction)."""
    w = t.detach().to(torch.float32)
    o, i = w.shape
    assert i % 64 == 0 and o % 16 == 0, f"{name}: {tuple(w.shape)} not int4-tileable"
    qs, ss, ms = [], [], []
    num = den = 0.0
    for r0 in range(0, o, 8192):                  # bounded memory for embed_tokens
        g = w[r0:r0 + 8192].to(DEVICE).reshape(-1, i // GROUP, GROUP)
        q, s16, m16 = quantize_groups(g)
        num += (q * s16.float()[..., None] + m16.float()[..., None] - g).pow(2).sum().item()
        den += g.pow(2).sum().item()
        qs.append(q.reshape(-1, i).to(torch.uint8).cpu())
        ss.append(s16.cpu()); ms.append(m16.cpu())
    q, s16, m16 = torch.cat(qs), torch.cat(ss), torch.cat(ms)

    pack_mma_tiled(q).tofile(out_dir / f"{name}.q4.bin")
    torch.stack([s16, m16], -1).numpy().astype("<f2").tofile(
        out_dir / f"{name}.q4sm.bin")                                # [o, i/32, 2]
    return [o, i], (num / den) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model dir or hub id")
    ap.add_argument("--out", default="weights")
    ap.add_argument("--untied-lm-head", action="store_true",
                    help="write lm_head.bin even when the model ties it to the "
                         "embedding table (the pre-S6 layout; +525 MB for 1B)")
    ap.add_argument("--int4", action="store_true",
                    help="INT4 g32 weights (5.0 bits/weight) instead of fp16")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(args.model)
    print(f"Loading {args.model} ...")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16)
    sd = model.state_dict()

    head_dim = getattr(cfg, "head_dim", None) or \
               cfg.hidden_size // cfg.num_attention_heads

    # rope_theta moved into a `rope_parameters` dict in newer transformers, so
    # getattr(cfg, "rope_theta") silently returns the default — which wrote
    # 10000.0 into every manifest while the real value is 500000.0. Harmless so
    # far only because model_config.h reads config.json instead of the manifest.
    cfgd = cfg.to_dict()
    rope_theta = cfgd.get("rope_theta")
    if rope_theta is None:
        rope_theta = (cfgd.get("rope_parameters") or {}).get("rope_theta", 10000.0)

    # LLaMA-3.1/3.2 apply frequency-dependent RoPE scaling on top of rope_theta.
    # The kernel implements plain RoPE, which is why this is recorded but not
    # consumed — see the note in benchmarks/ about where that approximation
    # starts to matter.
    rope_scaling = cfgd.get("rope_scaling") or cfgd.get("rope_parameters")

    manifest = {
        "num_layers":       cfg.num_hidden_layers,
        "hidden_size":      cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim":         head_dim,
        "vocab_size":       cfg.vocab_size,
        "rms_norm_eps":     cfg.rms_norm_eps,
        "rope_theta":       rope_theta,
        "rope_scaling":     rope_scaling,
        "max_position_embeddings": cfg.max_position_embeddings,
        "tensors": {},
        "quant": f"int4_g{GROUP}_asym" if args.int4 else "fp16",
    }
    errs = []

    def emit(name, tensor, transpose):
        fn = f"{name}.bin"
        shape = save(tensor, out / fn, transpose)
        manifest["tensors"][name] = {"file": fn, "shape": shape,
                                     "transposed": transpose}
        print(f"  {name:44s} {str(shape):>20s}")

    def emit_mat(name, tensor, transpose):
        """A matrix: fp16 (transposed as requested) or int4 [out, in]."""
        if not args.int4:
            return emit(name, tensor, transpose)
        shape, err = save_int4(tensor, out, name)
        errs.append(err)
        manifest["tensors"][name] = {"file": f"{name}.q4.bin", "shape": shape,
                                     "format": f"int4_g{GROUP}_asym"}
        print(f"  {name:44s} {str(shape):>20s}  int4  rel.err {err:.4f}")

    if args.int4 and any(out.glob("layer00.q_proj.bin")):
        print(f"WARNING: {out} already holds an fp16 export; use a fresh --out")

    print("\nGlobal:")
    emit_mat("embed_tokens", sd["model.embed_tokens.weight"], False)
    emit("model.norm",   sd["model.norm.weight"], False)
    # LLaMA-3.2-1B ties lm_head to the embedding table. If tied, skip the file:
    # weights.h falls back to embed_tokens and reads it with a transpose flag.
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    for stale in (out / "lm_head.bin", out / "lm_head.q4.bin"):
        if tied and not args.untied_lm_head and stale.exists():
            stale.unlink()       # a leftover would silently be loaded instead
    if tied and not args.untied_lm_head:
        print(f"  {'lm_head':44s} {'tied -> embed_tokens':>20s}")
        manifest["lm_head_tied"] = True
    else:
        lm = sd.get("lm_head.weight", sd["model.embed_tokens.weight"])
        emit_mat("lm_head", lm, True)  # fp16 -> [hidden, vocab]; int4 [vocab, hidden]
        manifest["lm_head_tied"] = False

    print("\nLayers:")
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        tag = f"layer{i:02d}"
        emit(f"{tag}.input_layernorm", sd[p + "input_layernorm.weight"], False)
        emit_mat(f"{tag}.q_proj", sd[p + "self_attn.q_proj.weight"], True)
        emit_mat(f"{tag}.k_proj", sd[p + "self_attn.k_proj.weight"], True)
        emit_mat(f"{tag}.v_proj", sd[p + "self_attn.v_proj.weight"], True)
        emit_mat(f"{tag}.o_proj", sd[p + "self_attn.o_proj.weight"], True)
        emit(f"{tag}.post_attention_layernorm",
             sd[p + "post_attention_layernorm.weight"], False)
        emit_mat(f"{tag}.gate_proj", sd[p + "mlp.gate_proj.weight"], True)
        emit_mat(f"{tag}.up_proj",   sd[p + "mlp.up_proj.weight"], True)
        emit_mat(f"{tag}.down_proj", sd[p + "mlp.down_proj.weight"], True)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    total = sum(f.stat().st_size for f in out.glob("*.bin"))
    print(f"\nWrote {len(manifest['tensors'])} tensors, "
          f"{total/1e9:.2f} GB → {out}/")
    print("Manifest: " + str(out / "manifest.json"))
    if errs:
        print(f"INT4 relative RMS error: mean {sum(errs)/len(errs):.4f}, "
              f"max {max(errs):.4f}")


if __name__ == "__main__":
    main()
