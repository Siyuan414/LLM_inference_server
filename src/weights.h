/**
 * weights.h — load the raw fp16 tensors written by tools/export_weights.py.
 *
 * No manifest parsing: file names are conventional and every shape is derivable
 * from ModelConfig, so the loader just checks that each file is the size it
 * should be. A mismatch means the export and the config disagree — worth
 * failing loudly on, because the alternative is silently reading a wrong-shaped
 * matrix and getting fluent nonsense.
 *
 * ── Layout convention ────────────────────────────────────────────────────────
 * Projections were TRANSPOSED at export to [in, out] row-major, which cuBLAS
 * reads directly as a column-major [out, in] matrix. So every GEMM here is
 * CUBLAS_OP_N / CUBLAS_OP_N:
 *
 *     y[out, B] = W[out, in] * x[in, B]
 *     cublasHgemm(N, N, m=out, n=B, k=in, W, lda=out, x, ldb=in, y, ldc=out)
 *
 * `lda = out` because the file holds [in, out] row-major = [out, in]
 * column-major with leading dimension `out`.
 */

#pragma once

#include "model_config.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

/// INT4 group size of the on-disk format (export_weights.py GROUP); must equal
/// w4::kGroup in kernels/int4_gemm.cuh (static_assert in decode_layer.h).
constexpr int kInt4Group = 32;

/// One projection matrix, fp16 OR int4 (S6). gemm(blas, Linear, ...) in
/// decode_layer.h dispatches on which pointer is set, so call sites are the
/// same for both formats.
struct Linear {
    // fp16: [in, out] row-major (pre-transposed at export, cuBLAS OP_N)
    const __half*   w16 = nullptr;
    // int4: q mma-tiled nibbles, sm [out, in/kInt4Group] (scale, min) — see
    // kernels/int4_gemm.cuh (namespace w4) for the format
    const uint32_t* q   = nullptr;
    const __half2*  sm  = nullptr;
    int out = 0, in = 0;

    bool is_int4() const { return q != nullptr; }
};

struct LayerWeights {
    __half* input_norm  = nullptr;   // [hidden]
    Linear  q_proj;                  // [hidden -> n_q*head_dim]
    Linear  k_proj;                  // [hidden -> n_kv*head_dim]
    Linear  v_proj;                  // [hidden -> n_kv*head_dim]
    Linear  o_proj;                  // [n_q*head_dim -> hidden]
    __half* post_norm   = nullptr;   // [hidden]
    Linear  gate_proj;               // [hidden -> inter]
    Linear  up_proj;                 // [hidden -> inter]
    Linear  down_proj;               // [inter -> hidden]
};

class Weights {
public:
    void load(const std::string& dir, const ModelConfig& cfg) {
        cfg_ = cfg;
        dir_ = dir;
        const int H  = cfg.hidden_dim;
        const int QD = cfg.num_q_heads  * cfg.head_dim;
        const int KD = cfg.num_kv_heads * cfg.head_dim;
        const int I  = cfg.inter_dim;
        if (I <= 0) throw std::runtime_error("config.json has no intermediate_size");

        // INT4 export (export_weights.py --int4) is detected from the files.
        int4 = file_exists(dir_ + "/layer00.q_proj.q4.bin");
        final_norm = load_one("model.norm", (size_t)H);
        if (int4) { load_int4(cfg); return; }

        embed_tokens = load_one("embed_tokens", (size_t)cfg.vocab_size * H);
        // Tied head: LLaMA-3.2 uses the embedding table as lm_head. An export
        // without lm_head.bin (export_weights.py's default for tied models)
        // reuses embed_tokens in place — saves vocab*hidden*2 bytes (525 MB
        // for 1B), which matters on an 8 GB Jetson. lm_head_gemm() reads it
        // with a transpose flag instead of needing a pre-transposed copy.
        if (file_exists(dir_ + "/lm_head.bin")) {
            lm_head = load_one("lm_head", (size_t)H * cfg.vocab_size);
            lm_head_tied = false;
        } else {
            lm_head = embed_tokens;
            lm_head_tied = true;
        }

        layers.resize(cfg.num_layers);
        for (int l = 0; l < cfg.num_layers; ++l) {
            const std::string t = tag(l);
            LayerWeights& w = layers[l];
            w.input_norm = load_one(t + ".input_layernorm", (size_t)H);
            w.q_proj     = fp16_linear(t + ".q_proj",    QD, H);
            w.k_proj     = fp16_linear(t + ".k_proj",    KD, H);
            w.v_proj     = fp16_linear(t + ".v_proj",    KD, H);
            w.o_proj     = fp16_linear(t + ".o_proj",    H,  QD);
            w.post_norm  = load_one(t + ".post_attention_layernorm", (size_t)H);
            w.gate_proj  = fp16_linear(t + ".gate_proj", I,  H);
            w.up_proj    = fp16_linear(t + ".up_proj",   I,  H);
            w.down_proj  = fp16_linear(t + ".down_proj", H,  I);
        }
        printf("Weights:   %d layers, %.2f GB on device%s\n",
               cfg.num_layers, bytes_ / 1e9,
               lm_head_tied ? " (lm_head tied to embed_tokens)" : "");
    }

    void free() {
        for (auto p : owned_) cudaFree(p);
        owned_.clear();
        layers.clear();
    }

    __half* embed_tokens = nullptr;
    __half* final_norm   = nullptr;
    // Untied: [hidden, vocab] row-major (pre-transposed, OP_N).
    // Tied:   aliases embed_tokens, [vocab, hidden] row-major (read with OP_T).
    __half* lm_head      = nullptr;
    bool    lm_head_tied = false;
    std::vector<LayerWeights> layers;

    // ── INT4 mode (embed_tokens / lm_head above stay null) ──
    bool   int4 = false;
    Linear embed_q;      // [vocab, hidden] int4: embedding gather AND tied lm_head
    Linear lm_head_q;    // == embed_q when tied

private:
    Linear fp16_linear(const std::string& name, int out, int in) {
        Linear L;
        L.w16 = load_one(name, (size_t)in * out);
        L.out = out; L.in = in;
        return L;
    }

    Linear int4_linear(const std::string& name, int out, int in) {
        if (in % 64 || out % 16)
            throw std::runtime_error(name + ": int4 needs in % 64 == 0 and out % 16 == 0");
        Linear L;
        L.q   = static_cast<const uint32_t*>(load_raw(name + ".q4",   (size_t)out * in / 2));
        L.sm  = static_cast<const __half2*>(load_raw(name + ".q4sm", (size_t)out * (in / kInt4Group) * 4));
        L.out = out; L.in = in;
        return L;
    }

    void load_int4(const ModelConfig& cfg) {
        const int H  = cfg.hidden_dim;
        const int QD = cfg.num_q_heads  * cfg.head_dim;
        const int KD = cfg.num_kv_heads * cfg.head_dim;
        const int I  = cfg.inter_dim;

        embed_q = int4_linear("embed_tokens", cfg.vocab_size, H);
        if (file_exists(dir_ + "/lm_head.q4.bin")) {
            lm_head_q = int4_linear("lm_head", cfg.vocab_size, H);
            lm_head_tied = false;
        } else {
            lm_head_q = embed_q;
            lm_head_tied = true;
        }

        layers.resize(cfg.num_layers);
        for (int l = 0; l < cfg.num_layers; ++l) {
            const std::string t = tag(l);
            LayerWeights& w = layers[l];
            w.input_norm = load_one(t + ".input_layernorm", (size_t)H);
            w.post_norm  = load_one(t + ".post_attention_layernorm", (size_t)H);
            w.q_proj     = int4_linear(t + ".q_proj",    QD, H);
            w.k_proj     = int4_linear(t + ".k_proj",    KD, H);
            w.v_proj     = int4_linear(t + ".v_proj",    KD, H);
            w.o_proj     = int4_linear(t + ".o_proj",    H,  QD);
            w.gate_proj  = int4_linear(t + ".gate_proj", I,  H);
            w.up_proj    = int4_linear(t + ".up_proj",   I,  H);
            w.down_proj  = int4_linear(t + ".down_proj", H,  I);
        }

        printf("Weights:   %d layers, %.2f GB on device, INT4 g%d%s\n",
               cfg.num_layers, bytes_ / 1e9,
               kInt4Group, lm_head_tied ? ", lm_head tied to embed_tokens" : "");
    }

    /// Raw device copy of `name`.bin, which must be exactly `bytes` long.
    void* load_raw(const std::string& name, size_t bytes) {
        const std::string path = dir_ + "/" + name + ".bin";
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);
        fseek(f, 0, SEEK_END);
        const long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if ((size_t)sz != bytes) {
            fclose(f);
            throw std::runtime_error(path + ": expected " + std::to_string(bytes)
                                     + " bytes, file has " + std::to_string(sz)
                                     + " — export and config disagree");
        }
        std::vector<unsigned char> host(bytes);
        if (fread(host.data(), 1, bytes, f) != bytes) {
            fclose(f);
            throw std::runtime_error("short read: " + path);
        }
        fclose(f);
        void* d = nullptr;
        if (cudaMalloc(&d, bytes) != cudaSuccess)
            throw std::runtime_error("cudaMalloc failed for " + name);
        if (cudaMemcpy(d, host.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("cudaMemcpy failed for " + name);
        owned_.push_back(d);
        bytes_ += bytes;
        return d;
    }

    static bool file_exists(const std::string& p) {
        FILE* f = fopen(p.c_str(), "rb");
        if (f) fclose(f);
        return f != nullptr;
    }

    static std::string tag(int l) {
        char buf[16];
        snprintf(buf, sizeof buf, "layer%02d", l);
        return buf;
    }

    __half* load_one(const std::string& name, size_t n_elems) {
        const std::string path = dir_ + "/" + name + ".bin";
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);

        fseek(f, 0, SEEK_END);
        const long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        const size_t want = n_elems * sizeof(__half);
        if ((size_t)sz != want) {
            fclose(f);
            throw std::runtime_error(path + ": expected " + std::to_string(want)
                                     + " bytes, file has " + std::to_string(sz)
                                     + " — export and config disagree");
        }

        std::vector<__half> host(n_elems);
        if (fread(host.data(), sizeof(__half), n_elems, f) != n_elems) {
            fclose(f);
            throw std::runtime_error("short read: " + path);
        }
        fclose(f);

        __half* d = nullptr;
        if (cudaMalloc(&d, want) != cudaSuccess)
            throw std::runtime_error("cudaMalloc failed for " + name);
        if (cudaMemcpy(d, host.data(), want, cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("cudaMemcpy failed for " + name);

        owned_.push_back(d);
        bytes_ += want;
        return d;
    }

    ModelConfig cfg_{};
    std::string dir_;
    std::vector<void*> owned_;
    double bytes_ = 0;

};
