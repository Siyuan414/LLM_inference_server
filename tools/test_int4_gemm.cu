/**
 * test_int4_gemm.cu — correctness + bandwidth of kernels/int4_gemm.cuh (S6).
 *
 *   nvcc -std=c++17 -O3 -I kernels tools/test_int4_gemm.cu -o build/test_int4 \
 *        -lcublas -arch=sm_120          (sm_87 on Jetson Orin)
 *
 * Correctness: random nibbles + random (scale, min), packed on the host with
 * w4::locate (the layout's reference formula; export_weights.py's tensor
 * permutation is checked against the same formula by tools/check_int4_pack.py).
 * Reference = dequantized matrix times x in fp64. Covers every template
 * (NT8 = 1,2,3,4,6,8), ragged m-groups, split-K and non-split shapes, B > 64
 * (64-column slices, the prefill path), dequant bit-exact, the embedding gather.
 *
 * Speed: GB/s of weight bytes for 3B-shaped matrices vs fp16 cuBLAS. Decode is
 * bandwidth-bound, so the ceiling is ~3.2x (5.0 vs 16 bits per weight at g32).
 */
#include "int4_gemm.cuh"

#include <cublas_v2.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

struct HostQ {
    int out, in;
    std::vector<uint32_t> q;      // tiled
    std::vector<__half2>  sm;     // [out, in/kGroup]
    std::vector<float>    w;      // dequantized reference [out, in], fp16-rounded like the GPU
};

static HostQ make(int out, int in, std::mt19937& rng) {
    HostQ h{out, in};
    h.q.assign((size_t)out * in / 8, 0);
    h.sm.resize((size_t)out * in / w4::kGroup);
    h.w.resize((size_t)out * in);
    std::uniform_int_distribution<int> nib(0, 15);
    std::uniform_real_distribution<float> sc(0.002f, 0.02f), mn(-0.15f, -0.01f);
    std::vector<int> qv((size_t)out * in);
    for (auto& v : qv) v = nib(rng);
    for (size_t g = 0; g < h.sm.size(); ++g)
        h.sm[g] = __halves2half2(__float2half(sc(rng)), __float2half(mn(rng)));
    for (int r = 0; r < out; ++r)
        for (int c = 0; c < in; ++c) {
            size_t word; int shift;
            w4::locate(r, c, in, word, shift);
            h.q[word] |= (uint32_t)qv[(size_t)r * in + c] << shift;
            const __half2 s2 = h.sm[(size_t)r * (in / w4::kGroup) + c / w4::kGroup];
            // GPU: hfma(q, scale, min) in fp16 -> rounded once
            const float v = (float)qv[(size_t)r * in + c] * __low2float(s2) + __high2float(s2);
            h.w[(size_t)r * in + c] = __half2float(__float2half(v));
        }
    return h;
}

template <class T> static T* up(const std::vector<T>& v) {
    T* d; CK(cudaMalloc(&d, v.size() * sizeof(T)));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

static int fails = 0;

static void check_gemm(const HostQ& h, int B, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> x((size_t)B * h.in);
    for (auto& v : x) v = __float2half(nd(rng));
    uint32_t* dq = up(h.q); __half2* dsm = up(h.sm); __half* dx = up(x);
    __half* dy; CK(cudaMalloc(&dy, (size_t)B * h.out * sizeof(__half)));
    w4::gemm(dq, dsm, dx, dy, h.out, h.in, B, 0);
    CK(cudaDeviceSynchronize());
    std::vector<__half> y((size_t)B * h.out);
    CK(cudaMemcpy(y.data(), dy, y.size() * sizeof(__half), cudaMemcpyDeviceToHost));

    double num = 0, den = 0, worst = 0;
    for (int b = 0; b < B; ++b)
        for (int r = 0; r < h.out; ++r) {
            double ref = 0;
            for (int c = 0; c < h.in; ++c)
                ref += (double)h.w[(size_t)r * h.in + c] * __half2float(x[(size_t)b * h.in + c]);
            const double d = __half2float(y[(size_t)b * h.out + r]) - ref;
            num += d * d; den += ref * ref; worst = std::max(worst, std::fabs(d));
        }
    const double rel = std::sqrt(num / den);
    const bool ok = rel < 2e-3;
    fails += !ok;
    printf("  gemm out=%5d in=%5d B=%3d %-7s rel.err %.2e  max|d| %.3f  %s\n",
           h.out, h.in, B, B <= 64 ? "" : "sliced", rel, worst, ok ? "ok" : "FAIL");
    cudaFree(dq); cudaFree(dsm); cudaFree(dx); cudaFree(dy);
}

static void check_dequant_and_embed(const HostQ& h) {
    uint32_t* dq = up(h.q); __half2* dsm = up(h.sm);
    __half* dw; CK(cudaMalloc(&dw, (size_t)h.out * h.in * sizeof(__half)));
    w4::dequant_matrix<<<256, 256>>>(dq, dsm, dw, h.out, h.in);
    std::vector<__half> w((size_t)h.out * h.in);
    CK(cudaMemcpy(w.data(), dw, w.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < w.size(); ++i) bad += __half2float(w[i]) != h.w[i];
    fails += bad != 0;
    printf("  dequant_matrix %dx%d: %zu mismatches (bit-exact expected)  %s\n",
           h.out, h.in, bad, bad ? "FAIL" : "ok");

    std::vector<int> ids = {0, h.out - 1, 7, 7, h.out / 2};
    int* dids = up(ids);
    __half* dx; CK(cudaMalloc(&dx, ids.size() * h.in * sizeof(__half)));
    w4::embed(dq, dsm, dids, dx, (int)ids.size(), h.in, 0);
    std::vector<__half> x(ids.size() * h.in);
    CK(cudaMemcpy(x.data(), dx, x.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    bad = 0;
    for (size_t t = 0; t < ids.size(); ++t)
        for (int c = 0; c < h.in; ++c)
            bad += __half2float(x[t * h.in + c]) != h.w[(size_t)ids[t] * h.in + c];
    fails += bad != 0;
    printf("  embed_gather: %zu mismatches  %s\n", bad, bad ? "FAIL" : "ok");
    cudaFree(dq); cudaFree(dsm); cudaFree(dw); cudaFree(dids); cudaFree(dx);
}

static void bench(cublasHandle_t blas, int out, int in, int B, const char* label) {
    std::mt19937 rng(1);
    std::vector<uint32_t> q((size_t)out * in / 8);
    for (auto& v : q) v = rng();
    std::vector<__half2> sm((size_t)out * in / w4::kGroup,
                            __halves2half2(__float2half(0.01f), __float2half(-0.08f)));
    std::vector<__half> x((size_t)B * in, __float2half(0.01f));
    uint32_t* dq = up(q); __half2* dsm = up(sm); __half* dx = up(x);
    __half *dy, *dw16;
    CK(cudaMalloc(&dy, (size_t)B * out * sizeof(__half)));
    CK(cudaMalloc(&dw16, (size_t)out * in * sizeof(__half)));
    CK(cudaMemset(dw16, 0, (size_t)out * in * sizeof(__half)));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    const __half one = __float2half(1.f), zero = __float2half(0.f);
    const int iters = 50;
    float t4 = 0, t16 = 0;
    for (int pass = 0; pass < 2; ++pass) {       // pass 0 = warm-up
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) w4::gemm(dq, dsm, dx, dy, out, in, B, 0);
        cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&t4, a, b);
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i)
            cublasHgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, out, B, in, &one, dw16, out,
                        dx, in, &zero, dy, out);
        cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&t16, a, b);
    }
    t4 /= iters; t16 /= iters;
    const double b4 = (double)out * in * 0.5 + (double)out * in / w4::kGroup * 4;
    const double b16 = (double)out * in * 2;
    printf("  %-8s %6dx%-5d B=%2d  int4 %7.1f us (%6.1f GB/s)   fp16 cuBLAS %7.1f us (%6.1f GB/s)   %.2fx\n",
           label, out, in, B, t4 * 1e3, b4 / (t4 * 1e-3) / 1e9, t16 * 1e3,
           b16 / (t16 * 1e-3) / 1e9, t16 / t4);
    cudaFree(dq); cudaFree(dsm); cudaFree(dx); cudaFree(dy); cudaFree(dw16);
}

int main() {
    cublasHandle_t blas; cublasCreate(&blas);
    std::mt19937 rng(42);

    printf("Correctness\n");
    HostQ small = make(208, 384, rng);            // 13 m-tiles: ragged m-groups
    for (int B : {1, 5, 8, 9, 16, 17, 24, 25, 32, 33, 48, 49, 64, 65, 200})
        check_gemm(small, B, rng);
    HostQ mid = make(1024, 3072, rng);            // split-K on every GPU
    for (int B : {1, 3, 16, 48, 96}) check_gemm(mid, B, rng);
    check_dequant_and_embed(small);
    check_dequant_and_embed(mid);

    printf("\nSpeed (3B shapes; weight bytes / time)\n");
    for (int B : {1, 3, 16, 48}) {
        bench(blas, 5120, 3072, B, "qkv");
        bench(blas, 8192, 3072, B, "gate/up");
        bench(blas, 3072, 8192, B, "down");
        bench(blas, 1024, 3072, B, "k/v");
    }
    bench(blas, 128256, 3072, 1, "lm_head");
    bench(blas, 128256, 3072, 16, "lm_head");

    printf("\n%s\n", fails ? "FAILED" : "ALL OK");
    return fails ? 1 : 0;
}
