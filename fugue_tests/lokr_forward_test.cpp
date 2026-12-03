// The LoKr product applied at runtime (ggml_ext_lokr_forward) against the dense Kronecker product, on the CPU
// (bmaltais/fugue#448). The factors are named as in the files: w = w1 kron w2, w1 = w1_a w1_b, w2 = w2_a w2_b, so the
// b factor is the one that reads the input. No w1 is symmetric or square by accident, so a transposed one cannot pass.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "model/adapter/lora_ops.h"

namespace {
    int failures = 0;

    struct Matrix {  // rows x cols, row-major: a ggml tensor of ne [cols, rows]
        int rows = 0, cols = 0;
        std::vector<float> v;
        float at(int r, int c) const { return v[size_t(r) * cols + c]; }
    };

    Matrix random_matrix(std::mt19937& rng, int rows, int cols) {
        std::normal_distribution<float> normal(0.f, 1.f);
        Matrix m{rows, cols, std::vector<float>(size_t(rows) * cols)};
        for (float& x : m.v)
            x = normal(rng);
        return m;
    }

    // BF16 storage changes the values: the reference uses what the tensor holds.
    void round_to(ggml_type type, Matrix& m) {
        if (type != GGML_TYPE_BF16)
            return;
        std::vector<ggml_bf16_t> half(m.v.size());
        ggml_fp32_to_bf16_row(m.v.data(), half.data(), int64_t(m.v.size()));
        ggml_bf16_to_fp32_row(half.data(), m.v.data(), int64_t(m.v.size()));
    }

    Matrix mul(const Matrix& a, const Matrix& b) {
        Matrix out{a.rows, b.cols, std::vector<float>(size_t(a.rows) * b.cols)};
        for (int r = 0; r < a.rows; ++r)
            for (int c = 0; c < b.cols; ++c) {
                double sum = 0;
                for (int k = 0; k < a.cols; ++k)
                    sum += double(a.at(r, k)) * b.at(k, c);
                out.v[size_t(r) * out.cols + c] = float(sum);
            }
        return out;
    }

    Matrix kron(const Matrix& a, const Matrix& b) {
        Matrix out{a.rows * b.rows, a.cols * b.cols, std::vector<float>(a.v.size() * b.v.size())};
        for (int r = 0; r < out.rows; ++r)
            for (int c = 0; c < out.cols; ++c)
                out.v[size_t(r) * out.cols + c] = a.at(r / b.rows, c / b.cols) * b.at(r % b.rows, c % b.cols);
        return out;
    }

    struct Case {
        std::string name;
        int up, uq, vp, vq;
        int rank1 = 0, rank2 = 0;  // 0: a dense factor
        int tokens     = 7;
        ggml_type type = GGML_TYPE_F32;
        float scale    = 0.75f;
        int batches    = 1;  // above 1: h is [q, tokens, batches], and the output keeps that shape
    };

    void run(const Case& c) {
        std::mt19937 rng(448);
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_context* ctx      = ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true});

        std::vector<std::pair<ggml_tensor*, Matrix>> inputs;
        auto add = [&](int rows, int cols, ggml_type type) {
            Matrix m = random_matrix(rng, rows, cols);
            round_to(type, m);
            ggml_tensor* t = ggml_new_tensor_2d(ctx, type, cols, rows);
            ggml_set_input(t);
            inputs.emplace_back(t, m);
            return std::make_pair(t, m);
        };
        const int rows = c.tokens * c.batches;
        auto [x, xm]   = add(rows, c.uq * c.vq, GGML_TYPE_F32);
        if (c.batches > 1) {
            x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.uq * c.vq, c.tokens, c.batches);
            ggml_set_input(x);
            inputs.back().first = x;
        }
        ggml_tensor *w1 = nullptr, *w1a = nullptr, *w1b = nullptr, *w2 = nullptr, *w2a = nullptr, *w2b = nullptr;
        Matrix m1, m2;
        auto factor = [&](int out, int in, int rank, ggml_tensor*& w, ggml_tensor*& wa, ggml_tensor*& wb, Matrix& dense) {
            if (!rank) {
                std::tie(w, dense) = add(out, in, c.type);
                return;
            }
            Matrix a, b;
            std::tie(wa, a) = add(out, rank, c.type);
            std::tie(wb, b) = add(rank, in, c.type);
            dense           = mul(a, b);
        };
        factor(c.up, c.uq, c.rank1, w1, w1a, w1b, m1);
        factor(c.vp, c.vq, c.rank2, w2, w2a, w2b, m2);

        GGMLRunnerContext runner;
        runner.backend   = backend;
        runner.ggml_ctx  = ctx;
        ggml_tensor* out = ggml_ext_lokr_forward(&runner, x, w1, w1a, w1b, w2, w2a, w2b, false, {}, c.scale);
        ggml_cgraph* gf  = ggml_new_graph(ctx);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        for (const auto& [t, m] : inputs) {
            if (t->type == GGML_TYPE_BF16) {
                std::vector<ggml_bf16_t> half(m.v.size());
                ggml_fp32_to_bf16_row(m.v.data(), half.data(), int64_t(m.v.size()));
                ggml_backend_tensor_set(t, half.data(), 0, ggml_nbytes(t));
            } else {
                ggml_backend_tensor_set(t, m.v.data(), 0, ggml_nbytes(t));
            }
        }
        bool ok      = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS &&
                       out->ne[0] == c.up * c.vp && out->ne[1] == c.tokens && out->ne[2] == c.batches && ggml_nelements(out) == int64_t(c.up) * c.vp * rows;
        double worst = -1;
        if (ok) {
            std::vector<float> got(ggml_nelements(out));
            ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
            const Matrix w = kron(m1, m2);
            double peak    = 0;
            worst          = 0;
            for (int t = 0; t < rows; ++t)
                for (int r = 0; r < w.rows; ++r) {
                    double sum = 0;
                    for (int k = 0; k < w.cols; ++k)
                        sum += double(w.at(r, k)) * xm.at(t, k);
                    sum *= c.scale;
                    peak  = std::max(peak, std::fabs(sum));
                    worst = std::max(worst, std::fabs(sum - got[size_t(t) * w.rows + r]));
                }
            // A BF16 product rounds its F32 input to 8 bits.
            ok = worst <= peak * (c.type == GGML_TYPE_BF16 ? 2e-2 : 1e-5);
        }
        std::printf("%s %s (worst %.2e)\n", ok ? "ok  " : "FAIL", c.name.c_str(), worst);
        failures += ok ? 0 : 1;
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
}  // namespace

int main() {
    run({"wide output", 4, 4, 24, 8});
    run({"wide input", 4, 4, 8, 24});
    run({"square", 4, 4, 16, 16});
    run({"wide output, w1 2x3", 2, 3, 20, 8});
    run({"wide output, w1 3x2", 3, 2, 20, 8});
    run({"wide input, w1 2x3", 2, 3, 8, 20});
    run({"wide input, w1 3x2", 3, 2, 8, 20});
    run({"one token", 3, 2, 20, 8, 0, 0, 1});
    run({"scale 1", 3, 2, 20, 8, 0, 0, 7, GGML_TYPE_F32, 1.f});
    run({"BF16 wide output", 3, 2, 20, 8, 0, 0, 7, GGML_TYPE_BF16});
    run({"BF16 wide input", 3, 2, 8, 20, 0, 0, 7, GGML_TYPE_BF16});
    run({"low-rank w2, wide output", 3, 2, 20, 8, 0, 5});
    run({"low-rank w2, wide input", 3, 2, 8, 20, 0, 5});
    run({"low-rank w1", 3, 4, 20, 8, 2});
    run({"low-rank w1 and w2", 3, 4, 8, 20, 2, 5});
    // Upstream's batched DiT inputs (ac0441a), on the dense-w1 path and the low-rank-w1 one.
    run({"batched, wide output", 3, 2, 20, 8, 0, 0, 7, GGML_TYPE_F32, 0.75f, 2});
    run({"batched, wide input", 3, 2, 8, 20, 0, 0, 7, GGML_TYPE_F32, 0.75f, 2});
    run({"batched, low-rank w1", 3, 4, 20, 8, 2, 0, 7, GGML_TYPE_F32, 0.75f, 2});
    return failures ? 1 : 0;
}
