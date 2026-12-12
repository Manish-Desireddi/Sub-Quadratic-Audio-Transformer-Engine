/* 
 * Copyright (c) 2026 Manish. All rights reserved.
 * 
 * This work is licensed under the terms of the MIT license.
 * For a copy, see <https://opensource.org/licenses/MIT>.
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "attention.hpp"
#include "kernels.hpp"
#include <vector>
#include <cmath>
#include <stdexcept>
#include <limits>
#include <algorithm>

TEST_CASE("Feature Map Activation (ELU + 1)", "[feature_map]") {
    std::vector<size_t> dims = {1, 1, 4};
    std::vector<float> h_data = {-1.0f, 2.0f, 0.0f, -2.0f}; 
    // Expected:
    // x = -1.0 => exp(-1) = 0.367879
    // x = 2.0  => 2.0 + 1 = 3.0
    // x = 0.0  => exp(0) = 1.0
    // x = -2.0 => exp(-2) = 0.135335
    
    float* d_data;
#if defined(USE_CUDA)
    cudaMalloc(&d_data, 4 * sizeof(float));
    cudaMemcpy(d_data, h_data.data(), 4 * sizeof(float), cudaMemcpyHostToDevice);
#elif defined(USE_HIP)
    hipMalloc(&d_data, 4 * sizeof(float));
    hipMemcpy(d_data, h_data.data(), 4 * sizeof(float), hipMemcpyHostToDevice);
#else
    d_data = h_data.data();
#endif

    TensorDescriptor desc{dims, {}, PrecisionMode::FP32, d_data, true};
    run_feature_map(desc);

#if defined(USE_CUDA)
    cudaMemcpy(h_data.data(), d_data, 4 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_data);
#elif defined(USE_HIP)
    hipMemcpy(h_data.data(), d_data, 4 * sizeof(float), hipMemcpyDeviceToHost);
    hipFree(d_data);
#endif

    REQUIRE_THAT(h_data[0], Catch::Matchers::WithinAbs(0.367879f, 1e-4f));
    REQUIRE_THAT(h_data[1], Catch::Matchers::WithinAbs(3.0f, 1e-4f));
    REQUIRE_THAT(h_data[2], Catch::Matchers::WithinAbs(1.0f, 1e-4f));
    REQUIRE_THAT(h_data[3], Catch::Matchers::WithinAbs(0.135335f, 1e-4f));
}

TEST_CASE("Analytical Backward Pass (Reverse Adjoint Scan)", "[attention_backward]") {
    const size_t B = 1;
    const size_t H = 1;
    const size_t T = 2;
    const size_t D = 2;

    std::vector<float> Q = {1.0f, -0.5f, 0.5f, 1.0f};
    std::vector<float> K = {0.0f, 1.0f, -1.0f, 0.0f};
    std::vector<float> V = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> dO = {1.0f, 1.0f, 1.0f, 1.0f};

    std::vector<float> dQ(B * T * D, 0.0f);
    std::vector<float> dK(B * T * D, 0.0f);
    std::vector<float> dV(B * T * D, 0.0f);
    float d_gamma = 0.0f;
    float d_w = 0.0f;
    float raw_w = 0.0f; // sigmoid(0) = 0.5

    subq::AttentionBackwardContext<float> ctx;
    ctx.Q = Q.data();
    ctx.K = K.data();
    ctx.V = V.data();
    ctx.dO = dO.data();
    ctx.dQ = dQ.data();
    ctx.dK = dK.data();
    ctx.dV = dV.data();
    ctx.raw_decay_w = raw_w;
    ctx.d_raw_decay_w = &d_w;
    ctx.d_gamma = &d_gamma;
    ctx.batch_size = B;
    ctx.num_heads = H;
    ctx.seq_len = T;
    ctx.head_dim = D;

    subq::subquadratic_attention_backward(ctx);

    // Verify non-zero gradients computed for all tensors
    for (size_t i = 0; i < B * T * D; ++i) {
        REQUIRE(!std::isnan(dQ[i]));
        REQUIRE(!std::isnan(dK[i]));
        REQUIRE(!std::isnan(dV[i]));
    }
    REQUIRE(!std::isnan(d_gamma));
    REQUIRE(!std::isnan(d_w));

    // For w = 0 -> gamma = 0.5 -> dw = d_gamma * 0.5 * 0.5 = d_gamma * 0.25
    REQUIRE_THAT(d_w, Catch::Matchers::WithinAbs(d_gamma * 0.25f, 1e-6f));
}

TEST_CASE("Double Precision Analytical Backward Pass", "[attention_backward_double]") {
    const size_t B = 1;
    const size_t H = 1;
    const size_t T = 2;
    const size_t D = 2;

    std::vector<double> Q = {0.5, -0.2, 0.8, 0.1};
    std::vector<double> K = {0.1, 0.9, -0.4, 0.3};
    std::vector<double> V = {1.5, 2.5, 0.5, 1.2};
    std::vector<double> dO = {0.7, 0.3, 1.1, 0.4};

    std::vector<double> dQ(B * T * D, 0.0);
    std::vector<double> dK(B * T * D, 0.0);
    std::vector<double> dV(B * T * D, 0.0);
    double d_gamma = 0.0;
    double d_w = 0.0;
    double raw_w = 1.0;

    subq::AttentionBackwardContext<double> ctx;
    ctx.Q = Q.data();
    ctx.K = K.data();
    ctx.V = V.data();
    ctx.dO = dO.data();
    ctx.dQ = dQ.data();
    ctx.dK = dK.data();
    ctx.dV = dV.data();
    ctx.raw_decay_w = raw_w;
    ctx.d_raw_decay_w = &d_w;
    ctx.d_gamma = &d_gamma;
    ctx.batch_size = B;
    ctx.num_heads = H;
    ctx.seq_len = T;
    ctx.head_dim = D;

    subq::subquadratic_attention_backward(ctx);

    for (size_t i = 0; i < B * T * D; ++i) {
        REQUIRE(!std::isnan(dQ[i]));
        REQUIRE(!std::isnan(dK[i]));
        REQUIRE(!std::isnan(dV[i]));
    }
    REQUIRE(!std::isnan(d_gamma));
    REQUIRE(!std::isnan(d_w));

    double gamma = 1.0 / (1.0 + std::exp(-raw_w));
    REQUIRE_THAT(d_w, Catch::Matchers::WithinAbs(d_gamma * gamma * (1.0 - gamma), 1e-10));
}

namespace {

// Loss = sum(dO * O) for the recurrence S_t = gamma S_{t-1} + phi(K_t)^T V_t, O_t = phi(Q_t) S_t,
// starting from initial state S0 [D, D] (single batch, single head).
double loss_with_state(const std::vector<double>& Q, const std::vector<double>& K, const std::vector<double>& V,
                       const std::vector<double>& dO, const std::vector<double>& S0, double gamma,
                       size_t T, size_t D) {
    auto phi = [](double x) { return x > 0.0 ? x + 1.0 : std::exp(x); };
    std::vector<double> S = S0;
    double loss = 0.0;
    for (size_t t = 0; t < T; ++t) {
        for (size_t i = 0; i < D; ++i) {
            for (size_t j = 0; j < D; ++j) {
                S[i * D + j] = gamma * S[i * D + j] + phi(K[t * D + i]) * V[t * D + j];
            }
        }
        for (size_t j = 0; j < D; ++j) {
            double o = 0.0;
            for (size_t i = 0; i < D; ++i) o += phi(Q[t * D + i]) * S[i * D + j];
            loss += dO[t * D + j] * o;
        }
    }
    return loss;
}

} // namespace

TEST_CASE("Backward with nonzero initial state matches finite differences", "[attention_backward_state]") {
    // T = 70 crosses the 64-token chunk boundary; D = 3 keeps finite differences cheap.
    const size_t T = 70, D = 3;
    const double raw_w = 0.4;
    const double gamma = 1.0 / (1.0 + std::exp(-raw_w));

    std::vector<double> Q(T * D), K(T * D), V(T * D), dO(T * D), S0(D * D);
    for (size_t i = 0; i < T * D; ++i) {
        Q[i] = 0.6 * std::sin(0.7 * i + 0.1);
        K[i] = 0.5 * std::cos(0.9 * i + 0.3);
        V[i] = 0.8 * std::sin(1.3 * i + 0.5);
        dO[i] = 0.7 * std::cos(0.4 * i + 0.2);
    }
    for (size_t i = 0; i < D * D; ++i) S0[i] = 0.5 + 0.1 * i;

    std::vector<double> dQ(T * D), dK(T * D), dV(T * D);
    double d_gamma = 0.0, d_w = 0.0;
    subq::AttentionBackwardContext<double> ctx;
    ctx.Q = Q.data(); ctx.K = K.data(); ctx.V = V.data(); ctx.dO = dO.data();
    ctx.S0 = S0.data();
    ctx.dQ = dQ.data(); ctx.dK = dK.data(); ctx.dV = dV.data();
    ctx.raw_decay_w = raw_w; ctx.d_raw_decay_w = &d_w; ctx.d_gamma = &d_gamma;
    ctx.batch_size = 1; ctx.num_heads = 1; ctx.seq_len = T; ctx.head_dim = D;
    subq::subquadratic_attention_backward(ctx);

    const double eps = 1e-6;
    auto check = [&](std::vector<double>& x, const std::vector<double>& analytic, const char* name) {
        for (size_t i = 0; i < x.size(); i += 5) {
            const double orig = x[i];
            x[i] = orig + eps;
            const double lp = loss_with_state(Q, K, V, dO, S0, gamma, T, D);
            x[i] = orig - eps;
            const double lm = loss_with_state(Q, K, V, dO, S0, gamma, T, D);
            x[i] = orig;
            INFO(name << "[" << i << "]");
            REQUIRE_THAT(analytic[i], Catch::Matchers::WithinAbs((lp - lm) / (2 * eps), 1e-5));
        }
    };
    check(Q, dQ, "dQ");
    check(K, dK, "dK");
    check(V, dV, "dV");

    const double lp = loss_with_state(Q, K, V, dO, S0, gamma + eps, T, D);
    const double lm = loss_with_state(Q, K, V, dO, S0, gamma - eps, T, D);
    REQUIRE_THAT(d_gamma, Catch::Matchers::WithinAbs((lp - lm) / (2 * eps), 1e-4));
}

TEST_CASE("run_attention_backward_ex keeps inputs intact and rejects aliasing", "[attention_backward_ex]") {
    const size_t B = 1, T = 5, D = 2;
    std::vector<float> Q = {1.f, -.5f, .5f, 1.f, .2f, .1f, -.3f, .4f, .9f, -.7f};
    std::vector<float> K = {0.f, 1.f, -1.f, 0.f, .3f, .2f, .6f, -.1f, .5f, .5f};
    std::vector<float> V = {1.f, 2.f, 3.f, 4.f, .5f, .6f, -.7f, .8f, .9f, 1.f};
    std::vector<float> dO(B * T * D, 1.0f);
    std::vector<float> S(B * D * D, 0.0f), O = dO;

    auto desc = [&](std::vector<float>& v) {
        return TensorDescriptor{{B, T, D}, {}, PrecisionMode::FP32, v.data(), true};
    };
    AttentionContext ctx;
    ctx.Q = desc(Q); ctx.K = desc(K); ctx.V = desc(V); ctx.O = desc(O);
    ctx.S = TensorDescriptor{{B, D, D}, {}, PrecisionMode::FP32, S.data(), true};
    ctx.decay_factor = 0.9f;

    const std::vector<float> Q0 = Q, K0 = K, V0 = V;
    std::vector<float> dQ(B * T * D), dK(B * T * D), dV(B * T * D);
    float d_gamma = 0.0f;
#if defined(USE_CUDA) || defined(USE_HIP)
    // GPU builds have no backward kernel yet; the entry point must say so explicitly.
    REQUIRE_THROWS_AS(run_attention_backward_ex(ctx, dQ.data(), dK.data(), dV.data(), &d_gamma),
                      std::runtime_error);
    return;
#endif
    run_attention_backward_ex(ctx, dQ.data(), dK.data(), dV.data(), &d_gamma);
    REQUIRE(Q == Q0);
    REQUIRE(K == K0);
    REQUIRE(V == V0);
    REQUIRE(!std::isnan(d_gamma));
    REQUIRE(d_gamma != 0.0f);

    // Legacy in-place entry must produce identical gradients.
    run_attention_backward(ctx);
    REQUIRE(Q == dQ);
    REQUIRE(K == dK);
    REQUIRE(V == dV);

    // Aliasing an output with an input is a hard error (not an assert).
    std::vector<float> a = Q0;
    ctx.Q = desc(a);
    REQUIRE_THROWS_AS(run_attention_backward_ex(ctx, a.data(), dK.data(), dV.data()), std::invalid_argument);
}

namespace {

struct ForwardFixture {
    static constexpr size_t B = 1, T = 4, D = 2;
    std::vector<float> Q = std::vector<float>(B * T * D, 0.1f);
    std::vector<float> K = std::vector<float>(B * T * D, 0.2f);
    std::vector<float> V = std::vector<float>(B * T * D, 0.3f);
    std::vector<float> O = std::vector<float>(B * T * D, 0.0f);
    std::vector<float> S = std::vector<float>(B * D * D, 0.0f);

    AttentionContext make() {
        AttentionContext ctx;
        auto desc = [&](std::vector<float>& v) {
            return TensorDescriptor{{B, T, D}, {}, PrecisionMode::FP32, v.data(), true};
        };
        ctx.Q = desc(Q); ctx.K = desc(K); ctx.V = desc(V); ctx.O = desc(O);
        ctx.S = TensorDescriptor{{B, D, D}, {}, PrecisionMode::FP32, S.data(), true};
        ctx.decay_factor = 0.9f;
        return ctx;
    }
};

} // namespace

TEST_CASE("Attention entry points reject malformed contexts", "[attention][validation]") {
    ForwardFixture f;
    AttentionContext ctx = f.make();

    SECTION("tensor that is not rank 3") {
        ctx.Q.dimensions = {ForwardFixture::T, ForwardFixture::D};
        REQUIRE_THROWS_AS(run_attention_forward(ctx), std::invalid_argument);
    }
    SECTION("null data pointer") {
        ctx.V.data = nullptr;
        REQUIRE_THROWS_AS(run_attention_forward(ctx), std::invalid_argument);
    }
    SECTION("non-FP32 input is not reinterpreted as float") {
        ctx.Q.precision = PrecisionMode::FP16;
        REQUIRE_THROWS_AS(run_attention_forward(ctx), std::invalid_argument);
    }
    SECTION("non-FP32 state") {
        ctx.S.precision = PrecisionMode::BF16;
        REQUIRE_THROWS_AS(run_attention_forward(ctx), std::invalid_argument);
    }
    SECTION("mismatched shapes") {
        ctx.K.dimensions = {ForwardFixture::B, ForwardFixture::T + 1, ForwardFixture::D};
        REQUIRE_THROWS_AS(run_attention_forward(ctx), std::invalid_argument);
    }
    SECTION("state with the wrong shape") {
        ctx.S.dimensions = {ForwardFixture::B, ForwardFixture::D, ForwardFixture::D + 1};
        REQUIRE_THROWS_AS(run_attention_forward(ctx), std::invalid_argument);
    }
    SECTION("zero-sized dimension") {
        ctx.Q.dimensions = {0, ForwardFixture::T, ForwardFixture::D};
        ctx.K.dimensions = ctx.Q.dimensions;
        ctx.V.dimensions = ctx.Q.dimensions;
        ctx.O.dimensions = ctx.Q.dimensions;
        REQUIRE_THROWS_AS(run_attention_forward(ctx), std::invalid_argument);
    }
    SECTION("decay outside [0, 1] or not finite") {
        for (float bad : {-0.1f, 1.5f, std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()}) {
            INFO("decay_factor = " << bad);
            ctx.decay_factor = bad;
            REQUIRE_THROWS_AS(run_attention_forward(ctx), std::invalid_argument);
        }
    }
    SECTION("feature map checks its tensor too") {
        TensorDescriptor t = ctx.Q;
        t.precision = PrecisionMode::FP16;
        REQUIRE_THROWS_AS(run_feature_map(t), std::invalid_argument);
        t = ctx.Q;
        t.data = nullptr;
        REQUIRE_THROWS_AS(run_feature_map(t), std::invalid_argument);
        t = ctx.Q;
        t.dimensions = {ForwardFixture::T};
        REQUIRE_THROWS_AS(run_feature_map(t), std::invalid_argument);
    }
    SECTION("backward_ex checks the same fields") {
        std::vector<float> dQ(f.Q.size()), dK(f.K.size()), dV(f.V.size());
        ctx.K.precision = PrecisionMode::BF16;
        REQUIRE_THROWS_AS(run_attention_backward_ex(ctx, dQ.data(), dK.data(), dV.data()),
                          std::invalid_argument);
    }
}

#if !defined(USE_CUDA) && !defined(USE_HIP)
TEST_CASE("Decay of exactly 0 and 1 stays valid", "[attention][validation]") {
    for (float decay : {0.0f, 1.0f}) {
        INFO("decay_factor = " << decay);
        ForwardFixture f;
        AttentionContext ctx = f.make();
        ctx.decay_factor = decay;
        REQUIRE_NOTHROW(run_attention_forward(ctx));
        for (float v : f.O) REQUIRE(std::isfinite(v));
    }
}
#endif

#if defined(USE_CUDA) || defined(USE_HIP)
TEST_CASE("GPU forward rejects d_model above the block-size limit", "[attention][gpu][validation]") {
    // One thread per feature, so d_model > 1024 cannot launch; the check must come first.
    const size_t B = 1, T = 2, D = 1025;
    std::vector<float> buf(B * T * D, 0.1f), state(B * D * D, 0.0f);
    AttentionContext ctx;
    auto desc = [&](std::vector<float>& v) {
        return TensorDescriptor{{B, T, D}, {}, PrecisionMode::FP32, v.data(), true};
    };
    ctx.Q = desc(buf); ctx.K = desc(buf); ctx.V = desc(buf); ctx.O = desc(buf);
    ctx.S = TensorDescriptor{{B, D, D}, {}, PrecisionMode::FP32, state.data(), true};
    REQUIRE_THROWS_AS(run_attention_forward(ctx), std::invalid_argument);
}

TEST_CASE("Deprecated GPU backward refuses to run instead of returning wrong gradients",
          "[attention][gpu]") {
    ForwardFixture f;
    AttentionContext ctx = f.make();
    REQUIRE_THROWS_AS(run_attention_backward(ctx), std::runtime_error);
}
#endif

#include <random>
#include <catch2/benchmark/catch_benchmark.hpp>

namespace {

// Sequential double-precision recurrence, independent of the chunked implementation:
//   S_t = gamma * S_{t-1} + phi(K_t)^T V_t      (state updated before the read)
//   O_t = phi(Q_t) S_t
struct ReferenceResult {
    std::vector<double> O;
    std::vector<double> S;
};

double phi(double x) { return x > 0.0 ? x + 1.0 : std::exp(x); }

ReferenceResult sequential_reference(const std::vector<float>& Q, const std::vector<float>& K,
                                     const std::vector<float>& V, const std::vector<float>& S0,
                                     size_t B, size_t T, size_t D, double gamma) {
    ReferenceResult r;
    r.O.assign(B * T * D, 0.0);
    r.S.assign(S0.begin(), S0.end());
    for (size_t b = 0; b < B; ++b) {
        double* S = &r.S[b * D * D];
        for (size_t t = 0; t < T; ++t) {
            const size_t off = (b * T + t) * D;
            for (size_t i = 0; i < D; ++i) {
                const double k = phi(K[off + i]);
                for (size_t j = 0; j < D; ++j) S[i * D + j] = gamma * S[i * D + j] + k * V[off + j];
            }
            for (size_t j = 0; j < D; ++j) {
                double o = 0.0;
                for (size_t i = 0; i < D; ++i) o += phi(Q[off + i]) * S[i * D + j];
                r.O[off + j] = o;
            }
        }
    }
    return r;
}

std::vector<float> random_floats(size_t n, unsigned seed, float scale) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(gen);
    return v;
}

#if defined(USE_CUDA) || defined(USE_HIP)
struct DeviceBuffer {
    float* ptr = nullptr;
    size_t count;
    explicit DeviceBuffer(const std::vector<float>& host) : count(host.size()) {
        CHECK_GPU_ERROR(gpuMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(float)));
        CHECK_GPU_ERROR(gpuMemcpy(ptr, host.data(), count * sizeof(float), gpuMemcpyHostToDevice));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (ptr) gpuFree(ptr); }
    void download(std::vector<float>& host) const {
        CHECK_GPU_ERROR(gpuDeviceSynchronize());
        CHECK_GPU_ERROR(gpuMemcpy(host.data(), ptr, count * sizeof(float), gpuMemcpyDeviceToHost));
    }
};
#endif

struct ForwardRun {
    std::vector<float> Q, K, V, O, S;
    size_t B, T, D;

    ForwardRun(size_t b, size_t t, size_t d, unsigned seed)
        : Q(random_floats(b * t * d, seed, 1.5f)), K(random_floats(b * t * d, seed + 1, 1.5f)),
          V(random_floats(b * t * d, seed + 2, 1.0f)), O(b * t * d, 0.0f), S(b * d * d, 0.0f),
          B(b), T(t), D(d) {}

    // Runs forward over [t0, t0 + len) of the stored sequence, carrying S between calls.
    void run(size_t t0, size_t len, float gamma) {
        std::vector<float> q, k, v, o(B * len * D);
        for (size_t b = 0; b < B; ++b) {
            const size_t src = (b * T + t0) * D;
            q.insert(q.end(), Q.begin() + src, Q.begin() + src + len * D);
            k.insert(k.end(), K.begin() + src, K.begin() + src + len * D);
            v.insert(v.end(), V.begin() + src, V.begin() + src + len * D);
        }
        AttentionContext ctx;
        ctx.decay_factor = gamma;
#if defined(USE_CUDA) || defined(USE_HIP)
        // GPU kernels read device memory: stage inputs and the carried state up, copy
        // outputs and the new state back, so the same tests exercise the device path.
        DeviceBuffer dq(q), dk(k), dv(v), dout(o), dstate(S);
        auto desc = [&](DeviceBuffer& d) {
            return TensorDescriptor{{B, len, D}, {}, PrecisionMode::FP32, d.ptr, false};
        };
        ctx.Q = desc(dq); ctx.K = desc(dk); ctx.V = desc(dv); ctx.O = desc(dout);
        ctx.S = TensorDescriptor{{B, D, D}, {}, PrecisionMode::FP32, dstate.ptr, false};
        run_attention_forward(ctx);
        dout.download(o);
        dstate.download(S);
#else
        auto desc = [&](std::vector<float>& x) {
            return TensorDescriptor{{B, len, D}, {}, PrecisionMode::FP32, x.data(), true};
        };
        ctx.Q = desc(q); ctx.K = desc(k); ctx.V = desc(v); ctx.O = desc(o);
        ctx.S = TensorDescriptor{{B, D, D}, {}, PrecisionMode::FP32, S.data(), true};
        run_attention_forward(ctx);
#endif
        for (size_t b = 0; b < B; ++b) {
            std::copy(o.begin() + b * len * D, o.begin() + (b + 1) * len * D,
                      O.begin() + (b * T + t0) * D);
        }
    }
};

void require_close(const std::vector<float>& actual, const std::vector<double>& expected, const char* what,
                   double abs_tol = 2e-4) {
    REQUIRE(actual.size() == expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        const double tol = abs_tol + 2e-4 * std::abs(expected[i]);
        INFO(what << "[" << i << "] actual=" << actual[i] << " expected=" << expected[i]);
        REQUIRE(std::abs(actual[i] - expected[i]) <= tol);
    }
}

} // namespace

TEST_CASE("Forward matches the sequential recurrence across chunk boundaries", "[attention_forward]") {
    // The CPU path works in 64-step chunks; probe lengths on and around the boundary.
    const size_t B = 2, D = 4;
    for (size_t T : {size_t{1}, size_t{2}, size_t{63}, size_t{64}, size_t{65}, size_t{127},
                     size_t{128}, size_t{129}, size_t{200}}) {
        for (float gamma : {0.0f, 0.5f, 0.9f, 0.99f, 1.0f}) {
            INFO("T=" << T << " gamma=" << gamma);
            ForwardRun run(B, T, D, 1234u + static_cast<unsigned>(T));
            run.run(0, T, gamma);
            auto ref = sequential_reference(run.Q, run.K, run.V, std::vector<float>(B * D * D, 0.0f),
                                            B, T, D, gamma);
            require_close(run.O, ref.O, "O");
            require_close(run.S, ref.S, "S");
        }
    }
}

TEST_CASE("Forward carries state across calls", "[attention_forward][state]") {
    const size_t B = 2, T = 150, D = 8;
    const float gamma = 0.95f;

    ForwardRun whole(B, T, D, 99u);
    whole.run(0, T, gamma);

    // Same data in uneven pieces that straddle chunk boundaries.
    ForwardRun pieces(B, T, D, 99u);
    pieces.run(0, 30, gamma);
    pieces.run(30, 64, gamma);
    pieces.run(94, 1, gamma);
    pieces.run(95, 55, gamma);

    auto ref = sequential_reference(whole.Q, whole.K, whole.V, std::vector<float>(B * D * D, 0.0f),
                                    B, T, D, gamma);
    require_close(whole.O, ref.O, "whole O");
    require_close(pieces.O, ref.O, "pieces O");
    require_close(pieces.S, ref.S, "pieces S");
}

TEST_CASE("Forward continues from a nonzero initial state", "[attention_forward][state]") {
    const size_t B = 1, T = 70, D = 4;
    ForwardRun run(B, T, D, 7u);
    run.S = random_floats(B * D * D, 31u, 0.5f);
    const std::vector<float> S0 = run.S;
    run.run(0, T, 0.9f);
    auto ref = sequential_reference(run.Q, run.K, run.V, S0, B, T, D, 0.9);
    require_close(run.O, ref.O, "O");
    require_close(run.S, ref.S, "S");
}

TEST_CASE("Forward flushes underflowing state to zero", "[attention_forward]") {
    // phi(K) is tiny (exp of a large negative number) and V is tiny, so the product
    // underflows float; the state must be exactly zero, not a subnormal.
    const size_t B = 1, T = 8, D = 2;
    ForwardRun run(B, T, D, 5u);
    std::fill(run.K.begin(), run.K.end(), -60.0f);
    std::fill(run.V.begin(), run.V.end(), 1e-20f);
    run.run(0, T, 0.5f);
    for (float s : run.S) {
        REQUIRE((s == 0.0f || std::abs(s) >= std::numeric_limits<float>::min()));
    }
}

TEST_CASE("Forward propagates NaN inputs instead of hiding them", "[attention_forward][nan]") {
    // -ffast-math lets the compiler assume no NaN; a poisoned input must still surface in the
    // output and state so callers can detect it.
    const size_t B = 1, T = 8, D = 4;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    ForwardRun run(B, T, D, 11u);
    run.V[3 * D + 1] = nan;
    run.run(0, T, 0.9f);
    bool output_has_nan = false, state_has_nan = false;
    for (size_t t = 3; t < T; ++t) {
        output_has_nan = output_has_nan || std::isnan(run.O[t * D + 1]);
    }
    for (float s : run.S) state_has_nan = state_has_nan || std::isnan(s);
    REQUIRE(output_has_nan);
    REQUIRE(state_has_nan);
    // Rows before the poisoned step are unaffected.
    for (size_t i = 0; i < 3 * D; ++i) REQUIRE(!std::isnan(run.O[i]));
}

TEST_CASE("Non-finite decay is rejected", "[attention][validation][nan]") {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (float gamma : {nan, inf, -inf}) {
        ForwardRun run(1, 4, 2, 3u);
        REQUIRE_THROWS_AS(run.run(0, 4, gamma), std::invalid_argument);
    }
}

namespace {

// One forward call over [B, T, D] split into H heads of D/H columns each. S is [B*H, Dh, Dh]
// and is read and written in place. head_decay (H values) overrides gamma when not null.
void forward_heads(const std::vector<float>& Q, const std::vector<float>& K, const std::vector<float>& V,
                   std::vector<float>& O, std::vector<float>& S, size_t B, size_t T, size_t D, size_t H,
                   float gamma, const std::vector<float>* head_decay = nullptr) {
    const size_t Dh = D / H;
    AttentionContext ctx;
    ctx.decay_factor = gamma;
    ctx.num_heads = H;
#if defined(USE_CUDA) || defined(USE_HIP)
    DeviceBuffer dq(Q), dk(K), dv(V), dout(O), dstate(S);
    std::vector<float> hd = head_decay ? *head_decay : std::vector<float>(H, gamma);
    DeviceBuffer ddecay(hd);
    auto desc = [&](DeviceBuffer& d) {
        return TensorDescriptor{{B, T, D}, {}, PrecisionMode::FP32, d.ptr, false};
    };
    ctx.Q = desc(dq); ctx.K = desc(dk); ctx.V = desc(dv); ctx.O = desc(dout);
    ctx.S = TensorDescriptor{{B * H, Dh, Dh}, {}, PrecisionMode::FP32, dstate.ptr, false};
    if (head_decay) ctx.head_decay = ddecay.ptr;
    run_attention_forward(ctx);
    dout.download(O);
    dstate.download(S);
#else
    std::vector<float> q = Q, k = K, v = V;
    auto desc = [&](std::vector<float>& x) {
        return TensorDescriptor{{B, T, D}, {}, PrecisionMode::FP32, x.data(), true};
    };
    ctx.Q = desc(q); ctx.K = desc(k); ctx.V = desc(v); ctx.O = desc(O);
    ctx.S = TensorDescriptor{{B * H, Dh, Dh}, {}, PrecisionMode::FP32, S.data(), true};
    if (head_decay) ctx.head_decay = head_decay->data();
    run_attention_forward(ctx);
#endif
}

// Column block [h*Dh, (h+1)*Dh) of every token, as a [B, T, Dh] tensor.
std::vector<float> head_slice(const std::vector<float>& x, size_t B, size_t T, size_t D, size_t h, size_t Dh) {
    std::vector<float> out(B * T * Dh);
    for (size_t row = 0; row < B * T; ++row) {
        std::copy(x.begin() + row * D + h * Dh, x.begin() + row * D + (h + 1) * Dh, out.begin() + row * Dh);
    }
    return out;
}

} // namespace

TEST_CASE("Multi-head forward equals independent per-head recurrences", "[attention_forward][heads]") {
    const size_t B = 2, T = 150, H = 3, Dh = 4, D = H * Dh;
    const std::vector<float> decay = {0.5f, 0.9f, 0.99f};
    const auto Q = random_floats(B * T * D, 11u, 1.5f);
    const auto K = random_floats(B * T * D, 12u, 1.5f);
    const auto V = random_floats(B * T * D, 13u, 1.0f);
    std::vector<float> O(B * T * D, 0.0f), S(B * H * Dh * Dh, 0.0f);
    forward_heads(Q, K, V, O, S, B, T, D, H, 0.0f, &decay);

    for (size_t h = 0; h < H; ++h) {
        const auto q = head_slice(Q, B, T, D, h, Dh), k = head_slice(K, B, T, D, h, Dh),
                   v = head_slice(V, B, T, D, h, Dh);
        const auto ref = sequential_reference(q, k, v, std::vector<float>(B * Dh * Dh, 0.0f), B, T, Dh, decay[h]);
        require_close(head_slice(O, B, T, D, h, Dh), ref.O, "head output");
        for (size_t b = 0; b < B; ++b) {
            std::vector<float> got(S.begin() + (b * H + h) * Dh * Dh, S.begin() + (b * H + h + 1) * Dh * Dh);
            std::vector<double> want(ref.S.begin() + b * Dh * Dh, ref.S.begin() + (b + 1) * Dh * Dh);
            require_close(got, want, "head state");
        }
    }
}

TEST_CASE("Multi-head forward with a shared decay and carried state", "[attention_forward][heads][state]") {
    const size_t B = 1, T = 130, H = 2, Dh = 8, D = H * Dh;
    const auto Q = random_floats(B * T * D, 21u, 1.0f);
    const auto K = random_floats(B * T * D, 22u, 1.0f);
    const auto V = random_floats(B * T * D, 23u, 1.0f);
    std::vector<float> whole(B * T * D, 0.0f), S_whole(B * H * Dh * Dh, 0.0f);
    forward_heads(Q, K, V, whole, S_whole, B, T, D, H, 0.95f);

    // Same sequence in two calls; the state buffer is the only thing carried across.
    const size_t split = 61;
    std::vector<float> S(B * H * Dh * Dh, 0.0f), first(split * D), second((T - split) * D);
    const std::vector<float> q1(Q.begin(), Q.begin() + split * D), k1(K.begin(), K.begin() + split * D),
        v1(V.begin(), V.begin() + split * D), q2(Q.begin() + split * D, Q.end()),
        k2(K.begin() + split * D, K.end()), v2(V.begin() + split * D, V.end());
    forward_heads(q1, k1, v1, first, S, B, split, D, H, 0.95f);
    forward_heads(q2, k2, v2, second, S, B, T - split, D, H, 0.95f);

    std::vector<float> joined = first;
    joined.insert(joined.end(), second.begin(), second.end());
    for (size_t i = 0; i < joined.size(); ++i) REQUIRE_THAT(joined[i], Catch::Matchers::WithinAbs(whole[i], 1e-4f));
    for (size_t i = 0; i < S.size(); ++i) REQUIRE_THAT(S[i], Catch::Matchers::WithinAbs(S_whole[i], 1e-4f));
}

TEST_CASE("Forward matches the reference across head sizes and super-block boundaries",
          "[attention_forward][heads][shapes]") {
    // head_dim 300 and 520 select the wider GPU tile variants; 5000 tokens cross the 4096-token
    // super-block boundary; 40 and 100 are not multiples of the feature tile.
    struct Shape { size_t B, T, H, Dh; };
    for (Shape sh : {Shape{2, 130, 1, 300}, Shape{1, 70, 1, 520}, Shape{2, 90, 2, 40}, Shape{1, 200, 3, 100},
                     Shape{1, 5000, 2, 8}}) {
        const size_t D = sh.H * sh.Dh;
        INFO("B=" << sh.B << " T=" << sh.T << " H=" << sh.H << " Dh=" << sh.Dh);
        const auto Q = random_floats(sh.B * sh.T * D, 31u, 0.5f);
        const auto K = random_floats(sh.B * sh.T * D, 32u, 0.5f);
        const auto V = random_floats(sh.B * sh.T * D, 33u, 1.0f);
        std::vector<float> O(sh.B * sh.T * D, 0.0f), S(sh.B * sh.H * sh.Dh * sh.Dh, 0.0f);
        forward_heads(Q, K, V, O, S, sh.B, sh.T, D, sh.H, 0.97f);
        for (size_t h = 0; h < sh.H; ++h) {
            const auto q = head_slice(Q, sh.B, sh.T, D, h, sh.Dh), k = head_slice(K, sh.B, sh.T, D, h, sh.Dh),
                       v = head_slice(V, sh.B, sh.T, D, h, sh.Dh);
            const auto ref = sequential_reference(q, k, v, std::vector<float>(sh.B * sh.Dh * sh.Dh, 0.0f),
                                                  sh.B, sh.T, sh.Dh, 0.97);
            // Float32 sums over up to 520 terms with heavy cancellation; a few 1e-4 is rounding, not error.
            require_close(head_slice(O, sh.B, sh.T, D, h, sh.Dh), ref.O, "output", 2e-3);
        }
    }
}

TEST_CASE("Multi-head contexts are validated", "[attention][validation][heads]") {
    const size_t B = 1, T = 4, D = 6;
    std::vector<float> x(B * T * D, 0.1f), O(B * T * D, 0.0f);
    auto make = [&](size_t H, size_t s0, size_t s1, size_t s2, std::vector<float>& S) {
        AttentionContext ctx;
        auto desc = [&](std::vector<float>& v) {
            return TensorDescriptor{{B, T, D}, {}, PrecisionMode::FP32, v.data(), true};
        };
        ctx.Q = desc(x); ctx.K = desc(x); ctx.V = desc(x); ctx.O = desc(O);
        ctx.S = TensorDescriptor{{s0, s1, s2}, {}, PrecisionMode::FP32, S.data(), true};
        ctx.num_heads = H;
        return ctx;
    };
    std::vector<float> S(64, 0.0f);
#if !defined(USE_CUDA) && !defined(USE_HIP)
    SECTION("d_model must divide by num_heads") {
        auto ctx = make(4, 4, 1, 1, S);
        REQUIRE_THROWS_AS(run_attention_forward(ctx), std::invalid_argument);
    }
    SECTION("state must be [batch * heads, head_dim, head_dim]") {
        auto ctx = make(2, 1, 3, 3, S);
        REQUIRE_THROWS_AS(run_attention_forward(ctx), std::invalid_argument);
    }
    SECTION("zero heads") {
        auto ctx = make(0, 1, 6, 6, S);
        REQUIRE_THROWS_AS(run_attention_forward(ctx), std::invalid_argument);
    }
    SECTION("per-head decay outside [0, 1]") {
        auto ctx = make(2, 2, 3, 3, S);
        std::vector<float> bad = {0.5f, 1.5f};
        ctx.head_decay = bad.data();
        REQUIRE_THROWS_AS(run_attention_forward(ctx), std::invalid_argument);
    }
#endif
    (void)make;
}

#if !defined(USE_CUDA) && !defined(USE_HIP)
namespace {

struct BackwardRun {
    std::vector<float> Q, K, V, dO, dQ, dK, dV;
    size_t T, D;
    float raw_w;

    BackwardRun(size_t t, size_t d, unsigned seed, float w)
        : Q(random_floats(t * d, seed, 1.0f)), K(random_floats(t * d, seed + 1, 1.0f)),
          V(random_floats(t * d, seed + 2, 1.0f)), dO(random_floats(t * d, seed + 3, 1.0f)),
          dQ(t * d), dK(t * d), dV(t * d), T(t), D(d), raw_w(w) {}

    void run() {
        float d_w = 0.0f, d_gamma = 0.0f;
        subq::AttentionBackwardContext<float> ctx;
        ctx.Q = Q.data(); ctx.K = K.data(); ctx.V = V.data(); ctx.dO = dO.data();
        ctx.dQ = dQ.data(); ctx.dK = dK.data(); ctx.dV = dV.data();
        ctx.raw_decay_w = raw_w;
        ctx.d_raw_decay_w = &d_w;
        ctx.d_gamma = &d_gamma;
        ctx.batch_size = 1; ctx.num_heads = 1; ctx.seq_len = T; ctx.head_dim = D;
        subq::subquadratic_attention_backward(ctx);
    }
};

// Loss = sum(dO * O) from the double-precision sequential reference.
double reference_loss(const BackwardRun& r, const std::vector<float>& K, const std::vector<float>& V) {
    const double gamma = 1.0 / (1.0 + std::exp(-static_cast<double>(r.raw_w)));
    auto ref = sequential_reference(r.Q, K, V, std::vector<float>(r.D * r.D, 0.0f), 1, r.T, r.D, gamma);
    double loss = 0.0;
    for (size_t i = 0; i < ref.O.size(); ++i) loss += static_cast<double>(r.dO[i]) * ref.O[i];
    return loss;
}

} // namespace

TEST_CASE("Backward matches finite differences on a long sequence", "[attention_backward][long]") {
    // Long enough that the backward checkpoint stride grows beyond the minimum chunk.
    const size_t T = 6000, D = 2;
    BackwardRun run(T, D, 77u, 0.7f);
    run.run();
    for (size_t idx : {size_t{0}, size_t{1}, size_t{2 * 63 + 1}, size_t{2 * 64}, size_t{2 * 2999},
                       size_t{2 * 5999 + 1}}) {
        const float eps = 1e-2f;
        auto V_plus = run.V, V_minus = run.V;
        V_plus[idx] += eps; V_minus[idx] -= eps;
        const double fd_v = (reference_loss(run, run.K, V_plus) - reference_loss(run, run.K, V_minus)) / (2.0 * eps);
        INFO("dV idx=" << idx << " analytic=" << run.dV[idx] << " fd=" << fd_v);
        REQUIRE(std::abs(run.dV[idx] - fd_v) <= 2e-3 + 2e-3 * std::abs(fd_v));

        auto K_plus = run.K, K_minus = run.K;
        K_plus[idx] += eps; K_minus[idx] -= eps;
        const double fd_k = (reference_loss(run, K_plus, run.V) - reference_loss(run, K_minus, run.V)) / (2.0 * eps);
        INFO("dK idx=" << idx << " analytic=" << run.dK[idx] << " fd=" << fd_k);
        REQUIRE(std::abs(run.dK[idx] - fd_k) <= 2e-2 + 2e-2 * std::abs(fd_k));
    }
}

// Hidden from ctest; measure peak working set externally.
TEST_CASE("CPU backward memory, seq 65536, d_model 256", "[.][membench]") {
    BackwardRun run(65536, 256, 5u, 0.5f);
    run.run();
    REQUIRE(std::isfinite(run.dV[0]));
}

// Hidden from ctest; run with: test_attention "[bench]"
TEST_CASE("CPU forward latency, batch 1, seq 1024, d_model 256", "[.][bench]") {
    ForwardRun run(1, 1024, 256, 3u);
    BENCHMARK("run_attention_forward (1 x 1024 x 256)") {
        run.run(0, 1024, 0.99f);
        return run.O[0];
    };
}

#endif // !USE_CUDA && !USE_HIP
