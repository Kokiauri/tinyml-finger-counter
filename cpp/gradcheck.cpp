/*
 * gradcheck.cpp: are the gradients from the backward() functions correct?
 *
 * The idea (same as in micrograd): a derivative is "how much does the loss
 * change if I nudge this one number a tiny bit". We can measure that directly:
 *
 *     numerical grad of p  ≈  ( L(p + eps) - L(p - eps) ) / (2 * eps)
 *
 * This is slow (two full forward passes per parameter) but almost impossible to
 * get wrong, because it only uses forward(). backward() is fast but easy to get
 * wrong. So we compute both and compare them. If they agree for every
 * parameter, backward() is correct.
 *
 * We use a tiny layer (10 inputs, 6 outputs) with random numbers, so it runs
 * instantly. Bugs in the formulas show up at any size.
 * When you add a new layer type (ReLU, conv, ...), add a check for it here.
 */
#include <algorithm> // std::max
#include <cmath>     // std::fabs
#include <cstdio>    // std::printf
#include <limits>    // std::numeric_limits
#include <random>

#include "layers.h"

// constexpr = a constant known at compile time (C++'s typed replacement for
// #define). The 'f' suffix (1e-2f) makes it a float instead of a double.
constexpr int IN = 10;       // inputs to the dense layer
constexpr int OUT = 6;       // outputs = classes (0..5 fingers)
constexpr float EPS = 1e-2f; // the nudge size
constexpr float TOL = 1e-2f; // max allowed relative error to count as "ok"
// Why such loose numbers (micrograd used ~1e-7)? Everything here is float, with
// only ~7 significant digits. L(p+eps) - L(p-eps) subtracts two almost equal
// numbers, so most of those digits cancel out. A bigger eps means a bigger
// difference, so less rounding noise. A real bug gives errors near 1, not 1e-3.

constexpr int LABEL = 2; // pretend the true class is "2 fingers"

// Full forward pass: input -> dense -> loss. Returns the loss.
// Takes the objects by reference (&) so it uses the real layer, not a copy,
// and therefore sees our nudges to its weights.
static float loss(Dense &dense, SoftmaxCrossEntropy &xent, const Vec &x) {
    return xent.forward(dense.forward(x), LABEL);
}

// Check one group of numbers, e.g. all of W.
//   name:  label for printing ("W", "b", "x")
//   p:     the numbers we nudge (by reference, so changing p[k] changes the real W)
//   grad:  what backward() said the gradients are
//   f:     "compute the loss". It's a template parameter, so any function-like
//          thing works. We pass a lambda (see main) that runs loss() with the
//          right objects.
// Returns the worst relative error found.
template <typename LossFn>
static float check(const char *name, Vec &p, const Vec &grad, LossFn f) {
    float worst = 0.0f, biggest = 0.0f;
    for (size_t k = 0; k < p.size(); k++) {
        float orig = p[k];
        p[k] = orig + EPS; // nudge up, measure
        float lp = f();
        p[k] = orig - EPS; // nudge down, measure
        float lm = f();
        p[k] = orig;       // put it back! otherwise later checks use a changed W

        float num = (lp - lm) / (2.0f * EPS); // the numerical gradient

        // Relative error: |a - b| / (|a| + |b|). "Relative" so that a gradient of
        // 100 vs 100.1 counts as close, while 0.001 vs 0.002 counts as far.
        // std::max(..., 1e-2f): if both gradients are tiny (say 1e-6 vs 3e-6), the
        // ratio would look huge even though both are basically zero, so the
        // denominator is never allowed below 1e-2.
        float rel = std::fabs(grad[k] - num) / std::max(std::fabs(grad[k]) + std::fabs(num), 1e-2f);
        worst = std::max(worst, rel);
        biggest = std::max({biggest, std::fabs(grad[k]), std::fabs(num)}); // {} = max of a list
    }
    // If every gradient is zero, both sides "agree" (0 == 0), but with random
    // inputs that can only mean a function isn't implemented yet.
    if (biggest < 1e-6f) {
        std::printf("  %-3s all gradients are zero  FAIL\n", name);
        return std::numeric_limits<float>::infinity();
    }
    // printf formats: %-3s = string, left-aligned in 3 chars; %.2e = scientific
    // notation with 2 decimals (1.11e-03). cond ? a : b = "a if cond, else b".
    std::printf("  %-3s max rel error %.2e  %s\n", name, worst, worst < TOL ? "ok" : "FAIL");
    return worst;
}

int main() {
    // Random input in [-1, 1]. The weights get random values from Dense's
    // constructor; we also randomize b (it starts at 0) so its effect is tested too.
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    Vec x(IN);
    for (float &v : x) v = dist(rng);

    Dense dense(IN, OUT, /*seed=*/1);
    for (float &v : dense.b) v = dist(rng);
    SoftmaxCrossEntropy xent(OUT);

    // Step 1: the analytic gradients, i.e. one forward + one backward pass,
    // exactly like one training step in train.cpp. dense.dW and dense.db start
    // at 0 (constructor), which matters because backward() uses +=.
    std::printf("loss %.4f\n", loss(dense, xent, x));
    // backward() returns a reference to dense's internal dx_ buffer. We copy it
    // into our own Vec, because the nudging below runs forward() many times and
    // we want to keep this result.
    Vec dx = dense.backward(xent.backward());

    // Step 2: compare each group against the numerical gradients.
    // [&] { ... } is a lambda: a small unnamed function written inline. [&] means
    // it can use the local variables (dense, xent, x) by reference, so it sees
    // the nudges that check() makes to them.
    auto f = [&] { return loss(dense, xent, x); };
    // We check x too: dL/dx isn't used to update anything here, but later the
    // conv layers in front of the dense layer need it to get their gradients.
    bool fail = false;
    fail |= check("W", dense.W, dense.dW, f) >= TOL; // |= : once true, stays true
    fail |= check("b", dense.b, dense.db, f) >= TOL;
    fail |= check("x", x, dx, f) >= TOL;
    std::printf(fail ? "gradcheck FAILED\n" : "gradcheck passed\n");
    return fail ? 1 : 0; // exit code: 0 = success, 1 = failure (shells and make can check it)
}
