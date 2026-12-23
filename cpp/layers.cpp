#include "layers.h"

#include <cmath>  // std::exp, std::log, std::sqrt
#include <random> // std::mt19937, std::uniform_real_distribution

// TODO(you): four functions in this file are stubs, so everything compiles and
// runs but nothing learns: Dense::forward, Dense::backward,
// SoftmaxCrossEntropy::forward and SoftmaxCrossEntropy::backward.
// Fill them in, then (from cpp/):
//     make debug && ./build/gradcheck     (must say "gradcheck passed")
//     make clean all && ./build/train     (loss should drop, accuracy should rise)
// Do the forwards first, then the backwards.
//
// About the stub code you'll replace: it writes something harmless (y = b,
// uniform probs, zero grads) so the programs run instead of using garbage.
// (void)dy; just tells the compiler "I know dy is unused, don't warn". It
// does nothing at runtime. Delete it once you use dy.

// ===========================================================================
// Dense
// ===========================================================================

// Constructor. The part after ':' is the "member initializer list": it builds
// each member directly with these arguments, before the { body } runs.
// Vec(n) = a vector of n zeros, so every buffer has its final size from the start.
Dense::Dense(int in, int out, unsigned seed)
    : in(in), out(out),
      W(out * in), b(out), dW(out * in), db(out),
      x_(in), y_(out), dx_(in) {
    // Random, not zero: if all weights started equal, all outputs would get
    // identical gradients and stay identical forever ("symmetry").
    // Small: an output is a sum of 'in' terms (4096 for an image). With weights
    // in [-1, 1] the outputs would be huge, softmax would give ~0 and ~1, and
    // the gradients would almost vanish. Scaling by 1/sqrt(in) keeps outputs ~1.
    // (He init, for conv + ReLU layers later, is the same idea with a different factor.)
    //
    // C++ random numbers come in two parts: a generator (mt19937, makes random
    // bits from the seed) and a distribution (turns the bits into floats in a range).
    std::mt19937 rng(seed);
    float scale = 1.0f / std::sqrt(static_cast<float>(in)); // static_cast<float> = C's (float)
    std::uniform_real_distribution<float> dist(-scale, scale);
    // Range-for: "for each element w in W". The & makes w a reference to the
    // element itself, so assigning to w changes W. Without &, w would be a copy.
    for (float &w : W) w = dist(rng);
    // b stays 0 (from the initializer list): fine for biases.
}

const Vec &Dense::forward(const Vec &x) {
    x_ = x; // save the input for backward(). Same size, so this copies without allocating.

    // TODO: y_[o] = b[o] + sum over i of W[o * in + i] * x[i]
    // Hint: two nested loops, outer over o (outputs), inner over i (inputs).
    // Sum into a local float, then store it in y_[o].
    y_ = b; // stub
    return y_;
}

const Vec &Dense::backward(const Vec &dy) {
    // TODO: the dense-layer gradients from Week 1 (dW = δ xᵀ, db = δ, dx = Wᵀ δ,
    // with δ = dy and x = x_, the input saved by forward()).
    // Remember: dW and db use += (gradients add up over a batch), dx_ uses =.
    // Hint: translate each formula into loops over o and i. For each one, ask
    // which index the result has (dW[o*in+i]? db[o]? dx_[i]?) and what gets
    // summed over.
    (void)dy;
    for (float &g : dx_) g = 0.0f; // stub
    return dx_;
}

std::vector<Param> Dense::parameters() {
    // {&W, &dW} builds a Param from the addresses of our own vectors.
    // The outer {} builds the std::vector<Param> with two elements.
    return {{&W, &dW}, {&b, &db}};
}

// ===========================================================================
// SoftmaxCrossEntropy
// ===========================================================================

SoftmaxCrossEntropy::SoftmaxCrossEntropy(int n) : probs_(n), dlogits_(n) {}

float SoftmaxCrossEntropy::forward(const Vec &logits, int label) {
    label_ = label; // backward needs to know which class was correct
    int n = static_cast<int>(logits.size());

    // TODO: probs_[k] = exp(logits[k]) / sum of exp(logits[j]); return -log(probs_[label]).
    // Subtract the max logit before exp, or std::exp overflows to inf for big logits.
    // (Why is subtracting a constant allowed? Worth knowing for the presentation.)
    // Hint: three passes over k: find the max, compute exps + their sum, divide.
    for (int k = 0; k < n; k++) probs_[k] = 1.0f / n; // stub: "every class equally likely"
    return -std::log(probs_[label]);
}

const Vec &SoftmaxCrossEntropy::backward() {
    // TODO: dL/dlogits, from the on-paper derivation, using probs_ and label_
    // (both saved by forward). One loop, one line inside.
    for (float &g : dlogits_) g = 0.0f; // stub
    return dlogits_;
}

// ===========================================================================
// Model
// ===========================================================================

// layers_.emplace_back(layer) wraps the raw pointer in a unique_ptr and appends
// it. From here on the unique_ptr owns the layer and deletes it when the Model
// goes away.
void Model::add(Layer *layer) { layers_.emplace_back(layer); }

const Vec &Model::forward(const Vec &x) {
    // A pointer, not a reference: a reference can't be re-pointed to another
    // vector, but we need 'h' to follow along from layer to layer.
    const Vec *h = &x;
    for (auto &layer : layers_) h = &layer->forward(*h); // 'auto' = let the compiler figure
                                                         // out the type (unique_ptr<Layer>)
    return *h; // *h = "the vector h points to"
}

void Model::backward(const Vec &dy) {
    const Vec *g = &dy;
    // Reverse order: the last layer's backward runs first (chain rule).
    // rbegin()/rend() are iterators that walk the vector backwards;
    // (*it) is the unique_ptr, (*it)->backward calls the layer.
    for (auto it = layers_.rbegin(); it != layers_.rend(); ++it) g = &(*it)->backward(*g);
    // The final g is dL/d(image), which nobody needs. Computing it wastes a
    // little time on the first layer; simple beats fast here.
}

std::vector<Param> Model::parameters() {
    std::vector<Param> all;
    for (auto &layer : layers_)
        for (Param p : layer->parameters()) all.push_back(p);
    return all;
}

void Model::zero_grad() {
    for (Param p : parameters())
        for (float &g : *p.grad) g = 0.0f; // *p.grad = the grad vector p points to
}
