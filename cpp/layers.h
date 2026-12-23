/*
 * layers.h: the building blocks of the network, as classes.
 * (Declarations only; the code is in layers.cpp.)
 *
 * How this maps to what you know:
 *
 *   micrograd                       PyTorch                     here
 *   ---------                       -------                     ----
 *   Value (one number)              Tensor (many numbers)       Vec (std::vector<float>)
 *   Neuron / Layer / MLP            nn.Linear, nn.Sequential    Dense, Model
 *   Module.parameters()             model.parameters()          Model::parameters()
 *   Module.zero_grad()              optimizer.zero_grad()       Model::zero_grad()
 *   loss.backward() (automatic)     loss.backward() (automatic) backward() per layer, written by hand
 *
 * The big difference: micrograd and PyTorch build a graph during the forward
 * pass and walk it backward automatically (autograd). Here, each layer class has
 * a hand-written backward() and the Model calls them in reverse order.
 * That is the same as writing a custom torch.autograd.Function: you provide
 * forward and backward yourself.
 *
 * Why not micrograd's one-object-per-number design? A dense layer on a 64x64
 * image already does 6 * 4096 = 24,576 multiplications per image. As Value objects,
 * that's ~50,000 heap objects per image, and conv layers would need millions.
 * Far too slow, and it would never fit on the ESP32. So, like PyTorch, a layer works
 * on whole arrays at once.
 *
 * Rules for everything in this file (so it can run on the ESP32 later):
 *   - No OpenCV here. OpenCV is a laptop-only tool (dataset.cpp).
 *   - Memory is allocated only in constructors. forward() and backward() only
 *     write into vectors that already have the right size, so they never
 *     allocate. (parameters() and zero_grad() do build small lists, but
 *     training only runs on the laptop. The board only calls forward().)
 */
#pragma once // include guard: if this file is #included twice, skip the second copy

#include <memory> // std::unique_ptr
#include <vector> // std::vector

// A shorter name for "array of floats that knows its own size".
// std::vector<float> is C++'s resizable array: v.size() gives the length,
// v[i] accesses element i, and it frees its memory automatically (no free()).
using Vec = std::vector<float>;

// A parameter = the numbers we train + their gradients, side by side.
// Like a micrograd Value has .data and .grad, but for a whole array.
// They are pointers (*) because they point INTO a layer's own W/dW vectors:
// the optimizer changes the real weights through them, not copies.
struct Param {
    Vec *value;
    Vec *grad;
};

// ---------------------------------------------------------------------------
// Layer: the base class every layer inherits from (like torch.nn.Module).
//
// 'virtual' means "subclasses provide their own version". Model holds a list of
// Layer pointers and calls layer->forward(x); C++ looks up at runtime whether
// that layer is a Dense, a Conv, ... and runs the right forward().
// '= 0' means "pure virtual": Layer itself has no forward(), every subclass
// must write one (like an abstract method).
// ---------------------------------------------------------------------------
class Layer {
public:
    // Virtual destructor: needed whenever you delete a subclass through a
    // base-class pointer (Model does), so the subclass's vectors get freed too.
    virtual ~Layer() = default;

    // Compute the output from input x and return it. The layer also remembers
    // what backward() will need (for Dense: a copy of x).
    // 'const Vec &x' = pass by reference (no copy of 4096 floats), and const
    // = forward() promises not to modify the caller's x.
    // Returns a reference to the layer's own output vector (again: no copy).
    virtual const Vec &forward(const Vec &x) = 0;

    // Given dL/d(output), ADD (+=) this layer's parameter gradients into its
    // grad vectors and return dL/d(input), for the layer before it (chain rule).
    // Must be called after forward(), because it uses what forward() saved.
    virtual const Vec &backward(const Vec &dy) = 0;

    // The layer's trainable parameters. Default: none (ReLU, pooling, ...).
    // Not pure virtual, so layers without parameters don't need to write it.
    virtual std::vector<Param> parameters() { return {}; }
};

// ---------------------------------------------------------------------------
// Dense (fully connected) layer: y = W x + b      (PyTorch: nn.Linear)
//
// W is an out x in matrix, stored flat row by row ("row-major"): row o,
// column i is W[o * in + i]. Example with in=3, out=2:
//     W = [ w00 w01 w02 | w10 w11 w12 ]   ->   W[1*3 + 2] is w12
// Row o holds all the weights that feed output o.
// ---------------------------------------------------------------------------
class Dense : public Layer { // ': public Layer' = Dense is a kind of Layer
public:
    // Constructor: runs when you create a Dense(4096, 6). Allocates W, b, the
    // grads and the buffers, and fills W with small random numbers.
    // 'seed' makes the random init repeatable.
    Dense(int in, int out, unsigned seed = 0);

    // 'override' = "this replaces the virtual function from Layer". The
    // compiler errors if the signature doesn't match, which catches typos.
    const Vec &forward(const Vec &x) override;
    const Vec &backward(const Vec &dy) override;
    std::vector<Param> parameters() override;

    // Public so gradcheck and the optimizer can reach them directly.
    // (Real libraries hide these behind getters; that's not worth it here.)
    int in, out;
    Vec W, b;   // weights [out*in] and biases [out]
    Vec dW, db; // their gradients, same sizes. Accumulated with +=.

private: // only Dense's own functions can touch these
    // Trailing underscore = "member variable" (a common naming habit).
    Vec x_;  // copy of the last input; backward needs it for dW
    Vec y_;  // output buffer [out], returned by forward
    Vec dx_; // input-gradient buffer [in], returned by backward
};

// ---------------------------------------------------------------------------
// Softmax + cross-entropy loss       (PyTorch: nn.CrossEntropyLoss)
//
//     probs = softmax(logits)        raw scores -> probabilities that sum to 1
//     loss  = -log(probs[label])     0 if the true class gets probability 1,
//                                    large if it gets ~0
//
// Not a Layer: it takes the label too, and it returns a single number.
// It is one class (not Softmax + CrossEntropy separately) because the combined
// gradient is much simpler than either one alone (see the TODO in layers.cpp).
// ---------------------------------------------------------------------------
class SoftmaxCrossEntropy {
public:
    explicit SoftmaxCrossEntropy(int n); // explicit: no accidental conversion from int

    // Returns the loss. Saves probs and label for backward().
    float forward(const Vec &logits, int label);

    // Returns dL/dlogits, to feed into the last layer's backward().
    const Vec &backward();

    // The probabilities from the last forward(), e.g. to show "73% sure it's 3".
    const Vec &probs() const { return probs_; } // 'const' at the end: doesn't change the object

private:
    Vec probs_;   // [n]
    Vec dlogits_; // [n]
    int label_ = 0;
};

// ---------------------------------------------------------------------------
// Model: a list of layers, run in order    (PyTorch: nn.Sequential, micrograd: MLP)
// ---------------------------------------------------------------------------
class Model {
public:
    // Add a layer at the end. Model takes ownership: it deletes the layer
    // when the Model itself is destroyed (that's what unique_ptr does, see below).
    // Usage: model.add(new Dense(4096, 6));
    void add(Layer *layer);

    // x -> layer 1 -> layer 2 -> ... -> returns the last layer's output.
    const Vec &forward(const Vec &x);

    // dL/d(output) -> last layer -> ... -> first layer. Chain rule, step by step.
    void backward(const Vec &dy);

    // All trainable parameters of all layers in one list (like micrograd's parameters()).
    std::vector<Param> parameters();

    // Set every gradient to 0. Needed because backward() uses +=.
    void zero_grad();

private:
    // A vector of unique_ptr<Layer>. A unique_ptr is a pointer that owns
    // what it points to and deletes it automatically. No manual 'delete', no leaks.
    // It holds Layer pointers (not Layer objects) so it can mix Dense, Conv, ...
    std::vector<std::unique_ptr<Layer>> layers_;
};
