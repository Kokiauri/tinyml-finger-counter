/*
 * train.cpp: train the model on the 64x64 finger images.
 *
 * The model right now is just:
 *     image (4096 pixels) -> Dense -> 6 scores (logits) -> softmax -> probabilities
 * (This is called softmax regression.) Later, conv layers get added with
 * model.add(...) before the Dense, and the training loop below doesn't change:
 * forward through all layers, backward through all layers in reverse, update
 * all parameters.
 *
 * Training in one sentence: show the model images, measure how wrong it is (loss),
 * compute which direction to move each weight to be less wrong (gradients), move
 * the weights a small step that way, repeat.
 *
 * Usage (from cpp/): ./build/train [folder containing train/ and test/]
 */
#include <algorithm> // std::shuffle
#include <cstdio>    // std::printf, std::fprintf
#include <exception> // std::exception
#include <numeric>   // std::iota
#include <random>    // std::mt19937
#include <string>

#include "dataset.h"
#include "layers.h"

// Hyperparameters: settings we choose, as opposed to weights the model learns.
constexpr int H = 64, W = 64;
constexpr int IN = H * W;  // inputs: one per pixel
constexpr int OUT = 6;     // classes: 0..5 fingers
constexpr int EPOCHS = 5;  // how many times we go through the whole training set
constexpr int BATCH = 32;  // images per weight update (a "mini-batch")
constexpr float LR = 0.05f; // learning rate: how big a step each update takes

// The class with the highest score is the prediction ("argmax").
// std::max_element returns an iterator (a position) to the biggest element;
// subtracting begin() turns that position into an index.
// (No need to apply softmax first: softmax keeps the order.)
static int argmax(const Vec &v) {
    return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

// Fraction of images the model currently classifies correctly.
// Forward pass only, no learning.
static float accuracy(Model &model, const Dataset &ds) {
    Vec x(IN);
    int correct = 0;
    for (int i = 0; i < ds.size(); i++) {
        ds.get(i, x);
        if (argmax(model.forward(x)) == ds.labels[i]) correct++;
    }
    return static_cast<float>(correct) / ds.size(); // cast first, or int/int rounds down to 0
}

// The actual program. main() below only wraps it to catch errors.
// argc = number of command-line arguments (including the program name),
// argv = the arguments as strings. "./build/train foo" -> argc=2, argv[1]="foo".
static int run(int argc, char **argv) {
    // ---- load data ----
    std::string dir = argc > 1 ? argv[1] : "../data/external/fingers-counter/datasets/fingers_64x64";
    Dataset train = Dataset::load(dir + "/train", H, W);
    Dataset test = Dataset::load(dir + "/test", H, W);
    std::printf("train %d, test %d images of %dx%d\n", train.size(), test.size(), W, H);

    // ---- build the model ----
    // 'new Dense(...)' creates the layer on the heap; model.add takes ownership
    // and deletes it when the model goes away (see Model in layers.h).
    Model model;
    model.add(new Dense(IN, OUT));
    SoftmaxCrossEntropy xent(OUT);

    // We shuffle a list of indices [0, 1, 2, ..., n-1] instead of the images
    // themselves: moving 18000 ints is much cheaper than moving 18000 images.
    // std::iota fills it with 0, 1, 2, ...
    std::vector<int> idx(train.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(0); // fixed seed -> same run every time, easier to compare changes

    Vec x(IN); // current image

    // ---- training loop ----
    for (int epoch = 1; epoch <= EPOCHS; epoch++) {
        // New random order every epoch. Why shuffle at all? If the data were in
        // some order (e.g. all 0-finger images first), batches of only one class
        // would push the weights back and forth instead of toward something
        // that works for all classes.
        std::shuffle(idx.begin(), idx.end(), rng);
        double total_loss = 0.0; // double: adding 18000 floats one by one loses precision

        // Walk through the shuffled data in chunks of BATCH. The last batch may
        // be smaller (18000 / 32 doesn't divide evenly), hence std::min for end.
        for (int start = 0; start < train.size(); start += BATCH) {
            int end = std::min(start + BATCH, train.size());

            // backward() uses +=, so clear the leftovers from the last batch.
            model.zero_grad();

            for (int s = start; s < end; s++) {
                int i = idx[s];   // which image (shuffled order)
                train.get(i, x);  // pixels -> floats in [0, 1]
                // forward: image -> scores -> probabilities + loss
                total_loss += xent.forward(model.forward(x), train.labels[i]);
                // backward: loss -> last layer -> ... -> first layer (chain rule)
                model.backward(xent.backward());
            }

            // SGD update, exactly like micrograd's  p.data -= lr * p.grad.
            // Minus because the gradient points uphill (loss increases) and we
            // want to go downhill. The grads hold the SUM over the batch, so
            // divide by the batch size to get the average. That way LR means
            // the same thing for any batch size.
            float step = LR / (end - start);
            for (Param p : model.parameters()) {
                Vec &value = *p.value, &grad = *p.grad; // short names for the two vectors
                for (size_t k = 0; k < value.size(); k++) value[k] -= step * grad[k];
            }
        }

        // Loss: average over the epoch, should go down.
        // Train acc vs test acc: if train is much higher than test, the model
        // memorizes the training images instead of learning fingers (overfitting).
        std::printf("epoch %d  loss %.4f  train acc %.3f  test acc %.3f\n", epoch,
                    total_loss / train.size(), accuracy(model, train), accuracy(model, test));
    }
    return 0;
}

int main(int argc, char **argv) {
    // Errors (missing folder, unreadable image, ...) are thrown as exceptions
    // from deep inside Dataset::load. Catching them here prints a readable
    // message instead of the program just aborting.
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
