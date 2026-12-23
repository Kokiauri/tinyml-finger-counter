/*
 * dataset.h: load a folder of images into memory, with OpenCV. Laptop only.
 *
 * Right now that's the Kaggle fingers set:
 *     data/external/fingers-counter/datasets/fingers_64x64/{train,test}/<uuid>_<count><L|R>.png
 * The label (finger count) comes from the filename. Your own board-camera images
 * will come later as data/raw/<session>/<label>/NNNN.pgm (see TODO, Week 2);
 * load() will need a second way to find the label then.
 */
#pragma once

#include <string>
#include <vector>

#include "layers.h" // for Vec

class Dataset {
public:
    // Reads every .png/.pgm in 'dir' as grayscale. Every image must be h x w.
    // Throws std::runtime_error with a message if something is wrong; the
    // program then stops and prints it (see main() in train.cpp).
    // 'static' member function: called on the class, not on an object:
    //     Dataset train = Dataset::load("...");
    static Dataset load(const std::string &dir, int h, int w);

    int size() const { return static_cast<int>(labels.size()); }

    // Copies image i into out (h*w floats in [0, 1], i.e. pixel / 255).
    // The network works on floats, and 0..1 keeps the numbers small (see the
    // weight-init comment in layers.cpp for why that matters).
    void get(int i, Vec &out) const;

    int h = 0, w = 0;
    std::vector<unsigned char> labels; // finger count 0..5, one per image
    // All images back to back, as bytes (0..255). Image i starts at index i*h*w.
    // Bytes instead of floats: 4x less memory (74 MB vs 295 MB for 18000 images).
    std::vector<unsigned char> pixels;
};
