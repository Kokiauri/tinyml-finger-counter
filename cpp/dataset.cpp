#include "dataset.h"

#include <algorithm>  // std::sort
#include <filesystem> // listing files in a folder (C++17)
#include <stdexcept>  // std::runtime_error

#include <opencv2/imgcodecs.hpp> // cv::imread

namespace fs = std::filesystem; // short alias, so we can write fs::path

Dataset Dataset::load(const std::string &dir, int h, int w) {
    // 1. Collect the image paths.
    std::vector<fs::path> files;
    // directory_iterator throws if dir doesn't exist, with the path in the message.
    for (const auto &entry : fs::directory_iterator(dir)) {
        std::string ext = entry.path().extension().string(); // ".png"
        if (ext == ".png" || ext == ".pgm") files.push_back(entry.path());
    }
    if (files.empty()) throw std::runtime_error("no .png/.pgm images in " + dir);
    // The OS lists files in no particular order. Sorting makes every run load
    // them the same way, so results are repeatable.
    std::sort(files.begin(), files.end());

    // 2. Read them. reserve() allocates the final size once up front, instead of
    //    the vectors growing (and copying themselves) again and again in the loop.
    Dataset ds;
    ds.h = h;
    ds.w = w;
    ds.labels.reserve(files.size());
    ds.pixels.reserve(files.size() * h * w);

    for (const fs::path &p : files) {
        // cv::Mat is OpenCV's image type: rows x cols of pixels, plus metadata.
        // IMREAD_GRAYSCALE converts color images to 1 byte per pixel.
        cv::Mat img = cv::imread(p.string(), cv::IMREAD_GRAYSCALE);
        if (img.empty()) throw std::runtime_error("can't read " + p.string());
        if (img.rows != h || img.cols != w)
            throw std::runtime_error(p.string() + " is " + std::to_string(img.cols) + "x" +
                                     std::to_string(img.rows) + ", expected " +
                                     std::to_string(w) + "x" + std::to_string(h));

        // Label from the filename: stem "…_3L" -> second-to-last character '3'.
        // Characters are numbers in C++: '3' - '0' = 3.
        std::string stem = p.stem().string();
        int label = stem.size() >= 2 ? stem[stem.size() - 2] - '0' : -1;
        if (label < 0 || label > 5) throw std::runtime_error("no finger count in name " + p.string());
        ds.labels.push_back(static_cast<unsigned char>(label));

        // img.data points to the first pixel; a freshly loaded image stores its
        // rows back to back ("continuous"), so all h*w pixels can be copied at once.
        // insert(at end, from, to) appends that range to our big pixel array.
        ds.pixels.insert(ds.pixels.end(), img.data, img.data + h * w);
    }
    return ds;
}

void Dataset::get(int i, Vec &out) const {
    const unsigned char *src = pixels.data() + static_cast<size_t>(i) * h * w; // first pixel of image i
    // 255.0f, not 255: byte / int would be integer division (always 0, except 255 / 255).
    for (int k = 0; k < h * w; k++) out[k] = src[k] / 255.0f;
}
