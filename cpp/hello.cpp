// Sanity check: the C++ compiler works and OpenCV is found and links.
#include <cstdio>

#include <opencv2/core.hpp>

int main() {
    std::printf("hello from c++%ld, opencv %s\n", (__cplusplus / 100) % 100, CV_VERSION);
    return 0;
}
