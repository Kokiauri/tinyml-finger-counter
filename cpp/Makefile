# Makefile: how to build the programs. `make` reads this and runs only the
# commands whose inputs changed since the last build.
#
#   make              optimized build (fast; use for training)
#   make debug        slow build with sanitizers: crashes with a clear message on
#                     out-of-bounds access, use of freed memory, int overflow...
#                     Use it when something behaves strangely.
#   make clean        delete build/
#
# A rule looks like:
#     target: prerequisites
#     <TAB>command
# "To make target, first make sure the prerequisites exist, then run the command.
#  Rerun it only if a prerequisite is newer than the target."

# Variables. (Comments go on their own line: "X = a  # note" would make X
# equal to "a  " with the trailing spaces.)
# CXX: the C++ compiler. CXXFLAGS: C++17 standard + as many warnings as possible.
CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -Wpedantic
BUILD = build

# OpenCV is a big library split into modules; we only need core (cv::Mat) and
# imgcodecs (reading image files). pkg-config knows where nix put the headers
# and libraries and prints the right compiler flags (-I...) and linker flags
# (-L... -lopencv_core ...). $(shell ...) runs a command and pastes its output.
OPENCV_CFLAGS = $(shell pkg-config --cflags opencv4)
OPENCV_LIBS = -lopencv_core -lopencv_imgcodecs $(filter -L%,$(shell pkg-config --libs opencv4))

# The programs, and all headers (if a header changes, rebuild everything).
BINS = $(BUILD)/hello $(BUILD)/train $(BUILD)/gradcheck
HDRS = $(wildcard *.h)

# These are command names, not files that get built.
.PHONY: all debug clean

# The first target is what plain `make` builds.
# "all: CXXFLAGS += -O2" adds -O2 (optimize) only when building through 'all'.
all: CXXFLAGS += -O2
all: $(BINS)

# sanitizers need a clean build: `make clean debug` when switching from `make`
# (make only looks at timestamps, so it doesn't know the flags changed)
debug: CXXFLAGS += -O0 -g -fsanitize=address,undefined -fno-omit-frame-pointer
# the nix cc wrapper adds -D_FORTIFY_SOURCE, which warns at -O0
debug: export NIX_HARDENING_ENABLE := $(filter-out fortify fortify3,$(NIX_HARDENING_ENABLE))
debug: LDFLAGS += -fsanitize=address,undefined
debug: $(BINS)

# Which .cpp files make up each program, and which need OpenCV.
# gradcheck deliberately doesn't use OpenCV: layers.cpp must work without it,
# because OpenCV won't exist on the ESP32.
$(BUILD)/hello: hello.cpp
$(BUILD)/hello: LDLIBS = $(OPENCV_LIBS)
$(BUILD)/train: train.cpp layers.cpp dataset.cpp
$(BUILD)/train: LDLIBS = $(OPENCV_LIBS)
$(BUILD)/gradcheck: gradcheck.cpp layers.cpp

# One recipe for all programs. Automatic variables:
#   $@                   the target, e.g. build/train
#   $^                   all prerequisites (the .cpp files above + headers + ...)
#   $(filter %.cpp,$^)   only the .cpp files (headers aren't compiled on their own)
# "| $(BUILD)" = build/ must exist, but its timestamp doesn't trigger rebuilds.
$(BINS): $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(OPENCV_CFLAGS) $(filter %.cpp,$^) -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)
