CC = gcc
CFLAGS = -std=c99 -Wall -Wextra -Wpedantic
BUILD = build

SRCS = hello.c
BIN = $(BUILD)/hello

.PHONY: all debug clean

all: CFLAGS += -O2
all: $(BIN)

# sanitizers need a clean build: `make clean debug` when switching from `make`
debug: CFLAGS += -O0 -g -fsanitize=address,undefined -fno-omit-frame-pointer
debug: LDFLAGS += -fsanitize=address,undefined
debug: $(BIN)

$(BIN): $(SRCS) | $(BUILD)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)
