# cnn-engine

TinyML finger counter: a small CNN trained in PyTorch, quantized to int8 with
ESP-PPQ, and run on a battery-powered XIAO ESP32-S3 Sense with ESP-DL. The board
camera sees a hand, the model counts the fingers (0–5), and that many of 5 LEDs
light up. Everything after the camera runs on the board.

```
laptop:  board-camera images → train (PyTorch) → quantize + export (ESP-PPQ) → .espdl
board:   camera → crop/gray/64×64 → ESP-DL model → argmax → LEDs     (C++, ESP-IDF)
```

Phase 2 (optional): an own int8 inference engine in C++ for the same model,
compared against ESP-DL. The earlier from-scratch C++ training engine is parked
on the `archive/cpp-training-engine` branch.

```
python/    training (train_fingers.py), export, labeling tool, plots
firmware/  ESP-IDF project for the XIAO ESP32-S3 Sense (C++)
data/      datasets (gitignored)
models/    exported weights (gitignored)
```

## Setup

Everything comes from `flake.nix`, pinned by `flake.lock`. There are two shells
because ESP-IDF brings its own Python environment, which would clash with the ML one.

| Shell | Command | Contents |
|---|---|---|
| ML | `nix develop` | Python 3.12 (torch CPU, torchvision, opencv, sklearn, jupyter, …), gcc, clang/clangd, make, gdb, valgrind, bear, ruff, basedpyright, v4l-utils, picocom |
| ESP | `nix develop .#esp` | ESP-IDF v5.5.2 for esp32s3: `idf.py`, Xtensa toolchain, esptool, component manager |

Notes:

- **First build is slow.** OpenCV compiles from source once (the cached build has no
  GUI backend, so `cv2.imshow` would fail). Everything else comes from the binary cache.
- **Don't import `cv2` and `torch` in the same script.** Multi-threaded torch then hangs
  forever (see notes.md). Training scripts read images with Pillow instead.
- **nixpkgs is pinned to 25.11**, not unstable: it's the newest channel where
  Python 3.12 torch is prebuilt. On unstable, torch for 3.12 would compile for hours.
- **Torch is CPU-only.** nixpkgs only builds CUDA when `cudaSupport` is set, and it isn't.
- **Jupyter / jupynvim:** start `nvim` from inside `nix develop` (or let direnv load
  it) so it finds the shell's kernel. Check with `jupyter kernelspec list`.
- **Firmware C++:** built with ESP-IDF's own toolchain in `nix develop .#esp`. For clangd,
  point it at the `compile_commands.json` that `idf.py build` writes into `firmware/build/`.
- **direnv (optional):** `.envrc` contains `use flake`. Run `direnv allow` once and the
  ML shell loads automatically on `cd`. Use `nix develop .#esp` for firmware work.

### System config (NixOS, one time)

In your NixOS configuration:

```nix
users.users.<you>.extraGroups = [ "video" "dialout" ];  # webcam + /dev/ttyACM0
programs.direnv.enable = true;                          # optional, includes nix-direnv
```

Then `sudo nixos-rebuild switch` and log out/in for the groups to take effect.

### Sanity checks

```sh
nix develop
python python/check_env.py        # torch ... cuda: False, opencv GTK+/V4L2 lines
python python/check_webcam.py     # frame shape: (480, 640, 3)
jupyter kernelspec list
python python/train_fingers.py    # ~3 min on CPU, saves models/fingers_cnn.pt

nix develop .#esp
cp -r $IDF_PATH/examples/get-started/hello_world /tmp/hello_world
cd /tmp/hello_world && idf.py set-target esp32s3 && idf.py build
```
