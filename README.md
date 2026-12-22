# cnn-engine

A small CNN trained in PyTorch, quantized to int8, and run on an ESP32-S3 by a
hand-written C99 inference engine (no ML libraries). Demo task: hand-gesture
recognition (finger count 0–5, rock-paper-scissors) from the board's camera.

```
python/    capture, training, quantization, eval scripts + notebooks
c/         inference engine + bridge exercise (plain C99, Makefile)
firmware/  ESP-IDF project for the XIAO ESP32-S3 Sense
data/      datasets (gitignored)
models/    exported weights (gitignored)
```

## Setup

Everything comes from `flake.nix`, pinned by `flake.lock`. There are two shells
because ESP-IDF brings its own Python environment, which would clash with the ML one.

| Shell | Command | Contents |
|---|---|---|
| ML + C | `nix develop` | Python 3.12 (torch CPU, torchvision, opencv, sklearn, jupyter, …), gcc, clang/clangd, make, gdb, valgrind, bear, ruff, basedpyright, v4l-utils, picocom |
| ESP | `nix develop .#esp` | ESP-IDF v5.5.2 for esp32s3: `idf.py`, Xtensa toolchain, esptool, component manager |

Notes:

- **First build is slow.** OpenCV compiles from source once (the cached build has no
  GUI backend, so `cv2.imshow` would fail). Everything else comes from the binary cache.
- **nixpkgs is pinned to 25.11**, not unstable: it's the newest channel where
  Python 3.12 torch is prebuilt. On unstable, torch for 3.12 would compile for hours.
- **Torch is CPU-only.** nixpkgs only builds CUDA when `cudaSupport` is set, and it isn't.
- **Jupyter / jupynvim:** start `nvim` from inside `nix develop` (or let direnv load
  it) so it finds the shell's kernel. Check with `jupyter kernelspec list`.
- **C compiler:** `cc`/`gcc` is gcc; clang is there for clangd, clang-format and
  cross-checking. Run `bear -- make` in `c/` to generate `compile_commands.json` for clangd.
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
make -C c debug && ./c/build/hello

nix develop .#esp
cp -r $IDF_PATH/examples/get-started/hello_world /tmp/hello_world
cd /tmp/hello_world && idf.py set-target esp32s3 && idf.py build
```
