{
  description = "cnn-engine: int8 CNN inference engine for ESP32-S3 (gesture recognition demo)";

  inputs = {
    # nixos-25.11 is the newest channel whose python312 torch/torchvision are in the binary cache
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";
    esp-dev = {
      url = "github:mirrexagon/nixpkgs-esp-dev";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    { nixpkgs, esp-dev, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };

      # default opencv has no GUI backend; GTK3 makes imshow work (built from source once).
      # The Python package is the full C++ library with Python bindings on top, so this one
      # build serves both `import cv2` and C++ (#include <opencv2/...>, pkg-config opencv4).
      opencv = pkgs.python312Packages.opencv4.override { enableGtk3 = true; };

      python = pkgs.python312.withPackages (ps: [
        ps.numpy
        opencv
        ps.scikit-learn
        ps.matplotlib
        ps.torch # CPU build: nixpkgs only enables CUDA with config.cudaSupport
        ps.torchvision
        ps.pyserial
        ps.pillow
        ps.tqdm
        ps.graphviz
        ps.jupyter
        ps.ipykernel
        ps.ipython
      ]);
    in
    {
      devShells.${system} = {
        # ML (training, capture, quantization) + C++ (engine, training, OpenCV tools)
        default = pkgs.mkShell {
          packages = [
            python
            pkgs.graphviz
            pkgs.ruff
            pkgs.basedpyright

            # gcc/g++ come from mkShell's stdenv; clang is for clangd/clang-format and
            # cross-checking warnings, it does not replace `cc`/`c++`
            pkgs.clang
            pkgs.clang-tools
            pkgs.gnumake
            pkgs.pkg-config # finds OpenCV's compiler/linker flags: pkg-config --cflags --libs opencv4
            opencv
            pkgs.gdb
            pkgs.valgrind
            pkgs.bear

            pkgs.git
            pkgs.v4l-utils
            pkgs.picocom
          ];
        };

        # ESP-IDF for the XIAO ESP32-S3. Kept separate: IDF ships its own python env
        esp = pkgs.mkShell {
          packages = [
            esp-dev.packages.${system}.esp-idf-esp32s3
            pkgs.picocom
          ];
        };
      };
    };
}
