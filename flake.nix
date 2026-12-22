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

      python = pkgs.python312.withPackages (ps: [
        ps.numpy
        # default opencv has no GUI backend; GTK3 makes cv2.imshow work (built from source once)
        (ps.opencv4.override { enableGtk3 = true; })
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
        # ML (training, capture, quantization) + C (inference engine)
        default = pkgs.mkShell {
          packages = [
            python
            pkgs.graphviz
            pkgs.ruff
            pkgs.basedpyright

            # gcc comes from mkShell's stdenv; clang is for clangd/clang-format and
            # cross-checking warnings, it does not replace `cc`
            pkgs.clang
            pkgs.clang-tools
            pkgs.gnumake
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
