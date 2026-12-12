{
  description = "Schwarzschild black hole — Manim CE visualization";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
    in {
      devShells = forAllSystems (system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          python = pkgs.python3.withPackages (ps: with ps; [
            manim
            numpy
            opencv4
            pillow
          ]);
          texlive = pkgs.texlive.withPackages (ps: with ps; [
            scheme-medium
            standalone
            preview
          ]);
        in {
          default = pkgs.mkShell {
            packages = [
              python
              pkgs.ffmpeg
              texlive
            ];

            shellHook = ''
              export PYTHONPATH="$PWD''${PYTHONPATH:+:$PYTHONPATH}"
              echo "Manim CE environment"
            '';
          };
        });
    };
}
