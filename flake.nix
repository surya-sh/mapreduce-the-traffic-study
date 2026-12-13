{
  description = "MapReduce the Traffic: stable performative prediction on Manhattan traffic, on Hadoop";

  inputs = {
    # Hadoop, Python, Rust and the data tools: the nixos-26.05 revision the study ran on,
    # so its results reproduce with the same library versions.
    nixpkgs-study.url = "github:NixOS/nixpkgs/26f4107e47e3ad0ffd0db220469ba83b6f6d96e8";
  };

  outputs =
    { nixpkgs-study, ... }:
    let
      systems = [
        "aarch64-darwin"
        "aarch64-linux"
        "x86_64-linux"
      ];
      forAll = f: nixpkgs-study.lib.genAttrs systems (system: f (import nixpkgs-study { inherit system; }));
      parts =
        study:
        let
          inherit (study) lib;
          hadoop = import ./nix/hadoop.nix {
            pkgs = study;
            inherit lib;
          };
          python = import ./nix/python.nix {
            pkgs = study;
            inherit lib;
            inherit (hadoop) hadoop;
          };

          # Serves data/viz on localhost:8765 for the map demo (`python3 -m viz --open`).
          viz-server = study.writeShellApplication {
            name = "viz-server";
            runtimeInputs = [
              study.gitMinimal
              study.python3
            ];
            text = ''
              top=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
              mkdir -p "$top/data/viz"
              exec python3 -m http.server 8765 --bind 127.0.0.1 --directory "$top/data/viz"
            '';
          };

          write-requirements = study.writeShellApplication {
            name = "write-requirements";
            text = ''cat ${python.requirements} > requirements.txt'';
          };
        in
        {
          inherit
            hadoop
            python
            viz-server
            write-requirements
            ;
        };
    in
    {
      packages = forAll (
        study:
        let
          p = parts study;
        in
        {
          inherit (p.hadoop) hadoop;
          inherit (p) viz-server write-requirements;
        }
      );

      apps = forAll (study: {
        write-requirements = {
          type = "app";
          program = "${(parts study).write-requirements}/bin/write-requirements";
        };
      });

      # Fails when the committed requirements.txt is out of date.
      checks = forAll (study: {
        requirements = study.runCommand "requirements-up-to-date" { } ''
          diff -u ${./requirements.txt} ${(parts study).python.requirements}
          touch $out
        '';
      });

      devShells = forAll (
        study:
        let
          p = parts study;
        in
        {
          default = study.mkShell {
            packages = [
              # The verified deployment job (core/, driver/)
              study.cargo
              study.rustc
              # Study
              p.python.python
              p.hadoop.hadoop
              p.hadoop.jdk
              p.hadoop.hadoop-up
              p.hadoop.hadoop-down
              p.viz-server
              study.ruff
              # Data
              study.curl
              study.unzip
              study.duckdb
              study.jq
              study.git
            ];
            shellHook = ''
              export TRAFFIC_RAW=''${TRAFFIC_RAW:-''${XDG_STATE_HOME:-$HOME/.local/state}/mapreduce-the-traffic/raw}
            '';
          };
        }
      );
    };
}
