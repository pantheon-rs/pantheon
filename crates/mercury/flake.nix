{
  description = "Mercury: write-once numeric/symbolic modeling for pantheon-rs, on CasADi";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    treefmt-nix.url = "github:numtide/treefmt-nix";
    crane.url = "github:ipetkov/crane";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      treefmt-nix,
      crane,
    }:
    # The prebuilt CasADi archive pinned in nix/casadi.nix is x86_64-linux.
    flake-utils.lib.eachSystem [ "x86_64-linux" ] (
      system:
      let
        pkgs = import nixpkgs { inherit system; };
        casadi = import ./nix/casadi.nix { inherit pkgs; };
        craneLib = crane.mkLib pkgs;
        formatter = import ./nix/formatter.nix {
          inherit pkgs treefmt-nix;
          projectRootFile = "flake.nix";
        };
        packages = import ./nix/packages.nix {
          inherit pkgs craneLib casadi;
          src = ./.;
        };
        checks = import ./nix/checks.nix {
          inherit
            self
            craneLib
            formatter
            ;
          inherit (packages) commonArgs cargoArtifacts mercury;
        };
        devShells = import ./nix/dev-shells.nix {
          inherit pkgs formatter casadi;
        };
      in
      {
        packages = {
          default = packages.mercury;
          inherit (packages) mercury;
          inherit casadi;
        };
        inherit checks devShells;
        formatter = formatter.config.build.wrapper;
      }
    );
}
