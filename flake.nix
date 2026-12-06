{
  description = "pantheon: Rust monorepo for pantheon-rs";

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
    let
      # Checks that need no CasADi: formatting and the crate dependency
      # direction. These run on every system.
      portable = flake-utils.lib.eachDefaultSystem (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
          formatter = import ./nix/formatter.nix {
            inherit pkgs treefmt-nix;
            projectRootFile = "flake.nix";
          };
        in
        {
          checks = {
            formatting = formatter.config.build.check self;
            crate-layers = import ./nix/crate-layers.nix {
              inherit pkgs;
              root = ./.;
            };
            crate-wiring = import ./nix/crate-wiring.nix {
              inherit pkgs;
              root = ./.;
            };
          };
          formatter = formatter.config.build.wrapper;
        }
      );

      # The prebuilt CasADi archive pinned in nix/casadi.nix is x86_64-linux.
      workspace = flake-utils.lib.eachSystem [ "x86_64-linux" ] (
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
            inherit craneLib;
            inherit (packages) commonArgs cargoArtifacts workspace;
          };
          site = import ./nix/site.nix {
            inherit pkgs;
            rustdoc = checks.docs;
          };
        in
        {
          packages = {
            default = packages.workspace;
            inherit casadi site;
          };
          checks = checks // {
            inherit site;
          };
          devShells = import ./nix/dev-shells.nix {
            inherit pkgs formatter casadi;
          };
        }
      );
    in
    nixpkgs.lib.recursiveUpdate portable workspace;
}
