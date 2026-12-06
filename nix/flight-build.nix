# Builds every flight crate (`world = "flight"` in nix/crate-layers.nix)
# for a bare-metal Cortex-M target with no `std` and no allocator, so a
# flight crate that reaches for either fails here instead of on hardware.
# The nixpkgs `rustc` ships no `rust-std` for the target, so this uses
# rust-overlay's prebuilt toolchain at the workspace's `rust-version`,
# which evaluation checks against the nixpkgs `rustc` the other checks use.
{
  pkgs,
  crane,
  src,
  flightCrates,
}:

let
  inherit (pkgs) lib;
  target = "thumbv7em-none-eabihf";
  rustVersion = (lib.importTOML (src + "/Cargo.toml")).workspace.package.rust-version;
  toolchain = pkgs.rust-bin.stable."${rustVersion}.0".minimal.override { targets = [ target ]; };
  craneLib = (crane.mkLib pkgs).overrideToolchain toolchain;
in
# With no `-p`, cargo would build the whole workspace, host crates too.
assert lib.assertMsg (flightCrates != [ ]) "flight-build: crate-layers lists no flight crates";
assert lib.assertMsg (lib.versions.majorMinor pkgs.rustc.version == rustVersion)
  "flight-build: nixpkgs rustc ${pkgs.rustc.version} is not the workspace rust-version ${rustVersion}";
craneLib.buildPackage {
  pname = "flight-build";
  version = "0";
  src = craneLib.cleanCargoSource src;
  strictDeps = true;
  # Only the flight crates' own dependencies are built, so caching a
  # separate dependency layer would save little.
  cargoArtifacts = null;
  cargoExtraArgs = "--locked --target ${target} ${
    lib.concatMapStringsSep " " (c: "-p ${c}") flightCrates
  }";
  doCheck = false;
}
