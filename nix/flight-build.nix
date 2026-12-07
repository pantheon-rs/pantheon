# Builds every flight crate (`world = "flight"` in nix/crate-layers.nix)
# for a bare-metal Cortex-M target with no `std` and no allocator, so a
# flight crate that reaches for either fails here instead of on hardware.
{
  pkgs,
  crane,
  src,
  flightCrates,
}:

let
  inherit (pkgs) lib;
  inherit (import ./flight-toolchain.nix { inherit pkgs crane src; }) target craneLib checkedArgs;
in
# With no `-p`, cargo would build the whole workspace, host crates too.
assert lib.assertMsg (flightCrates != [ ]) "flight-build: crate-layers lists no flight crates";
craneLib.buildPackage {
  pname = "flight-build";
  version = "0";
  src = craneLib.cleanCargoSource src;
  strictDeps = true;
  # Only the flight crates' own dependencies are built, so caching a
  # separate dependency layer would save little.
  cargoArtifacts = null;
  # crane runs `cargo build --release` with these; `checkedArgs` fails
  # evaluation if they would build dev-dependencies.
  cargoExtraArgs = checkedArgs "--locked --target ${target} ${
    lib.concatMapStringsSep " " (c: "-p ${c}") flightCrates
  }";
  # No `cargo test`: that would build the dev-dependencies.
  doCheck = false;
}
