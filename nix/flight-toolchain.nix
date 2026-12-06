# The toolchain the bare-metal flight checks build with: rust-overlay's
# prebuilt compiler and `rust-std` for the Cortex-M target, which the
# nixpkgs `rustc` does not ship. It is the workspace's `rust-version`, and
# evaluation fails if that drifts from the nixpkgs `rustc` the other checks
# use.
{
  pkgs,
  crane,
  src,
}:

let
  inherit (pkgs) lib;
  target = "thumbv7em-none-eabihf";
  rustVersion = (lib.importTOML (src + "/Cargo.toml")).workspace.package.rust-version;
  toolchain = pkgs.rust-bin.stable."${rustVersion}.0".minimal.override { targets = [ target ]; };
in
assert lib.assertMsg (lib.versions.majorMinor pkgs.rustc.version == rustVersion)
  "flight checks: nixpkgs rustc ${pkgs.rustc.version} is not the workspace rust-version ${rustVersion}";
{
  inherit target;
  craneLib = (crane.mkLib pkgs).overrideToolchain toolchain;
}
