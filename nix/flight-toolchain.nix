# The toolchain the bare-metal flight checks build with: rust-overlay's
# prebuilt compiler and `rust-std` for the Cortex-M target, which the
# nixpkgs `rustc` does not ship. It is the workspace's `rust-version`, and
# evaluation fails if that drifts from the nixpkgs `rustc` the other checks
# use.
#
# `cargoBuild` is the only way the flight checks run cargo. crate-layers
# leaves dev-dependencies out of its CasADi rule because a plain
# `cargo build -p <package>` never builds them, so it fails evaluation for
# arguments that would build tests, examples or benches, or the whole
# workspace, and so pull dev-dependencies (mercury, CasADi) in.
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
  # Flags that make cargo build dev-dependencies, or every package.
  devTargetFlags = [
    "--workspace"
    "--all"
    "--all-targets"
    "--tests"
    "--test"
    "--benches"
    "--bench"
    "--examples"
    "--example"
  ];
  checkedArgs =
    args:
    let
      tokens = builtins.filter (t: t != "") (lib.splitString " " args);
      flag = token: builtins.head (lib.splitString "=" token);
      bad = builtins.filter (token: builtins.elem (flag token) devTargetFlags) tokens;
    in
    assert lib.assertMsg (bad == [ ])
      "flight checks: `cargo build ${args}` would build dev-dependencies (${toString bad}); build packages with -p only";
    assert lib.assertMsg (builtins.elem "-p" tokens)
      "flight checks: `cargo build ${args}` names no package; without -p cargo builds the whole workspace";
    args;
in
assert lib.assertMsg (lib.versions.majorMinor pkgs.rustc.version == rustVersion)
  "flight checks: nixpkgs rustc ${pkgs.rustc.version} is not the workspace rust-version ${rustVersion}";
{
  inherit target checkedArgs;
  craneLib = (crane.mkLib pkgs).overrideToolchain toolchain;
  # `cargo build` of the given packages for the target: never their tests,
  # examples or benches.
  cargoBuild = args: "cargo build ${checkedArgs args}";
}
