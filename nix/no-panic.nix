# Links nix/no-panic/main.rs, a bare-metal binary that calls every public
# `f64` entry point of the flight crates and whose panic handler calls a
# symbol that does not exist. The release build (opt-level 3, the default
# profile) drops every panic path the optimizer can prove unreachable, so
# the link succeeds only if none is left: an index, slice or assertion
# that could fail fails this check instead of a flight computer.
#
# The probe is copied into crates/ inside the build only, so it shares the
# workspace's lockfile without being a crate of the workspace.
{
  pkgs,
  crane,
  src,
}:

let
  inherit (import ./flight-toolchain.nix { inherit pkgs crane src; }) target craneLib;
  probe = "crates/no-panic-probe";
in
craneLib.mkCargoDerivation {
  pname = "no-panic";
  version = "0";
  src = craneLib.cleanCargoSource src;
  strictDeps = true;
  cargoArtifacts = null;
  cargoVendorDir = craneLib.vendorCargoDeps { src = craneLib.cleanCargoSource src; };
  postPatch = ''
    mkdir -p ${probe}/src
    cp nix/no-panic/Cargo.toml ${probe}/Cargo.toml
    cp nix/no-panic/main.rs ${probe}/src/main.rs
  '';
  # Not `--locked`: Cargo.lock gains the probe's own entry, and nothing
  # else, as every dependency is already locked and vendored.
  buildPhaseCargoCommand = ''
    if ! cargo build --offline --release --target ${target} -p no-panic-probe 2>&1 | tee build.log; then
      if grep -q no_panic_path_reached build.log; then
        echo "no-panic: a panic path survives in a flight build." >&2
        echo "Find it: build nix/no-panic/main.rs with a looping panic handler and" >&2
        echo "list the callers of core::panicking with llvm-objdump." >&2
      fi
      exit 1
    fi
  '';
  doInstallCargoArtifacts = false;
  installPhaseCommand = "touch $out";
}
