# Runs atlas's golden bit patterns (crates/atlas/tests/golden.rs) on the
# flight CPU: nix/arm-golden builds them into a bare-metal Cortex-M4F
# binary, and QEMU's mps2-an386 board runs it. There `f64` is software
# floating point, so this is where host and target could first disagree;
# any case whose bits differ fails the check and is printed.
#
# Like nix/no-panic.nix, the binary is copied into crates/ inside the build
# only, so it shares the workspace's lockfile.
{
  pkgs,
  crane,
  src,
}:

let
  inherit (import ./flight-toolchain.nix { inherit pkgs crane src; }) target craneLib cargoBuild;
  binary = "crates/arm-golden";
  cleanSrc = craneLib.cleanCargoSource src;
in
craneLib.mkCargoDerivation {
  pname = "arm-golden";
  version = "0";
  # The linker script is not a Cargo source, so it is added back.
  src = pkgs.lib.cleanSourceWith {
    inherit src;
    name = "source";
    filter =
      path: type:
      craneLib.filterCargoSources path type || pkgs.lib.hasSuffix "/nix/arm-golden/memory.x" path;
  };
  strictDeps = true;
  cargoArtifacts = null;
  cargoVendorDir = craneLib.vendorCargoDeps { src = cleanSrc; };
  nativeBuildInputs = [ pkgs.qemu ];
  postPatch = ''
    cp -r nix/arm-golden ${binary}
  '';
  # Not `--locked`: Cargo.lock gains the binary's own entry, and nothing
  # else, as every dependency is already locked and vendored.
  buildPhaseCargoCommand = ''
    export CARGO_TARGET_${
      pkgs.lib.toUpper (builtins.replaceStrings [ "-" ] [ "_" ] target)
    }_RUSTFLAGS="-C link-arg=-T$PWD/${binary}/memory.x"
    ${cargoBuild "--offline --release --target ${target} -p arm-golden"}
    timeout 300 qemu-system-arm -M mps2-an386 -nographic \
      -semihosting-config enable=on,target=native \
      -kernel target/${target}/release/arm-golden
  '';
  doInstallCargoArtifacts = false;
  installPhaseCommand = "touch $out";
}
