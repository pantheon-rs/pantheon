# CasADi with its Rust front end (casadi/casadi#3821), from the prebuilt
# archive of the upstream nightly that introduced the `casadi-sys` crate.
# The Rust crates are not on crates.io yet; Cargo.toml pins the matching
# source revision (222724af) and casadi-sys finds this tree via CASADI_DIR.
#
# The archive ships manylinux binaries: autoPatchelf points them at Nix's
# libstdc++/zlib. Commercial solver plugins (SNOPT, KNITRO, MOSEK, ...) stay
# unresolved and simply fail to load if requested.
{ pkgs }:

pkgs.stdenv.mkDerivation {
  pname = "casadi-rust";
  version = "3.8.2-nightly-rust_crates";

  src = pkgs.fetchzip {
    url = "https://github.com/casadi/casadi/releases/download/nightly-rust_crates/casadi-rust_crates-linux64-rust.zip";
    hash = "sha256-yeEGzZqMvhMxIOlRLE2CNCIbhT1iZ/DdhSsu67wyz0s=";
    stripRoot = false;
  };

  nativeBuildInputs = [ pkgs.autoPatchelfHook ];
  buildInputs = [
    pkgs.stdenv.cc.cc.lib
    pkgs.zlib
  ];
  autoPatchelfIgnoreMissingDeps = [
    "libconopt.so.4"
    "libeng.so"
    "libhsl.so"
    "libknitro.so"
    "libMad.so"
    "libmex.so"
    "libmosek64.so"
    "libmx.so"
    "libsnopt7.so"
    "libut.so"
    "libworhp.so"
    "libxprs.so"
  ];

  dontConfigure = true;
  dontBuild = true;
  installPhase = ''
    runHook preInstall
    cp -r . $out
    runHook postInstall
  '';
}
