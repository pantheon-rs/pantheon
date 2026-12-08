# CasADi with its Rust front end (casadi/casadi#3821), from the prebuilt
# archive of the upstream `main` nightly, mirrored as a release of this
# repository because upstream replaces its `nightly-main` asset every night.
# Bump the pin by dispatching the "CasADi mirror" workflow with a new tag and
# hash, then pointing `url` and `hash` here at that release. The Rust crate is not on crates.io
# yet; Cargo.toml pins the matching source revision (9f0be1f0). Its build
# script reads the SWIG-generated casadi.rs from CASADI_RUST_GEN and links
# libcasadi_rust_wrap from the same directory, so casadi.rs is linked into
# the top of this tree next to the libraries.
#
# The archive ships manylinux binaries: autoPatchelf points them at Nix's
# libstdc++/zlib. Commercial solver plugins (SNOPT, KNITRO, MOSEK, ...) stay
# unresolved and simply fail to load if requested, as does the standalone
# spral_ssids executable (libgfortran), which nothing here runs.
{ pkgs }:

pkgs.stdenv.mkDerivation {
  pname = "casadi-rust";
  version = "3.8.2-nightly-main";

  src = pkgs.fetchzip {
    url = "https://github.com/pantheon-rs/pantheon/releases/download/casadi-3.8.2-nightly-9f0be1f0/casadi-main-linux64-rust.zip";
    hash = "sha256-hrRG5bD3i/G91VvR1OvO8hu6Bxuta8K8rLdT8OWiWYg=";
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
    "libgfortran.so.5"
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

  # CasADi dlopens solver plugins by bare name, which the dynamic loader looks
  # up through libcasadi's runpath. autoPatchelf replaces the shipped $ORIGIN
  # with Nix store paths, so restore it.
  appendRunpaths = [ "$ORIGIN" ];

  dontConfigure = true;
  dontBuild = true;
  installPhase = ''
    runHook preInstall
    cp -r . $out
    ln -s rust/casadi.rs $out/casadi.rs
    runHook postInstall
  '';
}
