# CasADi with its Rust front end (casadi/casadi#3821), from the prebuilt
# archive of the upstream `main` nightly, mirrored as a release of this
# repository because upstream replaces its `nightly-main` asset every night.
# Bump the pin by dispatching the "CasADi mirror" workflow with a new tag and
# hash, then pointing `url` and `hash` here at that release. The Rust crate is not on crates.io
# yet; Cargo.toml pins the matching source revision (4840a1d4). Its build
# script reads the SWIG-generated casadi.rs from CASADI_RUST_GEN and links
# libcasadi_rust_wrap from the same directory, so casadi.rs is linked into
# the top of this tree next to the libraries.
#
# Every job without a warm Nix store builds this package, so it takes only the
# libraries and casadi.rs from the archive, not the headers and example
# programs. The zip stores each library once per version suffix; those copies
# become symlinks, so autoPatchelf patches each library once.
#
# The archive ships manylinux binaries: autoPatchelf points them at Nix's
# libstdc++/zlib. Commercial solver plugins (SNOPT, KNITRO, MOSEK, ...) stay
# unresolved and simply fail to load if requested.
{ pkgs }:

pkgs.stdenv.mkDerivation {
  pname = "casadi-rust";
  version = "3.8.2-nightly-main";

  src = pkgs.fetchurl {
    url = "https://github.com/pantheon-rs/pantheon/releases/download/casadi-3.8.2-nightly-4840a1d4/casadi-main-linux64-rust.zip";
    hash = "sha256-Hbv06Y4+MjithChh+yVIygVf1N4gk2EJuTafMeLVaV8=";
  };

  nativeBuildInputs = [
    pkgs.autoPatchelfHook
    pkgs.unzip
  ];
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

  # CasADi dlopens solver plugins by bare name, which the dynamic loader looks
  # up through libcasadi's runpath. autoPatchelf replaces the shipped $ORIGIN
  # with Nix store paths, so restore it.
  appendRunpaths = [ "$ORIGIN" ];

  unpackPhase = ''
    runHook preUnpack
    unzip -q $src '*.so*' rust/casadi.rs
    runHook postUnpack
  '';
  dontConfigure = true;
  dontBuild = true;
  installPhase = ''
    runHook preInstall
    for lib in *.so*; do
      versions=("''${lib%%.so*}".so*)
      full="''${versions[-1]}"
      if [ "$lib" != "$full" ] && cmp -s "$lib" "$full"; then
        ln -sf "$full" "$lib"
      fi
    done
    mkdir $out
    cp -P rust/casadi.rs *.so* $out
    runHook postInstall
  '';
}
