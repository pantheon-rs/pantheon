{
  pkgs,
  craneLib,
  casadi,
  src,
}:

let
  commonArgs = {
    pname = "pantheon";
    version = "0";
    src = craneLib.cleanCargoSource src;
    strictDeps = true;
    CASADI_RUST_GEN = "${casadi}";
    # mercury's Function::compile runs the C compiler during tests and examples.
    nativeBuildInputs = [ pkgs.stdenv.cc ];
  };

  cargoArtifacts = craneLib.buildDepsOnly commonArgs;

  workspace = craneLib.buildPackage (
    commonArgs
    // {
      inherit cargoArtifacts;
      doCheck = true;
    }
  );
in
{
  inherit commonArgs cargoArtifacts workspace;
}
