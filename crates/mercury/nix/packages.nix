{
  pkgs,
  craneLib,
  casadi,
  src,
}:

let
  cargoToml = builtins.fromTOML (builtins.readFile ../Cargo.toml);

  commonArgs = {
    pname = cargoToml.package.name;
    version = cargoToml.package.version;
    src = craneLib.cleanCargoSource src;
    strictDeps = true;
    CASADI_DIR = "${casadi}";
    # Function::compile runs the C compiler during tests and examples.
    nativeBuildInputs = [ pkgs.stdenv.cc ];
  };

  cargoArtifacts = craneLib.buildDepsOnly commonArgs;

  mercury = craneLib.buildPackage (
    commonArgs
    // {
      inherit cargoArtifacts;
      doCheck = true;
    }
  );
in
{
  inherit commonArgs cargoArtifacts mercury;
}
