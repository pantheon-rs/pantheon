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
    # Cargo sources plus the crates' READMEs and guides, which `cargo test`
    # runs as doctests.
    src = pkgs.lib.cleanSourceWith {
      inherit src;
      name = "source";
      filter =
        path: type:
        craneLib.filterCargoSources path type
        || builtins.match ".*/crates/[^/]+/README\\.md" path != null
        || (
          builtins.match ".*/crates/[^/]+/docs(/.*)?" path != null
          && (type == "directory" || pkgs.lib.hasSuffix ".md" path)
        );
    };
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
