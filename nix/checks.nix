{
  craneLib,
  commonArgs,
  cargoArtifacts,
  workspace,
}:

let
  withArtifacts = commonArgs // {
    inherit cargoArtifacts;
  };
in
{
  # Builds every crate and runs every test and doctest.
  inherit workspace;

  clippy = craneLib.cargoClippy (
    withArtifacts
    // {
      cargoClippyExtraArgs = "--workspace --all-targets -- -D warnings";
    }
  );

  docs = craneLib.cargoDoc (
    withArtifacts
    // {
      cargoDocExtraArgs = "--workspace --no-deps --all-features";
      RUSTDOCFLAGS = "-D warnings";
    }
  );

  # Advisories need the network, so they run in the scheduled security
  # workflow instead.
  deny = craneLib.cargoDeny (
    commonArgs
    // {
      cargoDenyChecks = "bans licenses sources";
    }
  );

  # Examples are part of CI: build all of them and run each one.
  examples = craneLib.mkCargoDerivation (
    withArtifacts
    // {
      pnameSuffix = "-examples";
      buildPhaseCargoCommand = ''
        cargo build --release --locked --workspace --examples
        for example in crates/*/examples/*.rs; do
          cargo run --release --locked --example "$(basename "$example" .rs)"
        done
      '';
      doCheck = false;
    }
  );
}
