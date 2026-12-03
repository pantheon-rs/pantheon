{
  self,
  craneLib,
  formatter,
  commonArgs,
  cargoArtifacts,
  mercury,
}:

let
  withArtifacts = commonArgs // {
    inherit cargoArtifacts;
  };
in
{
  package = mercury;

  formatting = formatter.config.build.check self;

  clippy = craneLib.cargoClippy (
    withArtifacts
    // {
      cargoClippyExtraArgs = "--all-targets -- -D warnings";
    }
  );

  docs = craneLib.cargoDoc (
    withArtifacts
    // {
      cargoDocExtraArgs = "--no-deps";
    }
  );

  # Examples are part of CI: build all of them and run each one.
  examples = craneLib.mkCargoDerivation (
    withArtifacts
    // {
      pnameSuffix = "-examples";
      buildPhaseCargoCommand = ''
        cargo build --release --locked --examples
        for example in examples/*.rs; do
          cargo run --release --locked --example "$(basename "$example" .rs)"
        done
      '';
      doCheck = false;
    }
  );
}
