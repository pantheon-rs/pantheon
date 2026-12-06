{
  pkgs,
  formatter,
  casadi,
}:

{
  default = pkgs.mkShell {
    packages = with pkgs; [
      cargo
      rustc
      clippy
      rustfmt
      rust-analyzer
      # Function::compile runs the system C compiler.
      stdenv.cc
      git
      gh
      jq
      formatter.config.build.wrapper
      cargo-deny
      cargo-machete
      cargo-semver-checks
      # The task runner: `just` lists the recipes every human, agent and CI
      # job runs.
      just
      mdbook
    ];

    # The casadi crate builds against the generated bindings and links the
    # native libraries here.
    CASADI_RUST_GEN = "${casadi}";

    shellHook = ''
      export RUST_BACKTRACE=1
      echo "pantheon shell: $(rustc --version 2>/dev/null), CasADi ${casadi.version}"
    '';
  };
}
