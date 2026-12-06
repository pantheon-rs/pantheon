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
      cargo-llvm-cov
      cargo-machete
      cargo-semver-checks
      # The task runner: `just` lists the recipes every human, agent and CI
      # job runs.
      just
      mdbook
      mdbook-mermaid
    ];

    # The casadi crate builds against the generated bindings and links the
    # native libraries here.
    CASADI_RUST_GEN = "${casadi}";

    # cargo-llvm-cov needs the llvm-cov and llvm-profdata of the LLVM that
    # rustc was built with, which a nixpkgs rustc does not ship itself.
    LLVM_COV = "${pkgs.rustc.llvmPackages.llvm}/bin/llvm-cov";
    LLVM_PROFDATA = "${pkgs.rustc.llvmPackages.llvm}/bin/llvm-profdata";

    shellHook = ''
      export RUST_BACKTRACE=1
      echo "pantheon shell: $(rustc --version 2>/dev/null), CasADi ${casadi.version}"
    '';
  };
}
