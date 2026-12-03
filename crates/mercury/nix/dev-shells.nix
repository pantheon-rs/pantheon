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
      jq
      formatter.config.build.wrapper
      cargo-deny
      cargo-semver-checks
    ];

    # casadi-sys finds the native libraries and generated bindings here.
    CASADI_DIR = "${casadi}";
    MERCURY_SHELL = "1";

    shellHook = ''
      export RUST_BACKTRACE=1
      echo "Mercury shell: $(rustc --version 2>/dev/null), CasADi ${casadi.version}"
    '';
  };
}
