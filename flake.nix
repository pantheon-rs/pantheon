{
  description = "pantheon-rs workspace: cross-repo docs and checkout tooling";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    git-hooks.url = "github:cachix/git-hooks.nix";
    git-hooks.inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      git-hooks,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs { inherit system; };
        # One list of hooks: pre-commit locally, `nix flake check` in CI.
        hooks = git-hooks.lib.${system}.run {
          src = ./.;
          hooks = {
            nixfmt.enable = true;
            shellcheck.enable = true;
            shfmt = {
              enable = true;
              settings.indent = 2;
            };
            lychee = {
              enable = true;
              settings.flags = "--offline --include-fragments";
            };
            check-merge-conflicts.enable = true;
            detect-private-keys.enable = true;
            end-of-file-fixer.enable = true;
            trim-trailing-whitespace.enable = true;
          };
        };
      in
      {
        devShells.default = pkgs.mkShell {
          inherit (hooks) shellHook;
          packages =
            hooks.enabledPackages
            ++ (with pkgs; [
              git
              gh
              jq
            ]);
        };
        checks.hooks = hooks;
        formatter = pkgs.nixfmt;
      }
    );
}
