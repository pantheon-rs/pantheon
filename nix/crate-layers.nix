# Enforces the dependency direction between workspace crates: a crate may
# depend only on crates earlier in `layers`, or on itself (a dev-dependency
# that turns on its own test features). Evaluated from the Cargo.toml
# files, so it runs on every system without building anything.
{ pkgs, root }:

let
  inherit (pkgs) lib;

  layers = [
    "mercury"
    "vulcan"
    "icarus"
  ];

  crates = builtins.attrNames (
    lib.filterAttrs (_: type: type == "directory") (builtins.readDir (root + "/crates"))
  );
  rank = name: lib.lists.findFirstIndex (layer: layer == name) null layers;
  manifest = name: builtins.fromTOML (builtins.readFile (root + "/crates/${name}/Cargo.toml"));
  dependencySections =
    m:
    [
      (m.dependencies or { })
      (m.dev-dependencies or { })
      (m.build-dependencies or { })
    ]
    ++ lib.concatMap (target: [
      (target.dependencies or { })
      (target.dev-dependencies or { })
      (target.build-dependencies or { })
    ]) (builtins.attrValues (m.target or { }));
  workspaceDependencies =
    name:
    builtins.filter (dep: builtins.elem dep crates) (
      lib.unique (lib.concatMap builtins.attrNames (dependencySections (manifest name)))
    );

  problems = lib.concatMap (
    name:
    if rank name == null then
      [ "crates/${name} is not listed in `layers` in nix/crate-layers.nix" ]
    else
      map (dep: "crates/${name} depends on ${dep}, which is not below it in nix/crate-layers.nix") (
        builtins.filter (dep: dep != name && (rank dep == null || rank dep >= rank name)) (
          workspaceDependencies name
        )
      )
  ) crates;
in
pkgs.runCommand "crate-layers" { } (
  if problems == [ ] then
    "touch $out"
  else
    ''
      printf '%s\n' ${lib.escapeShellArg (lib.concatStringsSep "\n" problems)} >&2
      exit 1
    ''
)
