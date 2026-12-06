# Enforces the crate architecture of pantheon-rs/pantheon#106: which
# workspace crates each crate may build on, and the line between flight
# and host code. Evaluated from the Cargo.toml files and Cargo.lock, so it
# runs on every system without building anything.
#
# - A crate may depend only on the crates it builds on in `crates` below,
#   directly or through them, or on itself (a dev-dependency that turns on
#   its own test features).
# - A flight crate builds only on flight crates, and no package named in
#   `hostOnly` (CasADi) may appear anywhere in its dependency tree.
# - Every directory under crates/ is listed here, and the graph has no cycle.
{ pkgs, root }:

let
  inherit (pkgs) lib;

  # The target graph. `buildsOn` lists the direct edges of the issue's
  # diagram; a crate may also use whatever those build on. Crates that do
  # not exist yet are listed so the first one to land is already checked.
  crates = {
    atlas = {
      world = "flight";
      buildsOn = [ ];
    };
    mercury = {
      world = "host";
      buildsOn = [ "atlas" ];
    };
    vulcan = {
      world = "flight";
      buildsOn = [ "atlas" ];
    };
    hermes = {
      world = "flight";
      buildsOn = [ "atlas" ];
    };
    argus = {
      world = "flight";
      buildsOn = [ "vulcan" ];
    };
    athena = {
      world = "flight";
      buildsOn = [ "vulcan" ];
    };
    talos = {
      world = "flight";
      buildsOn = [ "hermes" ];
    };
    icarus = {
      world = "host";
      buildsOn = [
        "hermes"
        "mercury"
        "vulcan"
      ];
    };
    helios = {
      world = "host";
      buildsOn = [
        "hermes"
        "icarus"
      ];
    };
    medusa = {
      world = "host";
      buildsOn = [ "helios" ];
    };
    daedalus = {
      world = "host";
      buildsOn = [
        "helios"
        "hermes"
      ];
    };
  };

  # Package name prefixes that must never reach a flight crate, however
  # indirectly: `casadi` also catches any `casadi-sys`-style binding.
  hostOnly = [ "casadi" ];

  present = builtins.attrNames (
    lib.filterAttrs (_: type: type == "directory") (builtins.readDir (root + "/crates"))
  );

  # Every crate `name` may use: what it builds on, and what those build on.
  ancestors =
    name:
    map (item: item.key) (
      builtins.genericClosure {
        startSet = map (key: { inherit key; }) crates.${name}.buildsOn;
        operator = item: map (key: { inherit key; }) (crates.${item.key}.buildsOn or [ ]);
      }
    );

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
    builtins.filter (dep: dep != name && builtins.elem dep present) (
      lib.unique (lib.concatMap builtins.attrNames (dependencySections (manifest name)))
    );

  # Cargo.lock's packages by name, and every package reachable from one.
  # A dependency entry is "name" or "name version [source]"; the name is
  # enough because no host-only package shares its name with another.
  lockPackages = (builtins.fromTOML (builtins.readFile (root + "/Cargo.lock"))).package;
  dependenciesOf =
    name:
    lib.concatMap (
      package: map (dep: builtins.head (lib.splitString " " dep)) (package.dependencies or [ ])
    ) (builtins.filter (package: package.name == name) lockPackages);
  lockClosure =
    name:
    map (item: item.key) (
      builtins.genericClosure {
        startSet = [ { key = name; } ];
        operator = item: map (key: { inherit key; }) (dependenciesOf item.key);
      }
    );

  graphProblems = lib.concatMap (
    name:
    let
      inherit (crates.${name}) world buildsOn;
    in
    map (dep: "nix/crate-layers.nix: ${name} builds on ${dep}, which is not listed") (
      builtins.filter (dep: !(crates ? ${dep})) buildsOn
    )
    ++ lib.optional (builtins.elem name (ancestors name)) (
      "nix/crate-layers.nix: ${name} builds on itself through a cycle"
    )
    ++ map (dep: "nix/crate-layers.nix: flight crate ${name} builds on host crate ${dep}") (
      builtins.filter (dep: world == "flight" && (crates.${dep}.world or "") == "host") (ancestors name)
    )
  ) (builtins.attrNames crates);

  crateProblems = lib.concatMap (
    name:
    if !(crates ? ${name}) then
      [ "crates/${name} is not listed in `crates` in nix/crate-layers.nix" ]
    else
      map (dep: "crates/${name} depends on ${dep}, which it does not build on in nix/crate-layers.nix") (
        builtins.filter (dep: !(builtins.elem dep (ancestors name))) (workspaceDependencies name)
      )
      ++ lib.optionals (crates.${name}.world == "flight") (
        map (pkg: "crates/${name} is a flight crate, but ${pkg} is in its dependency tree (Cargo.lock)") (
          builtins.filter (pkg: builtins.any (prefix: lib.hasPrefix prefix pkg) hostOnly) (
            lockClosure name
          )
        )
      )
  ) present;

  problems = graphProblems ++ crateProblems;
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
