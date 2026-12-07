# Enforces the crate architecture of pantheon-rs/pantheon#106: which
# workspace crates each crate may build on, and the line between flight
# and host code. Evaluated from the Cargo.toml files and Cargo.lock, so it
# runs on every system without building anything.
#
# - A crate's normal and build dependencies may name only the crates it
#   builds on in `crates` below, directly or through them. Its
#   dev-dependencies may also name itself (to turn on its own test
#   features) and the crates in its `testsWith`.
# - A flight crate builds only on flight crates, and no package named in
#   `hostOnly` (CasADi) may appear in the tree of its normal and build
#   dependencies. Dev-dependencies are left out: the flight checks run
#   `cargo build -p` for the target, which never builds them (asserted in
#   nix/flight-toolchain.nix), so a flight crate may trace its own models
#   in its tests with mercury.
# - Every directory under crates/ is listed here, and the graph has no cycle.
#
# `check` is a pure function of the graph, manifests and lockfile, so the
# fixtures at the end run every rule, passing and failing, on each build.
{ pkgs, root }:

let
  inherit (pkgs) lib;

  # The target graph. `buildsOn` lists the direct edges of the issue's
  # diagram; a crate may also use whatever those build on. `testsWith`
  # lists the extra crates its dev-dependencies may name, host crates
  # included. Crates that do not exist yet are listed so the first one to
  # land is already checked.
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
      # Traces its own models native against symbolic in its tests.
      testsWith = [ "mercury" ];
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

  # Every problem with a workspace: `crates` is the graph above, `present`
  # the directories under crates/, `manifests` each present crate's parsed
  # Cargo.toml, `workspaceDeps` the root's [workspace.dependencies], and
  # `lock` Cargo.lock's packages.
  check =
    {
      crates,
      present,
      manifests,
      workspaceDeps ? { },
      lock,
    }:
    let
      # Every crate `name` may use: what it builds on, and what those build on.
      ancestors =
        name:
        map (item: item.key) (
          builtins.genericClosure {
            startSet = map (key: { inherit key; }) crates.${name}.buildsOn;
            operator = item: map (key: { inherit key; }) (crates.${item.key}.buildsOn or [ ]);
          }
        );

      # The dependency tables of a manifest that reach a build of the crate
      # (normal and build dependencies, plain and per target), and those
      # that only reach its tests, examples and benches.
      runtimeSections =
        m:
        [
          (m.dependencies or { })
          (m.build-dependencies or { })
        ]
        ++ lib.concatMap (target: [
          (target.dependencies or { })
          (target.build-dependencies or { })
        ]) (builtins.attrValues (m.target or { }));
      devSections =
        m:
        [ (m.dev-dependencies or { }) ]
        ++ map (target: target.dev-dependencies or { }) (builtins.attrValues (m.target or { }));
      # The package a dependency entry names: its key, unless it renames
      # one with `package`, there or in the workspace entry it inherits.
      packageOf =
        key: spec:
        if builtins.isAttrs spec && spec ? package then
          spec.package
        else if builtins.isAttrs spec && spec.workspace or false then
          workspaceDeps.${key}.package or key
        else
          key;
      packagesIn =
        sections: lib.unique (lib.concatMap (section: lib.mapAttrsToList packageOf section) sections);
      # The workspace crates that `name`'s normal and build dependencies,
      # or its dev-dependencies, name; itself left out.
      workspaceDependencies =
        sections: name:
        builtins.filter (dep: dep != name && builtins.elem dep present) (
          packagesIn (sections manifests.${name})
        );

      # The packages a Cargo.lock dependency entry, "name", "name version"
      # or "name version (source)", can mean. Cargo writes the version and
      # source only when the name alone is ambiguous, so this is one package.
      resolve =
        entry:
        let
          parts = lib.splitString " " entry;
          version = if builtins.length parts > 1 then builtins.elemAt parts 1 else null;
          source =
            if builtins.length parts > 2 then
              lib.removeSuffix ")" (lib.removePrefix "(" (lib.concatStringsSep " " (lib.drop 2 parts)))
            else
              null;
        in
        builtins.filter (
          package:
          package.name == builtins.head parts
          && (version == null || package.version == version)
          && (source == null || (package.source or null) == source)
        ) lock;
      identity = package: "${package.name} ${package.version} ${package.source or ""}";
      isMember = package: !(package ? source) && builtins.elem package.name present;
      # The lock packages a package depends on in a build. Cargo.lock does
      # not record dependency kinds, so a workspace member's entries are
      # narrowed to the packages its manifest names as normal or build
      # dependencies. A registry package's entries are already only those:
      # Cargo never resolves the dev-dependencies of a registry package.
      buildEdges =
        package:
        let
          entries = package.dependencies or [ ];
          wanted = packagesIn (runtimeSections manifests.${package.name});
          kept =
            if isMember package then
              builtins.filter (entry: builtins.elem (builtins.head (lib.splitString " " entry)) wanted) entries
            else
              entries;
        in
        lib.concatMap resolve kept;
      # The names of every package a build of workspace crate `name` reaches.
      buildClosure =
        name:
        map (item: item.package.name) (
          builtins.genericClosure {
            startSet = map (package: {
              key = identity package;
              inherit package;
            }) (builtins.filter (package: package.name == name && !(package ? source)) lock);
            operator =
              item:
              map (package: {
                key = identity package;
                inherit package;
              }) (buildEdges item.package);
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
        ++ map (dep: "nix/crate-layers.nix: ${name} tests with ${dep}, which is not listed") (
          builtins.filter (dep: !(crates ? ${dep})) (crates.${name}.testsWith or [ ])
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
            builtins.filter (dep: !(builtins.elem dep (ancestors name))) (
              workspaceDependencies runtimeSections name
            )
          )
          ++
            map
              (
                dep:
                "crates/${name} dev-depends on ${dep}, which it neither builds on nor tests with in nix/crate-layers.nix"
              )
              (
                builtins.filter (dep: !(builtins.elem dep (ancestors name ++ crates.${name}.testsWith or [ ]))) (
                  workspaceDependencies devSections name
                )
              )
          ++ lib.optionals (crates.${name}.world == "flight") (
            map
              (
                pkg:
                "crates/${name} is a flight crate, but ${pkg} is in the tree of its normal and build dependencies (Cargo.lock)"
              )
              (
                lib.unique (
                  builtins.filter (pkg: builtins.any (prefix: lib.hasPrefix prefix pkg) hostOnly) (buildClosure name)
                )
              )
          )
      ) present;
    in
    graphProblems ++ crateProblems;

  present = builtins.attrNames (
    lib.filterAttrs (_: type: type == "directory") (builtins.readDir (root + "/crates"))
  );
  readToml = path: builtins.fromTOML (builtins.readFile path);

  problems = check {
    inherit crates present;
    manifests = lib.genAttrs present (name: readToml (root + "/crates/${name}/Cargo.toml"));
    workspaceDeps = (readToml (root + "/Cargo.toml")).workspace.dependencies or { };
    lock = (readToml (root + "/Cargo.lock")).package;
  };

  # Fixture workspaces for each rule. `expect` is the exact problem list.
  flight = buildsOn: {
    world = "flight";
    inherit buildsOn;
  };
  host = buildsOn: {
    world = "host";
    inherit buildsOn;
  };
  # A flight crate whose tests may use `testsWith`.
  flightTestedWith = buildsOn: testsWith: {
    world = "flight";
    inherit buildsOn testsWith;
  };
  # A workspace crate in Cargo.lock: path packages carry no source.
  member = name: dependencies: {
    inherit name dependencies;
    version = "0.1.0";
  };
  registry = name: version: dependencies: {
    inherit name version dependencies;
    source = "registry+https://github.com/rust-lang/crates.io-index";
  };
  fixture =
    {
      crates,
      manifests ? { },
      workspaceDeps ? { },
      lock ? [ ],
      expect,
    }:
    {
      inherit expect;
      got = check {
        inherit crates workspaceDeps lock;
        present = builtins.attrNames manifests;
        manifests = manifests;
      };
    };
  fixtures = {
    passes = fixture {
      crates = {
        a = flight [ ];
        b = flight [ "a" ];
        c = host [ "b" ];
      };
      manifests = {
        a = { };
        b.dependencies.a.path = "../a";
        # Through b, and itself for its test features.
        c.dependencies.a.path = "../a";
        c.dev-dependencies.c.path = ".";
      };
      expect = [ ];
    };
    self-edge = fixture {
      crates.a = flight [ "a" ];
      expect = [ "nix/crate-layers.nix: a builds on itself through a cycle" ];
    };
    two-node-cycle = fixture {
      crates = {
        a = flight [ "b" ];
        b = flight [ "a" ];
      };
      expect = [
        "nix/crate-layers.nix: a builds on itself through a cycle"
        "nix/crate-layers.nix: b builds on itself through a cycle"
      ];
    };
    unknown-edge = fixture {
      crates.a = flight [ "z" ];
      expect = [ "nix/crate-layers.nix: a builds on z, which is not listed" ];
    };
    flight-on-host = fixture {
      crates = {
        h = host [ ];
        m = host [ "h" ];
        f = flight [ "m" ];
      };
      expect = [
        "nix/crate-layers.nix: flight crate f builds on host crate h"
        "nix/crate-layers.nix: flight crate f builds on host crate m"
      ];
    };
    unlisted-crate = fixture {
      crates = { };
      manifests.a = { };
      expect = [ "crates/a is not listed in `crates` in nix/crate-layers.nix" ];
    };
    undeclared-edge = fixture {
      crates = {
        a = flight [ ];
        b = flight [ ];
      };
      manifests = {
        a = { };
        b.target."cfg(unix)".dev-dependencies.a.path = "../a";
      };
      expect = [
        "crates/b dev-depends on a, which it neither builds on nor tests with in nix/crate-layers.nix"
      ];
    };
    renamed-dependency = fixture {
      crates = {
        a = flight [ ];
        b = flight [ ];
      };
      manifests = {
        a = { };
        b.dependencies.physics = {
          package = "a";
          path = "../a";
        };
      };
      expect = [ "crates/b depends on a, which it does not build on in nix/crate-layers.nix" ];
    };
    renamed-workspace-dependency = fixture {
      crates = {
        a = flight [ ];
        b = flight [ ];
      };
      manifests = {
        a = { };
        b.dependencies.physics.workspace = true;
      };
      workspaceDeps.physics = {
        package = "a";
        path = "crates/a";
      };
      expect = [ "crates/b depends on a, which it does not build on in nix/crate-layers.nix" ];
    };
    transitive-casadi = fixture {
      crates.a = flight [ ];
      manifests.a.dependencies.bridge = "1";
      lock = [
        (member "a" [ "bridge" ])
        (registry "bridge" "1.0.0" [ "casadi-sys" ])
        (registry "casadi-sys" "0.1.0" [ ])
      ];
      expect = [
        "crates/a is a flight crate, but casadi-sys is in the tree of its normal and build dependencies (Cargo.lock)"
      ];
    };
    casadi-in-another-version = fixture {
      crates.a = flight [ ];
      manifests.a.dependencies.bridge = "1";
      lock = [
        (member "a" [ "bridge 1.0.0" ])
        (registry "bridge" "1.0.0" [ ])
        (registry "bridge" "2.0.0" [ "casadi" ])
        (registry "casadi" "0.1.0" [ ])
      ];
      expect = [ ];
    };
    casadi-in-the-selected-version = fixture {
      crates.a = flight [ ];
      manifests.a.dependencies.bridge = "1";
      lock = [
        (member "a" [ "bridge 2.0.0 (registry+https://github.com/rust-lang/crates.io-index)" ])
        (registry "bridge" "1.0.0" [ ])
        (registry "bridge" "2.0.0" [ "casadi" ])
        (registry "casadi" "0.1.0" [ ])
      ];
      expect = [
        "crates/a is a flight crate, but casadi is in the tree of its normal and build dependencies (Cargo.lock)"
      ];
    };
    casadi-in-a-host-crate = fixture {
      crates.h = host [ ];
      manifests.h = { };
      lock = [
        (member "h" [ "casadi" ])
        (registry "casadi" "0.1.0" [ ])
      ];
      expect = [ ];
    };
    # vulcan's own case: mercury, and CasADi through it, in the tests only.
    host-crate-as-a-listed-dev-dependency = fixture {
      crates = {
        a = flight [ ];
        m = host [ "a" ];
        v = flightTestedWith [ "a" ] [ "m" ];
      };
      manifests = {
        a = { };
        m.dependencies = {
          a.path = "../a";
          casadi.git = "https://github.com/casadi/casadi";
        };
        v = {
          dependencies.a.path = "../a";
          dev-dependencies.m.path = "../m";
        };
      };
      lock = [
        (member "a" [ ])
        (member "m" [
          "a"
          "casadi"
        ])
        (member "v" [
          "a"
          "m"
        ])
        (registry "casadi" "0.1.0" [ ])
      ];
      expect = [ ];
    };
    host-crate-as-a-normal-dependency = fixture {
      crates = {
        m = host [ ];
        v = flightTestedWith [ ] [ "m" ];
      };
      manifests = {
        m.dependencies.casadi = "0.1";
        v.dependencies.m.path = "../m";
      };
      lock = [
        (member "m" [ "casadi" ])
        (member "v" [ "m" ])
        (registry "casadi" "0.1.0" [ ])
      ];
      expect = [
        "crates/v depends on m, which it does not build on in nix/crate-layers.nix"
        "crates/v is a flight crate, but casadi is in the tree of its normal and build dependencies (Cargo.lock)"
      ];
    };
    host-crate-as-a-build-dependency = fixture {
      crates = {
        m = host [ ];
        v = flightTestedWith [ ] [ "m" ];
      };
      manifests = {
        m.dependencies.casadi = "0.1";
        v.target."cfg(unix)".build-dependencies.m.path = "../m";
      };
      lock = [
        (member "m" [ "casadi" ])
        (member "v" [ "m" ])
        (registry "casadi" "0.1.0" [ ])
      ];
      expect = [
        "crates/v depends on m, which it does not build on in nix/crate-layers.nix"
        "crates/v is a flight crate, but casadi is in the tree of its normal and build dependencies (Cargo.lock)"
      ];
    };
    casadi-as-a-build-dependency = fixture {
      crates.a = flight [ ];
      manifests.a.build-dependencies.casadi = "0.1";
      lock = [
        (member "a" [ "casadi" ])
        (registry "casadi" "0.1.0" [ ])
      ];
      expect = [
        "crates/a is a flight crate, but casadi is in the tree of its normal and build dependencies (Cargo.lock)"
      ];
    };
    casadi-as-a-dev-dependency = fixture {
      crates.a = flight [ ];
      manifests.a.dev-dependencies.casadi = "0.1";
      lock = [
        (member "a" [ "casadi" ])
        (registry "casadi" "0.1.0" [ ])
      ];
      expect = [ ];
    };
    # A flight crate built on another reaches that one's normal
    # dependencies, never its dev-dependencies.
    casadi-through-a-member = fixture {
      crates = {
        a = flight [ ];
        b = flight [ "a" ];
      };
      manifests = {
        a = {
          dependencies.bridge = "1";
          dev-dependencies.casadi = "0.1";
        };
        b.dependencies.a.path = "../a";
      };
      lock = [
        (member "a" [
          "bridge"
          "casadi"
        ])
        (member "b" [ "a" ])
        (registry "bridge" "1.0.0" [ "casadi-sys" ])
        (registry "casadi" "0.1.0" [ ])
        (registry "casadi-sys" "0.1.0" [ ])
      ];
      expect = [
        "crates/a is a flight crate, but casadi-sys is in the tree of its normal and build dependencies (Cargo.lock)"
        "crates/b is a flight crate, but casadi-sys is in the tree of its normal and build dependencies (Cargo.lock)"
      ];
    };
    unlisted-host-dev-dependency = fixture {
      crates = {
        h = host [ ];
        m = host [ ];
        v = flightTestedWith [ ] [ "m" ];
      };
      manifests = {
        h = { };
        m = { };
        v.dev-dependencies.h.path = "../h";
      };
      expect = [
        "crates/v dev-depends on h, which it neither builds on nor tests with in nix/crate-layers.nix"
      ];
    };
    unknown-tests-with = fixture {
      crates.v = flightTestedWith [ ] [ "z" ];
      expect = [ "nix/crate-layers.nix: v tests with z, which is not listed" ];
    };
  };
  fixtureProblems = lib.concatLists (
    lib.mapAttrsToList (
      name: f:
      lib.optional (lib.naturalSort f.got != lib.naturalSort f.expect)
        "nix/crate-layers.nix: fixture ${name} expected ${builtins.toJSON f.expect}, got ${builtins.toJSON f.got}"
    ) fixtures
  );

  allProblems = fixtureProblems ++ problems;
in
pkgs.runCommand "crate-layers"
  {
    # The present crates in the flight world, for nix/flight-build.nix.
    passthru.flightCrates = builtins.filter (name: (crates.${name}.world or "") == "flight") present;
  }
  (
    if allProblems == [ ] then
      "touch $out"
    else
      ''
        printf '%s\n' ${lib.escapeShellArg (lib.concatStringsSep "\n" allProblems)} >&2
        exit 1
      ''
  )
