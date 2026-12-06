# Fails when a crate is wired into the workspace only halfway, or when a
# workflow that gates pull requests skips the merge queue. Each message
# names the fix. Evaluated from files alone, so it runs on every system
# without building anything.
{ pkgs, root }:

let
  inherit (pkgs) lib;

  # A crate README is a splash page; design and contracts go in its docs/.
  readmeMaxLines = 70;

  crates = builtins.attrNames (
    lib.filterAttrs (_: type: type == "directory") (builtins.readDir (root + "/crates"))
  );
  workspacePackage = (builtins.fromTOML (builtins.readFile (root + "/Cargo.toml"))).workspace.package;
  # Lines of a YAML file with comments removed.
  yamlLines =
    path:
    map (line: builtins.head (lib.splitString "#" line)) (
      lib.splitString "\n" (builtins.readFile path)
    );
  codecovLines = yamlLines (root + "/codecov.yml");
  codecovHas =
    key: name:
    builtins.any (
      line:
      builtins.match "[[:space:]]*-?[[:space:]]*${key}:[[:space:]]*[\"']?${name}[\"']?[[:space:]]*" line
      != null
    ) codecovLines;
  workflowDir = root + "/.github/workflows";
  workflows = builtins.filter (file: lib.hasSuffix ".yml" file || lib.hasSuffix ".yaml" file) (
    builtins.attrNames (builtins.readDir workflowDir)
  );

  lineCount = text: builtins.length (lib.splitString "\n" (lib.removeSuffix "\n" text));

  crateProblems =
    name:
    let
      dir = "crates/${name}";
      manifest = builtins.fromTOML (builtins.readFile (root + "/${dir}/Cargo.toml"));
      package = manifest.package or { };
      readme = root + "/${dir}/README.md";
      readmeLines = lineCount (builtins.readFile readme);
    in
    lib.optional (
      !(manifest.lints.workspace or false)
    ) "${dir}/Cargo.toml: add `[lints] workspace = true` so the workspace lints apply"
    ++ map (key: "${dir}/Cargo.toml: set `${key}.workspace = true` under [package]") (
      builtins.filter (key: !(package.${key}.workspace or false)) (builtins.attrNames workspacePackage)
    )
    ++ lib.optional (
      !builtins.pathExists (workflowDir + "/${name}.yml")
    ) ".github/workflows/${name}.yml is missing: copy mercury.yml and pass `crate: ${name}`"
    ++ lib.optional (
      !codecovHas "name" name
    ) "codecov.yml: add a `${name}` flag under flag_management.individual_flags"
    ++ lib.optional (
      !codecovHas "component_id" name
    ) "codecov.yml: add a `${name}` component under component_management.individual_components"
    ++
      lib.optional (builtins.pathExists readme && readmeLines > readmeMaxLines)
        "${dir}/README.md has ${toString readmeLines} lines, over ${toString readmeMaxLines}: move detail into ${dir}/docs/";

  # The event names under a workflow's top-level `on:`, in any of its
  # forms (scalar, list or mapping, any indentation).
  triggers =
    file:
    let
      onLines =
        (lib.foldl'
          (
            state: line:
            if builtins.match "[A-Za-z\"'].*" line != null then
              let
                isOn = builtins.match "[\"']?on[\"']?:.*" line != null;
              in
              {
                inOn = isOn;
                lines = state.lines ++ lib.optional isOn line;
              }
            else
              state // { lines = state.lines ++ lib.optional state.inOn line; }
          )
          {
            inOn = false;
            lines = [ ];
          }
          (yamlLines (workflowDir + "/${file}"))
        ).lines;
    in
    builtins.filter builtins.isString (builtins.split "[^A-Za-z_]+" (lib.concatStringsSep " " onLines));

  # ci-pass waits on every Actions check, so a pull-request workflow that
  # does not also run on merge_group is never tested in the merge queue.
  workflowProblems =
    map
      (file: ".github/workflows/${file}: runs on pull_request, so add merge_group to its `on:` triggers")
      (
        builtins.filter (
          file:
          let
            events = triggers file;
          in
          builtins.elem "pull_request" events && !builtins.elem "merge_group" events
        ) workflows
      );

  problems = lib.concatMap crateProblems crates ++ workflowProblems;
in
pkgs.runCommand "crate-wiring" { } (
  if problems == [ ] then
    "touch $out"
  else
    ''
      printf '%s\n' ${lib.escapeShellArg (lib.concatStringsSep "\n" problems)} >&2
      exit 1
    ''
)
