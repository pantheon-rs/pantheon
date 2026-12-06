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
  # Lines of a YAML file without comments: a `#` starts one at the start
  # of a line or after a space, as in YAML, so `a#b` stays intact.
  yamlLines =
    path:
    map (
      line:
      if builtins.match "[[:space:]]*#.*" line != null then
        ""
      else
        builtins.head (lib.splitString " #" (builtins.head (lib.splitString "\t#" line)))
    ) (lib.splitString "\n" (builtins.readFile path));
  # The lines of a top-level YAML key: its own line and the indented or
  # list lines under it, up to the next top-level key.
  yamlSection =
    key: lines:
    (lib.foldl'
      (
        state: line:
        if builtins.match "[A-Za-z\"'].*" line != null then
          let
            inKey = builtins.match "[\"']?${key}[\"']?:.*" line != null;
          in
          {
            inherit inKey;
            lines = state.lines ++ lib.optional inKey line;
          }
        else
          state // { lines = state.lines ++ lib.optional state.inKey line; }
      )
      {
        inKey = false;
        lines = [ ];
      }
      lines
    ).lines;
  codecovLines = yamlLines (root + "/codecov.yml");
  # Whether the codecov.yml section has an entry `key: name`.
  codecovHas =
    section: key: name:
    builtins.any (
      line:
      builtins.match "[[:space:]]*-?[[:space:]]*${key}:[[:space:]]*[\"']?${name}[\"']?[[:space:]]*" line
      != null
    ) (yamlSection section codecovLines);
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
      !codecovHas "flag_management" "name" name
    ) "codecov.yml: add a `${name}` flag under flag_management.individual_flags"
    ++ lib.optional (
      !codecovHas "component_management" "component_id" name
    ) "codecov.yml: add a `${name}` component under component_management.individual_components"
    ++
      lib.optional (builtins.pathExists readme && readmeLines > readmeMaxLines)
        "${dir}/README.md has ${toString readmeLines} lines, over ${toString readmeMaxLines}: move detail into ${dir}/docs/";

  # The event names under a workflow's top-level `on:`, in any of its
  # forms (scalar, list or mapping, any indentation).
  # The event names of a workflow's top-level `on:`: the inline scalar or
  # list, or the keys (or list items) at its first indentation level, so
  # options such as `branches: [merge_group]` are not events.
  triggers =
    file:
    let
      section = yamlSection "on" (yamlLines (workflowDir + "/${file}"));
      inline = builtins.head (builtins.match "[^:]*:(.*)" (builtins.head section));
      body = builtins.filter (line: builtins.match "[[:space:]]*" line == null) (builtins.tail section);
      indent = line: lib.stringLength (builtins.head (builtins.match "([[:space:]]*).*" line));
      outer = lib.foldl' lib.min 1000 (map indent body);
      keys = map (
        line: builtins.head (builtins.match "[[:space:]]*-?[[:space:]]*[\"']?([A-Za-z_]+).*" line)
      ) (builtins.filter (line: indent line == outer) body);
    in
    if section == [ ] then
      [ ]
    else
      builtins.filter builtins.isString (builtins.split "[^A-Za-z_]+" inline) ++ keys;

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
