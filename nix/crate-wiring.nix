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
  codecov = builtins.readFile (root + "/codecov.yml");
  workflowDir = root + "/.github/workflows";
  workflows = builtins.filter (lib.hasSuffix ".yml") (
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
      !lib.hasInfix "- name: ${name}\n" codecov
    ) "codecov.yml: add a `${name}` flag under flag_management.individual_flags"
    ++ lib.optional (
      !lib.hasInfix "- component_id: ${name}\n" codecov
    ) "codecov.yml: add a `${name}` component under component_management.individual_components"
    ++
      lib.optional (builtins.pathExists readme && readmeLines > readmeMaxLines)
        "${dir}/README.md has ${toString readmeLines} lines, over ${toString readmeMaxLines}: move detail into ${dir}/docs/";

  # ci-pass waits on every Actions check, so a pull-request workflow that
  # does not also run on merge_group is never tested in the merge queue.
  workflowProblems =
    map (file: ".github/workflows/${file}: runs on pull_request, so add `merge_group:` under `on:`")
      (
        builtins.filter (
          file:
          let
            text = builtins.readFile (workflowDir + "/${file}");
          in
          lib.hasInfix "\n  pull_request:" text && !lib.hasInfix "\n  merge_group:" text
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
