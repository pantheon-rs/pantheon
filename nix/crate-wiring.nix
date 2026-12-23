# Fails when a crate is wired into the workspace only halfway, or when a
# pull-request job is one `ci-pass` does not wait for. Each message names
# the fix. Reads files alone, so it runs on every system without building
# the workspace.
{ pkgs, root }:

let
  inherit (pkgs) lib;

  # A crate README is a splash page; design and contracts go in its docs/.
  readmeMaxLines = 70;

  crates = builtins.attrNames (
    lib.filterAttrs (_: type: type == "directory") (builtins.readDir (root + "/crates"))
  );
  workspacePackage = (builtins.fromTOML (builtins.readFile (root + "/Cargo.toml"))).workspace.package;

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
    ++
      lib.optional (builtins.pathExists readme && readmeLines > readmeMaxLines)
        "${dir}/README.md has ${toString readmeLines} lines, over ${toString readmeMaxLines}: move detail into ${dir}/docs/";

  # Problems in the YAML files, given `$crates`, `$codecov` and `$workflows`
  # (each workflow's content under its file name).
  yamlProblems = pkgs.writeText "crate-wiring.jq" ''
    # The event names of a workflow's `on:`: a scalar, a list or a mapping.
    def events: .on | if type == "object" then keys elif type == "array" then . else [.] end;
    def list: if type == "array" then . else [.] end;

    ($crates[] | . as $crate
      | (if any($codecov.flag_management.individual_flags[]?; .name == $crate) then empty
         else "codecov.yml: add a `\($crate)` flag under flag_management.individual_flags" end),
        (if any($codecov.component_management.individual_components[]?; .component_id == $crate) then empty
         else "codecov.yml: add a `\($crate)` component under component_management.individual_components" end)),

    ($workflows | to_entries[]
      | select(.key != "ci.yml" and (.value | events | any(. == "pull_request" or . == "merge_group")))
      | ".github/workflows/\(.key): runs on pull requests, where ci-pass does not wait for it: move its jobs into ci.yml"),

    ($workflows["ci.yml"]
      | (["pull_request", "merge_group"] - events)[]
      | ".github/workflows/ci.yml: add \(.) to its `on:` triggers, or ci-pass never reports there"),

    ($workflows["ci.yml"].jobs
      | ((keys - ["ci-pass"]) - (.["ci-pass"].needs | list))[]
      | ".github/workflows/ci.yml: add `\(.)` to ci-pass's `needs:`, or its failure does not block a merge")
  '';
in
pkgs.runCommand "crate-wiring"
  {
    nativeBuildInputs = [
      pkgs.jq
      pkgs.yq-go
    ];
    crateProblems = lib.concatMapStrings (problem: problem + "\n") (lib.concatMap crateProblems crates);
    passAsFile = [ "crateProblems" ];
    crates = builtins.toJSON crates;
    workflows = root + "/.github/workflows";
    codecov = root + "/codecov.yml";
  }
  ''
    for file in "$workflows"/*.yml "$workflows"/*.yaml; do
      [ -e "$file" ] || continue
      yq --output-format json "$file" | jq --arg name "$(basename "$file")" '{($name): .}'
    done | jq --slurp add > workflows.json
    yq --output-format json "$codecov" > codecov.json

    jq --null-input --raw-output --argjson crates "$crates" \
      --slurpfile codecovs codecov.json --slurpfile workflowSets workflows.json \
      '$codecovs[0] as $codecov | $workflowSets[0] as $workflows | '"$(cat ${yamlProblems})" \
      > yaml-problems

    cat "$crateProblemsPath" yaml-problems > problems
    if [ -s problems ]; then
      cat problems >&2
      exit 1
    fi
    touch $out
  ''
