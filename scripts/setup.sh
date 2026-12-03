#!/usr/bin/env bash
set -euo pipefail

org=pantheon-rs
workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

repos=$(gh repo list "$org" --no-archived --limit 200 --json name --jq '.[].name')

# Only missing checkouts: never move an existing agent's branch or working tree.
while read -r name; do
  dest="$workspace/$name"
  if [[ -e $dest ]]; then
    printf 'present  %s\n' "$dest"
  else
    gh repo clone "$org/$name" "$dest" -- --quiet
    printf 'cloned   %s\n' "$dest"
  fi
done <<<"$repos"
