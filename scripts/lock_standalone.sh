#!/usr/bin/env bash
# Regenerate packages/openenv-daw/uv.lock for the Space image (`uv sync --frozen`) and standalone
# repo CI (`uv sync --locked --all-extras`), which build the package outside the monorepo workspace.
# Every runtime, extra, and dev dependency is pinned to the exact version the monorepo uv.lock
# resolved, so neither the image nor CI drifts when PyPI publishes new tool releases.
# Run from anywhere; CI re-runs it and fails on a diff.
set -euo pipefail
pkg="$(cd "$(dirname "$0")/.." && pwd)"
root="$(cd "$pkg/../.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

cp "$pkg/pyproject.toml" "$pkg/README.md" "$pkg/LICENSE" "$tmp/"

pins="$(cd "$root" && uv export --package openenv-daw --frozen --all-extras --group dev \
  --no-emit-workspace --no-hashes --no-annotate --no-header)"
{
  printf '\n[tool.uv]\nconstraint-dependencies = [\n'
  grep -v '^\s*$' <<<"$pins" | sed 's/\\/\\\\/g; s/"/\\"/g; s/^/  "/; s/$/",/'
  printf ']\n'
} >>"$tmp/pyproject.toml"

(cd "$tmp" && uv lock --no-progress -q)
cp "$tmp/uv.lock" "$pkg/uv.lock"
echo "wrote $pkg/uv.lock"
