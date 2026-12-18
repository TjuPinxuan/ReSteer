#!/usr/bin/env bash
set -euo pipefail
list="$(dirname -- "${BASH_SOURCE[0]}")/sources.tsv"
destination="${1:?Usage: bash fetch_sources.sh SOURCE_DIR}"
mkdir -p "$destination"
while IFS=$'\t' read -r name url rev; do
    checkout="$destination/$name"
    if [[ ! -e "$checkout" ]]; then
        git init -q "$checkout"
        git -C "$checkout" remote add origin "$url"
        git -C "$checkout" fetch --depth 1 origin "$rev"
        git -C "$checkout" checkout -q --detach FETCH_HEAD
    fi
    if [[ "$(git -C "$checkout" rev-parse HEAD)" != "$rev" ]]; then
        echo "Unexpected revision in $checkout; use a fresh destination" >&2
        exit 1
    fi
done < "$list"
