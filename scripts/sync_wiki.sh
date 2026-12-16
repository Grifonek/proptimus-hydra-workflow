#!/usr/bin/env bash
# Publish docs/wiki/ as the repository's wiki.
#
# usage: scripts/sync_wiki.sh [WIKI_GIT_URL]
#   WIKI_GIT_URL defaults to the .wiki.git of the "origin" remote
#   (git@github.com:OWNER/REPO.git -> git@github.com:OWNER/REPO.wiki.git).
#
# Clones the wiki repository into a temporary directory, replaces its content with
# docs/wiki/ (pages, _Sidebar.md, _Footer.md, images/), shows the changes, and commits
# and pushes them after a confirmation. The wiki must be enabled and have at least one
# page (create "Home" once in the browser), otherwise GitHub has no wiki repository to clone.
set -euo pipefail

repo_root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
src="$repo_root/docs/wiki"

if [ $# -ge 1 ]; then
    wiki_url=$1
else
    origin=$(git -C "$repo_root" remote get-url origin)
    wiki_url=${origin%.git}.wiki.git
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/hydra-wiki.XXXXXX")
trap 'rm -rf "$work"' EXIT

echo "wiki repository: $wiki_url"
git clone --quiet "$wiki_url" "$work/wiki"

# replace everything but .git with docs/wiki/
find "$work/wiki" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
cp -R "$src"/. "$work/wiki/"

cd "$work/wiki"
git add -A
if git diff --cached --quiet; then
    echo "wiki is up to date"
    exit 0
fi
git status --short
source_commit=$(git -C "$repo_root" rev-parse --short HEAD)
dirty=$(git -C "$repo_root" status --porcelain -- docs/wiki)
read -r -p "commit and push these changes? [y/N] " answer
[ "$answer" = y ] || { echo "nothing pushed"; exit 1; }
git commit --quiet -m "Sync from docs/wiki at $source_commit${dirty:+ (with uncommitted changes)}"
git push --quiet
echo "pushed"
