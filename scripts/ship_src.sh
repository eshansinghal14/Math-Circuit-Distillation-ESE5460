#!/usr/bin/env bash
# Pack the committed src/ plus src/BUILD_INFO.json (commit, code hash) as a tar on stdout, for a run machine:
#
#   scripts/ship_src.sh | ssh <host> 'tar x -C /content/Math-Circuit-Distillation-ESE5460'
#
# Bookkeeping rule (RESEARCH_NOTES section 6): code changed for a run is committed and pushed first, and the
# run records that commit. So this refuses when src/ has uncommitted changes or HEAD is not on a remote
# branch. ALLOW_UNPUSHED=1 skips the push check (still records pushed=false in BUILD_INFO.json).
# Files are taken from the commit (git archive, LF line endings: CRLF changes the teacher-cache digest).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
PY="${PYTHON:-python}"

if [ -n "$(git status --porcelain -- src)" ]; then
    echo "ship_src: src/ has uncommitted changes - commit and push them first:" >&2
    git status --short -- src >&2
    exit 1
fi
git fetch -q origin 2>/dev/null || echo "ship_src: warning: could not fetch origin; push check uses local refs" >&2
COMMIT="$(git rev-parse HEAD)"
if [ -z "$(git branch -r --contains "$COMMIT")" ] && [ "${ALLOW_UNPUSHED:-0}" != "1" ]; then
    echo "ship_src: $COMMIT is not on any remote branch - git push first (or ALLOW_UNPUSHED=1)" >&2
    exit 1
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/src"
"$PY" src/provenance.py build-info > "$TMP/src/BUILD_INFO.json"
git -c core.autocrlf=false archive --format=tar -o "$TMP/src.tar" HEAD src
tar -rf "$TMP/src.tar" -C "$TMP" src/BUILD_INFO.json
echo "ship_src: $(git log -1 --format='%h %s') (code hash $("$PY" src/provenance.py hash))" >&2
cat "$TMP/src.tar"
