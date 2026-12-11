#!/usr/bin/env bash
# Snapshot-freshness assertion (AGENTS rule 11, 2026-12-11).
#
# Background: a fix committed to the main repo AFTER a snapshot was cut
# silently never reaches the training on that snapshot (reproduced 3x;
# latest: guard fix 46370a4 missing from the fwnats01 snapshot, 2026-12-11).
# This check turns "snapshot base vs main repo HEAD" into a launch-time
# abort instead of a checklist item someone has to remember.
#
# Usage:
#   require_snapshot_fresh.sh <SNAPSHOT_DIR> [MAIN_REPO] [--allow-stale <sha>]...
#
# SNAPSHOT_DIR must contain SNAPSHOT_BASE (main-repo commit SHA written by
# the cp -a procedure). Abort if the main repo has newer commits touching
# me_rssm/ or mmdet3d/ (training code paths). Deliberately shipping without
# a listed fix is allowed ONLY via --allow-stale <sha> per exempted commit,
# and must be recorded in the training record.
set -euo pipefail

SNAP=${1:?usage: require_snapshot_fresh.sh <SNAPSHOT_DIR> [MAIN_REPO] [--allow-stale <sha>]...}
shift
MAIN=/home/lurui/workspace/R4Det
ALLOW=()
while [ $# -gt 0 ]; do
    case "$1" in
        --allow-stale) ALLOW+=("$2"); shift 2 ;;
        *) MAIN=$1; shift ;;
    esac
done

BASE_FILE="$SNAP/SNAPSHOT_BASE"
if [ ! -f "$BASE_FILE" ]; then
    echo "ABORT: $BASE_FILE missing — snapshot predates the SNAPSHOT_BASE" \
         "convention (rule 11 ④). Re-cut the snapshot or write the base" \
         "commit SHA before launching." >&2
    exit 1
fi
BASE=$(cat "$BASE_FILE")

STALE=""
if ! STALE=$(git -C "$MAIN" log --oneline "$BASE..HEAD" -- me_rssm mmdet3d 2>&1); then
    # Never treat a git failure as "fresh" (history rewrites/squash have
    # happened in this repo; a missing base commit must abort loudly).
    echo "ABORT: git log failed against base $BASE (commit unknown to" \
         "main repo? history rewritten?):" >&2
    echo "$STALE" >&2
    exit 1
fi
[ -z "$STALE" ] && { echo "snapshot fresh: $SNAP (base $BASE)"; exit 0; }

UNEXCUSED=""
while IFS= read -r line; do
    sha=$(echo "$line" | awk '{print $1}')
    skip=""
    for a in "${ALLOW[@]:-}"; do
        [ "$a" ] && { [ "${sha#"$a"}" != "$sha" ] || [ "${a#"$sha"}" != "$a" ]; } && skip=1
    done
    [ "$skip" ] || UNEXCUSED+="$line"$'\n'
done <<< "$STALE"

if [ -n "$UNEXCUSED" ]; then
    echo "ABORT: snapshot $SNAP (base $BASE) is BEHIND the main repo:" >&2
    echo "$UNEXCUSED" >&2
    echo "Re-cut the snapshot, or pass --allow-stale <sha> per exempted" \
         "commit and record the exemption in the training record." >&2
    exit 1
fi
echo "snapshot stale but excused: $SNAP (base $BASE, exempted: ${ALLOW[*]})"
