#!/usr/bin/env bash
# Clone upstream ByteDance verl at the pinned commit in UPSTREAM and apply SPAR/PEAR patches.
# Usage:
#   bash spar/rl_engine/patches/verl/apply_verl_patches.sh [TARGET_DIR]
set -euo pipefail

PATCH_ROOT=$(cd "$(dirname "$0")" && pwd -P)
# shellcheck source=UPSTREAM
source "$PATCH_ROOT/UPSTREAM"

TARGET_DIR=${1:-./third_party/verl}
if [ ! -d "$TARGET_DIR/.git" ]; then
  git clone "$VERL_URL" "$TARGET_DIR"
fi

git -C "$TARGET_DIR" fetch origin "$VERL_COMMIT"
git -C "$TARGET_DIR" checkout --force "$VERL_COMMIT"
git -C "$TARGET_DIR" am --abort >/dev/null 2>&1 || true

for patch in "$PATCH_ROOT/patches/"*.patch; do
  git -C "$TARGET_DIR" am --3way "$patch"
done

echo "Applied $(ls -1 "$PATCH_ROOT/patches/"*.patch | wc -l) verl patches onto $TARGET_DIR ($VERL_COMMIT)."
echo "Install editable with: pip install --no-deps -e $TARGET_DIR"
