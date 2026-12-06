#!/usr/bin/env bash
# Regenerate patches/svt-av1/0001-metalav1-integration-hooks.patch from the working tree of the
# third_party/SVT-AV1 submodule (run after editing MetalAV1 hooks inside SVT-AV1).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
git -C "$ROOT/third_party/SVT-AV1" diff > "$ROOT/patches/svt-av1/0001-metalav1-integration-hooks.patch"
echo "Updated patches/svt-av1/0001-metalav1-integration-hooks.patch ($(git -C "$ROOT/third_party/SVT-AV1" diff --stat | tail -1))"
