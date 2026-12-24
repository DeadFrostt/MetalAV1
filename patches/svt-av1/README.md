# SVT-AV1 integration patch

`third_party/SVT-AV1` is a git submodule pinned to upstream SVT-AV1 **main at commit `997cac9c`**
(https://github.com/AOMediaCodec/SVT-AV1). MetalAV1's hooks into the encoder are kept here as a patch
instead of a fork, so they stay small, reviewable and easy to rebase:

- every change is guarded by `#ifdef METALAV1_ENABLE` (stock SVT-AV1 builds are unaffected);
- CMake applies the patch automatically at configure time if it is not already applied;
- after editing code inside `third_party/SVT-AV1`, run `scripts/sync_svt_patch.sh` and commit the updated patch.

The patched files are derived from SVT-AV1 and remain under SVT-AV1's license
(BSD 3-Clause Clear License + Alliance for Open Media Patent License 1.0); see
`third_party/SVT-AV1/LICENSE.md` and `third_party/SVT-AV1/PATENTS.md`.
