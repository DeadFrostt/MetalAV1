#!/bin/bash
# build.sh FOLDER : fetch SVT-AV2, add the fast presets M6-M8 (and the Arm vector code on Apple Silicon) and build it
# The encoder ends up in FOLDER/svtav2 . Needs git, cmake, python3 and a C compiler. Nothing is installed.
set -e
here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$1"; cd "$1"
fetch() { # NAME URL COMMIT
    [ -d "$1" ] && return
    git init -q "$1.tmp"; git -C "$1.tmp" fetch -q --depth 1 "$2" "$3"; git -C "$1.tmp" checkout -q FETCH_HEAD; mv "$1.tmp" "$1"
}
if [ ! -f svt-av2/.ready ]; then
    fetch svt-av2 https://github.com/AOMediaCodec/SVT-AV2 e313563dac3f7d150bec73c85f09b5362fa8c730
    git -C svt-av2 apply "$here/../../patches/svt-av2/0001-unlock-presets-m6-m12.patch"
    python3 "$here/make_presets.py" svt-av2 "$here/presets.json"
    case $(uname -m) in arm64 | aarch64)
        fetch simde https://github.com/simd-everywhere/simde 587e10c1bffef68b7d8691f8d35f1dbb7bb2568c
        python3 "$here/arm_fill.py" svt-av2 simde ;;
    esac
    touch svt-av2/.ready
fi
cmake -S svt-av2 -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DSVT_AV2_LTO=OFF -DBUILD_TESTING=OFF \
    -DSVT_AV2_LOCALIZE_SYMBOLS=OFF -DCMAKE_OUTPUT_DIRECTORY="$PWD/build/out"
cmake --build build -j "${J:-$(getconf _NPROCESSORS_ONLN)}"
cp build/out/svtav2 svtav2
echo "ready: $PWD/svtav2"
