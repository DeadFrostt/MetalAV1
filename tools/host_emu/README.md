# Host emulator (no Metal)

Builds SVT-AV1 with the MetalAV1 hooks on any host (Linux x86-64/aarch64, or macOS without the Metal
toolchain) and replaces the GPU side of the **exact** offloads with a CPU executor that has the same
semantics. Everything except the Metal kernel itself runs for real: the picture-decision job enumeration,
the level-1 planner, the lookups at every SVT call site, the not-ready fallback and the
release/cancel paths. The other GPU bridges (legacy approximate ME, lookahead brain, intra partition,
CDEF, capture) report "unavailable".

The Metal kernels are checked separately on a Mac by `metalav1_hme_exact` (tests/test_sad_loop.cpp,
GPU vs SVT C and NEON); this emulator checks that the SVT integration around them is exact.

```bash
cmake -S tools/host_emu -B build/host_emu -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build/host_emu
build/host_emu/bin/metalav1_emu_hme_test          # runtime + planner path vs SVT's C kernel
tools/host_emu/verify_emu.sh build/host_emu clip1.y4m clip2.y4m   # PRESETS="2 4 5 6" FRAMES=16
```

`verify_emu.sh` checks, per clip and preset, that the exact-HME encode is byte-identical to
`METALAV1_GPU=0`, reports predicted/used searches with `METALAV1_HME_WAIT=1` (no timing, so a miss is
a misprediction), and that corrupting the results (`METALAV1_EMU_CORRUPT=1`) changes the encode, which
proves they are consumed.

On x86 the build uses SVT's C kernels only (`METALAV1_EMU_C_ONLY=ON`, no NASM needed), so its SAD
tie-breaking is the C reference's, which the GPU kernel and SVT's NEON kernels also follow.
Synthetic clips are enough to exercise the logic, e.g.
`ffmpeg -f lavfi -i "testsrc2=size=640x360:rate=30,format=yuv420p" -frames:v 24 clip.y4m`.
