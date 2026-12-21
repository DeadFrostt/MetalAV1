# Host emulator (no Metal)

Builds SVT-AV1 with the MetalAV1 hooks on any host (Linux x86-64/aarch64, or macOS without the Metal
toolchain) and replaces the GPU side of the **exact** offloads with a CPU executor that has the same
semantics. Everything except the Metal kernel itself runs for real: the picture-decision job enumeration,
the level-1 planner, the lookups at every SVT call site, the not-ready fallback and the
release/cancel paths. The other GPU bridges (legacy approximate ME, lookahead brain, intra partition,
CDEF, capture) report "unavailable".

The Metal kernels are checked separately on a Mac by `metalav1_hme_exact` (tests/test_sad_loop.cpp,
GPU vs SVT C and NEON); this emulator checks that the SVT integration around them is exact.

The approximate ME bridge still reports "unavailable" (the encoder runs its CPU ME), but it records the
requests that reach it: with `METALAV1_STATS=1` it prints `[MetalAV1 emu] approximate ME requests=N`.
`verify_me_gate.sh` uses that to check the SVT-side gates that decide whether the approximate Metal ME
lane runs at all (the P8-P9 TPL-EOB gate: low-EOB mini-GOPs keep CDF inheritance on and must not submit
GPU ME, high-EOB ones do, P10+ is never gated, `METALAV1_ME_EOB_GATE=0` / `METALAV1_ME_EXACT=0` bypass it).

```bash
cmake -S tools/host_emu -B build/host_emu -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build/host_emu
build/host_emu/bin/metalav1_emu_hme_test          # runtime + planner path vs SVT's C kernel
tools/host_emu/verify_emu.sh build/host_emu clip1.y4m clip2.y4m   # PRESETS="2 4 5 6" FRAMES=16
tools/host_emu/verify_me_gate.sh build/host_emu   # approximate-ME TPL-EOB gate (synthesizes its clips with ffmpeg)
```

`verify_emu.sh` checks, per clip and preset, that the exact-HME encode is byte-identical to
`METALAV1_GPU=0`, reports predicted/used searches with `METALAV1_HME_WAIT=1` (no timing, so a miss is
a misprediction), and that corrupting the results (`METALAV1_EMU_CORRUPT=1`) changes the encode, which
proves they are consumed.

`verify_me_gate.sh` covers 8-bit and 10-bit, CRF and VBR, P8/P9/P10, a mixed clip whose first mini-GOP is
low-EOB and second high-EOB, and the environment overrides. It checks that a gated-off P8 encode is
deterministic and byte-identical to `METALAV1_GPU=0`.

`lock_count.c` is a small Linux/glibc `LD_PRELOAD` counter for the SVT threading paths (semaphore and mutex
calls per encode), used to compare thread-overhead changes without a Mac:

```bash
gcc -shared -fPIC -O2 -o /tmp/lock_count.so tools/host_emu/lock_count.c -ldl -lpthread
LD_PRELOAD=/tmp/lock_count.so build/host_emu/bin/SvtAv1EncApp -i clip.y4m --preset 10 --crf 30 --lp 4 -n 8 -b out.ivf
# prints: [lock_count] sem_wait=... sem_post=... mutex_lock=... mutex_unlock=...
```

On x86 the build uses SVT's C kernels only (`METALAV1_EMU_C_ONLY=ON`, no NASM needed), so its SAD
tie-breaking is the C reference's, which the GPU kernel and SVT's NEON kernels also follow.
Synthetic clips are enough to exercise the logic, e.g.
`ffmpeg -f lavfi -i "testsrc2=size=640x360:rate=30,format=yuv420p" -frames:v 24 clip.y4m`.

`verify_cdf_wait.sh <build> clip.y4m ...` checks the Phase 12 scheduling changes: bit-exact against upstream's waiting
rules, and inheriting from an older reference is deterministic and decodes to the encoder's reconstruction. For timing
or BD-rate on x86, configure with `-DMETALAV1_EMU_C_ONLY=OFF` (needs NASM) and pass `--lp 4` to match an M4: hosts with
more cores default to a higher level with many more pictures in flight.
