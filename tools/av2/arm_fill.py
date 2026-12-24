#!/usr/bin/env python3
"""Give SVT-AV2 on Arm the vector code it lacks: Intel SSE/AVX2 intrinsics compiled for NEON through SIMDe.

  arm_fill.py SVT_AV2_SOURCE SIMDE_CHECKOUT [--skip NAMES]

Every function that has an Intel intrinsic version but only plain C on Arm gets the Intel version, compiled with the
headers in arm_shim. The results are bit-exact. Then build SVT-AV2 for Arm as usual.
"""
import argparse, os, re, shutil

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("source"), ap.add_argument("simde")
ap.add_argument("--skip", default="", help="comma separated functions to leave in C")
args = ap.parse_args()
lib, here = f"{args.source}/Source/Lib", os.path.dirname(os.path.abspath(__file__))
DIRS = ["ASM_SSE2", "ASM_SSSE3", "ASM_SSE4_1", "ASM_AVX2"]
NATIVE = {"av2_highbd_quantize_fp": "av2_highbd_quantize_fp_neon"}  # written by hand, faster than the converted code
usable = set(open(f"{here}/arm_shim/usable.txt").read().split())  # does not need Intel assembly
skip = set(args.skip.split(","))
total = 0
for name in ("common_dsp_rtcd.c", "aom_dsp_rtcd.c"):
    path = f"{lib}/Codec/{name}"
    t = open(path).read()
    assert "ASM_SIMDE" not in t, "already done"
    # the function body is: #ifdef ARCH_X86_64 (Intel) #elif defined ARCH_AARCH64 (Arm) #else (C) #endif
    x0 = re.compile(r"(?m)^#if.*ARCH_X86_64(?!.*AARCH64)").search(t, re.search(r"(?m)^void svt_aom_setup_\w*rtcd_internal\(", t).end()).start()
    depth, marks = 0, []
    for m in re.finditer(r"(?m)^#(if|elif|else|endif)", t[x0:]):
        if m[1] == "if":
            depth += 1
        elif depth == 1:
            marks.append(x0 + m.start())
        if m[1] == "endif":
            depth -= 1
            if not depth:
                break
    a0, end = marks[0], marks[1]
    assert "ARCH_AARCH64" in t[a0:t.index("\n", a0)]
    a1 = t.index("\n", a0)
    x86 = {}
    for m in re.finditer(r"SET_(\w+)\(\s*(\w+),([^;]*)\);", t[x0:a0]):
        impl = [v.strip() for v in m[3].split(",")]
        best = [v for v in impl[1:] if v in usable]
        if best and m[1] != "ONLY_C":
            x86[m[2]] = best[-1]
    part, decl = t[a1:end], []

    def fill(m):
        n, c = m[1], m[2].strip()
        if n not in x86 or n in skip:
            return m[0]
        best = NATIVE.get(n, x86[n])
        decl.append(f"extern __typeof__({c}) {best};")
        return f"SET_NEON({n}, {c}, {best});"

    part = re.sub(r"SET_ONLY_C\(\s*(\w+),([^;]*)\);", fill, part)
    t = t[:a1] + part + t[end:]
    first = re.search(r"(?m)^void svt_aom_setup_\w*rtcd_internal\(", t)
    t = t[:first.start()] + "// Intel vector code compiled for Arm (ASM_SIMDE)\n#if defined(ARCH_AARCH64)\n" + "\n".join(decl) + "\n#endif\n\n" + t[first.start():]
    open(path, "w").write(t)
    total += len(decl)
shutil.copytree(f"{here}/arm_shim", f"{lib}/ASM_SIMDE", dirs_exist_ok=True)
shutil.copytree(f"{args.simde}/simde", f"{lib}/ASM_SIMDE/simde", dirs_exist_ok=True)
inc = "\n".join(f"    ${{PROJECT_SOURCE_DIR}}/Source/{d}" for d in
                ["Lib/ASM_SIMDE", "API", "Lib/Codec", "Lib/Codec/avm_compat", "Lib/Codec/avm_compat/avm_dsp", "Lib/C_DEFAULT", "Lib/Globals"] +
                ["Lib/" + d for d in DIRS])
with open(f"{lib}/ASM_SIMDE/stubs.c", "w") as f:  # Intel assembly that only unused functions refer to
    f.write("#include <stdlib.h>\n" + "".join(f"void {n}(void);\nvoid {n}(void) {{ abort(); }}\n"
                                              for n in open(f"{here}/arm_shim/missing.txt").read().split()))
open(f"{lib}/ASM_SIMDE/CMakeLists.txt", "w").write(f"""# Intel intrinsic files compiled for Arm through SIMDe
file(GLOB simde_src {" ".join("${PROJECT_SOURCE_DIR}/Source/Lib/" + d + "/*.c" for d in DIRS)})
remove_definitions(-DARCH_AARCH64=1)
add_library(ASM_SIMDE STATIC ${{simde_src}} stubs.c quantize_fp_neon.c)
target_compile_definitions(ASM_SIMDE PRIVATE ARCH_X86_64=1 SIMDE_ENABLE_NATIVE_ALIASES)
target_compile_options(ASM_SIMDE PRIVATE -w -flax-vector-conversions -ffunction-sections)
target_include_directories(ASM_SIMDE BEFORE PRIVATE
{inc}
    ${{PROJECT_SOURCE_DIR}} ${{PROJECT_SOURCE_DIR}}/third_party/fastfeat)
""")
p = f"{lib}/CMakeLists.txt"
t = open(p).read()
t = t.replace("    add_subdirectory(ASM_NEON)\n", "    add_subdirectory(ASM_NEON)\n    add_subdirectory(ASM_SIMDE)\n", 1)
t = t.replace("    target_sources(svtav2 PRIVATE $<TARGET_OBJECTS:ASM_NEON>)\n", "    target_sources(svtav2 PRIVATE $<TARGET_OBJECTS:ASM_NEON>)\n    target_link_libraries(svtav2 PRIVATE $<BUILD_INTERFACE:ASM_SIMDE>)\n", 1)
assert t.count("ASM_SIMDE") == 2
open(p, "w").write(t)
print(total, "functions filled")
