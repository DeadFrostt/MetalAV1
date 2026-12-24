#!/usr/bin/env python3
"""Add real presets above M5 to a clean SVT-AV2 source tree (with the unlock patch applied).

  make_presets.py SVT_AV2_SOURCE presets.json

presets.json maps preset numbers, from 6 up without gaps, to switch lists "SITE:PRESET,...", as printed by
scripts/av2_ablate.py. Each new preset is M5 with those switches. Presets up to M5 give the same output as before.
"""
import json, os, re, subprocess, sys, tempfile

root, spec = sys.argv[1], json.load(open(sys.argv[2]))
nums = sorted(map(int, spec))
assert nums == list(range(6, 6 + len(nums))) and nums, "presets must be numbered 6, 7, ..."
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable, os.path.dirname(os.path.abspath(__file__)) + "/instrument.py", root, tmp + "/sites.json"], check=True)
    sites = json.load(open(tmp + "/sites.json"))
hdr, src = f"{root}/Source/API/svt_av2_enc.h", f"{root}/Source/Lib/Codec/enc_mode_config.c"
t = open(hdr).read()
a, b = t.index("extern short         svt_ab_tab"), t.index("\n", t.index("#define AB_KNOB")) + 1
t = t[:a] + """// The presets above M5 are M5 with single decisions taken from other presets (tables in enc_mode_config.c)
int svt_av2_preset_mode(int enc_mode, int site);
int svt_av2_preset_knob(int enc_mode, int id, int value);
#define AB_MODE(m, id) svt_av2_preset_mode(m, id)
""" + t[b:]
t = re.sub(r"(#define SVT_AV2_MAX_SUPPORTED_PRESET) ENC_M\d+", rf"\1 ENC_M{nums[-1]}", t)
open(hdr, "w").write(t)
t = open(src).read()
t = t[:t.index("\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\nshort         svt_ab_tab")]


def knobs(t, func, mode):
    i = t.index(func)
    j = t.index("\n}\n", i)
    return t[:i] + re.sub(r"AB_KNOB\((.+?), (\d+)\);", rf"\1 = svt_av2_preset_knob({mode}, \2, \1);", t[i:j]) + t[j:]


t = knobs(t, "static void set_block_based_depth_refinement_controls", "scs->static_config.enc_mode")
t = knobs(t, "void set_partition_ctrls(const PictureControlSet* pcs, PartitionCtrls* ctrls", "pcs->enc_mode")
t = knobs(t, "void svt_aom_sig_deriv_enc_dec_common(", "enc_mode")
t = t.replace("AB_LEVEL(", "preset_level(pcs, pd_pass, ")
assert "AB_KNOB" not in t
i = t.index("void svt_aom_sig_deriv_enc_dec_default(")
t = t[:i] + """// search level of one tool in the second pass; id + 1 applies to all frames but the base layer
static int preset_level(const PictureControlSet* pcs, PdPass pd_pass, int level, int id) {
    if (pd_pass == PD_PASS_0) {
        return level;
    }
    if (pcs->temporal_layer_index) {
        level = svt_av2_preset_knob(pcs->enc_mode, id + 1, level);
    }
    return svt_av2_preset_knob(pcs->enc_mode, id, level);
}

""" + t[i:]
tab = {n: {int(a): int(b) for a, b in (x.split(":") for x in spec[str(n)].split(",") if x)} for n in nums}
rows = "".join("    {" + ", ".join(str(tab[n].get(s["id"], 5)) for s in sites) + "}, // M" + str(n) + "\n" for n in nums)
kn = "".join(f"    {{{n}, {i}, {v}}},\n" for n in nums for i, v in sorted(tab[n].items()) if i >= 900)
t += f"""
static const signed char preset_site[{len(nums)}][{len(sites)}] = {{
{rows}}};
static const int preset_knob[][3] = {{ // preset, threshold, value
{kn}    {{0, 0, 0}},
}};
int svt_av2_preset_mode(int enc_mode, int site) {{
    return enc_mode <= ENC_M5 ? enc_mode : preset_site[AOMMIN(enc_mode, ENC_M{nums[-1]}) - ENC_M6][site];
}}
int svt_av2_preset_knob(int enc_mode, int id, int value) {{
    for (int i = 0; preset_knob[i][0]; i++)
        if (preset_knob[i][0] == enc_mode && preset_knob[i][1] == id)
            return preset_knob[i][2];
    return value;
}}
"""
open(src, "w").write(t)
print("presets", nums)
