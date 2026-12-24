#!/usr/bin/env python3
"""Make every preset decision of SVT-AV2 switchable at run time, to measure them one by one.

  instrument.py SVT_AV2_SOURCE sites.json

Each if/else chain that compares enc_mode with ENC_Mx becomes a numbered site. The environment variable
AV2_AB="12:7,30:5" makes site 12 act as preset 7 and site 30 as preset 5; without it the output is unchanged.
AV2_ABHIT=file writes the numbers of the sites that were evaluated. For experiments only, not for release builds.
"""
import json, re, sys

root, out = sys.argv[1:3]
FILES = ["Source/Lib/Codec/enc_mode_config.c", "Source/Lib/Codec/initial_rc_process.c", "Source/Lib/Codec/md_config_process.c",
         "Source/Lib/Codec/resource_coordination_process.c", "Source/Lib/Globals/enc_handle.c"]
CMP = re.compile(r"((?:\w+(?:->|\.))*enc_mode)\s*(<=|>=|<|>)\s*ENC_(MRS|MR|M\d+)\b")
FUNC = re.compile(r"^[A-Za-z_].*?\b(\w+)\(")
sites = []
for name in FILES:
    path, lines, func, chains, last = f"{root}/{name}", [], "", {}, None
    text = open(path).read()
    assert "AB_MODE(" not in text, "already instrumented"
    for no, line in enumerate(text.split("\n"), 1):
        if m := FUNC.match(line):
            func = m[1]
        if func != "copy_api_from_app" or no > 4012 or no < 3980:
            hits = list(CMP.finditer(line))
            ind = len(line) - len(line.lstrip())
            if re.match(r"\s*if ", line):
                chains.pop((func, ind), None)
            if hits:
                if re.match(r"\s*(\} )?else if", line) and (func, ind) in chains:
                    s = chains[func, ind]
                elif re.match(r"\s*(\(|&&|\|\||!)", line) and last and last["func"] == func:
                    s = last
                else:
                    s = dict(id=len(sites), file=name.split("/")[-1], line=no, func=func, edges=[], sets="")
                    sites.append(s)
                    if re.match(r"\s*(\} else )?if ", line):
                        chains[func, ind] = s
                last = s
                for h in hits:
                    v = {"MRS": -2, "MR": -1}.get(h[3]) if h[3][1] in "RM" and not h[3][1:].isdigit() else int(h[3][1:])
                    s["edges"].append(v + (h[2] in ("<=", ">")))
                line = CMP.sub(lambda h: f"AB_MODE({h[1]}, {s['id']}) {h[2]} ENC_{h[3]}", line)
            if last and not last["sets"] and (m := re.search(r"([\w>.\-\[\]]+)\s*=[^=]", line)):
                last["sets"] = m[1]
        lines.append(line)
    open(path, "w").write("\n".join(lines))
for s in sites:
    s["edges"] = sorted(set(s["edges"]))
hdr = f"{root}/Source/API/svt_av2_enc.h"
t = open(hdr).read()
t = t.replace("#define DEFAULT -1\n", """#define DEFAULT -1
extern short         svt_ab_tab[1024];
extern unsigned char svt_ab_hit[1024];
#define AB_MODE(m, id) (svt_ab_hit[id] = 1, svt_ab_tab[id] == 9999 ? (int)(m) : (int)svt_ab_tab[id])
#define AB_KNOB(field, id) ((field) = svt_ab_tab[id] == 9999 ? (field) : svt_ab_tab[id])
""", 1)
open(hdr, "w").write(t)
# Numbers 900 and up are the thresholds of the block size search themselves.
path = f"{root}/{FILES[0]}"
t = open(path).read()


def before(text, mark, add, start):
    i = text.index(mark, text.index(start))
    return text[:i] + add + text[i:]


knobs = lambda names, first: "".join(f"        AB_KNOB(ctrls->{n}, {first + i});\n" for i, n in enumerate(names))
t = before(t, "    if (scs->static_config.qp >= ctrls->trust_skip_max_qp)", "    {\n" + knobs(
    ["max_up", "max_down", "up_th_1", "up_th_2", "down_th_1", "down_th_2", "cost_band_th", "trust_skip_min_size",
     "ref_min_sq_size_down", "down_density_th[0]", "down_density_th[1]", "down_density_th[2]"], 902) + "    }\n",
    "static void set_block_based_depth_refinement_controls")
t = before(t, "    set_block_based_depth_refinement_controls(scs, &ctx->depth_refinement_ctrls",
           "    if (is_not_last_layer)\n        AB_KNOB(depth_refinement_level, 900);\n    else\n        AB_KNOB(depth_refinement_level, 901);\n",
           "void svt_aom_sig_deriv_enc_dec_common(")
i = t.index("void set_partition_ctrls(const PictureControlSet* pcs, PartitionCtrls* ctrls")
i = t.index("\n    }\n", i) + 7  # end of the switch
t = t[:i] + "    if (pcs && partition_level && partition_level < 8) {  // second pass only\n" + knobs(
    ["H_vs_V_split_rate_th", "dist_exit_th", "rate_exit_th", "part_rate_vs_none_rate_th", "current_depth_split_cost_th",
     "parent_depth_split_cost_th", "bslice_4xN_level", "part_rate_vs_none_rate_th_tip", "current_depth_early_exit_th",
     "parent_depth_early_exit_th", "skip_breakout"], 920) + "    }\n" + t[i:]
open(path, "w").write(t)
with open(path, "a") as f:
    f.write("""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
short         svt_ab_tab[1024];
unsigned char svt_ab_hit[1024];
static void svt_ab_dump(void) {
    const char* p = getenv("AV2_ABHIT");
    FILE*       f = p ? fopen(p, "w") : NULL;
    for (int i = 0; f && i < 1024; i++)
        if (svt_ab_hit[i])
            fprintf(f, "%d\\n", i);
    if (f)
        fclose(f);
}
__attribute__((constructor)) static void svt_ab_init(void) {
    for (int i = 0; i < 1024; i++) svt_ab_tab[i] = 9999;
    for (const char* p = getenv("AV2_AB"); p && *p;) {
        int id, m, n = 0;
        if (sscanf(p, "%d:%d%n", &id, &m, &n) != 2 || id < 0 || id >= 1024)
            abort();
        svt_ab_tab[id] = (short)m;
        p += n;
        p += *p == ',';
    }
    atexit(svt_ab_dump);
}
""")
json.dump(sites, open(out, "w"), indent=0)
print(len(sites), "sites")
