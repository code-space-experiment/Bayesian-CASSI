"""Table 4 (ablation) recomputed as the mean of five (check against the paper) and of all six reconstructors.
2026-11-08.  Run from the project root: py -3 experiments/probeFZ/tab4_sixmean.py"""
import json
from pathlib import Path

import numpy as np

R = Path("results/FZ")
SIX = ["DPU", "SSR", "L9", "DAUHST", "RDLUF", "MSTPP"]
FIVE = [b for b in SIX if b != "L9"]
CAMS = ["pan", "rgbG", "three"]
m = lambda v: float(np.mean(v))  # noqa: E731
E12 = json.load(open(R / "E12_summary.json"))["e2"]
X30 = {b: json.load(open(R / f"x30_{b}.json")) for b in SIX}
X26 = {b: json.load(open(R / f"x26_{b}.json")) for b in SIX}
X13 = {b: json.load(open(R / f"x13_{b}.json")) for b in SIX}
X10 = {b: json.load(open(R / f"x10_{b}_kaist.json")) for b in SIX}
X18 = json.load(open(R / "x18.json"))["swap"]


def x10_raw(b, c):
    if c == "three":
        ks = [q for q in X10[b]["stack"] if q.startswith("rgb_first/rgbN+ms6+pan/") and "40dB" in q]
        return m([m(X10[b]["stack"][q]["C_raw"]) for q in ks])
    return m([m(X10[b]["single"][f"{c}/40dB/s{s}"]["C_raw"]) for s in range(3)])


def x10_C(b, c):
    if c == "three":
        ks = [q for q in X10[b]["stack"] if q.startswith("rgb_first/rgbN+ms6+pan/") and "40dB" in q]
        return m([m(X10[b]["stack"][q]["C"]) for q in ks])
    return m([m(X10[b]["single"][f"{c}/40dB/s{s}"]["C"]) for s in range(3)])


ROWS = {
    "CS (x30)": lambda b, c: X30[b][f"{c}/40dB"]["CS"]["psnr"],
    "A (e2)": lambda b, c: E12[b][f"kaist/{c}/40dB"]["A"],
    "B (e2)": lambda b, c: E12[b][f"kaist/{c}/40dB"]["B"],
    "AT (e2)": lambda b, c: E12[b][f"kaist/{c}/40dB"]["AT"],
    "C (e2)": lambda b, c: E12[b][f"kaist/{c}/40dB"]["C"],
    "C (x30)": lambda b, c: X30[b][f"{c}/40dB"]["C"]["psnr"],
    "other G0 (x18)": lambda b, c: m([X18[b][f"{c}/src_{s}"] for s in SIX if s != b]),
    "AR1 (x18)": lambda b, c: X18[b][f"{c}/ar1"],
    "own (x18)": lambda b, c: X18[b][f"{c}/own_KC"],
    "R0 none (x26)": lambda b, c: m([o["psnr_R0"] for o in X26[b]["kaist"][f"{c}/40dB"]]),
    "R1 D (x26)": lambda b, c: m([o["psnr_R1"] for o in X26[b]["kaist"][f"{c}/40dB"]]),
    "R2 C (x26)": lambda b, c: m([o["psnr_R2"] for o in X26[b]["kaist"][f"{c}/40dB"]]),
    "A_beta (x13)": lambda b, c: m([m(X13[b][f"{c}/40dB/s{s}"]["rows"]["A_beta"]) for s in range(3)]),
    "B_beta (x13)": lambda b, c: m([m(X13[b][f"{c}/40dB/s{s}"]["rows"]["B_beta"]) for s in range(3)]),
    "C (x10)": x10_C,
    "C_raw (x10)": x10_raw,
}
out = {}
for name, f in ROWS.items():
    r = {}
    for grp, bs in (("five", FIVE), ("six", SIX)):
        try:
            r[grp] = [m([f(b, c if not (name.endswith("(x10)") and c == "rgbG") else "rgbG") for b in bs]) for c in CAMS]
        except Exception as ex:  # noqa: BLE001
            r[grp] = repr(ex)[:80]
    try:
        r["L9"] = [f("L9", c) for c in CAMS]
    except Exception as ex:  # noqa: BLE001
        r["L9"] = repr(ex)[:80]
    out[name] = r
    fmt = lambda v: " ".join(f"{x:6.2f}" for x in v) if isinstance(v, list) else v  # noqa: E731
    print(f"{name:16s} five {fmt(r['five'])} | six {fmt(r['six'])} | L9 {fmt(r['L9'])}")
nll = {grp: {mm: m([E12[b]["kaist_nll"][mm] for b in bs]) for mm in ("A", "B", "AT", "C")} for grp, bs in (("five", FIVE), ("six", SIX))}
print("NLL", nll)
out["nll"] = nll
json.dump(out, open(R / "tab4_sixmean_20261108.json", "w"), indent=1)
