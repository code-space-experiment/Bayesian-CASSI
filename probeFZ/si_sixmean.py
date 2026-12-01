"""SI numbers recomputed over five (check against the paper) and all six reconstructors.  2026-11-08.
Run from the project root: py -3 experiments/probeFZ/si_sixmean.py"""
import json
from pathlib import Path

import numpy as np

R = Path("results/FZ")
SIX = ["DPU", "SSR", "L9", "DAUHST", "RDLUF", "MSTPP"]
FIVE = [b for b in SIX if b != "L9"]
m = lambda v: float(np.mean(v))  # noqa: E731
J = lambda f: json.load(open(R / f))  # noqa: E731
G = {"five": FIVE, "six": SIX}
out = {}


def show(name, fn):
    r = {g: fn(bs) for g, bs in G.items()}
    out[name] = r
    f = lambda v: " ".join(f"{x:6.2f}" for x in v) if isinstance(v, (list, tuple)) else f"{v:.3f}"  # noqa: E731
    print(f"{name:28s} five {f(r['five'])} | six {f(r['six'])}")


# ---- s-reg (X14): noiseless PAN, translations and rotations
X14 = {b: J(f"x14_{b}.json") for b in SIX}
DS = ["t0", "t0.25", "t0.5", "t1", "t2", "r0.5", "r1"]
for t in ("A", "C"):
    show(f"s-reg {t}", lambda bs, t=t: [m([m(X14[b][f"{d}/pan/clean"][t]) for b in bs]) for d in DS])
show("margin C_reg-C (t0,.5,1,2)", lambda bs: [m([m(X14[b][f"{d}/pan/clean"]["C_reg"]) - m(X14[b][f"{d}/pan/clean"]["C"]) for b in bs])
                                              for d in ("t0", "t0.5", "t1", "t2")])
# ---- gain (X16 without correction, X20 corrected)
X16 = {b: J(f"x16_{b}.json") for b in SIX}
X20 = {b: J(f"x20_{b}.json") for b in SIX}
GS = ["-0.10", "-0.05", "+0.00", "+0.05", "+0.10"]
for cam in ("pan", "in2set", "rgbG"):
    for t in ("A", "C"):
        show(f"gain {cam} {t} fix", lambda bs, cam=cam, t=t: [m([X16[b]["gain"][f"{cam}/{g}"][f"{t}/fix"] for b in bs]) for g in GS])
        show(f"gain {cam} {t} corrected", lambda bs, cam=cam, t=t: [m([X20[b]["gain"][f"{cam}/{g}"][t] for b in bs]) for g in GS])
# ---- shift (X16)
SH = ["t0", "t0.25", "t0.5", "t1", "t2"]
for cam in ("pan", "rgbG", "three"):
    for t in ("C/fix", "C/on"):
        show(f"shift {cam} {t}", lambda bs, cam=cam, t=t: [m([m([X16[b]["shift"][f"{d}/{cam}/40dB/s{s}"][t] for s in range(3)]) for b in bs]) for d in SH])
# ---- frames (mf3g): selected rho - template at K=8, 32
T32 = {b: J(f"mf3g_trans32_{b}.json")["rows"] for b in SIX}
show("frames rho-template K8,K32", lambda bs: [m([m(T32[b][f"none/K{k}"]["struct.psnr"]) - m(T32[b][f"none/K{k}"]["tmpl.psnr"]) for b in bs]) for k in (8, 32)])
# ---- X30: CS noise sweep, three cameras, noiseless
X30 = {b: J(f"x30_{b}.json") for b in SIX}
show("CS pan clean,20dB,loss", lambda bs: [m([X30[b]["pan/clean"]["CS"]["psnr"] for b in bs]), m([X30[b]["sweep/pan/20"]["CS"]["psnr"] for b in bs]),
                                           m([X30[b]["pan/clean"]["CS"]["psnr"] - X30[b]["sweep/pan/20"]["CS"]["psnr"] for b in bs])])
show("C pan clean,20dB,loss", lambda bs: [m([X30[b]["pan/clean"]["C"]["psnr"] for b in bs]), m([X30[b]["sweep/pan/20"]["C"]["psnr"] for b in bs]),
                                          m([X30[b]["pan/clean"]["C"]["psnr"] - X30[b]["sweep/pan/20"]["C"]["psnr"] for b in bs])])
show("three 40dB CS psnr,sam", lambda bs: [m([X30[b]["three/40dB"]["CS"]["psnr"] for b in bs]), m([X30[b]["three/40dB"]["CS"]["sam"] for b in bs])])
show("three 40dB x0 psnr", lambda bs: [m([X30[b]["three/40dB"]["x0"]["psnr"] for b in bs])])
show("three clean CS,A,C", lambda bs: [m([X30[b]["three/clean"][t]["psnr"] for b in bs]) for t in ("CS", "A", "C")])
for t in ("A", "C"):
    for cam in ("pan", "rgbG", "three"):
        r = {b: X30[b][f"rel/{cam}/{t}"] for b in SIX}
        print(f"rel {t} {cam}: ratio", {b: round(r[b]["ratio_overall"], 2) for b in SIX}, "cov", {b: round(100 * r[b]["coverage95"], 1) for b in SIX},
              "dec", {b: (round(min(r[b]["decile_ratio"]), 2), round(max(r[b]["decile_ratio"]), 2)) for b in SIX} if "decile_ratio" in r["DPU"] else list(r["DPU"].keys()))
json.dump(out, open(R / "si_sixmean_20261108.json", "w"), indent=1)
