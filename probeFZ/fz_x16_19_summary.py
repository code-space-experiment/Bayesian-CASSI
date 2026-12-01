"""Summary of X16-X19 against the criteria pre-registered in.
Run (project root): py -3 experiments/probeFZ/fz_x16_19_summary.py -> results/FZ/X16_19_summary.json + stdout"""
import json
from pathlib import Path

import numpy as np

R = Path("results/FZ")
N5 = ["DPU", "SSR", "DAUHST", "RDLUF", "MSTPP"]
L = lambda n: json.loads((R / n).read_text())  # noqa: E731
x16 = {b: L(f"x16_{b}.json") for b in N5 + ["L9"]}
x17 = {b: L(f"x17_{b}.json") for b in N5 + ["L9"]}
x18 = L("x18.json")
x19 = {b: L(f"x19_{b}.json") for b in N5}
out = {}
m5 = lambda f: float(np.mean([f(b) for b in N5]))  # noqa: E731

# ---------------- X16
g = {}
for cam in ("pan", "in2set", "rgbG"):
    ref = m5(lambda b: x16[b]["gain"][f"{cam}/+0.00"]["C/fix"])
    row = {}
    for e in ("-0.10", "-0.05", "+0.00", "+0.05", "+0.10"):
        k = f"{cam}/{e}"
        row[e] = {m: round(m5(lambda b: x16[b]["gain"][k][m]), 3) for m in ("A/fix", "C/fix", "A/on", "C/on")}
    g[cam] = dict(ref_C_exact=round(ref, 3), rows=row,
                  P1_max_drop_on=round(max(ref - row[e]["C/on"] for e in row if e != "+0.00"), 3),
                  P1_cost_at_0=round(ref - row["+0.00"]["C/on"], 3),
                  P3_C_ge_A_on=all(row[e]["C/on"] >= row[e]["A/on"] for e in row))
out["X16_gain"] = g
P1 = all(v["P1_max_drop_on"] <= 0.2 and v["P1_cost_at_0"] <= 0.05 for v in g.values())
s = {}
for cam in ("pan", "rgbG", "three"):
    rows = {}
    for wn in ("t0", "t0.25", "t0.5", "t1", "t2", "r0.5", "r1"):
        rows[wn] = {}
        for noise in ("40", "clean"):
            ns = ["40dB/s0", "40dB/s1", "40dB/s2"] if noise == "40" else ["clean"]
            rows[wn][noise] = {m: round(m5(lambda b: np.mean([x16[b]["shift"][f"{wn}/{cam}/{n}"][m] for n in ns])), 3)
                               for m in ("A/fix", "C/fix", "A/on", "C/on")}
    ref = rows["t0"]["40"]["C/fix"]
    s[cam] = dict(rows=rows,
                  P2_max_drop_on_40=round(max(ref - rows[w]["40"]["C/on"] for w in ("t0.25", "t0.5", "t1", "t2")), 3),
                  P2_cost_at_0_40=round(ref - rows["t0"]["40"]["C/on"], 3),
                  P3_C_ge_A_on_40=all(rows[w]["40"]["C/on"] >= rows[w]["40"]["A/on"] for w in ("t0", "t0.25", "t0.5", "t1", "t2")))
out["X16_shift"] = s
P2 = all(v["P2_max_drop_on_40"] <= 0.5 and v["P2_cost_at_0_40"] <= 0.05 for v in s.values())
P3 = all(v["P3_C_ge_A_on"] for v in g.values()) and all(v["P3_C_ge_A_on_40"] for v in s.values())
out["X16_both"] = {c: {m: round(m5(lambda b: x16[b]["both"][c][m]), 3) for m in ("A/fix", "C/fix", "A/on", "C/on")}
                   for c in ("pan", "rgbG")}
# shift estimation accuracy (pan, 40 dB): estimated |shift| vs true d
acc = {}
for wn, d in (("t0", 0), ("t0.25", .25), ("t0.5", .5), ("t1", 1), ("t2", 2)):
    mags = [float(np.hypot(*e["shift"][0])) for b in N5 for n in ("40dB/s0", "40dB/s1", "40dB/s2")
            for e in x16[b]["est"][f"shift/{wn}/pan/{n}"]]
    acc[wn] = dict(true=d, median_est=round(float(np.median(mags)), 3))
out["X16_shift_est_pan"] = acc
gam = {}
for e in ("-0.10", "-0.05", "+0.00", "+0.05", "+0.10"):
    v = [x["gain"][0] for b in N5 for n in ("40dB/s0", "40dB/s1", "40dB/s2") for x in x16[b]["est"][f"gain/pan/{e}/{n}"]]
    gam[e] = dict(median=round(float(np.median(v)), 4), min=round(min(v), 4), max=round(max(v), 4))
out["X16_gain_est_pan"] = gam
out["X16_L9"] = dict(gain={c: {m: round(x16["L9"]["gain"][f"{c}/+0.05"][m], 3) for m in ("A/fix", "C/fix", "A/on", "C/on")}
                           for c in ("pan", "rgbG")})
out["P1"], out["P2"], out["P3"] = P1, P2, P3

# ---------------- X17
q = {}
q1 = True
for key in x17["SSR"]["rows"]:
    C = m5(lambda b: np.mean(x17[b]["rows"][key]["C"]))
    F = m5(lambda b: np.mean(x17[b]["rows"][key]["F"]))
    A = m5(lambda b: np.mean(x17[b]["rows"][key]["A"]))
    picks = sum(x17[b]["rows"][key]["pick"].count("A") for b in N5)
    l9 = x17["L9"]["rows"][key]
    lA, lC, lF = (float(np.mean(l9[m])) for m in ("A", "C", "F"))
    q[key] = dict(A5=round(A, 3), C5=round(C, 3), F5=round(F, 3), picksA5=picks,
                  nisC5_median=round(float(np.median([v for b in N5 for v in x17[b]["rows"][key]["nis_C"]])), 3),
                  L9_A=round(lA, 3), L9_C=round(lC, 3), L9_F=round(lF, 3), L9_picksA=l9["pick"].count("A"),
                  L9_recovered=(round((lF - lC) / (lA - lC), 3) if lA > lC else None))
    q1 &= F >= C - 0.05
out["X17"] = q
rec = [v["L9_recovered"] for v in q.values() if v["L9_recovered"] is not None]
out["Q1"], out["Q2"] = bool(q1), bool(rec and min(rec) >= 0.5)
out["Q2_detail"] = dict(configs_A_better=len(rec), min_recovered=min(rec) if rec else None)

# ---------------- X18
sw = {}
for tb, row in x18["swap"].items():
    sw[tb] = {}
    for cam in ("pan", "rgbG", "three"):
        own = row[f"{cam}/src_{tb}"]
        others = [row[f"{cam}/src_{sb}"] for sb in x18["ar1"] if sb != tb]
        sw[tb][cam] = dict(own=round(own, 3), others_mean=round(float(np.mean(others)), 3),
                           others_best=round(max(others), 3), ar1=round(row[f"{cam}/ar1"], 3))
out["X18_swap"] = sw
out["X18_ar1"] = x18["ar1"]
pr = x18["pair"]
bs = list(x18["ar1"])
out["X18_pair_relfro"] = {f"{a}|{b}": round(pr[f"{a}|{b}"]["relfro"], 3) for a in bs for b in bs if a < b}
own_minus_others = [sw[t][c]["own"] - sw[t][c]["others_mean"] for t in N5 for c in ("pan", "rgbG", "three")]
own_minus_ar1 = [sw[t][c]["own"] - sw[t][c]["ar1"] for t in N5 for c in ("pan", "rgbG", "three")]
out["X18_own_minus_others_mean5"] = round(float(np.mean(own_minus_others)), 3)
out["X18_own_minus_ar1_mean5"] = round(float(np.mean(own_minus_ar1)), 3)

# ---------------- X19
out["X19"] = {b: dict(band=x19[b]["band_acorr"], pan=x19[b]["pan_dir_acorr"], oracle=x19[b]["oracle_pan40"]) for b in N5}
out["X19_oracle_gain_neigh_minus_pixel"] = {b: round(x19[b]["oracle_pan40"]["neighbours"] - x19[b]["oracle_pan40"]["pixel"], 3)
                                            for b in N5}
(R / "X16_19_summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("P1", "P2", "P3", "Q1", "Q2", "Q2_detail", "X18_own_minus_others_mean5",
                                       "X18_own_minus_ar1_mean5", "X19_oracle_gain_neigh_minus_pixel")}, indent=1))
for cam, v in g.items():
    print("GAIN", cam, v["ref_C_exact"], "maxdrop_on", v["P1_max_drop_on"], "cost0", v["P1_cost_at_0"], "C>=A", v["P3_C_ge_A_on"])
    for e, r in v["rows"].items():
        print("   ", e, r)
for cam, v in s.items():
    print("SHIFT", cam, "maxdrop_on", v["P2_max_drop_on_40"], "cost0", v["P2_cost_at_0_40"], "C>=A", v["P3_C_ge_A_on_40"])
    for w, r in v["rows"].items():
        print("   ", w, r["40"], "| clean", r["clean"])
print("BOTH", out["X16_both"])
print("SHIFT EST", out["X16_shift_est_pan"])
print("GAIN EST", out["X16_gain_est_pan"])
print("L9 gain", out["X16_L9"])
for k, v in q.items():
    print("X17", k, v)
for t, r in sw.items():
    print("X18", t, r)
print("AR1", out["X18_ar1"])
print("PAIR", out["X18_pair_relfro"])
