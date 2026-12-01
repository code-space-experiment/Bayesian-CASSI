"""Summary of E1/E2 ().  Run from the project root: py -3 experiments/probeFZ/fz_e12_summary.py
Writes results/FZ/E12_summary.json; prints the report."""
import json
from pathlib import Path

import numpy as np
from scipy import stats

RES = Path("results/FZ")
BASES = ["SSR", "L9", "DPU", "DAUHST", "RDLUF", "MSTPP"]
NORMAL = [b for b in BASES if b != "L9"]
MODELS = ["A", "B", "AT", "C"]
CAMS = ["pan", "rgbG", "three"]


def ci(d):
    d = np.asarray(d, float)
    m = d.mean()
    h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return m, m - h, m + h


out = dict(repro={}, e2={}, e1={})
# ---------------- E2
for b in BASES:
    r = json.load(open(RES / f"e2_{b}.json"))
    x27 = json.load(open(RES / f"x27_{b}.json"))
    # reproduction vs X27 (A and C=R2), KAIST 40/20 dB and Harvard
    dmax = 0.0
    for cam in CAMS:
        for snr in ("40dB", "20dB"):
            old = {(o["scene"], o["seed"]): o for o in x27["kaist"][f"{cam}/{snr}"]}
            for s in range(3):
                for o in r["kaist"]["rec"][f"{cam}/{snr}/s{s}"]:
                    p = old[(o["scene"], s)]
                    dmax = max(dmax, abs(o["psnr_A"] - p["psnr_A"]), abs(o["psnr_C"] - p["psnr_R2"]))
        for o, p in zip(r["harvard"]["rec"][f"{cam}/40dB/s0"], x27["harvard"][cam]):
            dmax = max(dmax, abs(o["psnr_A"] - p["psnr_A"]), abs(o["psnr_C"] - p["psnr_R2"]))
    out["repro"][b] = dmax
    e = dict(alpha=r["alpha"])
    for ds in ("kaist", "harvard"):
        st = r[ds]["static"]
        e[f"{ds}_nll"] = {m: float(np.mean([s[f"nll_{m}"] for s in st])) for m in MODELS}
        e[f"{ds}_dnll_CB"] = ci([s["nll_C"] - s["nll_B"] for s in st])
        e[f"{ds}_dnll_CA"] = ci([s["nll_C"] - s["nll_A"] for s in st])
        e[f"{ds}_lam"] = {m: dict(p50=float(np.median([s[f"lam50_{m}"] for s in st])),
                                  p99=float(np.median([s[f"lam99_{m}"] for s in st])),
                                  max=float(max(s[f"lammax_{m}"] for s in st))) for m in MODELS}
        keys = [f"{c}/{n}" for c in CAMS for n in (("40dB", "20dB") if ds == "kaist" else ("40dB",))]
        for k in keys:
            if ds == "kaist":
                recs = [r[ds]["rec"][f"{k}/s{s}"] for s in range(3)]
                per = lambda f: np.mean([[o[f] for o in rr] for rr in recs], 0)  # noqa: E731  seeds averaged per scene
            else:
                recs = r[ds]["rec"][f"{k}/s0"]
                per = lambda f, recs=recs: np.array([o[f] for o in recs])  # noqa: E731
            row = {m: float(per(f"psnr_{m}").mean()) for m in MODELS}
            row["b"] = float(per("psnr_b").mean())
            row["CB"] = ci(per("psnr_C") - per("psnr_B"))
            row["CA"] = ci(per("psnr_C") - per("psnr_A"))
            row["pre_ratio"] = {m: float(per(f"pre_{m}").sum() / per("mse_x0").sum()) for m in MODELS}
            row["final_ratio"] = {m: float(per(f"mse_{m}").sum() / per("mse_b").sum()) for m in MODELS}
            row["worse_than_b"] = {m: int((per(f"mse_{m}") > per("mse_b")).sum()) for m in MODELS}
            row["n"] = int(len(per("psnr_b")))
            e[f"{ds}/{k}"] = row
    out["e2"][b] = e
# table-4 reproduction (KAIST 40 dB, mean of five normal backbones)
tab = {m: [float(np.mean([out["e2"][b][f"kaist/{c}/40dB"][m] for b in NORMAL])) for c in CAMS] for m in MODELS}
out["table4"] = tab
# gate
g = {}
for ds in ("kaist", "harvard"):
    g[f"{ds}_dnll_neg"] = sum(out["e2"][b][f"{ds}_dnll_CB"][0] < 0 for b in NORMAL)
    for c in ("pan", "rgbG"):
        g[f"{ds}_{c}_CB_lo_pos"] = sum(out["e2"][b][f"{ds}/{c}/40dB"]["CB"][1] > 0 for b in NORMAL)
support = (g["kaist_dnll_neg"] == 5 and g["harvard_dnll_neg"] == 5
           and all(g[f"{ds}_{c}_CB_lo_pos"] >= 4 for ds in ("kaist", "harvard") for c in ("pan", "rgbG")))
partial = (not support) and (g["kaist_dnll_neg"] + g["harvard_dnll_neg"] >= 5
                             or any(g[f"{ds}_{c}_CB_lo_pos"] >= 4 for ds in ("kaist", "harvard") for c in ("pan", "rgbG")))
g["verdict"] = "support" if support else ("partial" if partial else "not supported")
out["gate"] = g
# ---------------- E1
for b in BASES:
    p = RES / f"e1_{b}.json"
    if not p.exists():
        continue
    r = json.load(open(p))
    e = dict(Gstar_eig=r["Gstar_eig"], mc=r.get("mc"))
    for k, q in r["cells"].items():
        e[k] = dict(excess_over_ideal=q["excess"] / q["ideal"], bcam_over_ideal=q["bound_cam"] / q["ideal"],
                    bfree_over_ideal=q["bound_free"] / q["ideal"], bcam_over_excess=q["bound_cam"] / max(q["excess"], 1e-300),
                    ell_per_pix=q["ell"] / q["npix"], viol=q["viol_cam"] + q["viol_free"],
                    pix_ok_cam=q["pix_ok_cam"] / q["npix"], pix_ok_free=q["pix_ok_free"] / q["npix"],
                    ideal_over_trS=q["ideal"] / q["trS"])
    out["e1"][b] = e
json.dump(out, open(RES / "E12_summary.json", "w"), indent=1, default=float)

print("repro max |dPSNR| vs X27:", {b: f"{v:.1e}" for b, v in out["repro"].items()})
print("table 4 (A, B, AT, C):", {m: [round(x, 2) for x in v] for m, v in tab.items()})
for b in BASES:
    e = out["e2"][b]
    print(f"== E2 {b} alpha {e['alpha']}")
    for ds in ("kaist", "harvard"):
        n = e[f"{ds}_nll"]
        print(f"  {ds:7s} NLL A {n['A']:+.4f} B {n['B']:+.4f} AT {n['AT']:+.4f} C {n['C']:+.4f}  "
              f"dNLL(C-B) {e[f'{ds}_dnll_CB'][0]:+.4f}[{e[f'{ds}_dnll_CB'][1]:+.4f},{e[f'{ds}_dnll_CB'][2]:+.4f}]  "
              f"lmax(C) p50 {e[f'{ds}_lam']['C']['p50']:.2e} p99 {e[f'{ds}_lam']['C']['p99']:.2e} max {e[f'{ds}_lam']['C']['max']:.2e}")
        for c in CAMS:
            for nz in (("40dB", "20dB") if ds == "kaist" else ("40dB",)):
                w = e[f"{ds}/{c}/{nz}"]
                print(f"    {c:5s} {nz} PSNR b {w['b']:.2f} A {w['A']:.2f} B {w['B']:.2f} AT {w['AT']:.2f} C {w['C']:.2f}  "
                      f"C-B {w['CB'][0]:+.3f}[{w['CB'][1]:+.3f},{w['CB'][2]:+.3f}]  pre/x0 C {w['pre_ratio']['C']:.3f} B {w['pre_ratio']['B']:.3f}  "
                      f"worse-than-b C {w['worse_than_b']['C']}/{w['n']} B {w['worse_than_b']['B']}/{w['n']}")
print("gate", g)
for b, e in out["e1"].items():
    print(f"== E1 {b} G* eig {e['Gstar_eig']}  mc {e['mc']}")
    for k in sorted(k for k in e if "/" in k):
        q = e[k]
        print(f"  {k:16s} excess/I {q['excess_over_ideal']:.3e}  Bcam/I {q['bcam_over_ideal']:.3e}  Bfree/I {q['bfree_over_ideal']:.3e}  "
              f"Bcam/excess {q['bcam_over_excess']:.2e}  ell/pix {q['ell_per_pix']:.3f}  ok_cam {q['pix_ok_cam']:.3f}  viol {q['viol']}")
