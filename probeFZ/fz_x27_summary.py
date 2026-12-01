"""X27 summary () -> results/FZ/X27_summary.json.  py -3 experiments/probeFZ/fz_x27_summary.py
Same statistics and K1-K3 wording as fz_x26_summary.py; primary tolerance 1e-12 (no suffix), strict 1e-14 (_s).
GSM / Cs rows are projection-free and are taken from X26."""
import json

import numpy as np

B5 = ["DPU", "SSR", "DAUHST", "RDLUF", "MSTPP"]
B6 = B5 + ["L9"]
T975 = {9: 2.262, 33: 2.035}
SUF = ["", "_s"]
R = {b: json.load(open(f"results/FZ/x27_{b}.json")) for b in B6}
O = {b: json.load(open(f"results/FZ/x26_{b}.json")) for b in B6}
X23 = {b: json.load(open(f"results/FZ/x23_{b}.json"))["cells"] for b in B6}


def k_(row, sf):
    return f"{row}{sf}" if row in ("R0", "R1") else row


def per_scene(recs, k):
    sc = np.array([r["scene"] for r in recs])
    v = np.array([r[k] for r in recs])
    return np.array([v[sc == j].mean() for j in np.unique(sc)])


def paired(recs, a, b, sf="", recs_b=None):
    d = per_scene(recs, f"psnr_{k_(a, sf)}") - per_scene(recs_b or recs, f"psnr_{k_(b, sf)}")
    n = len(d)
    h = T975[n - 1] * d.std(ddof=1) / np.sqrt(n)
    return dict(m=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h), n=n, pos=int((d > 0).sum()))


def records():
    for b in B6:
        for ds in ("kaist", "harvard"):
            for key, recs in R[b][ds].items():
                for i, r in enumerate(recs):
                    yield b, ds, key, i, r


def cell_diag(recs, parts_keys):
    d = {}
    for sf in SUF:
        d[f"pred_rel_max{sf}"] = max(max(r[f"pred_rel_R0{sf}"], r[f"pred_rel_R1{sf}"]) for r in recs)
        d[f"pred_block_max{sf}"] = {p: max(max(r[f"pred_{p}_R0{sf}"], r[f"pred_{p}_R1{sf}"]) for r in recs)
                                    for p in parts_keys}
        d[f"dJ_max{sf}"] = max(max(r[f"dJ_R0{sf}"], r[f"dJ_R1{sf}"]) for r in recs)
        d[f"gres_max{sf}"] = max(r[f"gres_{k}{sf}"] for r in recs for k in ("vC", "vD", "Ne"))
        d[f"phires_max{sf}"] = max(r[f"phires_{k}{sf}"] for r in recs for k in ("vC", "vD", "Ne"))
        d[f"it_max{sf}"] = max(r[f"it_{k}{sf}"] for r in recs for k in ("vC", "vD", "Ne"))
        d[f"exits{sf}"] = sorted({r[f"exit_{k}{sf}"] for r in recs for k in ("vC", "vD", "Ne")})
        # decomposition: MSE difference between rows equals the null-space MSE difference
        for a, c in (("R1", "R0"), ("R2", "R1"), ("R2", "R0")):
            e = [abs((r[f"mse_{k_(a, sf)}"] - r[f"mse_{k_(c, sf)}"]) - (r[f"nmse_{a}{sf}"] - r[f"nmse_{c}{sf}"]))
                 for r in recs]
            d[f"decomp_{a}-{c}{sf}"] = dict(abs=float(max(e)),
                                            rel=float(max(x / r["mse_R2"] for x, r in zip(e, recs))))
    return d


PARTS = {"pan": ["cassi", "pan"], "rgbG": ["cassi", "rgbG"], "three": ["cassi", "rgbN", "ms6", "pan"]}
out = dict(kaist={}, harvard={}, counts={}, reproduce={})
for key in R["SSR"]["kaist"]:
    cam = key.split("/")[0]
    row = {}
    for b in B6:
        recs = R[b]["kaist"][key]
        rb = row[b] = {}
        for sf in SUF:
            for a, c in (("R1", "R0"), ("R2", "R1"), ("R2", "R0"), ("R0", "A")):
                rb[f"{a}-{c}{sf}"] = paired(recs, a, c, sf)
        olds = O[b]["kaist"][key]
        rb["Cs-R2"] = paired(olds, "Cs", "R2")
        rb["GSM-Cs"] = paired(olds, "GSM", "Cs")
        rb["old_R2-R1"] = paired(olds, "R2", "R1")
        nm0 = np.mean([r["nmse_R0"] for r in recs])
        rb["null_frac_R0"] = float(nm0 / np.mean([r["mse_R0"] for r in recs]))
        rb["null_red_R1"] = float(1 - np.mean([r["nmse_R1"] for r in recs]) / nm0)
        rb["null_red_R2"] = float(1 - np.mean([r["nmse_R2"] for r in recs]) / nm0)
        rb.update(cell_diag(recs, PARTS[cam]))
        rb["dR0_vs_x26_max"] = max(abs(r["psnr_R0"] - o["psnr_R0"]) for r, o in zip(recs, olds))
        rb["dR1_vs_x26_max"] = max(abs(r["psnr_R1"] - o["psnr_R1"]) for r, o in zip(recs, olds))
        rb["tol_dpsnr_max"] = max(abs(r[f"psnr_{k}"] - r[f"psnr_{k}_s"]) for r in recs for k in ("R0", "R1"))
        if key in X23[b]:
            c = X23[b][key]
            rb["x23_C_minus_CM0"] = float(np.mean(c["C"]) - c["CM_t"]["0.0"])
    out["kaist"][key] = row
for cam in ("pan", "rgbG", "three"):
    row = {}
    for b in B6:
        recs = R[b]["harvard"][cam]
        row[b] = {f"{a}-{c}{sf}": paired(recs, a, c, sf) for sf in SUF
                  for a, c in (("R1", "R0"), ("R2", "R1"), ("R2", "R0"))}
        row[b].update(cell_diag(recs, PARTS[cam]))
    out["harvard"][cam] = row
# counts and reproduction of projection-free rows
n_k = sum(len(v) for b in B6 for v in R[b]["kaist"].values())
n_h = sum(len(v) for b in B6 for v in R[b]["harvard"].values())
out["counts"] = dict(kaist=n_k, harvard=n_h, total=n_k + n_h)
rep = dict(R2=0.0, A=0.0)
for b in B6:
    for ds in ("kaist", "harvard"):
        for key in R[b][ds]:
            for r, o in zip(R[b][ds][key], O[b][ds][key]):
                assert (r["scene"], r["seed"]) == (o["scene"], o["seed"])
                for k in rep:
                    rep[k] = max(rep[k], abs(r[f"psnr_{k}"] - o[f"psnr_{k}"]))
out["reproduce"] = rep
out["nonfinite"] = sum(not r[f"finite_{k}{sf}"] for _, _, _, _, r in records() for k in ("vC", "vD", "Ne") for sf in SUF)
out["exit_counts"] = {}
for _, _, _, _, r in records():
    for k in ("vC", "vD", "Ne"):
        for sf in SUF:
            e = f"{r[f'exit_{k}{sf}']}{sf}"
            out["exit_counts"][e] = out["exit_counts"].get(e, 0) + 1
# gates (X26 wording); K2 prediction now over KAIST and Harvard
K = out["kaist"]
CELLS = [f"{cam}/{nz}" for cam in ("pan", "rgbG") for nz in ("30dB", "40dB")]
k1 = {sf or "primary": {c: sum(K[c][b][f"R2-R1{sf}"]["lo"] > 0 for b in B5) for c in CELLS} for sf in SUF}
sens = {c: [b for b in B5 if (K[c][b]["R2-R1"]["lo"] > 0) != (K[c][b]["R2-R1_s"]["lo"] > 0)] for c in CELLS}
k2_pred = max(max(r["pred_rel_R0"], r["pred_rel_R1"]) for _, _, _, _, r in records())
k2_x23 = {f"{cam}/40dB/{b}": K[f"{cam}/40dB"][b]["R2-R0"]["m"] - K[f"{cam}/40dB"][b]["x23_C_minus_CM0"]
          for cam in ("pan", "rgbG", "three") for b in B6 if "x23_C_minus_CM0" in K[f"{cam}/40dB"][b]}
k3 = {cam: K[f"{cam}/40dB"]["L9"]["R2-R0"]["m"] for cam in ("pan", "rgbG")}
out.update(K1_cells=k1, K1_tol_sensitive=sens, K2_pred_rel_max=k2_pred, K2_x23_diff=k2_x23, K3=k3)
out["pass"] = dict(K1=all(v >= 4 for v in k1["primary"].values()) and not any(sens.values()),
                   K2_pred=k2_pred <= 1e-4, K2_x23=max(abs(v) for v in k2_x23.values()) <= 0.02,
                   K3=all(v < 0 for v in k3.values()))
out["pass"]["K2"] = out["pass"]["K2_pred"] and out["pass"]["K2_x23"]
json.dump(out, open("results/FZ/X27_summary.json", "w"), indent=1)

f = lambda p: f"{p['m']:+.3f}[{p['lo']:+.3f},{p['hi']:+.3f}]"  # noqa: E731
for key, row in K.items():
    print("==", key)
    for b in B6:
        r = row[b]
        print(f"  {b:6s} R1-R0 {f(r['R1-R0'])}  R2-R1 {f(r['R2-R1'])} (x26 {f(r['old_R2-R1'])}, strict lo {r['R2-R1_s']['lo']:+.4f})"
              f"  R2-R0 {f(r['R2-R0'])}  null {r['null_frac_R0']:.2f}/{r['null_red_R1']:+.3f}/{r['null_red_R2']:+.3f}"
              f"  pred {r['pred_rel_max']:.1e} gres {r['gres_max']:.1e} it {r['it_max']}/{r['it_max_s']}"
              f"  dR0 {r['dR0_vs_x26_max']:.3f} dR1 {r['dR1_vs_x26_max']:.3f} tol {r['tol_dpsnr_max']:.1e}"
              + (f"  x23 {r['x23_C_minus_CM0']:+.3f}" if "x23_C_minus_CM0" in r else ""))
print("== harvard")
for cam, row in out["harvard"].items():
    for b in B6:
        r = row[b]
        print(f"  {cam:5s} {b:6s} R1-R0 {f(r['R1-R0'])}  R2-R1 {f(r['R2-R1'])}  R2-R0 {f(r['R2-R0'])}"
              f"  pos {r['R2-R1']['pos']}/{r['R2-R1']['n']}  pred {r['pred_rel_max']:.1e} gres {r['gres_max']:.1e}")
print("counts", out["counts"], "reproduce", {k: f"{v:.1e}" for k, v in rep.items()}, "nonfinite", out["nonfinite"])
print("exits", out["exit_counts"])
blk = {}
for ds in ("kaist", "harvard"):
    for row in out[ds].values():
        for r in row.values():
            for p, v in r["pred_block_max"].items():
                blk[p] = max(blk.get(p, 0), v)
            blk["dJ"] = max(blk.get("dJ", 0), r["dJ_max"])
            for pr in ("R1-R0", "R2-R1", "R2-R0"):
                blk[f"decomp_{pr}_rel"] = max(blk.get(f"decomp_{pr}_rel", 0), r[f"decomp_{pr}"]["rel"])
print("block maxima (primary)", {k: f"{v:.1e}" for k, v in blk.items()})
print("K1", k1, "sensitive", sens, "K2 pred", f"{k2_pred:.1e}", "K2 x23 maxabs",
      f"{max(abs(v) for v in k2_x23.values()):.3f}", "K3", {k: round(v, 3) for k, v in k3.items()})
print(out["pass"])
