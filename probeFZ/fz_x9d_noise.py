"""FZ X9d (2026-10-28): CASSI noise with error-model features built from the NOISY measurement the
backbone actually received.  X9/X9b/X9c computed the residual feature from Phi(x*) (the noiseless measurement), which is
wrong once CASSI is noisy.  Everything else as X9c: sigma = rms(y) 10^(-SNR/20), SNR 40 / 30 dB,
KAIST noise seeds 9700 + 1000 s + j (3 seeds), dev noise seed 9800 + j, PAN camera noiseless (60 dB floor) or 40 dB,
no projection (CASSI noisy).  Two calibrations:
  clean : the AL p1 calibration on noiseless dev outputs (unchanged), applied with noisy-y features on KAIST
  noisy : refitted on dev outputs under the same noise level, features from the noisy dev measurements
Rows x0, A, B, C for each calibration.  All six backbones (DPU/SSR: official Dataset measurement wrapped; L9:
ai_dump.Phi wrapped; DAUHST/RDLUF/MSTPP: bb_dump meas wrapped).
Run (LRDUN root): python ../experiments/probeFZ/fz_x9d_noise.py <B> -> results/FZ/x9d_<B>.json"""
import json
import sys

import numpy as np
import torch

base = sys.argv[1]
sys.path.insert(0, ".")
sys.path.insert(0, "../experiments")
sys.path.insert(0, "../experiments/probeFZ")
STATE = {"ys": []}


def add_noise(y):
    if STATE.get("snr") is not None:
        gen = torch.Generator(device=y.device).manual_seed(STATE["base"] + 1000 * STATE["seed"] + STATE["j"])
        sig = float(y.pow(2).mean().sqrt()) * 10 ** (-STATE["snr"] / 20)
        y = y + sig * torch.randn(y.shape, device=y.device, generator=gen)
    STATE["ys"].append(y.detach().reshape(1, 256, -1).float().cpu())
    return y


if base in ("DPU", "SSR", "L9"):
    sys.argv = ["aj_dump.py", "--base", base, "--set", "kaistdev"]
    import aj_dump as AD  # noqa: E402
    if base in ("DPU", "SSR"):
        run, _ = AD.dpu_family()
        DS = sys.modules["Dataset"].dataset
        _orig = DS.__getitem__

        def _noisy(self, index):
            g, label, Pb, Ps = _orig(self, index)
            return add_noise(g), label, Pb, Ps
        DS.__getitem__ = _noisy
    else:
        import ai_dump  # noqa: E402
        run, _ = AD.lrdun_family()
        _phi = ai_dump.Phi
        ai_dump.Phi = lambda x, m4: add_noise(_phi(x, m4))
else:
    src = open("../experiments/probeBB/bb_dump.py", encoding="utf-8").read()
    cut = src.index('GT = torch.load("../results/AI/gt.pt"')
    sys.argv = ["bb_dump.py", base]
    ns = {"__name__": "bb_dump_partial", "__file__": "../experiments/probeBB/bb_dump.py"}
    exec(compile(src[:cut], "bb_dump.py", "exec"), ns)
    _meas = ns["meas"]
    ns["meas"] = lambda x: add_noise(_meas(x))
    run = ns["run"]
import fz_common as Z  # noqa: E402
from fz_common import dev  # noqa: E402


def outputs(Xs, seed, sbase):
    x0s, xps, ys = [], [], []
    for j in range(len(Xs)):
        STATE.update(seed=seed, base=sbase, j=j)
        STATE["ys"] = []
        d = run(Xs[j:j + 1])
        assert len(STATE["ys"]) == 1, len(STATE["ys"])
        x0s.append(d["x0"].float()); xps.append(d["xp"].float()); ys.append(STATE["ys"][0])
    return torch.cat(x0s), torch.cat(xps), torch.cat(ys)


GTd = torch.load("../results/AI/gt.pt", weights_only=False)["dev"].float().clamp(0, 1)
X, _, _, _ = Z.load_set(base, "kaist")
res = dict(base=base)
with torch.no_grad():
    # layout + feature check on clean data: measurement captured == Phi(x*), features_y == ai_calib.features
    STATE["snr"] = None
    x0c, xpc, yc = outputs(X[:2], 0, 0)
    res["layout_maxabs"] = float((yc.to(dev) - Z.Phi(X[:2].to(dev), Z.M4)).abs().max())
    cal_clean = Z.calibrate(base, log=lambda *a: None)
    va1, vb1 = Z.variances(cal_clean, X[:2], x0c, xpc)
    va2, vb2 = Z.variances_y(cal_clean, X[:2], x0c, xpc, yc)
    res["feature_check_maxrel"] = float(((vb1 - vb2).abs() / vb1).max())
    Z.LOG(base, "layout", res["layout_maxabs"], "features_y vs features (clean) max rel", res["feature_check_maxrel"])
    assert res["layout_maxabs"] < 1e-4 and res["feature_check_maxrel"] < 1e-3
    for snr in (40, 30):
        STATE["snr"] = snr
        d0, dp, dy = outputs(GTd, 0, 9800)
        cal_noisy = Z.calibrate_y(d0, dp, dy, log=lambda *a: None)
        res[f"cassi{snr}/alpha_noisy"] = cal_noisy["info"]["alpha"]
        for seed in range(3):
            x0, xp, y = outputs(X, seed, 9700)
            V = {}
            for cn, c in (("clean", cal_clean), ("noisy", cal_noisy)):
                vA, vB = Z.variances_y(c, X, x0, xp, y)
                V[cn] = (vA, vB, c["KC"])
            for pn in ("clean", "40dB/s0"):
                rows = {t: [] for t in ("x0", "A_clean", "B_clean", "C_clean", "A_noisy", "B_noisy", "C_noisy")}
                for j in range(len(X)):
                    xs, x0j = X[j:j + 1].to(dev), x0[j:j + 1].to(dev)
                    G, g, R = Z.cameras(["pan"], xs, pn, 9500, j)
                    rows["x0"].append(Z.met(x0j, xs))
                    for cn, (vA, vB, KC) in V.items():
                        rows[f"A_{cn}"].append(Z.met(Z.fuse(x0j, vA[j:j + 1].to(dev), None, G, g, R), xs))
                        rows[f"B_{cn}"].append(Z.met(Z.fuse(x0j, vB[j:j + 1].to(dev), None, G, g, R), xs))
                        rows[f"C_{cn}"].append(Z.met(Z.fuse(x0j, vB[j:j + 1].to(dev), KC, G, g, R), xs))
                res[f"cassi{snr}/s{seed}/pan_{pn}"] = rows
                Z.LOG(base, snr, seed, pn, {t: round(float(np.mean(v)), 3) for t, v in rows.items()})
json.dump(res, open(f"{Z.OUT}/x9d_{base}.json", "w"), indent=1)
Z.LOG("DONE")
