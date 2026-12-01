"""FZ X10 + X7(ours) + X1 + X5 on KAIST for one frozen backbone.  python ../experiments/probeFZ/fz_x10.py <B> [kaist|hv34]

Part 1 (X10, stacking): sequences  RGB->+MS->+PAN  (rgbN, rgbN+ms6, rgbN+ms6+pan) and PAN->+RGB->+MS
  (pan, pan+rgbN, pan+rgbN+ms6); models A, B, AT, C (+projection) and C without projection; 40 dB x 3 seeds and clean
  (variance floor 60 dB for every model).
Part 2 (X7 ours + X1): single cameras pan, in2set, mono, gauss, rgbG, rgbN; models A, B, C (+proj), C raw,
  CS injection (+proj), Brovey (+proj, one-channel cameras only); clean and 40 dB x 3 seeds.
Part 3 (X5): wall time per scene of the fusion step and the projection (C, pan and three cameras), CUDA synchronised.
-> results/FZ/x10_<B>_<set>.json
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev, LOG  # noqa: E402

base = sys.argv[1]
SET = sys.argv[2] if len(sys.argv) > 2 else "kaist"
NOISES = ["40dB/s0", "40dB/s1", "40dB/s2", "clean"]
SEQS = {"rgb_first": [["rgbN"], ["rgbN", "ms6"], ["rgbN", "ms6", "pan"]],
        "pan_first": [["pan"], ["pan", "rgbN"], ["pan", "rgbN", "ms6"]]}
SINGLE = ["pan", "in2set", "mono", "gauss", "rgbG", "rgbN"]
if SET == "hv34":   # second dataset: the three single cameras of the main table only
    SEQS, SINGLE, NOISES = {}, ["pan", "in2set", "rgbG"], ["clean", "40dB/s0"]

t0 = time.time()
cal = Z.calibrate(base)
X, X0, XP, _ = Z.load_set(base, SET)
vA, vB = Z.variances(cal, X, X0, XP)
KA, KC = cal["KA"], cal["KC"]
MODELS = {"A": (vA, None), "B": (vB, None), "AT": (vA, KA), "C": (vB, KC)}
res = dict(base=base, set=SET, alpha=cal["info"]["alpha"], B_choice=cal["info"]["B_choice"],
           x0=[Z.met(X0[j:j + 1].to(dev), X[j:j + 1].to(dev)) for j in range(len(X))])
LOG(base, SET, "x0", f"{np.mean(res['x0']):.3f}", "calib", f"{time.time() - t0:.0f}s")


def run(parts, noise, tags, seed_base):
    rows = {t: [] for t in tags}
    for j in range(len(X)):
        xs = X[j:j + 1].to(dev)
        x0 = X0[j:j + 1].to(dev)
        y = Z.Phi(xs, Z.M4)
        G, g, R = Z.cameras(parts, xs, noise, seed_base, j)
        for t in tags:
            if t == "CS":
                x = Z.reproj(Z.cs_inject(x0, G, g), y)
            elif t == "Brovey":
                x = Z.reproj(Z.brovey(x0, G, g), y)
            else:
                m = t.replace("_raw", "")
                v, K = MODELS[m]
                x = Z.fuse(x0, v[j:j + 1].to(dev), K, G, g, R)
                if not t.endswith("_raw"):
                    x = Z.reproj(x, y)
            rows[t].append(Z.met(x, xs))
    return rows


with torch.no_grad():
    stack = {}
    for sname, seq in SEQS.items():
        for parts in seq:
            for noise in NOISES:
                k = f"{sname}/{'+'.join(parts)}/{noise}"
                stack[k] = run(parts, noise, ["A", "B", "AT", "C", "C_raw"], 9000)
                LOG(base, k, " ".join(f"{t}={np.mean(v):.3f}" for t, v in stack[k].items()))
    res["stack"] = stack
    single = {}
    for cam in SINGLE:
        for noise in NOISES:
            tags = ["A", "B", "C", "C_raw", "CS"] + (["Brovey"] if Z.RESP[cam].shape[0] == 1 else [])
            k = f"{cam}/{noise}"
            single[k] = run([cam], noise, tags, 9500)
            LOG(base, k, " ".join(f"{t}={np.mean(v):.3f}" for t, v in single[k].items()))
    res["single"] = single
    # full metrics (PSNR/SSIM/SAM) for the clean single-camera rows used in the main table
    full = {}
    for cam in ("pan", "in2set", "rgbG"):
        rows = {t: [] for t in ("x0", "A", "C", "CS")}
        for j in range(len(X)):
            xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
            y = Z.Phi(xs, Z.M4)
            G, g, R = Z.cameras([cam], xs, "clean", 9500, j)
            rows["x0"].append(Z.met(x0, xs, True))
            rows["A"].append(Z.met(Z.reproj(Z.fuse(x0, vA[j:j + 1].to(dev), None, G, g, R), y), xs, True))
            rows["C"].append(Z.met(Z.reproj(Z.fuse(x0, vB[j:j + 1].to(dev), KC, G, g, R), y), xs, True))
            rows["CS"].append(Z.met(Z.reproj(Z.cs_inject(x0, G, g), y), xs, True))
        full[cam] = rows
    res["full_clean"] = full
    # timing
    tim = {}
    for parts in (["pan"], ["rgbN", "ms6", "pan"]):
        xs, x0 = X[:1].to(dev), X0[:1].to(dev)
        y = Z.Phi(xs, Z.M4)
        G, g, R = Z.cameras(parts, xs, "40dB/s0", 9000, 0)
        v = vB[:1].to(dev)
        for _ in range(3):
            Z.reproj(Z.fuse(x0, v, KC, G, g, R), y)
        ts, tp = [], []
        for _ in range(10):
            torch.cuda.synchronize(); a = time.time()
            x = Z.fuse(x0, v, KC, G, g, R)
            torch.cuda.synchronize(); b = time.time()
            Z.reproj(x, y)
            torch.cuda.synchronize(); c = time.time()
            ts.append(b - a); tp.append(c - b)
        tim["+".join(parts)] = dict(fuse_ms=1e3 * float(np.median(ts)), proj_ms=1e3 * float(np.median(tp)))
    res["timing_ms"] = tim
    res["gpu"] = torch.cuda.get_device_name(0)
    LOG("timing", json.dumps(tim))
json.dump(res, open(f"{Z.OUT}/x10_{base}_{SET}.json", "w"), indent=1)
LOG("DONE", f"{time.time() - t0:.0f}s")
