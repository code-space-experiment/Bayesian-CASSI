"""ENS-R3 (2026-11-01): robustness of the test-time residual-Gram rules
OBSG / OBSRG (ens_r_rules.py) over camera configurations and noise, plus a spatial hold-out check of the
"camera used twice" concern.  Inputs: cache_<split>.pt (X, X0) and cal_<B>.pt (vB, KC) from ens_r_cache.py.
Run (LRDUN root on 66): python ../experiments/probeENS/ens_r3_obs.py -> ../results/ENS_robust/r3.json"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
sys.path.insert(0, "../experiments/probeENS")
import fz_common as Z  # noqa: E402
from fz_common import dev  # noqa: E402
import ens_r_rules as R  # noqa: E402

OUT = R.OUT
NB = R.NB
BASES = ["DPU", "SSR", "L9", "DAUHST", "RDLUF", "MSTPP"]
CONF = [("pan", ["pan"], "clean"), ("in2set", ["in2set"], "clean"), ("rgbN", ["rgbN"], "clean"),
        ("three", ["rgbN", "ms6", "pan"], "clean"), ("pan", ["pan"], "20dB"), ("in2set", ["in2set"], "20dB")]
HOLD = {"pan/clean", "pan/20dB"}
CAL = {b: torch.load(f"{OUT}/cal_{b}.pt", weights_only=False) for b in BASES}
SH = 54   # CASSI dispersion shift (detector width W + 54)


def psnr_cols(x, xs, cols):
    """psnr_paper restricted to scene columns cols (slice)."""
    a = (x[0][..., cols] * 256).round()
    b = (xs[0][..., cols] * 256).round()
    mse = ((a - b) ** 2).mean(dim=(-1, -2))
    return float((10 * torch.log10(255 * 255 / mse)).mean())


@torch.no_grad()
def crop_data(C, split, j, parts, noise, s, seed_base):
    xs = C["X"][j:j + 1].float().to(dev)
    y = Z.Phi(xs, Z.M4)
    X0 = C["X0"][j].float().to(dev)
    G, g, Rv = Z.cameras(parts, xs, noise if noise == "clean" else f"{noise}/s{s}", seed_base, j)
    P = []
    for bi, b in enumerate(BASES):
        v = CAL[b]["V"][split][j:j + 1].float().to(dev)
        K = CAL[b]["K"][split][j].to(dev)
        P.append(Z.reproj(Z.fuse(X0[bi:bi + 1], v, K, G, g, Rv), y)[0])
    P = torch.stack(P)
    rr = torch.stack([(y - Z.Phi(X0[b:b + 1], Z.M4))[0] for b in range(NB)])                      # [6,H,W+54]
    rg = torch.stack([(g - torch.einsum("kc,nchw->nkhw", G, X0[b:b + 1]))[0] for b in range(NB)])   # [6,k,H,W]
    return xs, y, P, rr, rg


def w_obs(rr, rg, kind):
    Qg = R.gram(rg)
    if kind == "OBSG":
        return R.gls(Qg)
    Qr = R.gram(rr)
    return R.gls(Qr / Qr.trace() + Qg / Qg.trace())


def main():
    Ch, Ck = R.load("hv"), R.load("kaist")
    W_ = Ck["X"].shape[-1]
    half = W_ // 2
    res = {}
    for cn, parts, noise in CONF:
        key = f"{cn}/{noise}"
        Q = torch.zeros(NB, NB, dtype=torch.float64)
        hv = {"OBSG": [], "OBSRG": [], "GLSH_insample": []}
        Ph = []
        for j in range(len(Ch["X"])):
            xs, y, P, rr, rg = crop_data(Ch, "hv", j, parts, noise, 0, 9200)
            Qj = R.gram(P - xs).cpu()
            Q += Qj / Qj.trace()
            for kd in ("OBSG", "OBSRG"):
                hv[kd].append(Z.met(R.combine(P, w_obs(rr, rg, kd), y), xs))
            Ph.append((j, P.half().cpu()))
        wg = R.gls(Q, ridge=0.0).to(dev)
        for j, P in Ph:
            xs = Ch["X"][j:j + 1].float().to(dev)
            hv["GLSH_insample"].append(Z.met(R.combine(P.float().to(dev), wg, Z.Phi(xs, Z.M4)), xs))
        del Ph
        r = {"GLSH_weights": wg.cpu().numpy().round(4).tolist(), "hv": {k: float(np.mean(v)) for k, v in hv.items()}}
        seeds = [0] if noise == "clean" else [0, 1, 2]
        ps = {k: [[] for _ in range(len(Ck["X"]))] for k in
              ["GLSH", "OBSG", "OBSRG"] + [f"single_{b}" for b in BASES] +
              (["H_GLSH", "H_OBSRG_full", "H_OBSRG_out", "H_OBSG_full", "H_OBSG_out"] if key in HOLD else [])}
        wts = []
        for j in range(len(Ck["X"])):
            for s in seeds:
                xs, y, P, rr, rg = crop_data(Ck, "kaist", j, parts, noise, s, 9900)
                ps["GLSH"][j].append(Z.met(R.combine(P, wg, y), xs))
                wf = {kd: w_obs(rr, rg, kd) for kd in ("OBSG", "OBSRG")}
                for kd in ("OBSG", "OBSRG"):
                    ps[kd][j].append(Z.met(R.combine(P, wf[kd], y), xs))
                if s == 0:
                    wts.append(wf["OBSRG"].cpu().numpy().round(3).tolist())
                for bi, b in enumerate(BASES):
                    ps[f"single_{b}"][j].append(Z.met(P[bi:bi + 1], xs))
                if key in HOLD:
                    # A = left (weights), evaluate right; then A = right, evaluate left; average of the two halves
                    hA = {"rr": rr[..., :half], "rg": rg[..., :half]}
                    hB = {"rr": rr[..., half + SH:], "rg": rg[..., half:]}
                    out = {k: [] for k in ("H_GLSH", "H_OBSRG_full", "H_OBSRG_out", "H_OBSG_full", "H_OBSG_out")}
                    for src, cols in ((hA, slice(half, W_)), (hB, slice(0, half))):
                        out["H_GLSH"].append(psnr_cols(R.combine(P, wg, y), xs, cols))
                        for kd in ("OBSRG", "OBSG"):
                            out[f"H_{kd}_full"].append(psnr_cols(R.combine(P, wf[kd], y), xs, cols))
                            wo = w_obs(src["rr"], src["rg"], kd)
                            out[f"H_{kd}_out"].append(psnr_cols(R.combine(P, wo, y), xs, cols))
                    for k, v in out.items():
                        ps[k][j].append(float(np.mean(v)))
        r["kaist"] = {k: float(np.mean([np.mean(v) for v in vv])) for k, vv in ps.items()}
        r["kaist_per_scene"] = {k: [round(float(np.mean(v)), 3) for v in vv] for k, vv in ps.items()}
        r["OBSRG_weights_seed0"] = wts
        res[key] = r
        Z.LOG(key, "hv", {k: round(v, 3) for k, v in r["hv"].items()}, "kaist",
              {k: round(v, 3) for k, v in r["kaist"].items()})
        json.dump(res, open(f"{OUT}/r3.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
