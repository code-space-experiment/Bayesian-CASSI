"""ENS-R6 (2026-11-01): numbers for the main-text combination table and its
supplement, all scored from the same caches in one pass (no network is re-run for the table).
  rules: single_<b>; U6 (equal weights); FIX (GLS weights fitted on hv34 with ground truth, per configuration,
         per-crop trace-normalised Gram, = ENS-B Hrob / R1 GLSH); PST (R4 rule: pseudo-scene Gram Q, ridge
         1e-3 * tr(Q)/6); PSTdiag (the same Q with its off-diagonal set to zero, same ridge).
  Every combination is followed by the CASSI projection with the test measurement; cameras via ens_r3_obs.crop_data.
  PST weights are computed once per scene from the CASSI pseudo-scenes and reused for every camera configuration.
Stages (LRDUN root on 66):
  python ../experiments/probeENS/ens_r6_table.py eval         -> r6.json
  python ../experiments/probeENS/ens_r6_table.py time <B>     -> r6_time_<B>.json  (one network, resident in memory)
  python ../experiments/probeENS/ens_r6_table.py timeops      -> r6_time_ops.json (all non-network steps)"""
import json
import sys
import time

import numpy as np
import torch

OUT = "../results/ENS_robust"
BASES = ["DPU", "SSR", "L9", "DAUHST", "RDLUF", "MSTPP"]
stage = sys.argv[1]


def transforms4(x):
    """= ens_r4_pst.transforms"""
    H, W = x.shape[-2:]
    return torch.stack([x.flip(-2), x.flip(-1), x.flip(-2).flip(-1), x.roll((H // 2, W // 2), (-2, -1))])


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


if stage == "time":
    base = sys.argv[2]
    sys.path.insert(0, ".")
    sys.path.insert(0, "../experiments")
    if base in ("DPU", "SSR", "L9"):
        sys.argv = ["aj_dump.py", "--base", base, "--set", "kaistdev"]
        import aj_dump as AD  # noqa: E402
        run, _ = AD.dpu_family() if base in ("DPU", "SSR") else AD.lrdun_family()
    else:
        src = open("../experiments/probeBB/bb_dump.py", encoding="utf-8").read()
        cut = src.index('GT = torch.load("../results/AI/gt.pt"')
        sys.argv = ["bb_dump.py", base]
        ns = {"__name__": "bb_dump_partial", "__file__": "../experiments/probeBB/bb_dump.py"}
        exec(compile(src[:cut], "bb_dump.py", "exec"), ns)
        run = ns["run"]
    C = torch.load(f"{OUT}/cache_kaist.pt", weights_only=False, mmap=True)
    S = torch.load(f"{OUT}/pst_scenes_kaist.pt", weights_only=False)
    t1, t4 = [], []
    for j in range(len(C["X"])):
        x1 = C["X"][j:j + 1].float()
        x4 = S[j].float()
        if j == 0:                       # warm-up, not timed
            run(x1)
            run(x4)
        a = sync()
        run(x1)
        b = sync()
        run(x4)
        c = sync()
        t1.append(b - a)
        t4.append(c - b)
    r = {"one_scene_s": float(np.median(t1)), "four_copies_s": float(np.median(t4)), "t1": t1, "t4": t4}
    json.dump(r, open(f"{OUT}/r6_time_{base}.json", "w"), indent=1)
    print(base, round(r["one_scene_s"], 4), round(r["four_copies_s"], 4), flush=True)
    sys.exit(0)

sys.path.insert(0, "../experiments/probeFZ")
sys.path.insert(0, "../experiments/probeENS")
import fz_common as Z  # noqa: E402
from fz_common import dev  # noqa: E402
import ens_r_rules as RR  # noqa: E402
import ens_r3_obs as R3  # noqa: E402

NB = 6


def pst_gram(S, O, j, diag=False):
    Q = torch.zeros(NB, NB, dtype=torch.float64, device=dev)
    for r in range(S.shape[1]):
        t = S[j, r:r + 1].float().to(dev)
        yt = Z.Phi(t, Z.M4)
        E = torch.stack([Z.reproj(O[j, r, b:b + 1].float().to(dev), yt)[0] for b in range(NB)]) - t
        Q += RR.gram(E)
    return Q


if stage == "timeops":
    C = RR.load("kaist")
    Sx = None
    resp = R3.CAL
    tt = {"pseudo_and_weights_s": [], "six_updates_pan_s": [], "combine_project_s": []}
    with torch.no_grad():
        for j in range(len(C["X"])):
            xs = C["X"][j:j + 1].float().to(dev)
            y = Z.Phi(xs, Z.M4)
            P0 = C["P0"][j].float().to(dev)
            X0 = C["X0"][j].float().to(dev)
            O = torch.stack([C["P0"][j]] * 4).float().to(dev)          # stand-in network outputs (timing only)
            G, g, Rv = Z.cameras(["pan"], xs, "clean", 0, j)
            for rep in range(2):                                    # rep 0 = warm-up
                a = sync()
                xb = P0.median(0).values.clamp(0, 1)
                T = transforms4(xb)
                Q = torch.zeros(NB, NB, dtype=torch.float64, device=dev)
                for r in range(4):
                    yt = Z.Phi(T[r:r + 1], Z.M4)
                    E = torch.stack([Z.reproj(O[r, b:b + 1], yt)[0] for b in range(NB)]) - T[r:r + 1]
                    Q += RR.gram(E)
                w = RR.gls(Q)
                b_ = sync()
                Pc = []
                for bi, bb in enumerate(BASES):
                    v = resp[bb]["V"]["kaist"][j:j + 1].float().to(dev)
                    K = resp[bb]["K"]["kaist"][j].to(dev)
                    Pc.append(Z.reproj(Z.fuse(X0[bi:bi + 1], v, K, G, g, Rv), y)[0])
                Pc = torch.stack(Pc)
                c_ = sync()
                RR.combine(Pc, w, y)
                d_ = sync()
                if rep == 1:
                    tt["pseudo_and_weights_s"].append(b_ - a)
                    tt["six_updates_pan_s"].append(c_ - b_)
                    tt["combine_project_s"].append(d_ - c_)
    r = {k: float(np.median(v)) for k, v in tt.items()}
    json.dump(r, open(f"{OUT}/r6_time_ops.json", "w"), indent=1)
    print(r, flush=True)
    sys.exit(0)

# ------------------------------------------------------------------ eval
CONF = [("cassi", None, "clean")] + [(c, p, n) for c, p, n in
                                     [("pan", ["pan"], "clean"), ("in2set", ["in2set"], "clean"),
                                      ("rgbN", ["rgbN"], "clean"), ("three", ["rgbN", "ms6", "pan"], "clean"),
                                      ("pan", ["pan"], "20dB")]]


def config_data(C, split, j, parts, noise, sd):
    if parts is None:
        xs = C["X"][j:j + 1].float().to(dev)
        return xs, Z.Phi(xs, Z.M4), C["P0"][j].float().to(dev)
    xs, y, P, _, _ = R3.crop_data(C, split, j, parts, noise, sd, 9900 if split == "kaist" else 9200)
    return xs, y, P


res = {}
Ch, Ck = RR.load("hv"), RR.load("kaist")
data = {"hv": Ch, "kaist": Ck}
PSTW = {}
with torch.no_grad():
    for s, C in data.items():
        S = torch.load(f"{OUT}/pst_scenes_{s}.pt", weights_only=False)
        O = torch.stack([torch.load(f"{OUT}/pst_out_{s}_{b}.pt", weights_only=False) for b in BASES], 2)
        PSTW[s] = []
        for j in range(len(C["X"])):
            Q = pst_gram(S, O, j)
            PSTW[s].append({"PST": RR.gls(Q), "PSTdiag": RR.gls(torch.diag(Q.diagonal()))})
        del O
    for cn, parts, noise in CONF:
        key = f"{cn}/{noise}"
        seeds_h = [0]
        # FIX: GLS weights fitted on hv34 with ground truth (per-crop trace-normalised Gram, ridge 0)
        Qf = torch.zeros(NB, NB, dtype=torch.float64)
        cacheh = []
        for j in range(len(Ch["X"])):
            xs, y, P = config_data(Ch, "hv", j, parts, noise, 0)
            Qj = RR.gram(P - xs).cpu()
            Qf += Qj / Qj.trace()
            cacheh.append((j, P.half().cpu()))
        wf = RR.gls(Qf, ridge=0.0).to(dev)
        ps = {}
        for s, C in data.items():
            seeds = [0] if (noise == "clean" or s == "hv") else [0, 1, 2]
            per = {}
            for j in range(len(C["X"])):
                for sd in seeds:
                    if s == "hv":
                        xs = Ch["X"][j:j + 1].float().to(dev)
                        y = Z.Phi(xs, Z.M4)
                        P = cacheh[j][1].float().to(dev)
                    else:
                        xs, y, P = config_data(C, s, j, parts, noise, sd)
                    ww = {"U6": torch.full((NB,), 1.0 / NB, device=dev), "FIX": wf,
                          "PST": PSTW[s][j]["PST"], "PSTdiag": PSTW[s][j]["PSTdiag"]}
                    for rule, w in ww.items():
                        per.setdefault(rule, [[] for _ in range(len(C["X"]))])[j].append(Z.met(RR.combine(P, w, y), xs))
                    for bi, b in enumerate(BASES):
                        per.setdefault(f"single_{b}", [[] for _ in range(len(C["X"]))])[j].append(
                            Z.met(Z.reproj(P[bi:bi + 1], y), xs))
            ps[s] = {r: [float(np.mean(v)) for v in vv] for r, vv in per.items()}
        res[key] = {"FIX_weights": wf.cpu().numpy().round(4).tolist(),
                    "hv": {r: float(np.mean(v)) for r, v in ps["hv"].items()},
                    "kaist": {r: float(np.mean(v)) for r, v in ps["kaist"].items()},
                    "kaist_per_scene": {r: [round(p, 3) for p in v] for r, v in ps["kaist"].items()}}
        Z.LOG(key, "kaist", {r: round(v, 3) for r, v in res[key]["kaist"].items()},
              "hv", {r: round(v, 3) for r, v in res[key]["hv"].items()})
        json.dump(res, open(f"{OUT}/r6.json", "w"), indent=1)
        del cacheh
res["PST_weights_mean"] = {s: np.mean([w["PST"].cpu().numpy() for w in PSTW[s]], 0).round(3).tolist() for s in PSTW}
res["PSTdiag_weights_mean"] = {s: np.mean([w["PSTdiag"].cpu().numpy() for w in PSTW[s]], 0).round(3).tolist()
                               for s in PSTW}
json.dump(res, open(f"{OUT}/r6.json", "w"), indent=1)
print("DONE", flush=True)
