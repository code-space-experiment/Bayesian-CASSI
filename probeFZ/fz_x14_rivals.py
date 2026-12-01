"""FZ X14 rivals (2026-10-28): released dual-camera networks with a misregistered side image, plus forward timing.
Setup = fz_x7_rivals.py (exec'd unchanged up to its result loop), KAIST, the response each network was trained on
(ADRNN-XST: pan, In2SET-9: in2set).  The side image is formed from warp(x*) with the warps of fz_x14_reg.py
(same per-scene directions); the CASSI measurement is unchanged.
Timing: the network forward only (cuda synchronised), unwarped inputs, 1 warm-up + 10 scenes x 3 repeats.
  python fz_x14_rivals.py adrnn | in2set  (cwd as fz_x7_rivals.py) -> results/FZ/x14_<net>.json"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
src = open(f"{HERE}/fz_x7_rivals.py", encoding="utf-8").read()
src = src[:src.index("res = dict(net=NET")]
src = src.replace('"meas_p = (gt * WRESP[None, :, None, None]).sum(1)"',
                  '"meas_p = (WARP(gt) * WRESP[None, :, None, None]).sum(1)"')
src = src.replace("y[:, :, 310:] = (x * (w * GAIN)", "y[:, :, 310:] = (WARP(x) * (w * GAIN)")
assert src.count("WARP(") == 2
from fz_x14_reg_warps import WARPS, warp  # noqa: E402

STATE = {"d": 0.0, "rot": 0.0, "j": 0, "times": None}
G = {"__name__": "x7_partial", "__file__": f"{HERE}/fz_x7_rivals.py",
     "WARP": lambda x: warp(x, STATE["d"], STATE["rot"], STATE["j"])}
exec(compile(src, "fz_x7_rivals.py", "exec"), G)
if G["NET"] == "adrnn":
    G["ns"]["WARP"] = G["WARP"]


class Timed(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, *a, **k):
        if STATE["times"] is None:
            return self.m(*a, **k)
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = self.m(*a, **k)
        torch.cuda.synchronize()
        STATE["times"].append(time.perf_counter() - t)
        return out


if G["NET"] == "adrnn":
    G["ns"]["model"] = Timed(G["ns"]["model"])
else:
    G["model"] = Timed(G["model"])

X = G["S"]["kaist"]
w = G["RESP"][G["trained"]]
res = dict(net=G["NET"], trained_response=G["trained"])
with torch.no_grad():
    for wname, d, rot in WARPS:
        ps = []
        for j in range(len(X)):
            STATE.update(d=d, rot=rot, j=j)
            O = G["forward"](X[j:j + 1], w)
            ps.append(G["psnr_paper"](O[0].to(G["dev"]), X[j].to(G["dev"])))
        res[wname] = ps
        print(G["NET"], wname, round(float(np.mean(ps)), 3), flush=True)
    STATE.update(d=0.0, rot=0.0, j=0)
    G["forward"](X[:1], w)
    STATE["times"] = []
    for _ in range(3):
        for j in range(len(X)):
            G["forward"](X[j:j + 1], w)
    res["time_s"] = STATE["times"]
    print(G["NET"], "forward s/scene median", float(np.median(STATE["times"])), flush=True)
json.dump(res, open(f"{G['ROOT']}/results/FZ/x14_{G['NET']}.json", "w"), indent=1)
print("DONE", flush=True)
