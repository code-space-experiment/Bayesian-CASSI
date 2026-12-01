"""FZ step 0: frozen outputs on the 102 Harvard test crops (hv34, see fz_common) under the AL protocol x* = clip(gt,0,1).
Inference only, official code paths reused unchanged:
  DPU | SSR | L9 : aj_dump.dpu_family / lrdun_family (as al_dump.py)
  DAUHST | RDLUF | MSTPP : probeBB/bb_dump.py, executed up to (not including) its data section, then its run().
Also times one backbone forward pass per crop (CUDA synchronised) for X5.
Run (LRDUN root): python ../experiments/probeFZ/fz_dump.py <B>  -> results/FZ/dump_hv34_<B>.pt (+ .json)"""
import json
import sys
import time

import numpy as np
import torch

base = sys.argv[1]
sys.path.insert(0, ".")
sys.path.insert(0, "../experiments")
sys.path.insert(0, "../experiments/probeFZ")
OUT = "../results/FZ"
if base in ("DPU", "SSR", "L9"):
    sys.argv = ["aj_dump.py", "--base", base, "--set", "kaistdev"]
    import aj_dump as AD  # noqa: E402
    run, info = AD.dpu_family() if base in ("DPU", "SSR") else AD.lrdun_family()
else:
    src = open("../experiments/probeBB/bb_dump.py", encoding="utf-8").read()
    cut = src.index('GT = torch.load("../results/AI/gt.pt"')
    sys.argv = ["bb_dump.py", base]
    ns = {"__name__": "bb_dump_partial", "__file__": "../experiments/probeBB/bb_dump.py"}
    exec(compile(src[:cut], "bb_dump.py", "exec"), ns)
    run, info = ns["run"], ns["info"]
import fz_common as Z  # noqa: E402

X, keep, names = Z.hv34_index()
Xs = X["cal"][keep].float().clamp(0, 1)
t0 = time.time()
d = run(Xs)
torch.cuda.synchronize()
info["sec_total"] = time.time() - t0
# per-forward timing on 5 crops (after warm-up)
run(Xs[:2])
tt = []
for j in range(5):
    torch.cuda.synchronize(); a = time.time()
    run(Xs[j:j + 1])
    torch.cuda.synchronize(); tt.append(time.time() - a)
info["forward_ms_median"] = 1e3 * float(np.median(tt))
per = [Z.psnr_paper(d["x0"][j].to(Z.dev), Xs[j].to(Z.dev)) for j in range(len(Xs))]
info.update(n=len(Xs), images=sorted(set(names)), psnr_mean=float(np.mean(per)), per=per,
            gpu=torch.cuda.get_device_name(0))
torch.save(dict(x0=d["x0"].float().cpu(), xp=d["xp"].float().cpu()), f"{OUT}/dump_hv34_{base}.pt")
json.dump(info, open(f"{OUT}/dump_hv34_{base}.json", "w"), indent=1, default=str)
Z.LOG(base, "hv34", f"{np.mean(per):.3f}", "min", f"{min(per):.2f}", "forward ms", f"{info['forward_ms_median']:.1f}")
