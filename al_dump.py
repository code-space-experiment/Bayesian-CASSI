"""AL step 0: re-export frozen-base outputs under the UNIFIED physical truth x* = clip(gt, 0, 1).  Inference only.

Same bases and code paths as aj_dump.py (imported unchanged; its argparse is fed through sys.argv):
  DPU | SSR : official Model.Net / Dataset test branch (these already clip the truth internally).
  L9  | C4k : ai_dump.run (y = Phi(x) with the LRDUN simulation mask) -- now fed x* instead of the raw truth.
Sets: KAIST x10 and the AI Harvard dev crops (results/AI/gt.pt), both clipped to [0, 1] before the base sees them.
Checks: max |new - old dump| per set (old = results/AI/dump_<L9|C4k>.pt, results/AJ/dump_<DPU|SSR>.pt), mask identity
DPU/SSR official mask vs LRDUN simulation mask.
Run from the LRDUN root on 66, one base per process:  python ../experiments/al_dump.py --base L9  -> results/AL/dump_L9.pt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, choices=["DPU", "SSR", "L9", "C4k"])
args = ap.parse_args()
sys.argv = ["aj_dump.py", "--base", args.base, "--set", "kaistdev"]
sys.path.insert(0, ".")
sys.path.insert(0, "../experiments")
import aj_dump as AD  # noqa: E402  (unchanged; sets tf32 off and the 0.25 memory fraction)
from kp_utils import psnr_paper  # noqa: E402

OUT = Path("../results/AL")
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda"


def first_array(p):
    d = sio.loadmat(p)
    return np.asarray(d[[k for k in d if not k.startswith("__")][0]], dtype=np.float64)


def main():
    base = args.base
    GT = torch.load("../results/AI/gt.pt", weights_only=False)
    raw = {"kaist": GT["kaist"].float(), "dev": GT["dev"].float()}
    S = {k: v.clamp(0.0, 1.0) for k, v in raw.items()}
    info = dict(base=base, x_star="clip(gt,0,1)",
                clip_changed_voxels={k: int((raw[k] != S[k]).sum()) for k in raw},
                raw_max={k: float(raw[k].max()) for k in raw}, raw_min={k: float(raw[k].min()) for k in raw})
    run, binfo = AD.dpu_family() if base in ("DPU", "SSR") else AD.lrdun_family()
    info.update(binfo)
    if base in ("DPU", "SSR"):
        mo = first_array(Path(AD.CODE[base]) / "mask_256_28.mat")
        ml = first_array("data/mask/simu/mask.mat")
        info["official_mask_shape"] = list(mo.shape)
        mo2 = mo[..., 0] if mo.ndim == 3 else mo
        info["official_vs_lrdun_mask_maxabs"] = float(np.abs(mo2 - ml).max()) if mo2.shape == ml.shape else None
    out = {}
    for k, X in S.items():
        d = run(X)
        out[k] = d
        per = [psnr_paper(d["x0"][j].to(dev), X[j].to(dev)) for j in range(len(X))]
        info[f"{k}_psnr_xstar"] = float(np.mean(per))
        info[f"{k}_per"] = per
        print(base, k, info[f"{k}_psnr_xstar"], flush=True)
    old_path = Path(f"../results/{'AI' if base in ('L9', 'C4k') else 'AJ'}/dump_{base}.pt")
    if old_path.exists():   # optional consistency check against an earlier dump
        old = torch.load(old_path, weights_only=False)
        info["maxabs_vs_old_dump"] = {f"{k}/{q}": float((old[k][q] - out[k][q]).abs().max()) for k in out for q in ("x0", "xp")}
        print("maxabs vs old dump", json.dumps(info["maxabs_vs_old_dump"]), flush=True)
    info["peak_mem_GB"] = torch.cuda.max_memory_allocated() / 2 ** 30
    torch.save(out, OUT / f"dump_{base}.pt")
    json.dump(info, open(OUT / f"dump_{base}.json", "w"), indent=1)
    print("done", json.dumps({k: v for k, v in info.items() if not k.endswith("_per")}), flush=True)


if __name__ == "__main__":
    main()
