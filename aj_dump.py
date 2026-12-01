"""AJ step 0: dump frozen-base outputs (pure CASSI only).  Inference only.

  --base DPU | SSR : official DPU-9stg / SSR-L (code imported unchanged; converted tensors-only weights,
                     torch.load(weights_only=True)); x0 = out[8], xp = out[7].
                     Protocol = Test_pretrain.py / af_eval_dpufamily.py: input truth clipped to [0, 1], mask_256_28.mat,
                     shift 2, official Dataset test branch builds g, Phi, PhiPhiT.
  --base L9 | C4k  : as ai_dump.py (only needed for the expanded calibration set).
  --set kaistdev   : KAIST x10 + the AI Harvard dev crops (results/AI/gt.pt)  -> results/AJ/dump_<base>.pt
  --set cal39      : expanded calibration crops (datasets/harvard_cal39_AJ)   -> results/AJ/dumpX_<base>.pt
Run from the LRDUN root on 66, one base per process (DPU and SSR both define modules Model / Dataset / Utils).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, choices=["DPU", "SSR", "L9", "C4k"])
ap.add_argument("--set", required=True, choices=["kaistdev", "cal39"])
a = ap.parse_args()

sys.path.insert(0, ".")
sys.path.insert(0, "../experiments")
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.set_per_process_memory_fraction(0.25, 0)
OUT = Path("../results/AJ")
OUT.mkdir(parents=True, exist_ok=True)
CODE = {"DPU": "../external/DPU", "SSR": "../external/SSR_code"}
CKPT = {"DPU": "../external/sota_weights_converted/DPU_model_9stg.pt",
        "SSR": "../external/sota_weights_converted/SSR_model_L.pt"}
REF = {"DPU": "dpu9", "SSR": "ssrL", "L9": "lrdun9"}


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def load_sets():
    if a.set == "kaistdev":
        GT = torch.load("../results/AI/gt.pt")
        return {"kaist": GT["kaist"].float(), "dev": GT["dev"].float()}
    GT = torch.load("../datasets/harvard_cal39_AJ/gtX.pt")
    return {"cal": GT["cal"].float()}


def dpu_family():
    sys.path.insert(0, str(Path(CODE[a.base]).resolve()))
    from Model import Net  # noqa: E402  (official, unchanged)
    from Dataset import dataset as OffDataset  # noqa: E402
    opt = SimpleNamespace(data_path=str(Path(CODE[a.base]) / "Test_data") + "/",
                          mask_path=str(Path(CODE[a.base]) / "mask_256_28.mat"), size=256, stage=9, trainset_num=5000,
                          testset_num=1, seed=42, batch_size=1, isTrain=False, bands=28, scene_num=1, len_shift=2)
    ck = torch.load(CKPT[a.base], map_location="cpu", weights_only=True)
    torch.manual_seed(42)
    m = Net(opt).to(dev)
    info = dict(ckpt=CKPT[a.base], ckpt_md5=md5(CKPT[a.base]), load=str(m.load_state_dict(ck["model"], strict=True)))
    m.eval()

    @torch.no_grad()
    def run(X):
        HSI = X.clamp(0.0, 1.0).permute(2, 3, 1, 0).contiguous().numpy().astype(np.float64)   # H,W,28,N
        opt.testset_num = opt.scene_num = HSI.shape[-1]
        ds = OffDataset(opt, HSI)
        x0, xp = [], []
        for i in range(len(ds)):
            g, label, Pb, Ps = ds[i]
            o = m(g[None], input_mask=(Pb[None], Ps[None]))
            x0.append(o[8].float().cpu())
            xp.append(o[7].float().cpu())
        return dict(x0=torch.cat(x0), xp=torch.cat(xp))
    return run, info


def lrdun_family():
    import scipy.io as sio
    import ai_dump
    mask = torch.from_numpy(sio.loadmat("data/mask/simu/mask.mat")["mask"]).float().to(dev)[None]
    m = ai_dump.load_lr() if a.base == "L9" else ai_dump.load_lr("../results/AA/pair4k/C_ema_it4000.pt")

    def run(X):
        d, _, _ = ai_dump.run(a.base, m, X, mask)
        return d
    return run, dict(base=a.base)


def main():
    from kp_utils import psnr_paper  # noqa: E402
    S = load_sets()
    run, info = dpu_family() if a.base in ("DPU", "SSR") else lrdun_family()
    out = {}
    for k, X in S.items():
        d = run(X)
        out[k] = d
        info[f"{k}_psnr_paper"] = float(np.mean([psnr_paper(d["x0"][j].to(dev), X[j].to(dev)) for j in range(len(X))]))
        info[f"{k}_per"] = [psnr_paper(d["x0"][j].to(dev), X[j].to(dev)) for j in range(len(X))]
        print(a.base, k, info[f"{k}_psnr_paper"], flush=True)
    if "kaist" in out and a.base in REF:
        ref = torch.load(f"../results/sota_outputs/{REF[a.base]}_kaist.pt", weights_only=True)["x"]
        info["maxabs_vs_sota_outputs"] = float((ref - out["kaist"]["x0"]).abs().max())
        print("maxabs vs sota_outputs", info["maxabs_vs_sota_outputs"], flush=True)
    info["peak_mem_GB"] = torch.cuda.max_memory_allocated() / 2 ** 30
    tag = "dump" if a.set == "kaistdev" else "dumpX"
    torch.save(out, OUT / f"{tag}_{a.base}.pt")
    json.dump(info, open(OUT / f"{tag}_{a.base}.json", "w"), indent=1)
    print("done", json.dumps({k: v for k, v in info.items() if not k.endswith("_per")}), flush=True)


if __name__ == "__main__":
    main()
