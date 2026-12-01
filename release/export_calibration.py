"""Export the calibrated error model of each reconstructor to a small portable file cal_<B>.pt (CPU tensors, plain
dicts), read by kp_model.load_calibration.  Same calibration as every result of the paper (fz_common.calibrate:
37 crops of five Harvard images, leave-one-image-out likelihood).
Run from the LRDUN root on the server:  python ../experiments/release/export_calibration.py DPU SSR L9 DAUHST RDLUF MSTPP"""
import sys

import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402

NAMES = {"DPU": "DPU-9", "SSR": "SSR-L", "L9": "LRDUN-9", "DAUHST": "DAUHST-9", "RDLUF": "RDLUF-MixS2-9", "MSTPP": "MST++"}


def cpu(v):
    if torch.is_tensor(v):
        return v.detach().cpu().clone()
    if isinstance(v, dict):
        return {k: cpu(x) for k, x in v.items()}
    return v


for b in sys.argv[1:]:
    cal = Z.calibrate(b)
    mA, mB, info = cal["A"], cal["B"], cal["info"]
    out = dict(reconstructor=NAMES[b], sigma2=float(mA.sigma2), B_kind=mB.kind, B_feature=mB.feat,
               features=list(mB.names), iso=cpu({k: mB.iso[k] for k in ("inner", "vals")}),
               ll=cpu(mB.ll) if mB.kind == "B2" else None, KC=cpu(cal["KC"]), KA=cpu(cal["KA"]),
               alpha=info["alpha"], calibration="37 crops of five Harvard images, leave-one-image-out likelihood")
    torch.save(out, f"../experiments/release/cal_{b}.pt")
    Z.LOG(b, out["B_kind"], out["B_feature"], "alpha", out["alpha"])
