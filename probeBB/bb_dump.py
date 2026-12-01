"""BB step 0: export frozen outputs of new backbones under the AL unified protocol (x* = clip(gt, 0, 1)).  Inference only.

Backbones (official code and released weights, imported unchanged):
  DAUHST  MST toolbox architecture/DAUHST.py, num_iterations = 9; input 'Y' = sum shift(mask * x) and
          (Phi = shifted 3-D mask, Phi_s = sum Phi^2 with zeros set to 1), as MST toolbox test.py / utils.py.
          xp = output of the 8th denoiser (forward hook, cloned), cropped to 256 columns like the final output.
  RDLUF   RDLUF_MixS2 architecture/duf_mixs2.py, 9 stages, body_share_params = 1, EMA weights (torch_ema is not
          installed, shadow parameters copied by hand as in eval_adrnn.py); input 'Y' = gen_meas_torch (measurement
          divided by 28/2), Phi = shifted 3-D mask.  xp = output of the last body stage (hook on body_PM, cloned).
  MSTPP   MST toolbox architecture/MST_Plus_Plus.py (stage 3); input 'H' = shift_back(meas / 28 * 2), mask 'Mask'.
          No earlier-stage estimate is defined: xp = x0 (the stage-change feature of the error model is then zero).
Mask = LRDUN data/mask/simu/mask.mat (the TSA simulation mask); the shifted 3-D mask is built with step 2.
Sets: results/AI/gt.pt KAIST x10 and Harvard dev crops, clipped to [0, 1].  -> results/AL/dump_<B>.pt (+ .json)
Run (LRDUN root): python ../experiments/probeBB/bb_dump.py <DAUHST|RDLUF|MSTPP>"""
import json
import sys
import types
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "../experiments")
from kp_utils import psnr_paper  # noqa: E402

dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
base = sys.argv[1]
EXT = Path("../external").resolve()
NC, STEP = 28, 2
mask = torch.from_numpy(sio.loadmat("data/mask/simu/mask.mat")["mask"]).float().to(dev)   # 256 x 256
mask3d = mask[None, None].expand(1, NC, 256, 256)
Phi3 = torch.zeros(1, NC, 256, 256 + (NC - 1) * STEP, device=dev)
for c in range(NC):
    Phi3[:, c, :, STEP * c:STEP * c + 256] = mask
# Network mask input for DAUHST / RDLUF = the official TSA mask_3d_shift.mat (copy shipped with In2SET): identical to
# Phi3 inside each band's 256-column window (asserted), but filled with mask values outside it, which both networks
# read (their shifts are circular rolls).  The measurement is unchanged (the shifted cube is zero outside the windows).
# Fixed after the first RDLUF export with Phi3 gave 34.16 dB against the official 39.57.
_off = sio.loadmat(str(EXT / "In2SET_code" / "data" / "mask_3d_shift.mat"))["mask_3d_shift"]
Phi_in = torch.from_numpy(_off).float().permute(2, 0, 1)[None].to(dev)
for c in range(NC):
    assert torch.equal(Phi_in[0, c, :, STEP * c:STEP * c + 256], mask), c
Phi_s = (Phi_in ** 2).sum(1)
Phi_s[Phi_s == 0] = 1


def meas(x):
    sh = torch.zeros(x.shape[0], NC, 256, 256 + (NC - 1) * STEP, device=dev)
    for c in range(NC):
        sh[:, c, :, STEP * c:STEP * c + 256] = x[:, c] * mask
    return sh.sum(1)


def shift_back(y):
    return torch.stack([y[:, :, STEP * c:STEP * c + 256] for c in range(NC)], 1)


cap = {}


def hook(name):
    def f(_m, _i, o):
        cap[name] = (o[0] if isinstance(o, tuple) else o).detach().clone()
    return f


if base in ("DAUHST", "MSTPP"):
    sys.path.insert(0, str(EXT / "MST_toolbox"))
    if base == "DAUHST":
        from architecture.DAUHST import DAUHST  # noqa: E402
        model = DAUHST(num_iterations=9).to(dev)
        ck = EXT / "bb_weights" / "dauhst_9stg.pth"
        model.denoisers[7].register_forward_hook(hook("xp"))
    else:
        from architecture.MST_Plus_Plus import MST_Plus_Plus  # noqa: E402
        model = MST_Plus_Plus(in_channels=28, out_channels=28, n_feat=28, stage=3).to(dev)
        ck = EXT / "bb_weights" / "mst_plus_plus.pth"
    st = torch.load(ck, map_location=dev, weights_only=True)
    st = st.get("state_dict", st) if isinstance(st, dict) else st
    info = dict(ckpt=str(ck), load=str(model.load_state_dict({k.replace("module.", ""): v for k, v in st.items()}, strict=True)))
else:
    sys.path.insert(0, str(EXT / "RDLUF"))
    from architecture.duf_mixs2 import DUF_MixS2  # noqa: E402
    opt = types.SimpleNamespace(spatial_branch=1, spectral_branch=1, spatial_interaction=1, spectral_interaction=1,
                                stage_interaction=1, block_interaction=1, in_dim=28, out_dim=28, dim=28, stage=9,
                                DW_Expand=1, ffn_name="Gated_Dconv_FeedForward", FFN_Expand=2.66, bias=False,
                                LayerNorm_type="BiasFree", act_fn_name="gelu", body_share_params=1)
    model = DUF_MixS2(opt).to(dev)
    ck = EXT / "bb_weights" / "RDLUF_MixS2_9stage.pth"
    st = torch.load(ck, map_location=dev, weights_only=False)
    info = dict(ckpt=str(ck), load=str(model.load_state_dict(st["model"], strict=True)))
    shadow = st["ema"]["shadow_params"]
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(shadow) == len(params), (len(shadow), len(params))
    with torch.no_grad():
        for p, s in zip(params, shadow):
            p.copy_(s)
    model.body_PM.register_forward_hook(hook("xp"))
model.eval()


@torch.no_grad()
def run(X):
    x0, xp = [], []
    for j in range(len(X)):
        x = X[j:j + 1].to(dev)
        y = meas(x)
        cap.clear()
        if base == "DAUHST":
            o = model(y, (Phi_in, Phi_s))
            p = cap["xp"][:, :, :, :256]
        elif base == "MSTPP":
            o = model(shift_back(y / NC * 2), mask3d)
            p = o
        else:
            o, _ = model(y / NC * 2, Phi_in)
            p = cap["xp"][:, :, :, :256]
        x0.append(o.float().cpu())
        xp.append(p.float().cpu())
    return dict(x0=torch.cat(x0), xp=torch.cat(xp))


GT = torch.load("../results/AI/gt.pt", weights_only=False)
S = {k: GT[k].float().clamp(0, 1) for k in ("kaist", "dev")}
out = {}
for k, X in S.items():
    d = run(X)
    out[k] = d
    per = [psnr_paper(d["x0"][j].to(dev), X[j].to(dev)) for j in range(len(X))]
    info[f"{k}_psnr_xstar"] = float(np.mean(per))
    info[f"{k}_per"] = per
    info[f"{k}_xp_psnr"] = float(np.mean([psnr_paper(d["xp"][j].to(dev), X[j].to(dev)) for j in range(len(X))]))
    print(base, k, info[f"{k}_psnr_xstar"], "xp", info[f"{k}_xp_psnr"], flush=True)
torch.save(out, f"../results/AL/dump_{base}.pt")
json.dump(info, open(f"../results/AL/dump_{base}.json", "w"), indent=1)
print("done", flush=True)
