"""Check tv_torch.denoise_tv_chambolle against skimage (dinov2 env, run from LRDUN root):
python ../experiments/tv_torch_check.py"""
import sys

import numpy as np
import torch
from skimage.restoration import denoise_tv_chambolle

sys.path.insert(0, "../experiments")
import tv_torch as T  # noqa: E402

rng = np.random.default_rng(0)
worst = 0.0
for trial in range(4):
    a = np.clip(rng.random((256, 256, 28)) * 0.3 + np.linspace(0, 0.7, 256)[:, None, None], 0, 1)
    if trial >= 2:      # smoother input, closer to a PnP iterate (early stopping can trigger)
        a = np.cumsum(rng.normal(size=(256, 256, 28)) * 1e-3, 0) + 0.5
    ref = denoise_tv_chambolle(a, weight=130.0 / 255.0, max_num_iter=5, channel_axis=-1)
    for devn in ("cpu", "cuda"):
        x = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).to(devn)
        out = T.denoise_tv_chambolle(x, 130.0 / 255.0, 5).cpu().numpy().transpose(1, 2, 0)
        err = float(np.abs(out - ref).max())
        worst = max(worst, err)
        print(trial, devn, "max abs diff", err)
print("WORST", worst, "PASS" if worst < 1e-10 else "FAIL")
