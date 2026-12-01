This guide describes the original benchmark code snapshot. Its table numbers and paths refer to that version, not to the current journal manuscript.

# Original benchmark snapshot: reproduction guide

Inference only. No network is trained or fine-tuned. Table, figure and section numbers refer to the paper and its
supplement.

## Quick start (about one minute, no reconstructor repository needed)

`release/` applies our update to the output of a reconstructor. It needs Python 3.10, PyTorch 2.x, NumPy and SciPy.

| File | Content |
|---|---|
| `kp_model.py` | CASSI operator, features, calibrated error model, per-pixel update, projection, PSNR |
| `cal_<B>.pt` | calibrated error models of the six reconstructors, used for every number of the paper (about 13 kB each) |
| `resp_*.npy` | camera responses (PAN', NTIRE 2022 RGB and multispectral) |
| `demo.py` | KAIST PSNR of a reconstructor alone, with the isotropic update and with the structured update |
| `export_calibration.py` | writes `cal_<B>.pt` from the full calibration (needs the pipeline below) |

Inputs of `demo.py`:
- `--rec`: a `.pt` file with tensors `x0` and `xp` of shape [10, 28, 256, 256], the output of the reconstructor and of
  its previous stage on the ten KAIST scenes, computed from the simulated snapshot of the clipped scene with the
  simulation mask (`aj_dump.py` and `al_dump.py` for DPU-9, SSR-L and LRDUN-9, `probeBB/bb_dump.py` for DAUHST-9,
  RDLUF-MixS2-9 and MST++; for LRDUN-9, `x0` and `xp` are the last two stage outputs of the official model);
- `--gt`: the folder of the KAIST test scenes `scene01.mat` ... `scene10.mat` and `--mask`: the simulation mask
  `mask.mat`, both as distributed with the TSA-Net and MST code;
- `--camera`: `pan`, `pan_in2set`, `rgb`, `rgbN` or `ms` (noiseless).

```
cd release
python demo.py --cal cal_SSR.pt --rec <dump_SSR.pt> --gt <Truth folder> --mask <mask.mat> --camera pan
```

Expected output (KAIST mean PSNR in dB; reconstructor alone / isotropic update / structured update):

| Reconstructor | PAN | RGB |
|---|---|---|
| DPU-9 | 40.33 / 44.15 / 44.62 | 40.33 / 47.73 / 48.15 |
| SSR-L | 40.47 / 44.29 / 44.75 | 40.47 / 47.75 / 48.23 |
| LRDUN-9 | 40.96 / 44.70 / 43.93 | 40.96 / 48.03 / 46.82 |
| DAUHST-9 | 38.38 / 42.06 / 42.48 | 38.38 / 45.80 / 46.16 |
| RDLUF-MixS2-9 | 39.59 / 43.41 / 43.94 | 39.59 / 47.21 / 47.72 |
| MST++ | 35.99 / 39.42 / 39.73 | 35.99 / 43.62 / 43.89 |

These are the entries of Table 1, Table S2 and Table S3. To use another reconstructor, calibrate it with the
pipeline below and `export_calibration.py`, or use the isotropic model (one variance, the mean squared error of the
reconstructor on calibration scenes).

## Full pipeline

Requirements: the official LRDUN repository (CASSI operators `model/simu/physical_op.py` and data layout); run every
script from its root, with this folder placed next to it as `../experiments`. The released weights of DPU-9, SSR-L,
LRDUN-9, DAUHST-9, RDLUF-MixS2-9 and MST++, and for the comparisons ADRNN-XST and In2SET-9, each from its official
repository (set the paths at the top of `aj_dump.py`, `probeBB/bb_dump.py` and `eval_adrnn.py`). KAIST test scenes and
Harvard images (28 bands); the real dual-camera data of ADRNN-XST and the reconstructions released with it.
Python 3.10, PyTorch 2.x, NumPy, SciPy, scikit-image, h5py.

1. Reconstructor outputs: `al_dump.py --base <DPU|SSR|L9>`, `probeBB/bb_dump.py <DAUHST|RDLUF|MSTPP>` (KAIST and the
   calibration crops), `probeFZ/fz_dump.py <B>` (Harvard test crops).
2. Calibration (`probeFZ/fz_common.calibrate`, using `aj_calib.py` and `ai_calib.py`): variance predictor, template and
   shrinkage chosen by leave-one-image-out likelihood on 37 crops of five Harvard images. Called by every script below.
   `core_listing.py` is Listing S1, a condensed version.
3. Experiments (each writes one JSON file):

| Script | Result |
|---|---|
| `probeFZ/fz_x10.py <B> [hv34]` | cameras, noiseless and at 40 dB, isotropic / per-voxel / structured: Tables 1, 3, S2 (left), S3-S6; Fig. 3b |
| `probeFZ/fz_x3.py` | template shrinkage, camera SNR, response and gain errors, calibration subsets: Table 1 (gain columns), Table S2 (right), Table S10, Fig. 6 |
| `probeFZ/fz_x7_rivals.py`, `fz_x12_noise_sweep.py`, `fz_noise_unify.py` | dual-camera networks across responses and camera noise, shared noise seeds: Table 1, Fig. 3a, Table S9 |
| `probeFZ/fz_adrnn_told.py` | ADRNN-XST given the actual side-camera response: Table 1, Fig. 3a |
| `probeFZ/fz_x32_in2set_resp.py` | In2SET-9 given the actual response: Sec. S4 |
| `probeFZ/fz_x11_pnp.py`, `fz_x34_pnp_es.py` (with `ao_pnp.py`) | PnP from the reconstructor output, early stopping selected on the calibration crops: Table 1, Sec. S6.1 |
| `probeFZ/fz_x36_pnp_ours.py` (with `ao_pnp.py`, `tv_torch.py`) | PnP with our update as its measurement update: Table 1, Sec. S6.1; `tv_torch_check.py` checks the TV denoiser against scikit-image |
| `probeFZ/fz_x35_joint.py` | sequential and joint treatment of the snapshot: Table S20 |
| `probeFZ/fz_x13_online_scale.py`, `fz_x15_controls.py`, `fz_x27_lsqr.py` (with `fz_nullproj.py`, summary `fz_x27_summary.py`) | online error scale, one covariance for all pixels, scene statistics, same measurement fit: Table 3 |
| `probeFZ/fz_x30_cs.py`, `fz_x33_csreg.py` | component substitution (ridge selected on the calibration crops), spectral angle, posterior intervals: Tables 3, S7-S9, Sec. S6.1 |
| `probeFZ/tab4_sixmean.py`, `si_sixmean.py` | means over the six reconstructors from the JSON results: Table 3, supplement |
| `probeFZ/fz_save.py <B>` | error correlations and variance ratios (Fig. 5), fused cubes for Fig. 4 |
| `probeFZ/mf3g_fuse.py <mode> <B>` | frames, random apertures, frames with a camera: Fig. 3c, Tables S13-S15 |
| `probeFZ/fz_x9d_noise.py` | noisy CASSI snapshot: Tables 2b, S12 |
| `probeENS/ens_r_cache.py`, `ens_r6_table.py`; `probeFZ/fz_ens.py`, `fz_ens_a.py`, `fz_ens_b.py` | combination of six reconstructors: Table 2a, Algorithm 2, Tables S17-S18 |
| `probeFZ/fz_x14_reg.py`, `fz_x14_reg_warps.py`, `fz_x14_rivals.py` | misregistration: Table S11 |
| `probeFZ/fz_x16_nuisance.py`, `fz_x20_gainfix.py`, `fz_x21_shiftdiag.py` (summary `fz_x16_19_summary.py`) | online gain and translation correction: Sec. S6.2, Tables S21-S22 |
| `probeFZ/fz_x17_consistency.py` | residual-based model selection: Sec. S6.3, Table S23 |
| `probeFZ/fz_x18_templates.py` | transfer of band templates: Sec. S6.4, Table S24 |
| `probeFZ/fz_x19_spatial.py` | local spatial-correlation diagnostic: Sec. S6.5, Table S25 |
| `probeFZ/fz_e1_controlled.py`, `fz_e2_calfuse.py` (summary `fz_e12_summary.py`) | size of the risk bound in a controlled model, likelihood and accuracy: Sec. S1 |
| `probeNT/t1_predict.py` | gain predicted before measuring: Sec. S6.1 |
| `probeFZ/fz_x8_real.py`, `fz_x8_cs.py`, `fz_x8b_gaptv.py` | real dual-camera data: Fig. 1, Figs. S4-S5, Table S19 |

4. Figures: `figures/` plots every figure from the JSON results and cubes above (set the results folder `R` at the
   top of each script): `make_fz_figs_v3.py` (Fig. 3), `fz_fig3_qual.py` (Fig. 4), `fz_figS_spectra_v2.py` (Fig. S1), `make_fz_fig5_single.py`
   (Figs. 5 and 6), `make_fz_figS_bandrmse.py` (Fig. S2), `fz_fig1_robust.py` (Fig. S3), `fz_x8_fig_crop_v4.py`,
   `fz_x8_fig_cs.py`, `fz_x8_supp_fig.py` (Fig. 1, Figs. S4-S5).
