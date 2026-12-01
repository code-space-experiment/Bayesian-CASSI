# Bayesian CASSI

**Zero-Shot Cross-Sensor Snapshot Spectral Imaging via Bayesian Estimation**

This framework uses calibrated reconstruction-error statistics to fuse new measurements
with the output of an existing CASSI reconstructor. The reconstructor stays
frozen. A camera is specified by its measurement operator and noise model.

## What is included

- `release/kp_model.py`: standalone calibration-model loading, variance features,
  pixelwise Bayesian fusion, CASSI projection and benchmark PSNR.
- `release/cal_*.pt`: six calibrated error models (DPU, SSR, LRDUN-9, DAUHST,
  RDLUF and MST++). These small files contain fitted error-model parameters,
  not reconstruction-network weights or images.
- `release/demo.py`: apply the model to saved reconstructor outputs.
- `extensions/spatial_operators.py`: spatially mixing cameras, spatial error
  covariance, and iterative measurement-space solves.
- `extensions/interval_readouts.py`: quantization, saturation, truncated moments
  and expectation propagation for interval-valued readings.
- `ai_calib.py`, `aj_calib.py`, `probeFZ/`, and the other experiment folders:
  the original benchmark calibration and evaluation pipeline.
- `figures/`: plotting scripts for that benchmark snapshot.

This initial public release includes the original benchmark snapshot and the
spatial and interval-readout numerical modules used in the journal extension.
It is not a complete reproduction package for every later experiment. In
particular, the original guide's table numbers refer to the earlier snapshot.
No manuscript draft, private project notes, evaluation images or third-party
network checkpoints are included.

## Install and check

Python 3.10 or newer is recommended. Install PyTorch appropriate for your CPU
or CUDA setup, then install the remaining requirements:

```bash
python -m pip install -r requirements.txt
python smoke_test.py
python release/demo.py --help
```

The smoke test uses tiny synthetic tensors and requires no dataset or trained
reconstructor. It checks the dense update, CASSI projection, six calibration
files, spatial-operator adjoints, PCG residual, and scalar/diagonal interval
moments. It is a numerical implementation check, not a benchmark result.

## Run the benchmark demo

Obtain the KAIST scenes, simulation mask, and the chosen reconstructor's weights
from their original providers. Run that reconstructor to save its final output
`x0` and previous-stage output `xp`, each of shape `[10, 28, 256, 256]`.

```bash
python release/demo.py --cal release/cal_SSR.pt --rec path/to/dump_SSR.pt \
  --gt path/to/Truth --mask path/to/mask.mat --camera pan
```

Use `--camera rgb`, `pan_in2set`, `rgbN`, or `ms` for the other supplied
responses. Add `--device cpu` for a CPU run. The demo uses noiseless camera
images with the benchmark's numerical noise floor.

For calibration, reconstructor-output extraction, and the full original
evaluation setup, see [the reproduction guide](docs/original_benchmarks.md).
Those experiment drivers expect the documented external repositories and data
layout; the standalone `release/` module does not depend on them.

## Model scope

One calibration can be reused with different known camera operators and noise
models. Recalibration uses reference scenes when the reconstruction-error
distribution changes; it does not retrain the reconstruction network.
The fixed-gain error bound is conditional on error-model and noise assumptions.
The interval module is an extension of the inference framework, not a claim
that the fixed-gain bound automatically covers nonlinear readout processing.
For spatial solves, inspect the returned true residual and solver diagnostics.

## Data and third-party methods

The evaluation uses published CASSI reconstructors and their original weights.
Their repositories, datasets and licenses remain with their respective authors.
The small supplied response arrays identify the In2SET PAN response and the
NTIRE 2022 RGB/multispectral responses used by the original benchmark. The
reproduction guide identifies the corresponding sources.

The paper title above is the reference for this code. Publication metadata will
be added when available.
