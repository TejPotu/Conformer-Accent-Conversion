# ConformerAC — Causal Accent Conversion (experimental)

Short status: this repository contains a small experimental effort toward a causal (streaming) accent conversion model for real-time/low-latency conversion. The implementation was exploratory and did not reach a stable, working state. I am no longer actively working on this project; the code is provided as-is for reference, reuse, or continued development.

## What this repo contains

- Accent conversion model components based on Conformer-style encoders/decoders and auxiliary modules.
- A Lightning training wrapper (`AccentConversionLightningModule.py`) and a simple training script (`train.py`).
- Data utilities and a small dataset wrapper (`dataset.py`) that expects precomputed encoder outputs and wav files.
- Modules live under `modules/` (encoders/decoders, style encoder, attention, upsampling, etc.).

Key files:

- `AccentConversion.py` — high-level model assembly (content encoder, style encoder, accent classifier, decoders).
- `train.py` — simple training loop and checkpoint saving.
- `AccentConversionLightningModule.py` — PyTorch Lightning wrapper (alternate training interface).
- `dataset.py` — dataset class `AccentDataset` used by the training loop.
- `modules/` — model building blocks (Conformer encoder/decoder, style encoder, auxiliary modules).

## Project purpose

The aim was to build a causal/streaming accent conversion pipeline that can run in (near) real-time and perform accent conversion on input speech. The design mixes Conformer-style encoders, global-style tokens (GST) style encoder, and an adversarial accent classifier for disentangling accent from content.

## Status and known issues

- Experimental: the training and model code are incomplete in places and some modules are placeholders or partially implemented.
- Several components (e.g. streaming Conformer pieces, attention masking, or upsampling notebook) may not be fully wired or tested.
- There are remaining TODOs and missing sanity checks; parts of the code print shapes for debugging rather than returning the full outputs.
- I am not maintaining this repository; use the code for study or as a starting point for further development.

## Minimal dependencies

This is a Python / PyTorch project. At minimum you'll likely need:

- Python 3.8+ (project was developed using a modern 3.x environment)
- torch (PyTorch)
- numpy
- librosa
- scipy
- typeguard (used for runtime type checks in some modules)

Install suggestion (adjust for your environment):

```bash
python -m pip install torch numpy librosa scipy typeguard
```

Note: pin versions as needed for your environment. If you use conda/venv, create an isolated environment first.

## How to run (quick, best-effort)

1. Prepare the dataset: the code expects precomputed encoder outputs and wav files as in `test/encoded_outputs` and `test/wav`. The `config.yaml` in the repo shows example paths and small config values used during development.

2. Edit `accent_conversion_config.yaml` or `config.yaml` to point to your data and to set hyperparameters.

3. Run training (simple script):

```bash
python train.py
```

`train.py` uses `AccentConversionModel` from `AccentConversion.py` and the dataloader utilities in `utils/`. Expect to debug and adapt data loading to your setup.

## Developer notes and pointers

- Many modules under `modules/` are adapted from variant Conformer/GST implementations. Check `modules/style_encoder.py`, `modules/conformer_encoder.py`, and the attention implementations for details on how attention/context sizes are computed.
- Runtime type checks: some constructors use `@typechecked` from `typeguard`. Install `typeguard` to avoid runtime errors from missing dependency.
- Example dataset: `test/encoded_outputs` contains `.npy` encoder outputs used by the small test dataset in the repo; adapt `dataset.py` for your own data format if needed.

## Suggested next steps if you want to continue

1. Add a `requirements.txt` or `pyproject.toml` with pinned dependency versions. (There is a TODO in project.)
2. Write/enable unit tests for small modules (Conformer blocks, attention, upsampling) and add a CI job to run them.
3. Flesh out the streaming interfaces and add small end-to-end smoke tests with tiny synthetic data.
4. Replace debug prints with structured logging and consistent return shapes.

## License & attribution

This repository contains code adapted from open-source implementations and research prototypes (see file headers). Reuse accordingly and respect original licenses. No explicit license file is included here — if you need one, add the license desired for your fork.