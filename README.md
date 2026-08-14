# SBI-MAQ: Simulation-Based Inference for Magnetic Quantum Materials

This repository contains three Snakemake workflows that implement Truncated Marginal Neural Ratio Estimation (TMNRE) followed by Neural Posterior Estimation implemented as joint flow-matching density estimation for inferring Hamiltonian parameters from RIXS spectra of NiPS3 and K2NiF4.

## Installation

This project uses [pixi](https://pixi.sh) (see [here](https://pixi.prefix.dev/latest/installation/) for installation instructions) for environment management:

```bash
pixi install
```

Initialize the git submodules for the simulator and annotation tools:

```bash
git submodule update --init --recursive
```

## Workflows

All workflows are run via Snakemake with the S3DF SLURM profile:

```bash
snakemake -s workflow/<workflow>.smk --profile profiles/s3df
```

### 1. NiPS3 (`workflow/nips3.smk`)

Full TMNRE + 5-seed flow-matching ensemble pipeline for NiPS3. Produces:
- 8 rounds of TMNRE truncation
- Joint density estimator (5-seed ensemble)
- TARP calibration diagnostics
- Posterior predictive checks (L1 distance, spectral slices)
- Nuisance parameter (sigma) sensitivity scan
- Posterior pairplots and marginal comparisons

### 2. K2NiF4 (`workflow/k2nif4.smk`)

Same pipeline adapted for K2NiF4, using `run_simulation_general.py` with `--material k2nif4` and appropriate parameter ordering.

### 3. Encoder comparison (`workflow/tmnre_encoder_fm.smk`)

Systematic comparison of 9 encoder architectures for the NiPS3 flow-matching model. Must be run after the TMNRE stages and final proposal of `nips3.smk`:
- Single-seed training and evaluation (TARP + L1 + sharpness)
- 5-seed ensemble study for the selected architecture
- Multi-architecture ensemble comparison
- Parameter impact analysis (G3_dp scan)

## Project structure

```
.
├── workflow/          # Snakemake workflow definitions
├── scripts/          # Python scripts invoked by workflows
├── src/sbi_maq/     # Core library (data loaders, models, priors, utils)
├── configs/          # Hydra configuration (dataset, embeddor, training, flow)
├── data/             # Input data (experimental observations, reference simulations)
├── profiles/         # Snakemake execution profiles (s3df SLURM, local)
├── external/         # Git submodules
│   ├── edrixs/      # RIXS simulator (edrixs fork with run scripts)
│   └── lajer2025Hamiltonian/  # Annotation tools (Lajer et al. 2025)
└── results/          # Generated outputs (ignored by git)
```

## Data

- `data/NiPS3v2.numpy`: Experimental NiPS3 RIXS spectrum (text format, n_eloss x n_omega)
- `data/K2NiF4_LH.hdf`: Experimental K2NiF4 RIXS spectrum

## Hardware requirements

- TMNRE rounds and simulations: CPU nodes (edrixs exact diagonalization)
- Flow-matching training: GPU nodes (NVIDIA Turing or newer)
- Typical training time: ~12-32 hours per seed on a single GPU
