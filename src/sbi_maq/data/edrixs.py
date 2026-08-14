from sbi_maq.utils.paths import identify_dataset_rounds
import h5py
import torch
import numpy as np
from typing import List, Tuple, Literal
from sbi_maq.data.base import SBIDataset
import logging


# Set up logging
log = logging.getLogger(__name__)


def load_data(
    datasets: List[str],
    ref_angles: List[float],
    data_file: str,
    drop_zeros: bool = True,
    n_test: int = 1,
    seed: int = 42,
    norm: Literal["sum", "max", "none"] = "none",
    d_omega_slice: int | None = None,
    ref_sample_paths: List[str] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    log.info(f"Loading {len(datasets)} dataset(s)")
    images_list = []
    labels_list = []
    weights_list = []
    # Identify rounds for each dataset
    # TODO: simplify once run_simulation script is updated!
    rounds = identify_dataset_rounds(datasets, initial_data_path=datasets[0])
    log.info(f"Identified dataset rounds: {rounds}")
    for dataset_path in datasets:
        log.info(f"Loading dataset from {dataset_path}")
        with h5py.File(dataset_path, "r") as handle:
            images_list.append(torch.from_numpy(handle["spectra"][:]).float())
            param_names = list(handle["params"].keys())
            # Extract labels by stacking parameter values in order
            labels = []
            for param_name in param_names:
                param_data = handle["params"][param_name][:]
                labels.append(param_data)

            # Stack into [N, num_params] tensor
            labels_array = np.stack(labels, axis=1)
            labels_list.append(torch.from_numpy(labels_array).float())
            # TODO: assuming uniform priors for now, fix this!
            log_prior = np.zeros(labels_array.shape[0])
            # Check if 'log_prob' in handle and extract if so
            if "log_probs" in handle:
                log_probs = handle["log_probs"][:]
            else:
                # Is from prior (assumed)
                log.info("No log_prob found in dataset, assuming prior samples.")
                log_probs = log_prior
            # Compute the weights
            weights = np.exp(log_prior - log_probs)
            weights_list.append(torch.from_numpy(weights).float())
            log.info("Loaded data.")

            log.info(f"Loaded {len(param_names)} parameters: {param_names}")

    # Concatenate all datasets
    images = torch.cat(images_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    weights = torch.cat(weights_list, dim=0)
    rounds = torch.cat(
        [r * torch.ones((w.size(0),)) for r, w in zip(rounds, weights_list)], dim=0
    )

    # Drop any images with infinities or NaNs
    # TODO: why do infs appear now?
    valid_mask = torch.isfinite(images).all(dim=[1, 2])
    # Log the number of dropped samples
    num_dropped = (~valid_mask).sum().item()
    if num_dropped > 0:
        log.warning(f"Dropping {num_dropped} samples with NaNs or infinities.")
    images = images[valid_mask]
    labels = labels[valid_mask]
    weights = weights[valid_mask]
    rounds = rounds[valid_mask]

    if drop_zeros:
        # TODO: without this the loss is immediatly nan, need to investigate why. Probably normalization issue.
        # Drop all images that have nothing in them (all zeros)
        nonzero_mask = (images > 0).any(dim=[1, 2])
        images = images[nonzero_mask]
        labels = labels[nonzero_mask]
        weights = weights[nonzero_mask]
        rounds = rounds[nonzero_mask]

    # Normalize weights within each round
    for r in rounds.unique():
        mx = rounds == r
        weights[mx] = weights[mx] / weights[mx].sum() * mx.sum()
    # Clamp weights to avoid numerical issues
    # TODO: this clipping might bias the results, need to investigate
    weights = torch.clamp(weights, min=1e-8, max=100)

    # Set reference angles
    ref_angles = torch.tensor(ref_angles, dtype=torch.float32)
    # Load observed data
    data_array = np.loadtxt(data_file)
    data_obs = torch.from_numpy(data_array).to(torch.float32)

    # Define a generator here for reproducibility across runs
    generator = torch.Generator().manual_seed(seed)
    # Shuffle the data
    perm = torch.randperm(images.size(0), generator=generator)
    images = images[perm]
    labels = labels[perm]
    weights = weights[perm]
    if d_omega_slice is not None:
        images = images[..., :d_omega_slice]
        data_obs = data_obs[..., :d_omega_slice]
    if norm == "sum":
        # Normalize all images to sum to 1
        images = images / images.sum(dim=[1, 2], keepdim=True)
        data_obs = data_obs / data_obs.sum()
    elif norm == "max":
        # Normalize all images to max of 1
        images = images / images.amax(dim=[1, 2], keepdim=True)
        data_obs = data_obs / data_obs.amax()
    elif norm == "none":
        # No normalization
        pass
    else:
        raise ValueError(f"Invalid norm type: {norm}")
    # Set all weights to 1 just as a test TODO: can't do this 5ever!
    weights = torch.ones_like(weights)

    # Load reference samples from HDF5 files if provided
    ref_samples = None
    ref_couplings = None
    if ref_sample_paths is not None:
        ref_images_list, ref_labels_list = [], []
        for path in ref_sample_paths:
            log.info(f"Loading reference sample from {path}")
            with h5py.File(path, "r") as handle:
                ref_images_list.append(torch.from_numpy(handle["spectra"][:]).float())
                ref_param_names = list(handle["params"].keys())
                ref_labels = np.stack(
                    [handle["params"][p][:] for p in ref_param_names], axis=1
                )
                ref_labels_list.append(torch.from_numpy(ref_labels).float())
        ref_samples = torch.cat(ref_images_list, dim=0)
        ref_couplings = torch.cat(ref_labels_list, dim=0)
        if d_omega_slice is not None:
            ref_samples = ref_samples[..., :d_omega_slice]
        if norm == "sum":
            ref_samples = ref_samples / ref_samples.sum(dim=[1, 2], keepdim=True)
        elif norm == "max":
            ref_samples = ref_samples / ref_samples.amax(dim=[1, 2], keepdim=True)
        log.info(f"Loaded {len(ref_samples)} reference sample(s).")

    return SBIDataset(
        images=images[n_test:],
        labels=labels[n_test:],
        weights=weights[n_test:],
        param_names=param_names,
        data_obs=data_obs,
        ref_angles=ref_angles,
        sim_imgs=images[:n_test],
        true_params=labels[:n_test],
        ref_samples=ref_samples,
        ref_couplings=ref_couplings,
        norm=norm,
        d_omega_slice=d_omega_slice,
    )


def param_combinations(params: torch.Tensor) -> torch.Tensor:
    """Compute derived parameters from the original parameters, e.g. for plotting."""
    # JH~F2dd+F4dd/14
    F2dd = params[:, 0]
    F4dd = params[:, 2]
    JH = F2dd + F4dd / 14
    return JH.reshape(-1, 1), ["JH"]
