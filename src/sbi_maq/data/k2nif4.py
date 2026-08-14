from sbi_maq.utils.paths import identify_dataset_rounds
import h5py
import torch
import numpy as np
from typing import List, Literal
from sbi_maq.data.base import SBIDataset
import logging

log = logging.getLogger(__name__)

EI_BOUNDS = (850.0, 857.0)
ELOSS_BOUNDS = (-0.1, 4.5)


def _load_observed(data_file: str) -> torch.Tensor:
    """Load and crop the experimental K2NiF4 spectrum to the inference window.

    Returns a (n_ei, n_eloss) = (30, 480) float32 tensor matching simulation output shape.
    """
    with h5py.File(data_file, "r") as f:
        Ei = f["Ei"][:]
        eloss = f["eloss"][:]
        intensity = f["intensity"][:]

    ei_mask = (Ei >= EI_BOUNDS[0]) & (Ei <= EI_BOUNDS[1])
    eloss_mask = (eloss >= ELOSS_BOUNDS[0]) & (eloss <= ELOSS_BOUNDS[1])

    cropped = intensity[np.ix_(ei_mask, eloss_mask)]  # (n_ei, n_eloss)
    log.info(
        f"Loaded observed K2NiF4 spectrum: {cropped.shape} "
        f"(Ei in {EI_BOUNDS}, eloss in {ELOSS_BOUNDS})"
    )
    return torch.from_numpy(cropped).float()


def load_data(
    datasets: List[str],
    ref_angles: List[float],
    data_file: str,
    drop_zeros: bool = True,
    n_test: int = 1,
    seed: int = 42,
    norm: Literal["sum", "max", "none"] = "none",
    ref_sample_paths: List[str] | None = None,
) -> SBIDataset:
    """Load K2NiF4 simulation datasets and the experimental observation.

    Simulation HDF5 files follow the standard format (keys: spectra, params, log_probs).
    The observed spectrum is loaded from ``data_file`` (K2NiF4_LH.hdf) and cropped
    to the inference window defined by EI_BOUNDS and ELOSS_BOUNDS.
    """
    log.info(f"Loading {len(datasets)} K2NiF4 dataset(s)")
    images_list, labels_list, weights_list = [], [], []

    rounds = identify_dataset_rounds(datasets, initial_data_path=datasets[0])
    for dataset_path in datasets:
        log.info(f"Loading {dataset_path}")
        with h5py.File(dataset_path, "r") as handle:
            images_list.append(torch.from_numpy(handle["spectra"][:]).float())
            param_names = list(handle["params"].keys())
            labels_array = np.stack(
                [handle["params"][p][:] for p in param_names], axis=1
            )
            labels_list.append(torch.from_numpy(labels_array).float())
            log_prior = np.zeros(labels_array.shape[0])
            log_probs = handle["log_probs"][:] if "log_probs" in handle else log_prior
            weights_list.append(torch.from_numpy(np.exp(log_prior - log_probs)).float())
            log.info(f"Loaded {len(param_names)} parameters: {param_names}")

    images = torch.cat(images_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    weights = torch.cat(weights_list, dim=0)
    rounds = torch.cat(
        [r * torch.ones(w.size(0)) for r, w in zip(rounds, weights_list)], dim=0
    )

    valid_mask = torch.isfinite(images).all(dim=[1, 2])
    n_dropped = (~valid_mask).sum().item()
    if n_dropped > 0:
        log.warning(f"Dropping {n_dropped} samples with NaN/Inf.")
    images, labels, weights, rounds = (
        images[valid_mask],
        labels[valid_mask],
        weights[valid_mask],
        rounds[valid_mask],
    )

    if drop_zeros:
        nonzero = (images > 0).any(dim=[1, 2])
        images, labels, weights, rounds = (
            images[nonzero],
            labels[nonzero],
            weights[nonzero],
            rounds[nonzero],
        )

    for r in rounds.unique():
        mx = rounds == r
        weights[mx] = weights[mx] / weights[mx].sum() * mx.sum()
    weights = torch.clamp(weights, min=1e-8, max=100)

    ref_angles = torch.tensor(ref_angles, dtype=torch.float32)
    data_obs = _load_observed(data_file)

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(images.size(0), generator=generator)
    images, labels, weights = images[perm], labels[perm], weights[perm]

    if norm == "sum":
        images = images / images.sum(dim=[1, 2], keepdim=True)
        data_obs = data_obs / data_obs.sum()
    elif norm == "max":
        images = images / images.amax(dim=[1, 2], keepdim=True)
        data_obs = data_obs / data_obs.amax()
    elif norm != "none":
        raise ValueError(f"Invalid norm: {norm}")

    weights = torch.ones_like(weights)

    ref_samples, ref_couplings = None, None
    if ref_sample_paths is not None:
        ref_imgs, ref_labs = [], []
        for path in ref_sample_paths:
            with h5py.File(path, "r") as handle:
                ref_imgs.append(torch.from_numpy(handle["spectra"][:]).float())
                rp = list(handle["params"].keys())
                ref_labs.append(
                    torch.from_numpy(
                        np.stack([handle["params"][p][:] for p in rp], axis=1)
                    ).float()
                )
        ref_samples = torch.cat(ref_imgs, dim=0)
        ref_couplings = torch.cat(ref_labs, dim=0)
        if norm == "sum":
            ref_samples = ref_samples / ref_samples.sum(dim=[1, 2], keepdim=True)
        elif norm == "max":
            ref_samples = ref_samples / ref_samples.amax(dim=[1, 2], keepdim=True)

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
        d_omega_slice=None,
    )


def param_combinations(params):
    """Compute derived Hund's coupling J_H = (F2_dd + F4_dd/14)."""
    # Alphabetical order: F2_dd=0, F2_dp=1, F4_dd=2, G1_dp=3, ...
    jh = params[:, 0] + params[:, 2] / 14
    if isinstance(params, torch.Tensor):
        return jh.unsqueeze(1), ["JH"]
    return jh[:, None], ["JH"]
