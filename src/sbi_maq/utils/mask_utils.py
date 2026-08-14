import numpy as np
import torch
import h5py
from pathlib import Path


def load_axes(
    h5_path: str | Path,
    d_omega_slice: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load physical axis arrays from a simulation HDF5 file.

    Returns eloss (n_eloss,), omega (n_omega,), ombounds_sliced (2,).
    """
    with h5py.File(h5_path, "r") as f:
        eloss = f["eloss"][:]
        ombounds = f["omega_bounds"][:]
        n_omega_full = f["spectra"].shape[-1]

    omega = np.linspace(ombounds[0], ombounds[1], n_omega_full)
    if d_omega_slice is not None:
        omega = omega[:d_omega_slice]
    ombounds_sliced = np.array([omega[0], omega[-1]])
    return eloss, omega, ombounds_sliced


def build_mask(
    eloss: np.ndarray,
    omega: np.ndarray,
    eloss_lo: float,
    eloss_hi: float,
    omega_lo: float,
    omega_hi: float,
) -> np.ndarray:
    """Boolean mask (True = masked out), shape (n_eloss, n_omega)."""
    row_mask = (eloss >= eloss_lo) & (eloss <= eloss_hi)
    col_mask = (omega >= omega_lo) & (omega <= omega_hi)
    return np.outer(row_mask, col_mask)


def apply_mask(
    data_obs: torch.Tensor,
    mask: np.ndarray,
    norm: str,
    fill_type: str = "zero",
) -> torch.Tensor:
    """Fill `mask` region of `data_obs` and re-normalise to match training norm.

    Args:
        data_obs:  Observed data tensor, shape (..., n_eloss, n_omega).
        mask:      Boolean array (True = masked out), shape (n_eloss, n_omega).
        norm:      Normalisation mode used during training: "sum", "max", or "none".
        fill_type: "zero" — fill with 0, normalise over whole image (zeros are real data).
                   "unphysical" — fill with -1, leave unmasked pixels at their
                   full-spectrum-normalised values (no second renormalisation).

    Returns:
        Masked observation tensor with the same shape and dtype as `data_obs`.
    """
    obs_np = data_obs.squeeze().cpu().numpy().astype(np.float32)
    fill_value = -1.0 if fill_type == "unphysical" else 0.0
    obs_np[mask] = fill_value

    if fill_type != "unphysical":
        # "zero" fill: zeros are real data, renormalise over the whole image.
        if norm == "sum":
            total = obs_np.sum()
            if total > 0:
                obs_np = obs_np / total
        elif norm == "max":
            mx = obs_np.max()
            if mx > 0:
                obs_np = obs_np / mx
    # "unphysical" fill: the input is already normalised by the full spectrum.
    # Do not renormalise after masking — that would change the physical scale of
    # the surviving pixels relative to what the model was trained to expect.

    return torch.tensor(obs_np, dtype=torch.float32).unsqueeze(0)


def apply_mask_augmentation_batch(
    batch: torch.Tensor,
    mask_stack: torch.Tensor,
    always_apply: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly apply one unphysical mask (or none) per sample in a training batch.

    Each sample is assigned uniformly at random to one of mask_stack.shape[0] options.
    Index 0 of mask_stack must be all-False (no mask). Masked pixels are filled with -1;
    unmasked pixels retain their full-spectrum-normalised values (no second renormalisation).
    Fully vectorized — no Python loops over batch size.

    Args:
        batch:        Float tensor (B, H, W) or (B, 1, H, W).
        mask_stack:   Bool tensor (N+1, H, W); index 0 = all-False (no mask).
        always_apply: If True, always pick a real mask (skip index 0). Requires N >= 1.

    Returns:
        Tuple of (augmented_batch, mask_indices) where augmented_batch has the same shape
        and device as input, and mask_indices is a [B] int64 tensor of chosen mask IDs
        (0 = no mask, 1..N = real masks).
    """
    squeezed = batch.dim() == 4
    x = batch.squeeze(1).clone().float() if squeezed else batch.clone().float()

    start = 1 if always_apply else 0
    choices = torch.randint(start, mask_stack.shape[0], (x.shape[0],))
    selected = mask_stack.to(x.device)[choices]  # (B, H, W) bool

    # Fill masked pixels with -1 sentinel. The batch is already normalised by the
    # full spectrum at load time; do not renormalise after masking so that the
    # physical scale of surviving pixels is preserved.
    x = x.masked_fill(selected, -1.0)

    return (x.unsqueeze(1) if squeezed else x), choices.to(x.device)
