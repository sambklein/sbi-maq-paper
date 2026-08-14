from dataclasses import dataclass
from typing import Union
import torch


@dataclass
class NoiseConfig:
    type: str = "none"  # "none" | "poisson"
    n_photons: float = 1_000_000.0
    sigma_readout: float = 0.0  # reserved for future Gaussian readout noise


def apply_noise(image: torch.Tensor, config: NoiseConfig, norm: str) -> torch.Tensor:
    """Apply detector noise to a single spectrum and re-normalise.

    Args:
        image: [C, H, W] or [H, W] non-negative spectrum (any scale).
        config: noise configuration.
        norm: normalisation mode used during data loading ("sum", "max", "none").

    Returns:
        Noisy spectrum re-normalised with the same norm as the input.
    """
    if config.type == "none":
        return image

    image = image.clone().float()

    def _noise_2d(spec: torch.Tensor) -> torch.Tensor:
        total = spec.sum()
        if total <= 0:
            return spec
        counts = torch.poisson((spec / total) * config.n_photons)
        if norm == "sum":
            s = counts.sum()
            return counts / s if s > 0 else counts
        elif norm == "max":
            m = counts.max()
            return counts / m if m > 0 else counts
        else:
            return counts

    if image.dim() == 2:
        return _noise_2d(image)
    # [C, H, W] — apply per channel
    for c in range(image.shape[0]):
        image[c] = _noise_2d(image[c])
    return image


def apply_noise_batch(
    batch: Union[torch.Tensor, dict],
    config: "NoiseConfig",
    norm: str,
) -> Union[torch.Tensor, dict]:
    """Vectorized batch-level noise application.

    Replaces per-sample apply_noise calls in the training loop with a single
    GPU op over the whole batch, reducing kernel launches ~64x.

    Args:
        batch: [B, H, W] or [B, C, H, W] tensor, or TensorDict of such tensors.
        config: noise configuration.
        norm: normalisation mode ("sum", "max", "none").

    Returns:
        Noisy batch with same shape and device as input.
    """
    if config is None or config.type == "none":
        return batch

    if isinstance(batch, dict):
        return type(batch)(
            {k: apply_noise_batch(v, config, norm) for k, v in batch.items()}
        )

    batch = batch.float()
    reduce_dims = tuple(range(1, batch.dim()))
    total = batch.sum(dim=reduce_dims, keepdim=True).clamp(min=1e-12)
    counts = torch.poisson((batch / total) * config.n_photons)
    if norm == "sum":
        s = counts.sum(dim=reduce_dims, keepdim=True)
        return torch.where(s > 0, counts / s.clamp(min=1e-12), counts)
    elif norm == "max":
        m = counts.amax(dim=reduce_dims, keepdim=True)
        return torch.where(m > 0, counts / m.clamp(min=1e-12), counts)
    return counts
