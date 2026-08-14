import torch
from torch import nn


class Encoder(nn.Module):
    """Base class for encoders used in SBI-MaQ."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", None)
        self.register_buffer("std", None)
        self.output_dim: int = None

    def fit_norm(self, data):
        """Fit normalization parameters to the data"""
        raise NotImplementedError("Subclasses should implement this method.")


class NuisanceConcatEncoder(nn.Module):
    """Wraps any base Encoder and augments its output with normalized nuisance parameters.

    At training time the flow passes context as a (obs, nuisance) tuple; this module
    encodes the observation with the base encoder and concatenates normalized nuisance
    parameters, producing a single flat context vector for the flow transforms.

    At inference time, when the observation embedding is pre-computed and fixed (see
    NuisanceDeconditionedFlow), the nuisance tensor alone is passed as context.

    Args:
        base_encoder: Any Encoder subclass that processes observations.
        nuisance_min:  [n_nuisance] tensor — per-parameter minimums from training data.
        nuisance_max:  [n_nuisance] tensor — per-parameter maximums from training data.
    """

    def __init__(
        self,
        base_encoder: Encoder,
        nuisance_min: torch.Tensor,
        nuisance_max: torch.Tensor,
    ):
        super().__init__()
        self.base_encoder = base_encoder
        self.register_buffer("nuisance_min", nuisance_min.float())
        self.register_buffer("nuisance_range", (nuisance_max - nuisance_min).float())
        self.output_dim = base_encoder.output_dim + len(nuisance_min)

    def fit_norm(self, data):
        """Delegate image normalization fitting to the base encoder."""
        self.base_encoder.fit_norm(data)

    def normalize_nuisance(self, nuisance: torch.Tensor) -> torch.Tensor:
        """Scale nuisance params to [-1, 1] using training-data min/max."""
        return 2.0 * (nuisance - self.nuisance_min) / self.nuisance_range - 1.0

    def forward(self, context):
        """Encode context into a flat vector for the flow.

        Args:
            context: Either a (obs, nuisance) tuple used during training, or a plain
                     nuisance tensor used inside NuisanceDeconditionedFlow where the obs
                     embedding is already baked into a FixedObsEmbedding wrapper.
        """
        if isinstance(context, (tuple, list)):
            obs, nuisance = context
            obs_emb = self.base_encoder(obs)
            return torch.cat(
                [obs_emb, self.normalize_nuisance(nuisance.to(obs_emb.device))], dim=-1
            )
        # Fallback for plain tensor context (not expected in normal usage)
        return self.base_encoder(context)
