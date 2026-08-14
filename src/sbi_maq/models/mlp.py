import torch
from torch import nn
import numpy as np
import logging

from sbi_maq.models.base import Encoder

log = logging.getLogger(__name__)


class FlattenEmbedding(Encoder):
    def __init__(
        self,
        input_shape=None,
        hidden_dim=128,
        output_dim=64,
        context_dims=None,
        dropout: float = 0.0,
        device=None,
    ):
        super().__init__()
        if input_shape is None and context_dims is not None:
            input_shape = context_dims
        elif input_shape is None:
            raise ValueError("Either input_shape or context_dims must be provided")
        self.flatten = nn.Flatten()
        input_size = np.prod(input_shape)
        layers = [nn.Linear(input_size, hidden_dim), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers += [nn.Linear(hidden_dim, output_dim), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)
        self.output_dim = output_dim
        if device is not None:
            self.net = self.net.to(device)

    def fit_norm(self, data):
        """Fit normalization parameters to the data"""
        self.mean = data.mean()
        self.std = data.std() + 1e-8
        log.info(f"Fitted normalization: mean={self.mean:.4f}, std={self.std:.4f}")

    def forward(self, x):
        x = self.flatten(x)
        if self.mean is not None:
            sentinel_mask = x.eq(-1.0)
            x = (x - self.mean) / self.std
            x = x.masked_fill(sentinel_mask, -10.0)
        return self.net(x)


class PCAEmbedding(Encoder):
    """PCA dimensionality reduction followed by an MLP.

    The PCA basis is fitted during fit_norm and frozen (not learned).
    Only the MLP head is trained, preventing overfitting to high-dimensional inputs.
    """

    def __init__(
        self,
        variance_threshold: float = 0.95,
        max_components: int = 256,
        hidden_dim: int = 128,
        output_dim: int = 64,
        context_dims=None,
        dropout: float = 0.0,
        device=None,
    ):
        super().__init__()
        self.variance_threshold = variance_threshold
        self.max_components = max_components
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self._dropout_p = dropout
        self._net_built = False

    def fit_norm(self, data):
        """Fit PCA on the flattened training data and build the MLP head."""
        flat = data.reshape(data.shape[0], -1).float()
        self.mean = flat.mean(dim=0)
        centered = flat - self.mean

        U, S, Vt = torch.linalg.svd(centered, full_matrices=False)
        explained_var = (S**2) / (S**2).sum()
        cumvar = explained_var.cumsum(0)
        n_components = int((cumvar < self.variance_threshold).sum().item()) + 1
        n_components = min(n_components, self.max_components, S.shape[0])

        self.register_buffer("components", Vt[:n_components])  # [n_components, D]
        self.register_buffer("singular_values", S[:n_components])
        self.std = None  # not used; PCA handles normalization

        log.info(
            f"PCA: {n_components} components explain "
            f"{cumvar[n_components - 1].item():.1%} variance "
            f"(from {flat.shape[1]} features)"
        )

        layers = [
            nn.Linear(n_components, self.hidden_dim),
            nn.SiLU(),
        ]
        if self._dropout_p > 0:
            layers.append(nn.Dropout(self._dropout_p))
        layers += [
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        ]
        if self._dropout_p > 0:
            layers.append(nn.Dropout(self._dropout_p))
        layers.append(nn.Linear(self.hidden_dim, self.output_dim))
        self.net = nn.Sequential(*layers)
        self._net_built = True

    def forward(self, x):
        flat = x.reshape(x.shape[0], -1)
        centered = flat - self.mean
        projected = centered @ self.components.T  # [B, n_components]
        projected = projected / self.singular_values  # whiten
        return self.net(projected)
