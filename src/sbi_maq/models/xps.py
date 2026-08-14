import torch
import torch.nn as nn
from sbi_maq.models.base import Encoder


class XPSEncoder(Encoder):
    """Encoder for 1D XPS spectra data."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list = None,
        output_dim: int = 128,
        encoder_type: str = "mlp",
        dropout: float = 0.1,
        embed_dim: int = 128,
        num_heads: int = 4,
        depth: int = 2,
        **kwargs,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.encoder_type = encoder_type

        self.encoder = self._build_encoder(
            encoder_type,
            input_dim,
            hidden_dims,
            output_dim,
            dropout,
            embed_dim,
            num_heads,
            depth,
        )

        # Normalization buffers
        self.register_buffer("norm_mean", None, persistent=True)
        self.register_buffer("norm_std", None, persistent=True)
        self._norm_eps = 1e-6

    def _build_encoder(
        self,
        encoder_type,
        input_dim,
        hidden_dims,
        output_dim,
        dropout,
        embed_dim,
        num_heads,
        depth,
    ) -> nn.Module:
        """Build XPS encoder based on type."""

        if encoder_type == "mlp":
            layers = []
            in_dim = input_dim
            for hidden_dim in hidden_dims or [256, 128]:
                layers.extend(
                    [
                        nn.Linear(in_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                    ]
                )
                in_dim = hidden_dim
            layers.append(nn.Linear(in_dim, output_dim))
            return nn.Sequential(*layers)

        elif encoder_type == "conv1d":
            layers = []
            in_channels = 1
            for out_channels in hidden_dims or [32, 64, 128]:
                layers.extend(
                    [
                        nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
                        nn.ReLU(),
                        nn.MaxPool1d(2),
                    ]
                )
                in_channels = out_channels
            layers.append(nn.AdaptiveAvgPool1d(1))
            layers.append(nn.Flatten())
            layers.append(nn.Linear(in_channels, output_dim))
            return nn.Sequential(*layers)

        elif encoder_type == "transformer":
            proj = nn.Linear(input_dim, embed_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=4 * embed_dim,
                dropout=dropout,
                batch_first=True,
            )
            transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

            class TransformerWrapper(nn.Module):
                def __init__(self, proj, transformer, output_dim, embed_dim):
                    super().__init__()
                    self.proj = proj
                    self.transformer = transformer
                    self.pool = nn.Linear(embed_dim, output_dim)

                def forward(self, x):
                    x = self.proj(x.unsqueeze(1))  # [B, 1, embed_dim]
                    x = self.transformer(x)
                    x = x.mean(dim=1)  # Global average pooling
                    return self.pool(x)

            return TransformerWrapper(proj, transformer, output_dim, embed_dim)

        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

    def fit_norm(self, data: torch.Tensor, eps: float = 1e-6):
        """Fit normalization parameters."""
        if data.dim() > 2:
            data = data.squeeze()
        data = data.to(torch.float32)
        mean = data.mean()
        std = data.std() + eps
        self.register_buffer("norm_mean", mean, persistent=True)
        self.register_buffer("norm_std", std, persistent=True)
        self._norm_eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: [B, D] XPS spectrum

        Returns:
            Embedding [B, output_dim]
        """
        x = x.to(torch.float32)
        if self.norm_mean is not None and self.norm_std is not None:
            sentinel_mask = x.eq(-1.0)
            x = (x - self.norm_mean) / (self.norm_std + self._norm_eps)
            x = x.masked_fill(sentinel_mask, -10.0)
        return self.encoder(x)
