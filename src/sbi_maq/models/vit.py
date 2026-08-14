from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sbi_maq.models.base import Encoder


def _sincos_1d_pos_embed(embed_dim: int, length: int, device=None) -> torch.Tensor:
    """
    1D sine-cosine positional encoding for column positions, shape [length, embed_dim].
    """
    omega = torch.arange(embed_dim // 2, device=device, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / (embed_dim // 2)))
    pos = torch.arange(length, device=device, dtype=torch.float32)
    out = pos[:, None] * omega[None, :]
    pe = torch.cat([torch.sin(out), torch.cos(out)], dim=1)  # [length, embed_dim]
    return pe


def _sincos_2d_pos_embed(
    embed_dim: int, grid_h: int, grid_w: int, device=None
) -> torch.Tensor:
    """
    2D sine-cosine positional encoding, shape [grid_h*grid_w, embed_dim].
    """

    def get_1d_pos_embed(dim, pos):
        omega = torch.arange(dim // 2, device=device, dtype=torch.float32)
        omega = 1.0 / (10000 ** (omega / (dim // 2)))
        out = pos[:, None] * omega[None, :]
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)  # [M, dim]

    grid_y = torch.arange(grid_h, device=device, dtype=torch.float32)
    grid_x = torch.arange(grid_w, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(grid_y, grid_x, indexing="ij")  # [H, W]

    half = embed_dim // 2
    emb_y = get_1d_pos_embed(half, gy.reshape(-1))  # [H*W, D/2]
    emb_x = get_1d_pos_embed(embed_dim - half, gx.reshape(-1))  # [H*W, D - D/2]
    pe = torch.cat([emb_y, emb_x], dim=1)  # [H*W, D]
    return pe


class ViTEmbedding(Encoder):
    """
    Vision Transformer-style embedding:
    - Patchify via Conv2d (kernel=stride=patch_size)
    - Add 2D sin-cos positional encodings
    - Transformer encoder stack
    - Global mean pooling over tokens -> [B, embed_dim]
    - Optional input normalization via fit_norm
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_size: Tuple[int, int] = (16, 16),
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        norm_eps: float = 1e-5,
        n_masks: int = 1,
        mask_embed_dim: int = 32,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.mask_embed_dim = mask_embed_dim

        # Input normalization (set by fit_norm)
        self.register_buffer("norm_mean", None, persistent=True)
        self.register_buffer("norm_std", None, persistent=True)
        self._norm_eps = 1e-6

        # Sequence-position mask token prepended to the transformer input
        self.mask_embed = nn.Embedding(n_masks + 1, embed_dim)
        nn.init.trunc_normal_(self.mask_embed.weight, std=0.1)

        # Learnable fill value replacing sentinel pixels before conv projection
        self.masked_pixel_fill = nn.Parameter(torch.zeros(1))

        # Concatenated mask conditioning appended to the pooled output
        self.mask_embed_out = nn.Embedding(n_masks + 1, mask_embed_dim)
        nn.init.trunc_normal_(self.mask_embed_out.weight, std=0.1)

        # AdaLN: modulate normalised backbone output by mask_id (scale + shift)
        # padding_idx=0 → clean obs (mask_id=0) is always identity, never updated.
        # mask_id=1+ rows are random-init (std=0.1) so the flow sees distinct
        # clean vs masked embeddings from epoch 1, breaking the zero-grad deadlock.
        self.ada_ln = nn.Embedding(n_masks + 1, 2 * embed_dim, padding_idx=0)
        nn.init.zeros_(self.ada_ln.weight)
        nn.init.trunc_normal_(self.ada_ln.weight[1:], std=0.1)

        # Patch embedding via conv with kernel=stride=patch_size
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        # Normalise patch projections to unit scale before the transformer so that
        # the mask token (initialised small) is not drowned out by large patch norms.
        self.patch_norm = nn.LayerNorm(embed_dim, eps=norm_eps)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,  # [B, L, D]
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.dropout = nn.Dropout(dropout)

        # Positional embedding buffer (lazy, depends on grid size)
        self.register_buffer("pos_embed", None, persistent=False)

        # Final normalization of pooled token
        self.out_norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.output_dim = embed_dim + mask_embed_dim

    def _ensure_pos_embed(self, grid_h: int, grid_w: int, device):
        L = grid_h * grid_w
        if (
            self.pos_embed is None
            or self.pos_embed.shape[0] != L
            or self.pos_embed.device != device
        ):
            pe = _sincos_2d_pos_embed(
                self.embed_dim, grid_h, grid_w, device=device
            )  # [L, D]
            self.pos_embed = pe  # buffer, not a parameter

    def fit_norm(self, data: torch.Tensor, eps: float = 1e-6):
        """
        Fit per-channel mean/std. Accepts [N, C, H, W] or [N, H, W].
        """
        if data.dim() == 3:
            data = data.unsqueeze(1)
        data = data.to(torch.float32)
        mean = data.mean(dim=(0, 2, 3), keepdim=True)
        std = data.std(dim=(0, 2, 3), keepdim=True) + eps
        self.register_buffer("norm_mean", mean, persistent=True)
        self.register_buffer("norm_std", std, persistent=True)
        self._norm_eps = eps

    def forward(self, x) -> torch.Tensor:
        # Unpack mask_id if x is a (image, mask_id) tuple
        if isinstance(x, (tuple, list)):
            x, mask_id = x
        else:
            mask_id = None

        # x: [B, C, H, W] or [B, H, W]
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if self.norm_mean is not None and self.norm_std is not None:
            sentinel_mask = x.eq(-1.0)
            x = (x - self.norm_mean.to(x.dtype)) / (
                self.norm_std.to(x.dtype) + self._norm_eps
            )
            x = torch.where(sentinel_mask, self.masked_pixel_fill.expand_as(x), x)

        B, C, H, W = x.shape

        # Build mask token: [B, 1, D]
        if mask_id is None:
            mask_id = torch.zeros(B, dtype=torch.long, device=x.device)
        elif not isinstance(mask_id, torch.Tensor):
            mask_id = torch.full((B,), mask_id, dtype=torch.long, device=x.device)
        mask_tok = self.mask_embed(mask_id.to(x.device)).unsqueeze(1)  # [B, 1, D]

        ph, pw = self.patch_size

        # Pad to multiples of patch size (right/bottom) if needed
        pad_h = (ph - (H % ph)) % ph
        pad_w = (pw - (W % pw)) % pw
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))  # pad W then H

        # Patchify: [B, D, H', W'] -> [B, L, D]
        x = self.proj(x)  # [B, D, H', W']
        Hp, Wp = x.shape[-2], x.shape[-1]
        x = x.flatten(2).transpose(1, 2)  # [B, L, D]
        x = self.patch_norm(x)

        # Positional encodings
        self._ensure_pos_embed(Hp, Wp, x.device)
        pe = self.pos_embed.unsqueeze(0)  # [1, L, D]
        x = x + pe

        # Prepend mask token before patch tokens
        x = torch.cat([mask_tok, x], dim=1)  # [B, 1+L, D]
        x = self.dropout(x)

        # Transformer encoder
        x = self.encoder(x)  # [B, 1+L, D]

        # Global mean pooling over patch tokens only (exclude mask token at position 0)
        x = x[:, 1:].mean(dim=1)  # [B, D]
        x = self.out_norm(x)
        scale, shift = self.ada_ln(mask_id).chunk(2, dim=-1)
        x = (1 + scale) * x + shift
        return torch.cat([x, self.mask_embed_out(mask_id)], dim=-1)


def get_patch_width(context_dims: list, n_patches: int) -> int:
    """Determine patch width to get approximately n_patches."""
    width = context_dims[-1]
    divisors = [i for i in range(1, width + 1) if width % i == 0]
    best_idx = np.argmin(np.abs((width // np.array(divisors)) - n_patches))
    patch_width = divisors[best_idx]
    return patch_width


def get_patch_height(context_dims: list, n_patches: int) -> int:
    """Determine patch height to get approximately n_patches."""
    height = context_dims[-2]
    divisors = [i for i in range(1, height + 1) if height % i == 0]
    best_idx = np.argmin(np.abs((height // np.array(divisors)) - n_patches))
    patch_height = divisors[best_idx]
    return patch_height


class RectViTEmbedding(Encoder):
    """
    Rectangular-patch 2D Vision Transformer:
    - Patches are tall and narrow (few along E_Loss, many along omega)
    - 2D sin-cos positional encodings give spatial attention in both axes
    - Transformer encoder stack
    - CLS token output -> [B, embed_dim]
    """

    def __init__(
        self,
        in_channels: int = 1,
        context_dims: list | None = None,
        target_n_patches_h: int = 4,
        target_n_patches_w: int = 10,
        embed_dim: int = 256,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        norm_eps: float = 1e-5,
        device: torch.device | None = None,
        n_masks: int = 1,
        mask_embed_dim: int = 32,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.mask_embed_dim = mask_embed_dim
        self.device = device

        assert context_dims is not None, "context_dims required for RectViTEmbedding"
        H, W = context_dims[-2], context_dims[-1]
        self.patch_height = max(1, round(H / target_n_patches_h))
        self.patch_width = get_patch_width(context_dims, target_n_patches_w)
        grid_h = int(np.ceil(H / self.patch_height))
        grid_w = W // self.patch_width
        print(
            f"RectViT: context_dims={context_dims}, "
            f"patch_size=({self.patch_height}, {self.patch_width}), "
            f"grid=({grid_h}, {grid_w}) = {grid_h * grid_w} tokens"
        )

        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=(self.patch_height, self.patch_width),
            stride=(self.patch_height, self.patch_width),
        )

        self.register_buffer("norm_mean", None, persistent=True)
        self.register_buffer("norm_std", None, persistent=True)
        self._norm_eps = 1e-6

        self.mask_embed = nn.Embedding(n_masks + 1, embed_dim)
        nn.init.trunc_normal_(self.mask_embed.weight, std=0.1)

        self.masked_pixel_fill = nn.Parameter(torch.zeros(1))

        self.mask_embed_out = nn.Embedding(n_masks + 1, mask_embed_dim)
        nn.init.trunc_normal_(self.mask_embed_out.weight, std=0.1)

        self.ada_ln = nn.Embedding(n_masks + 1, 2 * embed_dim, padding_idx=0)
        nn.init.zeros_(self.ada_ln.weight)
        nn.init.trunc_normal_(self.ada_ln.weight[1:], std=0.1)

        self.patch_norm = nn.LayerNorm(embed_dim, eps=norm_eps)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.dropout = nn.Dropout(dropout)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.register_buffer("pos_embed", None, persistent=False)

        self.out_norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.output_dim = embed_dim + mask_embed_dim

    def _ensure_pos_embed(self, grid_h: int, grid_w: int, device):
        L = grid_h * grid_w
        if (
            self.pos_embed is None
            or self.pos_embed.shape[0] != L
            or self.pos_embed.device != device
        ):
            self.pos_embed = _sincos_2d_pos_embed(
                self.embed_dim, grid_h, grid_w, device=device
            )

    def fit_norm(self, data: torch.Tensor, eps: float = 1e-6):
        if data.dim() == 3:
            data = data.unsqueeze(1)
        data = data.to(torch.float32)
        mean = data.mean(dim=(0, 2, 3), keepdim=True)
        std = data.std(dim=(0, 2, 3), keepdim=True) + eps
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError("Non-finite mean or std in fit_norm.")
        self.register_buffer("norm_mean", mean, persistent=True)
        self.register_buffer("norm_std", std, persistent=True)
        self._norm_eps = eps

    def forward(self, x) -> torch.Tensor:
        if isinstance(x, (tuple, list)):
            x, mask_id = x
        else:
            mask_id = None

        if x.dim() == 3:
            x = x.unsqueeze(1)
        if self.norm_mean is not None and self.norm_std is not None:
            sentinel_mask = x.eq(-1.0)
            x = (x - self.norm_mean.to(x.dtype)) / (
                self.norm_std.to(x.dtype) + self._norm_eps
            )
            x = torch.where(sentinel_mask, self.masked_pixel_fill.expand_as(x), x)

        B, C, H, W = x.shape

        if mask_id is None:
            mask_id = torch.zeros(B, dtype=torch.long, device=x.device)
        elif not isinstance(mask_id, torch.Tensor):
            mask_id = torch.full((B,), mask_id, dtype=torch.long, device=x.device)
        mask_tok = self.mask_embed(mask_id.to(x.device)).unsqueeze(1)

        ph, pw = self.patch_height, self.patch_width
        pad_h = (ph - (H % ph)) % ph
        pad_w = (pw - (W % pw)) % pw
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        x = self.proj(x)
        Hp, Wp = x.shape[-2], x.shape[-1]
        x = x.flatten(2).transpose(1, 2)
        x = self.patch_norm(x)

        self._ensure_pos_embed(Hp, Wp, x.device)
        x = x + self.pos_embed.unsqueeze(0)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([mask_tok, cls, x], dim=1)
        x = self.dropout(x)

        x = self.encoder(x)

        x = x[:, 1]
        x = self.out_norm(x)
        scale, shift = self.ada_ln(mask_id).chunk(2, dim=-1)
        x = (1 + scale) * x + shift
        return torch.cat([x, self.mask_embed_out(mask_id)], dim=-1)


class ColumnViTEmbedding(Encoder):
    """
    Column-wise Vision Transformer:
    - Patches span full image height, slide horizontally
    - Each patch is a full column (or width of kernel_width columns)
    - 1D positional encoding for horizontal position
    - Transformer encoder stack
    - Global mean pooling over column tokens -> [B, embed_dim]
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_width: int | None = 1,  # width of each column patch
        context_dims: list | None = None,
        target_n_patches: int | None = None,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        norm_eps: float = 1e-5,
        device: torch.device | None = None,
        n_masks: int = 1,
        mask_embed_dim: int = 32,
    ):
        super().__init__()
        # Will be created dynamically based on input height, or if provided context_dims
        self.proj = None
        self._height = None
        self.in_channels = in_channels
        self.patch_width = patch_width
        self.embed_dim = embed_dim
        self.mask_embed_dim = mask_embed_dim
        self.device = device
        if context_dims is not None:
            # TODO: this should be the only init option in the future
            assert target_n_patches is not None, (
                "Context_dims and n_patches must be provided."
            )
            # Determine patch width from target number of patches
            print(
                f"Determining patch width for context_dims={context_dims} and target_n_patches={target_n_patches}"
            )
            self.patch_width = get_patch_width(context_dims, target_n_patches)
            # Build projection layer now
            print(
                f"Height from context_dims: {context_dims[-2]}, patch_width: {self.patch_width}"
            )
            self._build_projection(context_dims[-2])

        # Input normalization (set by fit_norm)
        self.register_buffer("norm_mean", None, persistent=True)
        self.register_buffer("norm_std", None, persistent=True)
        self._norm_eps = 1e-6

        # Sequence-position mask token prepended to the transformer input
        self.mask_embed = nn.Embedding(n_masks + 1, embed_dim)
        nn.init.trunc_normal_(self.mask_embed.weight, std=0.1)

        # Learnable fill: one scalar per column patch along x, broadcast across patch pixels
        _n_fill = (
            (context_dims[-1] // self.patch_width) if context_dims is not None else 1
        )
        self.masked_pixel_fill = nn.Parameter(torch.zeros(_n_fill))

        # Concatenated mask conditioning appended to the pooled output
        self.mask_embed_out = nn.Embedding(n_masks + 1, mask_embed_dim)
        nn.init.trunc_normal_(self.mask_embed_out.weight, std=0.1)

        # AdaLN: modulate normalised backbone output by mask_id (scale + shift)
        # padding_idx=0 → clean obs (mask_id=0) is always identity, never updated.
        # mask_id=1+ rows are random-init (std=0.1) so the flow sees distinct
        # clean vs masked embeddings from epoch 1, breaking the zero-grad deadlock.
        self.ada_ln = nn.Embedding(n_masks + 1, 2 * embed_dim, padding_idx=0)
        nn.init.zeros_(self.ada_ln.weight)
        nn.init.trunc_normal_(self.ada_ln.weight[1:], std=0.1)

        self.patch_norm = nn.LayerNorm(embed_dim, eps=norm_eps)

        # Column patch embedding: kernel spans full height, width=patch_width

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,  # [B, L, D]
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.encoder = self.encoder.to(self.device)
        self.dropout = nn.Dropout(dropout)
        self.dropout = self.dropout.to(self.device)

        # CLS token for position-aware pooling
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Positional embedding buffer (lazy, depends on number of columns)
        self.register_buffer("pos_embed", None, persistent=False)

        # Final normalization of pooled token
        self.out_norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.output_dim = embed_dim + mask_embed_dim

    def _build_projection(self, height: int):
        """Build the projection layer with the correct kernel height."""
        self._height = height
        self.proj = nn.Conv2d(
            self.in_channels,
            self.embed_dim,
            kernel_size=(height, self.patch_width),
            stride=(1, self.patch_width),
            padding=(0, 0),
        )
        self.proj = self.proj.to(self.device)

    def _ensure_pos_embed(self, num_cols: int, device):
        """Ensure positional embeddings match the number of column tokens."""
        if (
            self.pos_embed is None
            or self.pos_embed.shape[0] != num_cols
            or self.pos_embed.device != device
        ):
            pe = _sincos_1d_pos_embed(self.embed_dim, num_cols, device=device)  # [L, D]
            self.pos_embed = pe

    def fit_norm(self, data: torch.Tensor, eps: float = 1e-6):
        """
        Fit per-channel mean/std. Accepts [N, C, H, W] or [N, H, W].
        """
        if data.dim() == 3:
            data = data.unsqueeze(1)
        data = data.to(torch.float32)
        mean = data.mean(dim=(0, 2, 3), keepdim=True)
        std = data.std(dim=(0, 2, 3), keepdim=True) + eps
        # Make sure both of these are finite
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError("Non-finite mean or std in fit_norm.")
        self.register_buffer("norm_mean", mean, persistent=True)
        self.register_buffer("norm_std", std, persistent=True)
        self._norm_eps = eps

    def forward(self, x) -> torch.Tensor:
        # Unpack mask_id if x is a (image, mask_id) tuple
        if isinstance(x, (tuple, list)):
            x, mask_id = x
        else:
            mask_id = None

        # x: [B, C, H, W] or [B, H, W]
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if self.norm_mean is not None and self.norm_std is not None:
            sentinel_mask = x.eq(-1.0)
            x = (x - self.norm_mean.to(x.dtype)) / (
                self.norm_std.to(x.dtype) + self._norm_eps
            )
            if self.masked_pixel_fill.numel() > 1:
                fill_1d = self.masked_pixel_fill.repeat_interleave(self.patch_width)
            else:
                fill_1d = self.masked_pixel_fill.expand(x.shape[-1])
            x = torch.where(sentinel_mask, fill_1d.view(1, 1, 1, -1).expand_as(x), x)

        B, C, H, W = x.shape

        # Build mask token: [B, 1, D]
        if mask_id is None:
            mask_id = torch.zeros(B, dtype=torch.long, device=x.device)
        elif not isinstance(mask_id, torch.Tensor):
            mask_id = torch.full((B,), mask_id, dtype=torch.long, device=x.device)
        mask_tok = self.mask_embed(mask_id.to(x.device)).unsqueeze(1)  # [B, 1, D]

        # Build projection layer on first forward pass
        if self.proj is None or self._height != H:
            self._build_projection(H)

        # Move parts to correct device
        self.proj = self.proj.to(x.device)
        self.encoder = self.encoder.to(x.device)
        self.out_norm = self.out_norm.to(x.device)

        # Pad width to multiple of patch_width if needed
        pad_w = (self.patch_width - (W % self.patch_width)) % self.patch_width
        if pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, 0))  # pad width only

        # Column patchify: [B, C, H, W] -> [B, D, 1, W']
        x = self.proj(x)  # [B, embed_dim, 1, num_cols]
        num_cols = x.shape[-1]

        # Reshape to [B, num_cols, D]
        x = x.squeeze(2).transpose(1, 2)  # [B, num_cols, D]
        x = self.patch_norm(x)

        # Add 1D positional encodings to column tokens only (not CLS or mask token)
        self._ensure_pos_embed(num_cols, x.device)
        pe = self.pos_embed.unsqueeze(0)  # [1, num_cols, D]
        x = x + pe

        # Prepend mask token then CLS token: [mask, cls, col_1, ..., col_N]
        cls = self.cls_token.expand(B, -1, -1)  # [B, 1, D]
        x = torch.cat([mask_tok, cls, x], dim=1)  # [B, 2+num_cols, D]

        x = self.dropout(x)

        # Transformer encoder
        x = self.encoder(x)  # [B, 2+num_cols, D]

        # Use CLS token output (position 1) as representation
        x = x[:, 1]  # [B, D]
        x = self.out_norm(x)
        scale, shift = self.ada_ln(mask_id).chunk(2, dim=-1)
        x = (1 + scale) * x + shift
        return torch.cat([x, self.mask_embed_out(mask_id)], dim=-1)


class ColumnViTEmbeddingClean(Encoder):
    """
    Column-wise Vision Transformer — no masking machinery.
    Identical inductive bias to ColumnViTEmbedding but with clean output_dim = embed_dim.
    For use in encoder comparison studies.
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_width: int | None = 1,
        context_dims: list | None = None,
        target_n_patches: int | None = None,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        norm_eps: float = 1e-5,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.proj = None
        self._height = None
        self.in_channels = in_channels
        self.patch_width = patch_width
        self.embed_dim = embed_dim
        self.device = device

        if context_dims is not None:
            assert target_n_patches is not None
            self.patch_width = get_patch_width(context_dims, target_n_patches)
            self._build_projection(context_dims[-2])

        self.register_buffer("norm_mean", None, persistent=True)
        self.register_buffer("norm_std", None, persistent=True)
        self._norm_eps = 1e-6

        self.patch_norm = nn.LayerNorm(embed_dim, eps=norm_eps)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.encoder = self.encoder.to(self.device)
        self.dropout = nn.Dropout(dropout)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.register_buffer("pos_embed", None, persistent=False)
        self.out_norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.output_dim = embed_dim

    def _build_projection(self, height: int):
        self._height = height
        self.proj = nn.Conv2d(
            self.in_channels,
            self.embed_dim,
            kernel_size=(height, self.patch_width),
            stride=(1, self.patch_width),
            padding=(0, 0),
        )
        self.proj = self.proj.to(self.device)

    def _ensure_pos_embed(self, num_cols: int, device):
        if self.pos_embed is None or self.pos_embed.shape[0] != num_cols:
            self.pos_embed = _sincos_1d_pos_embed(
                self.embed_dim, num_cols, device=device
            )

    def fit_norm(self, data: torch.Tensor, eps: float = 1e-6):
        if data.dim() == 3:
            data = data.unsqueeze(1)
        data = data.to(torch.float32)
        mean = data.mean(dim=(0, 2, 3), keepdim=True)
        std = data.std(dim=(0, 2, 3), keepdim=True) + eps
        self.register_buffer("norm_mean", mean, persistent=True)
        self.register_buffer("norm_std", std, persistent=True)

    def forward(self, x) -> torch.Tensor:
        if isinstance(x, (tuple, list)):
            x = x[0]  # drop mask_id if accidentally passed
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if self.norm_mean is not None:
            sentinel_mask = x.eq(-1.0)
            x = (x - self.norm_mean.to(x.dtype)) / (
                self.norm_std.to(x.dtype) + self._norm_eps
            )
            x = x.masked_fill(sentinel_mask, -10.0)

        B, C, H, W = x.shape
        if self.proj is None or self._height != H:
            self._build_projection(H)
        self.proj = self.proj.to(x.device)
        self.encoder = self.encoder.to(x.device)
        self.out_norm = self.out_norm.to(x.device)

        pad_w = (self.patch_width - (W % self.patch_width)) % self.patch_width
        if pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, 0))

        x = self.proj(x)  # (B, D, 1, num_cols)
        num_cols = x.shape[-1]
        x = x.squeeze(2).transpose(1, 2)  # (B, num_cols, D)
        x = self.patch_norm(x)

        self._ensure_pos_embed(num_cols, x.device)
        x = x + self.pos_embed.unsqueeze(0)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.dropout(x)
        x = self.encoder(x)
        x = x[:, 0]  # CLS output
        return self.out_norm(x)


class ColumnViTMLPEmbed(Encoder):
    """
    Column-wise ViT variant with a 2-hidden-layer MLP patch embedding.
    Replaces the single Conv2d projection with Linear(pp,pp)→GELU→Linear(pp,pp)→GELU→Linear(pp,embed_dim),
    where pp = height * patch_width * in_channels.
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_width: int | None = None,
        context_dims: list | None = None,
        target_n_patches: int | None = None,
        embed_dim: int = 128,
        embed_hidden_dim: int | None = None,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        embed_dropout: float = 0.0,
        out_dropout: float = 0.0,
        norm_eps: float = 1e-5,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.proj = None
        self._height = None
        self.in_channels = in_channels
        self.patch_width = patch_width
        self.embed_dim = embed_dim
        self.embed_hidden_dim = embed_hidden_dim
        self.embed_dropout = embed_dropout
        self.device = device

        if context_dims is not None:
            assert target_n_patches is not None
            self.patch_width = get_patch_width(context_dims, target_n_patches)
            self._build_projection(context_dims[-2])

        self.register_buffer("norm_mean", None, persistent=True)
        self.register_buffer("norm_std", None, persistent=True)
        self._norm_eps = 1e-6

        self.patch_norm = nn.LayerNorm(embed_dim, eps=norm_eps)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.encoder = self.encoder.to(self.device)
        self.dropout = nn.Dropout(dropout)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.register_buffer("pos_embed", None, persistent=False)
        self.out_dropout = nn.Dropout(out_dropout) if out_dropout > 0 else nn.Identity()
        self.out_norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.output_dim = embed_dim

    def _build_projection(self, height: int):
        self._height = height
        patch_pixels = height * self.patch_width * self.in_channels
        hidden = (
            self.embed_hidden_dim if self.embed_hidden_dim is not None else patch_pixels
        )
        layers = [nn.Linear(patch_pixels, hidden), nn.GELU()]
        if self.embed_dropout > 0:
            layers.append(nn.Dropout(self.embed_dropout))
        layers.extend([nn.Linear(hidden, hidden), nn.GELU()])
        if self.embed_dropout > 0:
            layers.append(nn.Dropout(self.embed_dropout))
        layers.append(nn.Linear(hidden, self.embed_dim))
        self.proj = nn.Sequential(*layers)
        self.proj = self.proj.to(self.device)

    def _ensure_pos_embed(self, num_cols: int, device):
        if self.pos_embed is None or self.pos_embed.shape[0] != num_cols:
            self.pos_embed = _sincos_1d_pos_embed(
                self.embed_dim, num_cols, device=device
            )

    def fit_norm(self, data: torch.Tensor, eps: float = 1e-6):
        if data.dim() == 3:
            data = data.unsqueeze(1)
        data = data.to(torch.float32)
        mean = data.mean(dim=(0, 2, 3), keepdim=True)
        std = data.std(dim=(0, 2, 3), keepdim=True) + eps
        self.register_buffer("norm_mean", mean, persistent=True)
        self.register_buffer("norm_std", std, persistent=True)

    def forward(self, x) -> torch.Tensor:
        if isinstance(x, (tuple, list)):
            x = x[0]
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if self.norm_mean is not None:
            sentinel_mask = x.eq(-1.0)
            x = (x - self.norm_mean.to(x.dtype)) / (
                self.norm_std.to(x.dtype) + self._norm_eps
            )
            x = x.masked_fill(sentinel_mask, -10.0)

        B, C, H, W = x.shape
        if self.proj is None or self._height != H:
            self._build_projection(H)
        self.proj = self.proj.to(x.device)
        self.encoder = self.encoder.to(x.device)
        self.out_norm = self.out_norm.to(x.device)

        pad_w = (self.patch_width - (W % self.patch_width)) % self.patch_width
        if pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, 0))

        # MLP patch embedding: unfold along width into column patches, flatten pixels
        # x: [B, C, H, W'] -> [B, num_cols, C*H*patch_width]
        num_cols = x.shape[-1] // self.patch_width
        # Reshape to [B, C, H, num_cols, patch_width] then permute to [B, num_cols, C, H, patch_width]
        x = x.view(B, C, H, num_cols, self.patch_width)
        x = x.permute(0, 3, 1, 2, 4).contiguous()  # [B, num_cols, C, H, pw]
        x = x.view(B, num_cols, C * H * self.patch_width)
        x = self.proj(x)  # [B, num_cols, embed_dim]
        x = self.patch_norm(x)

        self._ensure_pos_embed(num_cols, x.device)
        x = x + self.pos_embed.unsqueeze(0)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.dropout(x)
        x = self.encoder(x)
        x = x[:, 0]  # CLS output
        x = self.out_dropout(x)
        return self.out_norm(x)


class RowViTEmbeddingClean(Encoder):
    """
    Row-wise Vision Transformer — no masking machinery.
    Identical inductive bias to RowViTEmbedding but with clean output_dim = embed_dim.
    For use in encoder comparison studies.
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_height: int | None = 1,
        context_dims: list | None = None,
        target_n_patches: int | None = None,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        norm_eps: float = 1e-5,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.proj = None
        self._width = None
        self.in_channels = in_channels
        self.patch_height = patch_height
        self.embed_dim = embed_dim
        self.device = device

        if context_dims is not None:
            assert target_n_patches is not None
            self.patch_height = get_patch_height(context_dims, target_n_patches)
            self._build_projection(context_dims[-1])

        self.register_buffer("norm_mean", None, persistent=True)
        self.register_buffer("norm_std", None, persistent=True)
        self._norm_eps = 1e-6

        self.patch_norm = nn.LayerNorm(embed_dim, eps=norm_eps)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.encoder = self.encoder.to(self.device)
        self.dropout = nn.Dropout(dropout)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.register_buffer("pos_embed", None, persistent=False)
        self.out_norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.output_dim = embed_dim

    def _build_projection(self, width: int):
        self._width = width
        self.proj = nn.Conv2d(
            self.in_channels,
            self.embed_dim,
            kernel_size=(self.patch_height, width),
            stride=(self.patch_height, 1),
            padding=(0, 0),
        )
        self.proj = self.proj.to(self.device)

    def _ensure_pos_embed(self, num_rows: int, device):
        if self.pos_embed is None or self.pos_embed.shape[0] != num_rows:
            self.pos_embed = _sincos_1d_pos_embed(
                self.embed_dim, num_rows, device=device
            )

    def fit_norm(self, data: torch.Tensor, eps: float = 1e-6):
        if data.dim() == 3:
            data = data.unsqueeze(1)
        data = data.to(torch.float32)
        mean = data.mean(dim=(0, 2, 3), keepdim=True)
        std = data.std(dim=(0, 2, 3), keepdim=True) + eps
        self.register_buffer("norm_mean", mean, persistent=True)
        self.register_buffer("norm_std", std, persistent=True)

    def forward(self, x) -> torch.Tensor:
        if isinstance(x, (tuple, list)):
            x = x[0]
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if self.norm_mean is not None:
            sentinel_mask = x.eq(-1.0)
            x = (x - self.norm_mean.to(x.dtype)) / (
                self.norm_std.to(x.dtype) + self._norm_eps
            )
            x = x.masked_fill(sentinel_mask, -10.0)

        B, C, H, W = x.shape
        if self.proj is None or self._width != W:
            self._build_projection(W)
        self.proj = self.proj.to(x.device)
        self.encoder = self.encoder.to(x.device)
        self.out_norm = self.out_norm.to(x.device)

        pad_h = (self.patch_height - (H % self.patch_height)) % self.patch_height
        if pad_h > 0:
            x = F.pad(x, (0, 0, 0, pad_h))

        x = self.proj(x)  # (B, D, num_rows, 1)
        num_rows = x.shape[2]
        x = x.squeeze(3).transpose(1, 2)  # (B, num_rows, D)
        x = self.patch_norm(x)

        self._ensure_pos_embed(num_rows, x.device)
        x = x + self.pos_embed.unsqueeze(0)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.dropout(x)
        x = self.encoder(x)
        x = x[:, 0]
        return self.out_norm(x)


class ColumnMLPEmbedding(Encoder):
    """
    Column tokenizer + flatten + MLP.
    Uses the same large-kernel Conv2d projection as ColumnViTEmbedding
    but replaces the Transformer with a 2-layer MLP. No masking machinery.
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_width: int | None = None,
        context_dims: list | None = None,
        target_n_patches: int | None = None,
        hidden_dim: int = 256,
        output_dim: int = 128,
        embed_dim: int = 128,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.proj = None
        self._height = None
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        if context_dims is not None and target_n_patches is not None:
            self.patch_width = get_patch_width(context_dims, target_n_patches)
            self._build_projection(context_dims[-2])
            num_cols = context_dims[-1] // self.patch_width
            flat_dim = embed_dim * num_cols
            self.mlp = nn.Sequential(
                nn.Linear(flat_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim),
                nn.ReLU(),
            )
        elif patch_width is not None:
            self.patch_width = patch_width
            self.mlp = None  # built lazily on first forward
        else:
            raise ValueError(
                "Provide either (context_dims + target_n_patches) or patch_width"
            )

        self.register_buffer("norm_mean", None, persistent=True)
        self.register_buffer("norm_std", None, persistent=True)
        self._norm_eps = 1e-6
        self._hidden_dim = hidden_dim
        self._output_dim = output_dim
        self.output_dim = output_dim
        self.patch_norm = nn.LayerNorm(embed_dim, eps=norm_eps)

    def _build_projection(self, height: int):
        self._height = height
        self.proj = nn.Conv2d(
            self.in_channels,
            self.embed_dim,
            kernel_size=(height, self.patch_width),
            stride=(1, self.patch_width),
            padding=(0, 0),
        )

    def fit_norm(self, data: torch.Tensor, eps: float = 1e-6):
        if data.dim() == 3:
            data = data.unsqueeze(1)
        data = data.to(torch.float32)
        mean = data.mean(dim=(0, 2, 3), keepdim=True)
        std = data.std(dim=(0, 2, 3), keepdim=True) + eps
        self.register_buffer("norm_mean", mean, persistent=True)
        self.register_buffer("norm_std", std, persistent=True)

    def forward(self, x) -> torch.Tensor:
        if isinstance(x, (tuple, list)):
            x = x[0]
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if self.norm_mean is not None:
            sentinel_mask = x.eq(-1.0)
            x = (x - self.norm_mean.to(x.dtype)) / (
                self.norm_std.to(x.dtype) + self._norm_eps
            )
            x = x.masked_fill(sentinel_mask, -10.0)

        B, C, H, W = x.shape
        if self.proj is None or self._height != H:
            self._build_projection(H)
        self.proj = self.proj.to(x.device)

        pad_w = (self.patch_width - (W % self.patch_width)) % self.patch_width
        if pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, 0))

        x = self.proj(x)  # (B, embed_dim, 1, num_cols)
        x = x.squeeze(2).transpose(1, 2)  # (B, num_cols, embed_dim)
        x = self.patch_norm(x)
        x = x.reshape(B, -1)  # (B, num_cols * embed_dim)

        if self.mlp is None:
            flat_dim = x.shape[1]
            self.mlp = nn.Sequential(
                nn.Linear(flat_dim, self._hidden_dim),
                nn.ReLU(),
                nn.Linear(self._hidden_dim, self._output_dim),
                nn.ReLU(),
            ).to(x.device)

        return self.mlp(x)


class RowViTEmbedding(Encoder):
    """
    Row-wise Vision Transformer:
    - Patches span full image width, slide vertically
    - Each patch is patch_height rows of the full image width
    - 1D positional encoding for vertical position
    - Transformer encoder stack
    - CLS token output -> [B, embed_dim]
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_height: int | None = 1,
        context_dims: list | None = None,
        target_n_patches: int | None = None,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        norm_eps: float = 1e-5,
        device: torch.device | None = None,
        n_masks: int = 1,
        mask_embed_dim: int = 32,
    ):
        super().__init__()
        self.proj = None
        self._width = None
        self.in_channels = in_channels
        self.patch_height = patch_height
        self.embed_dim = embed_dim
        self.mask_embed_dim = mask_embed_dim
        self.device = device

        if context_dims is not None:
            assert target_n_patches is not None, (
                "context_dims and target_n_patches must both be provided."
            )
            print(
                f"Determining patch height for context_dims={context_dims} and target_n_patches={target_n_patches}"
            )
            self.patch_height = get_patch_height(context_dims, target_n_patches)
            print(
                f"Width from context_dims: {context_dims[-1]}, patch_height: {self.patch_height}"
            )
            self._build_projection(context_dims[-1])

        # Input normalization (set by fit_norm)
        self.register_buffer("norm_mean", None, persistent=True)
        self.register_buffer("norm_std", None, persistent=True)
        self._norm_eps = 1e-6

        # Sequence-position mask token prepended to the transformer input
        self.mask_embed = nn.Embedding(n_masks + 1, embed_dim)
        nn.init.trunc_normal_(self.mask_embed.weight, std=0.1)

        # Learnable fill value replacing sentinel pixels before conv projection
        self.masked_pixel_fill = nn.Parameter(torch.zeros(1))

        # Concatenated mask conditioning appended to the pooled output
        self.mask_embed_out = nn.Embedding(n_masks + 1, mask_embed_dim)
        nn.init.trunc_normal_(self.mask_embed_out.weight, std=0.1)

        # AdaLN: modulate normalised backbone output by mask_id (scale + shift)
        # padding_idx=0 → clean obs (mask_id=0) is always identity, never updated.
        # mask_id=1+ rows are random-init (std=0.1) so the flow sees distinct
        # clean vs masked embeddings from epoch 1, breaking the zero-grad deadlock.
        self.ada_ln = nn.Embedding(n_masks + 1, 2 * embed_dim, padding_idx=0)
        nn.init.zeros_(self.ada_ln.weight)
        nn.init.trunc_normal_(self.ada_ln.weight[1:], std=0.1)

        self.patch_norm = nn.LayerNorm(embed_dim, eps=norm_eps)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.encoder = self.encoder.to(self.device)
        self.dropout = nn.Dropout(dropout)
        self.dropout = self.dropout.to(self.device)

        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Positional embedding buffer (lazy, depends on number of rows)
        self.register_buffer("pos_embed", None, persistent=False)

        # Final normalization of pooled token
        self.out_norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.output_dim = embed_dim + mask_embed_dim

    def _build_projection(self, width: int):
        """Build the projection layer with the correct kernel width."""
        self._width = width
        self.proj = nn.Conv2d(
            self.in_channels,
            self.embed_dim,
            kernel_size=(self.patch_height, width),
            stride=(self.patch_height, 1),
            padding=(0, 0),
        )
        self.proj = self.proj.to(self.device)

    def _ensure_pos_embed(self, num_rows: int, device):
        """Ensure positional embeddings match the number of row tokens."""
        if (
            self.pos_embed is None
            or self.pos_embed.shape[0] != num_rows
            or self.pos_embed.device != device
        ):
            pe = _sincos_1d_pos_embed(self.embed_dim, num_rows, device=device)
            self.pos_embed = pe

    def fit_norm(self, data: torch.Tensor, eps: float = 1e-6):
        """
        Fit per-channel mean/std. Accepts [N, C, H, W] or [N, H, W].
        """
        if data.dim() == 3:
            data = data.unsqueeze(1)
        data = data.to(torch.float32)
        mean = data.mean(dim=(0, 2, 3), keepdim=True)
        std = data.std(dim=(0, 2, 3), keepdim=True) + eps
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError("Non-finite mean or std in fit_norm.")
        self.register_buffer("norm_mean", mean, persistent=True)
        self.register_buffer("norm_std", std, persistent=True)
        self._norm_eps = eps

    def forward(self, x) -> torch.Tensor:
        # Unpack mask_id if x is a (image, mask_id) tuple
        if isinstance(x, (tuple, list)):
            x, mask_id = x
        else:
            mask_id = None

        # x: [B, C, H, W] or [B, H, W]
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if self.norm_mean is not None and self.norm_std is not None:
            sentinel_mask = x.eq(-1.0)
            x = (x - self.norm_mean.to(x.dtype)) / (
                self.norm_std.to(x.dtype) + self._norm_eps
            )
            x = torch.where(sentinel_mask, self.masked_pixel_fill.expand_as(x), x)

        B, C, H, W = x.shape

        # Build mask token: [B, 1, D]
        if mask_id is None:
            mask_id = torch.zeros(B, dtype=torch.long, device=x.device)
        elif not isinstance(mask_id, torch.Tensor):
            mask_id = torch.full((B,), mask_id, dtype=torch.long, device=x.device)
        mask_tok = self.mask_embed(mask_id.to(x.device)).unsqueeze(1)  # [B, 1, D]

        # Build projection layer on first forward pass or if width changes
        if self.proj is None or self._width != W:
            self._build_projection(W)

        # Move parts to correct device
        self.proj = self.proj.to(x.device)
        self.encoder = self.encoder.to(x.device)
        self.out_norm = self.out_norm.to(x.device)

        # Pad height to multiple of patch_height if needed
        pad_h = (self.patch_height - (H % self.patch_height)) % self.patch_height
        if pad_h > 0:
            x = F.pad(x, (0, 0, 0, pad_h))  # pad height only

        # Row patchify: [B, C, H, W] -> [B, embed_dim, num_rows, 1]
        x = self.proj(x)
        num_rows = x.shape[2]

        # Reshape to [B, num_rows, D]
        x = x.squeeze(3).transpose(1, 2)  # [B, num_rows, D]
        x = self.patch_norm(x)

        # Add 1D positional encodings to row tokens only (not CLS or mask token)
        self._ensure_pos_embed(num_rows, x.device)
        pe = self.pos_embed.unsqueeze(0)  # [1, num_rows, D]
        x = x + pe

        # Prepend mask token then CLS token: [mask, cls, row_1, ..., row_N]
        cls = self.cls_token.expand(B, -1, -1)  # [B, 1, D]
        x = torch.cat([mask_tok, cls, x], dim=1)  # [B, 2+num_rows, D]

        x = self.dropout(x)

        # Transformer encoder
        x = self.encoder(x)  # [B, 2+num_rows, D]

        # Use CLS token output (position 1) as representation
        x = x[:, 1]  # [B, D]
        x = self.out_norm(x)
        scale, shift = self.ada_ln(mask_id).chunk(2, dim=-1)
        x = (1 + scale) * x + shift
        return torch.cat([x, self.mask_embed_out(mask_id)], dim=-1)
