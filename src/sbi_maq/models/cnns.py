import torch
import torch.nn as nn
from sbi_maq.models.base import Encoder
from sbi_maq.models.vit import _sincos_1d_pos_embed


class BasicMobileNet(Encoder):
    def __init__(
        self,
        in_channels=1,
        channels=[32, 64, 128],
        kernel_sizes=[3, 3, 3],
        strides=[2, 2, 2],
        activ=nn.SiLU,
        use_batchnorm=True,
        depthwise=True,
        global_pool=True,
        dropout: float = 0.0,
        context_dims=None,
    ):
        """
        A configurable CNN encoder for image-like inputs.
        This does not have the features of later versions of MobileNet.

        Args:
            in_channels (int): Number of input channels.
            channels (list[int]): Output channels per stage.
            kernel_sizes (list[int]): Kernel size per stage.
            strides (list[int]): Stride per stage.
            activ (nn.Module): Activation function class.
            use_batchnorm (bool): Whether to use batch normalization.
            depthwise (bool): Whether to use depthwise separable convolutions.
            global_pool (bool): Whether to apply global average pooling + flatten.
        """
        super().__init__()
        # Initialize parameters
        self.in_channels = in_channels
        # Build the convolutional layers
        layers = []
        prev_c = in_channels

        for i, out_c in enumerate(channels):
            k = kernel_sizes[i]
            s = strides[i]
            act = activ()

            if depthwise:
                # Depthwise separable conv block
                layers += [
                    nn.Conv2d(
                        prev_c,
                        prev_c,
                        kernel_size=k,
                        stride=s,
                        padding=k // 2,
                        groups=prev_c,
                    ),
                    nn.Conv2d(prev_c, out_c, kernel_size=1),
                ]
            else:
                layers += [
                    nn.Conv2d(prev_c, out_c, kernel_size=k, stride=s, padding=k // 2)
                ]

            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(act)
            # advance channel count for next stage
            prev_c = out_c

        if global_pool:
            layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))

        self.encoder = nn.Sequential(*layers)
        self.output_dim = out_c  # final number of channels

    def fit_norm(self, data):
        """Normalize the images. Accepts (N, C, H, W) or (N, H, W)."""
        if data.dim() == 3:
            data = data.unsqueeze(1)
        self.mean = data.mean(dim=(0, 2, 3), keepdim=True)
        self.std = data.std(dim=(0, 2, 3), keepdim=True) + 1e-8

    def forward(self, x):
        # Expect x as [B, C, H, W]. If single-channel [B, H, W], expand.
        if x.dim() == 3:
            x = x.unsqueeze(1)
        # Apply normalization if mean and std are set
        if self.mean is not None and self.std is not None:
            sentinel_mask = x.eq(-1.0)
            x = (x - self.mean) / self.std
            x = x.masked_fill(sentinel_mask, -10.0)
        return self.encoder(x)


def _conv_out_size(d: int, kernel: int, stride: int, padding: int) -> int:
    return (d + 2 * padding - kernel) // stride + 1


def _backbone_spatial_dims(h: int, w: int, kernel_sizes, strides) -> tuple[int, int]:
    for k, s in zip(kernel_sizes, strides):
        p = k // 2
        h = _conv_out_size(h, k, s, p)
        w = _conv_out_size(w, k, s, p)
    return h, w


def _build_mobilenet_backbone(
    in_channels, channels, kernel_sizes, strides, activ, use_batchnorm, depthwise
):
    """Build depthwise-separable CNN layers (no global pool)."""
    layers = []
    prev_c = in_channels
    for i, out_c in enumerate(channels):
        k = kernel_sizes[i]
        s = strides[i]
        if depthwise:
            layers += [
                nn.Conv2d(
                    prev_c,
                    prev_c,
                    kernel_size=k,
                    stride=s,
                    padding=k // 2,
                    groups=prev_c,
                ),
                nn.Conv2d(prev_c, out_c, kernel_size=1),
            ]
        else:
            layers += [
                nn.Conv2d(prev_c, out_c, kernel_size=k, stride=s, padding=k // 2)
            ]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_c))
        layers.append(activ())
        prev_c = out_c
    return nn.Sequential(*layers), out_c


class MobileNetEncoder(Encoder):
    """
    Depthwise-separable CNN backbone with configurable spatial aggregation and head.
    No masking machinery — designed for clean architectural comparison.

    aggregation:
      "col"  — pool height to 1, keep width → column tokens (B, W', C)
      "row"  — pool width to 1, keep height → row tokens (B, H', C)
      "flat" — flatten all spatial dims → (B, C * H' * W')

    head:
      "mlp"         — flatten tokens → Linear → ReLU, output_dim parameter controls size
      "transformer" — CLS + tokens → TransformerEncoder → CLS output, embed_dim controls size
    """

    def __init__(
        self,
        in_channels: int = 1,
        channels: list = None,
        kernel_sizes: list = None,
        strides: list = None,
        activ=nn.SiLU,
        use_batchnorm: bool = True,
        depthwise: bool = True,
        aggregation: str = "col",
        head: str = "transformer",
        output_dim: int = 128,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        norm_eps: float = 1e-5,
        context_dims=None,
    ):
        super().__init__()
        if channels is None:
            channels = [32, 64, 128]
        if kernel_sizes is None:
            kernel_sizes = [3, 3, 3]
        if strides is None:
            strides = [2, 2, 2]

        self.aggregation = aggregation
        self.head_type = head
        self.embed_dim = embed_dim

        self.backbone, backbone_channels = _build_mobilenet_backbone(
            in_channels,
            channels,
            kernel_sizes,
            strides,
            activ,
            use_batchnorm,
            depthwise,
        )

        if aggregation == "col":
            self.pool = nn.AdaptiveAvgPool2d((1, None))
        elif aggregation == "row":
            self.pool = nn.AdaptiveAvgPool2d((None, 1))
        else:
            self.pool = None

        if head == "transformer":
            self.token_proj = (
                nn.Linear(backbone_channels, embed_dim)
                if backbone_channels != embed_dim
                else nn.Identity()
            )
            self.patch_norm = nn.LayerNorm(embed_dim, eps=norm_eps)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio),
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
            self.out_norm = nn.LayerNorm(embed_dim, eps=norm_eps)
            self.dropout = nn.Dropout(dropout)
            self.register_buffer("pos_embed", None, persistent=False)
            self.output_dim = embed_dim
        else:
            # MLP head — need flat_dim; compute from context_dims or defer
            if context_dims is not None:
                h, w = context_dims[-2], context_dims[-1]
                h_out, w_out = _backbone_spatial_dims(h, w, kernel_sizes, strides)
                if aggregation == "col":
                    flat_dim = backbone_channels * w_out
                elif aggregation == "row":
                    flat_dim = backbone_channels * h_out
                else:
                    flat_dim = backbone_channels * h_out * w_out
                self.mlp_head = nn.Sequential(
                    nn.Linear(flat_dim, output_dim),
                    nn.ReLU(),
                )
            else:
                self.mlp_head = None
                self._output_dim_target = output_dim
            self.output_dim = output_dim

    def _ensure_pos_embed(self, n_tokens: int, device):
        if self.pos_embed is None or self.pos_embed.shape[0] != n_tokens:
            self.pos_embed = _sincos_1d_pos_embed(
                self.embed_dim, n_tokens, device=device
            )

    def _build_mlp_head_lazy(self, flat_dim: int, device):
        """Build MLP head on first forward when context_dims was not provided."""
        self.mlp_head = nn.Sequential(
            nn.Linear(flat_dim, self._output_dim_target),
            nn.ReLU(),
        ).to(device)

    def fit_norm(self, data):
        if data.dim() == 3:
            data = data.unsqueeze(1)
        self.mean = data.mean(dim=(0, 2, 3), keepdim=True)
        self.std = data.std(dim=(0, 2, 3), keepdim=True) + 1e-8

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if self.mean is not None:
            sentinel_mask = x.eq(-1.0)
            x = (x - self.mean) / self.std
            x = x.masked_fill(sentinel_mask, -10.0)

        x = self.backbone(x)  # (B, C, H', W')

        if self.aggregation == "col":
            x = self.pool(x).squeeze(2)  # (B, C, W')
            x = x.permute(0, 2, 1)  # (B, W', C)
        elif self.aggregation == "row":
            x = self.pool(x).squeeze(3)  # (B, C, H')
            x = x.permute(0, 2, 1)  # (B, H', C)
        # "flat" stays as (B, C, H', W')

        if self.head_type == "transformer":
            # x is (B, N, C) from col/row aggregation
            x = self.token_proj(x)  # (B, N, embed_dim)
            x = self.patch_norm(x)
            self._ensure_pos_embed(x.shape[1], x.device)
            x = x + self.pos_embed.unsqueeze(0)
            cls = self.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat([cls, x], dim=1)
            x = self.dropout(x)
            x = self.transformer(x)
            x = x[:, 0]  # CLS output
            return self.out_norm(x)
        else:
            x = x.reshape(x.shape[0], -1)  # flatten tokens or spatial dims
            if self.mlp_head is None:
                self._build_mlp_head_lazy(x.shape[1], x.device)
            return self.mlp_head(x)


class DepthwiseSepConv2d(nn.Module):
    """Single depthwise-separable conv block: depthwise → pointwise → BN → activation."""

    def __init__(self, in_ch, out_ch, kernel_size, stride=(1, 1), use_bn=True):
        super().__init__()
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        self.dw = nn.Conv2d(
            in_ch, in_ch, kernel_size, stride=stride, padding=padding, groups=in_ch
        )
        self.pw = nn.Conv2d(in_ch, out_ch, 1)
        self.bn = nn.BatchNorm2d(out_ch) if use_bn else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class AggressiveStrideCNN(Encoder):
    """Depthwise-separable CNN with aggressive asymmetric strides for RIXS spectra.

    Designed for inputs where height (energy-loss) >> width (omega), using large
    vertical strides to quickly collapse the eloss dimension while preserving
    omega resolution. Flattens the final spatial feature map (no pooling) so
    position information is preserved.

    Default strides: (4,2), (4,2), (2,2) map (151, 40) → (5, 5).
    """

    def __init__(
        self,
        in_channels: int = 1,
        channels: list = None,
        kernel_sizes: list = None,
        strides: list = None,
        use_batchnorm: bool = True,
        output_dim: int = 128,
        dropout: float = 0.1,
        context_dims: list = None,
    ):
        super().__init__()
        if channels is None:
            channels = [32, 64, 64]
        if kernel_sizes is None:
            kernel_sizes = [5, 3, 3]
        if strides is None:
            strides = [(4, 2), (4, 2), (2, 2)]

        # Build backbone
        layers = []
        in_ch = in_channels
        for ch, ks, s in zip(channels, kernel_sizes, strides):
            layers.append(
                DepthwiseSepConv2d(in_ch, ch, ks, stride=s, use_bn=use_batchnorm)
            )
            in_ch = ch
        self.backbone = nn.Sequential(*layers)

        # Compute flattened spatial dim
        if context_dims is not None:
            h, w = context_dims[-2], context_dims[-1]
        else:
            h, w = 151, 40
        for ks, s in zip(kernel_sizes, strides):
            ks_h = ks if isinstance(ks, int) else ks[0]
            ks_w = ks if isinstance(ks, int) else ks[1]
            s_h = s if isinstance(s, int) else s[0]
            s_w = s if isinstance(s, int) else s[1]
            h = (h + 2 * (ks_h // 2) - ks_h) // s_h + 1
            w = (w + 2 * (ks_w // 2) - ks_w) // s_w + 1
        flat_dim = channels[-1] * h * w

        self.head = nn.Sequential(
            nn.Linear(flat_dim, output_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.output_dim = output_dim

    def fit_norm(self, data):
        if data.dim() == 3:
            data = data.unsqueeze(1)
        self.mean = data.mean(dim=(0, 2, 3), keepdim=True)
        self.std = data.std(dim=(0, 2, 3), keepdim=True) + 1e-8

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if self.mean is not None and self.std is not None:
            sentinel_mask = x.eq(-1.0)
            x = (x - self.mean) / self.std
            x = x.masked_fill(sentinel_mask, -10.0)
        features = self.backbone(x)
        flat = features.flatten(1)
        return self.head(flat)


class ColumnWiseCNN(Encoder):
    def __init__(
        self,
        in_channels=1,
        channels=[32, 64, 128],
        kernel_width=3,  # kernel size in the width direction
        stride_width=2,  # stride in the width direction
        activ=nn.SiLU,
        use_batchnorm=True,
        global_pool=True,
        context_dims=None,
    ):
        """
        CNN that uses kernels spanning full image height with no stride vertically.
        Kernels are [H, kernel_width], stride is [1, stride_width].

        Args:
            in_channels (int): Number of input channels.
            channels (list[int]): Output channels per stage.
            kernel_width (int): Kernel size in width direction.
            stride_width (int): Stride in width direction.
            activ (nn.Module): Activation function class.
            use_batchnorm (bool): Whether to use batch normalization.
            global_pool (bool): Whether to apply global average pooling + flatten.
        """
        super().__init__()
        self.in_channels = in_channels
        self.mean = None
        self.std = None

        # Build the convolutional layers
        # First layer must determine kernel height dynamically
        self.register_buffer("requires_height", torch.tensor(1))
        self.kernel_height = None
        self.kernel_width = kernel_width
        self.stride_width = stride_width

        layers = []
        prev_c = in_channels

        for i, out_c in enumerate(channels):
            # Create conv layer (will be replaced after first forward if i==0)
            if i == 0:
                # Placeholder - will be rebuilt with correct height
                self.first_conv_params = {
                    "in_c": prev_c,
                    "out_c": out_c,
                    "use_bn": use_batchnorm,
                    "activ": activ(),
                }
                prev_c = out_c
            else:
                # After first layer, height is 1
                layers.append(
                    nn.Conv2d(
                        prev_c,
                        out_c,
                        kernel_size=(1, kernel_width),
                        stride=(1, stride_width),
                        padding=(0, kernel_width // 2),
                    )
                )
                if use_batchnorm:
                    layers.append(nn.BatchNorm2d(out_c))
                layers.append(activ())
                prev_c = out_c

        if global_pool:
            layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()]

        self.encoder = nn.Sequential(*layers) if layers else nn.Identity()
        self.output_dim = out_c

    def _build_first_layer(self, height):
        """Build the first conv layer with the correct kernel height."""
        p = self.first_conv_params
        first_layer = nn.Sequential(
            nn.Conv2d(
                p["in_c"],
                p["out_c"],
                kernel_size=(height, self.kernel_width),
                stride=(1, self.stride_width),
                padding=(0, self.kernel_width // 2),
            )
        )
        if p["use_bn"]:
            first_layer.append(nn.BatchNorm2d(p["out_c"]))
        first_layer.append(p["activ"])

        # Combine first layer with rest
        if len(self.encoder) > 0:
            self.encoder = nn.Sequential(first_layer, self.encoder)
        else:
            self.encoder = first_layer
        # TODO: should be
        self.requires_height = torch.tensor(0)

    def fit_norm(self, data):
        """Normalize the images. Assumes data is in (N, C, H, W) format."""
        if data.dim() == 3:
            data = data.unsqueeze(1)
        self.mean = data.mean(dim=(0, 2, 3), keepdim=True)
        self.std = data.std(dim=(0, 2, 3), keepdim=True) + 1e-8

    def forward(self, x):
        # Expect x as [B, C, H, W]. If single-channel [B, H, W], expand.
        if x.dim() == 3:
            x = x.unsqueeze(1)

        # Build first layer if needed
        if self.requires_height:
            height = x.shape[2]
            self._build_first_layer(height)

        # Apply normalization if mean and std are set
        if self.mean is not None and self.std is not None:
            sentinel_mask = x.eq(-1.0)
            x = (x - self.mean) / self.std
            x = x.masked_fill(sentinel_mask, -10.0)

        return self.encoder(x)
