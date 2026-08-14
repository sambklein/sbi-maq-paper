import shutil
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

from sbi_maq.utils.torch_utils import enable_mc_dropout

log = logging.getLogger(__name__)


class EMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].lerp_(v, 1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self):
        return self.shadow

    def load_into(self, model: nn.Module):
        model.load_state_dict(self.shadow)


class VelocityNetwork(nn.Module):
    """MLP velocity field for conditional flow matching.

    Input: [θ_t (D), t (1), context (C), sigma (1)] → velocity (D).
    """

    def __init__(
        self,
        param_dim: int,
        context_dim: int,
        hidden_dim: int = 256,
        n_layers: int = 4,
        has_sigma: bool = False,
    ):
        super().__init__()
        self.param_dim = param_dim
        self.has_sigma = has_sigma
        inp = param_dim + 1 + context_dim + (1 if has_sigma else 0)
        layers: list[nn.Module] = [nn.Linear(inp, hidden_dim), nn.SiLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        layers.append(nn.Linear(hidden_dim, param_dim))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        theta_t: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
        sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts = [theta_t, t.unsqueeze(-1), context]
        if self.has_sigma:
            parts.append(sigma.unsqueeze(-1) if sigma.dim() == 1 else sigma)
        x = torch.cat(parts, dim=-1)
        return self.net(x)


class FlowMatchingPosterior(nn.Module):
    """Encoder + velocity network with prior bounds registered as buffers.

    The encoder and velocity network are trained jointly. Normalization bounds
    are part of the model so a single checkpoint is self-contained.
    """

    def __init__(
        self,
        encoder: nn.Module,
        velocity_net: VelocityNetwork,
        lo: torch.Tensor,
        hi: torch.Tensor,
        sigma_lo: float | None = None,
        sigma_hi: float | None = None,
    ):
        super().__init__()
        self.encoder = encoder
        self.velocity_net = velocity_net
        self.register_buffer("lo", lo.float())
        self.register_buffer("hi", hi.float())
        if sigma_lo is not None and sigma_hi is not None:
            self.register_buffer("sigma_lo", torch.tensor(sigma_lo).float())
            self.register_buffer("sigma_hi", torch.tensor(sigma_hi).float())
        else:
            self.sigma_lo = None
            self.sigma_hi = None

    @property
    def param_dim(self) -> int:
        return self.velocity_net.param_dim

    @property
    def has_sigma(self) -> bool:
        return self.sigma_lo is not None

    def normalize(self, theta: torch.Tensor) -> torch.Tensor:
        return 2.0 * (theta - self.lo) / (self.hi - self.lo) - 1.0

    def unnormalize(self, theta_norm: torch.Tensor) -> torch.Tensor:
        return (theta_norm + 1.0) / 2.0 * (self.hi - self.lo) + self.lo

    def normalize_sigma(self, sigma: torch.Tensor) -> torch.Tensor:
        return 2.0 * (sigma - self.sigma_lo) / (self.sigma_hi - self.sigma_lo) - 1.0

    def sample_sigma(self, n: int, device: torch.device) -> torch.Tensor:
        return (
            torch.rand(n, device=device) * (self.sigma_hi - self.sigma_lo)
            + self.sigma_lo
        )


def train_flow_matching(
    model: FlowMatchingPosterior,
    images: torch.Tensor,
    theta: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
    lr: float = 1e-3,
    max_epochs: int = 100,
    stop_after_epochs: int = 20,
    validation_fraction: float = 0.1,
    work_dir: Path = Path("measurements"),
    frac_warmup: float = 0.05,
    ema_decay: float = 0.999,
    sigma: torch.Tensor | None = None,
    encoder_lr_factor: float = 0.1,
    encoder_warmup_frac: float = 0.25,
    encoder_weight_decay: float = 0.01,
    schedule_epochs: int | None = None,
) -> FlowMatchingPosterior:
    """Train encoder and velocity network jointly with an OT-CFM objective.

    OT paths: x_t = (1-t)*x_0 + t*theta_norm, target velocity = theta_norm - x_0.

    Args:
        model:  FlowMatchingPosterior (encoder + velocity net + normalization buffers).
        images: [N, ...] raw training observations.
        theta:  [N, D] unnormalized training parameters (normalized internally).
    Returns:
        Trained FlowMatchingPosterior with best checkpoint loaded, in eval mode.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)

    if sigma is not None:
        dataset = TensorDataset(images.float(), theta.float(), sigma.float())
    else:
        dataset = TensorDataset(images.float(), theta.float())
    n_val = max(1, int(len(dataset) * validation_fraction))
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    import math

    if schedule_epochs is None:
        schedule_epochs = max_epochs

    encoder_params = list(model.encoder.parameters())
    encoder_param_ids = {id(p) for p in encoder_params}
    velocity_params = [p for p in model.parameters() if id(p) not in encoder_param_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": velocity_params, "lr": lr},
            {
                "params": encoder_params,
                "lr": lr * encoder_lr_factor,
                "weight_decay": encoder_weight_decay,
            },
        ]
    )
    ema = EMA(model, decay=ema_decay)

    def get_velocity_lr(epoch: int) -> float:
        warmup = max(1, int(frac_warmup * schedule_epochs))
        if epoch < warmup:
            return lr * (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, schedule_epochs - warmup)
        return lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    def get_encoder_lr(epoch: int) -> float:
        base = get_velocity_lr(epoch)
        enc_warmup = int(encoder_warmup_frac * schedule_epochs)
        if epoch < enc_warmup:
            factor = encoder_lr_factor + (1.0 - encoder_lr_factor) * epoch / enc_warmup
        else:
            factor = 1.0
        return base * factor

    def cfm_loss(
        batch_images: torch.Tensor,
        batch_theta: torch.Tensor,
        batch_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        theta_norm = model.normalize(batch_theta)
        context = model.encoder(batch_images)
        B = theta_norm.shape[0]
        t = torch.rand(B, device=device)
        x0 = torch.randn_like(theta_norm)
        x_t = (1 - t.unsqueeze(-1)) * x0 + t.unsqueeze(-1) * theta_norm
        target = theta_norm - x0
        sigma_norm = (
            model.normalize_sigma(batch_sigma) if batch_sigma is not None else None
        )
        return F.mse_loss(model.velocity_net(x_t, t, context, sigma_norm), target)

    best_val_loss = float("inf")
    epochs_no_improve = 0
    train_losses, val_losses, lrs, encoder_lrs = [], [], [], []
    best_ckpt = work_dir / "best_flow_matching.pt"

    for epoch in range(max_epochs):
        optimizer.param_groups[0]["lr"] = get_velocity_lr(epoch)
        optimizer.param_groups[1]["lr"] = get_encoder_lr(epoch)

        model.train()
        train_loss = 0.0
        for batch in train_loader:
            batch_images = batch[0].to(device)
            batch_theta = batch[1].to(device)
            batch_sigma = batch[2].to(device) if len(batch) > 2 else None
            loss = cfm_loss(batch_images, batch_theta, batch_sigma)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ema.update(model)
            train_loss += loss.item() * batch_theta.shape[0]
        train_loss /= n_train
        train_losses.append(train_loss)

        # Validate using EMA weights
        live_state = {k: v.clone() for k, v in model.state_dict().items()}
        ema.load_into(model)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch_images = batch[0].to(device)
                batch_theta = batch[1].to(device)
                batch_sigma = batch[2].to(device) if len(batch) > 2 else None
                val_loss += (
                    cfm_loss(batch_images, batch_theta, batch_sigma).item()
                    * batch_theta.shape[0]
                )
        val_loss /= n_val
        val_losses.append(val_loss)
        lrs.append(optimizer.param_groups[0]["lr"])
        encoder_lrs.append(optimizer.param_groups[1]["lr"])

        print(
            f"Epoch {epoch + 1}/{max_epochs} | Train Loss: {train_loss:.4f} | Val Loss (EMA): {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(ema.state_dict(), best_ckpt)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= stop_after_epochs:
                print("Early stopping triggered.")
                model.load_state_dict(live_state)
                break

        # Restore live weights for next training epoch
        model.load_state_dict(live_state)

    epochs_range = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(
        2, 1, sharex=True, figsize=(8, 6), gridspec_kw={"height_ratios": [3, 1]}
    )
    ax[0].plot(epochs_range, train_losses, label="Train")
    ax[0].plot(epochs_range, val_losses, label="Val")
    ax[0].set_ylabel("CFM Loss (MSE)")
    ax[0].set_title("Flow Matching Training Curve")
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)
    ax[1].plot(epochs_range, lrs, color="C2", label="Velocity LR")
    ax[1].plot(
        epochs_range, encoder_lrs, color="C4", linestyle="--", label="Encoder LR"
    )
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Learning Rate")
    ax[1].set_yscale("log")
    ax[1].legend(fontsize=8)
    ax[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(work_dir / "flow_matching_training.png", bbox_inches="tight")
    plt.close(fig)

    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    shutil.copy2(best_ckpt, work_dir / "velocity_net.pt")
    model.eval()
    return model


@torch.no_grad()
def euler_sample(
    model: FlowMatchingPosterior,
    obs_image: torch.Tensor,
    n_samples: int,
    n_steps: int = 100,
    device: torch.device = torch.device("cpu"),
    mc_dropout: bool = False,
    batch_size: int = 4096,
) -> torch.Tensor:
    """Sample parameters via Euler ODE integration conditioned on a single observation.

    When the model has sigma conditioning, sigma is sampled from the restricted
    prior for each batch and held fixed through all Euler steps (marginalization
    over sigma via Monte Carlo).

    Args:
        model:      Trained FlowMatchingPosterior.
        obs_image:  [1, ...] single observation image.
        n_samples:  Number of posterior samples to draw.
        n_steps:    Number of Euler integration steps.
        mc_dropout: If True, keep encoder dropout active and re-encode per
                    batch so each ODE trajectory sees a different embedding.
        batch_size: Number of samples to process at once (controls GPU memory).
    Returns:
        samples: [n_samples, D] parameter samples in original (unnormalized) space.
    """
    model = model.to(device)
    obs = obs_image.to(device)
    if obs.dim() < 2 or obs.shape[0] != 1:
        obs = obs.unsqueeze(0)

    if mc_dropout:
        n_dropout = enable_mc_dropout(model.encoder)
        if n_dropout == 0:
            log.warning(
                "mc_dropout=True but the encoder has no dropout layers; "
                "sampling will be deterministic."
            )
    model.velocity_net.eval()

    all_samples = []
    remaining = n_samples
    while remaining > 0:
        B = min(batch_size, remaining)

        if mc_dropout:
            obs_batch = obs.expand(B, *obs.shape[1:])
            context = model.encoder(obs_batch)
        else:
            context = model.encoder(obs).expand(B, -1)

        # Sample sigma from restricted prior (one per trajectory, fixed through integration)
        if model.has_sigma:
            sigma_raw = model.sample_sigma(B, device)
            sigma_norm = model.normalize_sigma(sigma_raw)
        else:
            sigma_norm = None

        x = torch.randn(B, model.param_dim, device=device)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t = torch.full((B,), i * dt, device=device)
            x = x + model.velocity_net(x, t, context, sigma_norm) * dt

        all_samples.append(model.unnormalize(x))
        remaining -= B

    return torch.cat(all_samples, dim=0)
