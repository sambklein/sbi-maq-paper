# SB+ BAX for crystal diffraction images
import logging
import math
from pathlib import Path
import shutil
import matplotlib.pyplot as plt
import torch
from nflows.flows import Flow
from typing import Union
import numpy as np

from torch.utils.data import DataLoader

from sbi_maq.data.base import SbiTorchDataset
from sbi_maq.data.noise import NoiseConfig, apply_noise_batch
from sbi_maq.utils.mask_utils import apply_mask_augmentation_batch

# Set up logging
log = logging.getLogger(__name__)


def train_flow(
    flow: Flow,
    data: torch.Tensor,
    condition: Union[dict[str, torch.Tensor], torch.Tensor] | None = None,
    weights: torch.Tensor | None = None,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 512,
    lr: float = 1e-3,
    max_epochs: int = 100,
    stop_after_epochs: int = 20,
    validation_fraction: float = 0.2,
    work_dir: Path = Path("measurements"),
    from_scratch: bool = True,
    frac_warmup: float = 0.05,
    initial_model: Path | None = None,
    encoder_lr_factor: float = 0.1,
    encoder_warmup_frac: float = 0.25,
    encoder_weight_decay: float = 0.01,
    num_workers: int = 0,  # Only zero works for some reason?
    nuisance: torch.Tensor | None = None,
    wandb_run=None,
    noise_config: NoiseConfig | None = None,
    norm: str = "none",
    mask_stack: torch.Tensor | None = None,
    always_apply_mask: bool = False,
    gap_threshold: float | None = None,
    schedule_epochs: int | None = None,
):
    # Make the directory if it doesn't already exist
    work_dir.mkdir(parents=True, exist_ok=True)
    final_model = work_dir / "model.pt"
    # If an initial_model is passed then load it
    if initial_model is not None:
        flow.load_state_dict(torch.load(initial_model))
    # Get if the model is conditional or not
    is_conditional = condition is not None
    if not is_conditional:
        # Create a dummy condition tensor
        condition = torch.zeros((data.shape[0], 1), device=device)
    # Check if weights are provided
    if weights is None:
        weights = torch.ones((data.shape[0],), device=device)
    # Prepare dataset and dataloader
    dataset = SbiTorchDataset(
        data,
        condition,
        weights,
        device=device if num_workers == 0 else torch.device("cpu"),
        nuisance=nuisance,
    )
    n_val = int(len(dataset) * validation_fraction)
    n_train = len(dataset) - n_val
    train_set, val_set = torch.utils.data.random_split(dataset, [n_train, n_val])
    if from_scratch or not final_model.exists():
        train_loader = DataLoader(
            train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers
        )
        val_loader = DataLoader(
            val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
        )

        # Optimizer: separate param groups for flow transforms vs encoder
        encoder_params = list(flow._embedding_net.parameters())
        encoder_param_ids = {id(p) for p in encoder_params}
        flow_params = [p for p in flow.parameters() if id(p) not in encoder_param_ids]

        optimizer = torch.optim.AdamW(
            [
                {"params": flow_params, "lr": lr},
                {
                    "params": encoder_params,
                    "lr": lr * encoder_lr_factor,
                    "weight_decay": encoder_weight_decay,
                },
            ]
        )

        # LR schedule: cosine annealing with warmup (flow) + delayed ramp (encoder)
        _sched_epochs = schedule_epochs if schedule_epochs is not None else max_epochs

        def get_flow_lr(epoch):
            warmup = max(1, int(frac_warmup * _sched_epochs))
            if epoch < warmup:
                return lr * (epoch + 1) / warmup
            progress = (epoch - warmup) / max(1, _sched_epochs - warmup)
            return lr * 0.5 * (1.0 + math.cos(math.pi * progress))

        def get_encoder_lr(epoch):
            base = get_flow_lr(epoch)
            enc_warmup = int(encoder_warmup_frac * _sched_epochs)
            if epoch < enc_warmup:
                factor = (
                    encoder_lr_factor + (1.0 - encoder_lr_factor) * epoch / enc_warmup
                )
            else:
                factor = 1.0
            return base * factor

        best_val_loss = float("inf")
        best_unconstrained_state: dict | None = None
        best_gap_val_loss = float("inf")
        selected_epoch: int | None = None  # 1-indexed epoch saved as best_flow.pt
        unconstrained_best_epoch: int | None = None
        epochs_no_improve = 0
        train_losses, val_losses = [], []
        learning_rates = []

        has_nuisance = nuisance is not None

        encoder_learning_rates = []

        for epoch in range(max_epochs):
            # Update learning rates
            optimizer.param_groups[0]["lr"] = get_flow_lr(epoch)
            optimizer.param_groups[1]["lr"] = get_encoder_lr(epoch)

            flow.train()
            train_loss_acc = torch.tensor(0.0, device=device)
            for batch in train_loader:
                optimizer.zero_grad()
                if has_nuisance:
                    batch_data, batch_condition, batch_nuisance, batch_weights = batch
                    batch_condition = apply_noise_batch(
                        batch_condition.to(device), noise_config, norm
                    )
                    if mask_stack is not None:
                        batch_condition, mask_indices = apply_mask_augmentation_batch(
                            batch_condition, mask_stack, always_apply_mask
                        )
                        ctx = (
                            (batch_condition, mask_indices),
                            batch_nuisance.to(device),
                        )
                    else:
                        ctx = (batch_condition, batch_nuisance.to(device))
                else:
                    batch_data, batch_condition, batch_weights = batch
                    if is_conditional:
                        batch_condition = apply_noise_batch(
                            batch_condition.to(device), noise_config, norm
                        )
                        if mask_stack is not None:
                            batch_condition, mask_indices = (
                                apply_mask_augmentation_batch(
                                    batch_condition, mask_stack
                                )
                            )
                            ctx = (batch_condition, mask_indices)
                        else:
                            ctx = batch_condition
                    else:
                        ctx = None
                # Negative log likelihood loss
                log_prob = flow._log_prob(  # Use private member to avoid checks
                    batch_data.to(device),
                    ctx,
                )
                loss = (
                    -(log_prob * batch_weights.to(device)).sum() / batch_weights.sum()
                )
                loss.backward()
                optimizer.step()
                train_loss_acc += loss.detach() * batch_data.size(0)
            train_loss = train_loss_acc.item() / n_train
            train_losses.append(train_loss)

            # Validation
            flow.eval()
            val_loss_acc = torch.tensor(0.0, device=device)
            with torch.no_grad():
                for batch in val_loader:
                    if has_nuisance:
                        batch_data, batch_condition, batch_nuisance, batch_weights = (
                            batch
                        )
                        batch_condition = apply_noise_batch(
                            batch_condition.to(device), noise_config, norm
                        )
                        if mask_stack is not None:
                            batch_condition, mask_indices = (
                                apply_mask_augmentation_batch(
                                    batch_condition, mask_stack
                                )
                            )
                            ctx = (
                                (batch_condition, mask_indices),
                                batch_nuisance.to(device),
                            )
                        else:
                            ctx = (batch_condition, batch_nuisance.to(device))
                    else:
                        batch_data, batch_condition, batch_weights = batch
                        if is_conditional:
                            batch_condition = apply_noise_batch(
                                batch_condition.to(device), noise_config, norm
                            )
                            if mask_stack is not None:
                                batch_condition, mask_indices = (
                                    apply_mask_augmentation_batch(
                                        batch_condition, mask_stack
                                    )
                                )
                                ctx = (batch_condition, mask_indices)
                            else:
                                ctx = batch_condition
                        else:
                            ctx = None
                    log_prob = flow._log_prob(
                        batch_data.to(device),
                        ctx,
                    )
                    loss = (
                        -(log_prob * batch_weights.to(device)).sum()
                        / batch_weights.sum()
                    )
                    val_loss_acc += loss.detach() * batch_data.size(0)
            val_loss = val_loss_acc.item() / n_val
            val_losses.append(val_loss)
            learning_rates.append(optimizer.param_groups[0]["lr"])
            encoder_learning_rates.append(optimizer.param_groups[1]["lr"])

            gap = val_loss - train_loss
            print(
                f"Epoch {epoch + 1}/{max_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Gap: {gap:.4f}"
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_train_gap": gap,
                        "lr": optimizer.param_groups[0]["lr"],
                        "encoder_lr": optimizer.param_groups[1]["lr"],
                        "epoch": epoch + 1,
                    }
                )

            # Checkpoint selection: save when gap is within threshold (or no threshold set)
            gap_ok = gap_threshold is None or gap <= gap_threshold
            if gap_ok and val_loss < best_gap_val_loss:
                best_gap_val_loss = val_loss
                selected_epoch = epoch + 1
                torch.save(flow.state_dict(), work_dir / "best_flow.pt")

            # Patience-based stopping on unconstrained val loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_unconstrained_state = {
                    k: v.cpu().clone() for k, v in flow.state_dict().items()
                }
                unconstrained_best_epoch = epoch + 1
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= stop_after_epochs:
                    log.info("Early stopping triggered (patience).")
                    break

        # Fallback: if gap_threshold was set but no epoch satisfied it, use best unconstrained val
        if gap_threshold is not None and best_gap_val_loss == float("inf"):
            log.warning(
                f"gap_threshold={gap_threshold} was never satisfied; "
                "falling back to best unconstrained val checkpoint."
            )
            if best_unconstrained_state is not None:
                torch.save(best_unconstrained_state, work_dir / "best_flow.pt")
            selected_epoch = unconstrained_best_epoch

        # Save loss arrays for post-hoc inspection / threshold tuning
        np.save(work_dir / "train_losses.npy", np.array(train_losses))
        np.save(work_dir / "val_losses.npy", np.array(val_losses))

        # Plot training curve with gap panel and learning rate
        epochs = range(1, len(train_losses) + 1)
        gap_values = [v - t for t, v in zip(train_losses, val_losses)]
        fig, ax = plt.subplots(
            nrows=3,
            ncols=1,
            sharex=True,
            figsize=(8, 8),
            gridspec_kw={"height_ratios": [3, 2, 1]},
        )
        ax[0].plot(epochs, train_losses, label="Train Loss")
        ax[0].plot(epochs, val_losses, label="Val Loss")
        if selected_epoch is not None:
            ax[0].axvline(
                selected_epoch,
                color="k",
                linestyle=":",
                alpha=0.7,
                label=f"Selected (ep {selected_epoch})",
            )
        ax[0].set_ylabel("Loss")
        ax[0].set_title("Training Curve")
        ax[0].legend()
        ax[0].grid(True, alpha=0.3)

        ax[1].plot(epochs, gap_values, label="Val − Train", color="C3")
        if gap_threshold is not None:
            ax[1].axhline(
                gap_threshold,
                color="C3",
                linestyle="--",
                alpha=0.6,
                label=f"Threshold ({gap_threshold})",
            )
        if selected_epoch is not None:
            ax[1].axvline(selected_epoch, color="k", linestyle=":", alpha=0.7)
        ax[1].set_ylabel("Gap")
        ax[1].legend(fontsize=8)
        ax[1].grid(True, alpha=0.3)

        ax[2].plot(epochs, learning_rates, label="Flow LR", color="C2")
        ax[2].plot(
            epochs,
            encoder_learning_rates,
            label="Encoder LR",
            color="C4",
            linestyle="--",
        )
        ax[2].set_xlabel("Epoch")
        ax[2].set_ylabel("Learning Rate")
        ax[2].set_yscale("log")
        ax[2].legend(fontsize=8)
        ax[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(work_dir / "flow_training.png", bbox_inches="tight")
        plt.close(fig)
        if wandb_run is not None:
            import wandb

            wandb_run.log(
                {"training_curve": wandb.Image(str(work_dir / "flow_training.png"))}
            )

        # Copy best model to final model location
        shutil.copy2(work_dir / "best_flow.pt", final_model)
    else:
        # Ensure best_flow.pt exists even when training was skipped
        shutil.copy2(final_model, work_dir / "best_flow.pt")
    flow.load_state_dict(torch.load(final_model))
    return flow, train_set, val_set
