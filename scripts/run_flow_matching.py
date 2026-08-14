"""Train a conditional flow matching posterior on the final accumulated dataset.

Builds a fresh encoder from config (same architecture as the NF encoder) and
trains it jointly with a MLP velocity network using an OT-CFM objective.
Samples via Euler ODE integration at the end.
"""

import json
import logging
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from sbi_maq.data.base import SBIDataset
from sbi_maq.models.flow_matching import (
    FlowMatchingPosterior,
    VelocityNetwork,
    euler_sample,
    train_flow_matching,
)
from sbi_maq.utils.sbi_utils import log_dataset_stats, pairplot
from sbi_maq.utils.torch_utils import get_device

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    logging.basicConfig(level=logging.INFO)

    measure_dir = Path(cfg.measure_dir)
    measure_dir.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(measure_dir / "run_flow_matching.log")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logging.getLogger().addHandler(file_handler)

    seed = cfg.get("seed", None)
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        log.info(f"Set random seed: {seed}")

    prior = hydra.utils.call(cfg.dataset.prior)
    data: SBIDataset = hydra.utils.call(cfg.dataset.data)
    log_dataset_stats(data, log)
    device = get_device()

    # Build a fresh encoder from config (same architecture as the NF, random init).
    encoder = hydra.utils.instantiate(cfg.embeddor, context_dims=data.context_dims)
    encoder.fit_norm(data.images)
    encoder = encoder.to(device)

    nuisance_names = (
        OmegaConf.select(cfg, "dataset.nuisance_param_names", default=None) or []
    )
    nuisance_indices = {data.param_names.index(n) for n in nuisance_names}
    interest_indices = [
        i for i in range(len(data.param_names)) if i not in nuisance_indices
    ]

    interest_param_names = [data.param_names[i] for i in interest_indices]

    # Sigma conditioning: extract sigma column if it's a nuisance param
    sigma_index = None
    if "sigma" in nuisance_names:
        sigma_index = data.param_names.index("sigma")

    log.info(
        f"Built fresh encoder (output_dim={encoder.output_dim}). "
        f"Interest params: {interest_param_names}"
        + (
            f", sigma conditioning enabled (col {sigma_index})"
            if sigma_index is not None
            else ""
        )
    )

    # Save interest param names so the plot script can label axes correctly.
    with open(measure_dir / "interest_params.json", "w") as f:
        json.dump({"param_names": interest_param_names}, f, indent=2)

    # Resolve normalization bounds: use truncated bounds if provided, else full prior.
    interest_labels = data.labels[:, interest_indices].float()
    truncated_bounds_path = cfg.get("truncated_bounds", None)
    if truncated_bounds_path is not None:
        import json as _json

        with open(truncated_bounds_path) as f:
            trunc = _json.load(f)
        bounds_list = []
        for name in interest_param_names:
            if name in trunc:
                bounds_list.append(trunc[name])
            else:
                idx = data.param_names.index(name)
                b = (
                    prior.bounds[idx]
                    if hasattr(prior.bounds, "__getitem__")
                    else prior.bounds[idx]
                )
                bounds_list.append([float(b[0]), float(b[1])])
        bounds = torch.tensor(bounds_list).float()
        log.info(
            f"Using truncated bounds from {truncated_bounds_path} for normalization"
        )
    elif hasattr(prior.bounds, "shape"):
        bounds = prior.bounds[interest_indices].float()
    else:
        bounds = torch.tensor([prior.bounds[i] for i in interest_indices]).float()
    lo, hi = bounds[:, 0], bounds[:, 1]

    # Resolve sigma bounds for conditioning
    sigma_lo, sigma_hi = None, None
    if sigma_index is not None:
        if truncated_bounds_path is not None and "sigma" in trunc:
            sigma_lo, sigma_hi = trunc["sigma"]
        else:
            b = prior.bounds[sigma_index]
            sigma_lo, sigma_hi = float(b[0]), float(b[1])
        log.info(f"Sigma bounds for conditioning: [{sigma_lo}, {sigma_hi}]")

    # Build the combined model; encoder and velocity net trained jointly.
    velocity_net = VelocityNetwork(
        param_dim=len(interest_indices),
        context_dim=encoder.output_dim,
        has_sigma=(sigma_index is not None),
    )
    model = FlowMatchingPosterior(
        encoder=encoder,
        velocity_net=velocity_net,
        lo=lo,
        hi=hi,
        sigma_lo=sigma_lo,
        sigma_hi=sigma_hi,
    )
    log.info(
        f"FlowMatchingPosterior: param_dim={model.param_dim}, "
        f"context_dim={encoder.output_dim}, has_sigma={model.has_sigma}"
    )

    from_scratch: bool = cfg.training.get("from_scratch", True)
    best_ckpt = measure_dir / "best_flow_matching.pt"

    if not from_scratch and best_ckpt.exists():
        log.info(f"Reloading trained model from {best_ckpt} (from_scratch=False)")
        model = model.to(device)
        model.load_state_dict(torch.load(best_ckpt, map_location=device))
        model.eval()
        velocity_pt = measure_dir / "velocity_net.pt"
        if not velocity_pt.exists():
            import shutil

            shutil.copy2(best_ckpt, velocity_pt)
    else:
        sigma_labels = (
            data.labels[:, sigma_index].float() if sigma_index is not None else None
        )
        model = train_flow_matching(
            model=model,
            images=data.images,
            theta=interest_labels,
            device=device,
            batch_size=cfg.training.sbi_bs,
            lr=cfg.training.sbi_lr,
            max_epochs=cfg.training.max_epochs,
            stop_after_epochs=cfg.training.stop_after_epochs,
            validation_fraction=cfg.training.validation_fraction,
            work_dir=measure_dir,
            sigma=sigma_labels,
            encoder_lr_factor=cfg.training.get("encoder_lr_factor", 0.1),
            encoder_warmup_frac=cfg.training.get("encoder_warmup_frac", 0.25),
            encoder_weight_decay=cfg.training.get("encoder_weight_decay", 0.01),
            schedule_epochs=cfg.training.get("schedule_epochs", None),
        )

    if data.data_obs is None:
        log.warning("data_obs is None — skipping posterior sampling.")
        np.save(measure_dir / "theta_estimates.npy", np.array([]))
        return

    n_theta: int = cfg.training.n_theta
    mc_dropout: bool = cfg.get("mc_dropout", False)
    sample_batch_size: int = cfg.get("sample_batch_size", 4096)
    log.info(
        f"Sampling {n_theta} posterior samples via Euler integration (mc_dropout={mc_dropout}, batch_size={sample_batch_size})..."
    )
    samples = euler_sample(
        model=model,
        obs_image=data.data_obs,
        n_samples=n_theta,
        n_steps=100,
        device=device,
        mc_dropout=mc_dropout,
        batch_size=sample_batch_size,
    )
    np.save(measure_dir / "theta_estimates.npy", samples.cpu().numpy())
    log.info(f"Saved {n_theta} flow matching posterior samples to {measure_dir}")

    # Plot posterior pairplot
    ref_angles_interest = (
        data.ref_angles[:, interest_indices] if data.ref_angles is not None else None
    )
    if hasattr(prior.bounds, "shape"):
        interest_prior_bounds = prior.bounds[interest_indices].tolist()
    else:
        interest_prior_bounds = [prior.bounds[i] for i in interest_indices]

    fig, _ = pairplot(
        samples.cpu().numpy(),
        labels=interest_param_names,
        prior_bounds=interest_prior_bounds,
        true_angles=ref_angles_interest.numpy()
        if ref_angles_interest is not None
        else None,
        true_tag="Reference value",
    )
    fig.savefig(measure_dir / "flow_matching_posterior.pdf", bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved posterior pairplot to {measure_dir}/flow_matching_posterior.pdf")


if __name__ == "__main__":
    main()
