"""Sample posterior from an ensemble of flow matching models.

Loads multiple checkpoints (e.g. from a seed study), draws samples from each
conditioned on observed data, and pools them into a single theta_estimates.npy.
"""

import argparse
import json
import logging
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from sbi_maq.data.base import SBIDataset
from sbi_maq.models.flow_matching import (
    FlowMatchingPosterior,
    VelocityNetwork,
    euler_sample,
)
from sbi_maq.utils.torch_utils import get_device

log = logging.getLogger(__name__)


def load_model(checkpoint_path, cfg, data, interest_indices, trunc_bounds, device):
    """Load a single flow matching model from checkpoint."""
    nuisance_names = (
        OmegaConf.select(cfg, "dataset.nuisance_param_names", default=None) or []
    )
    interest_param_names = [data.param_names[i] for i in interest_indices]

    encoder = hydra.utils.instantiate(cfg.embeddor, context_dims=data.context_dims)
    encoder.fit_norm(data.images)
    ckpt_state = torch.load(checkpoint_path, map_location="cpu")

    if "encoder.components" in ckpt_state:
        n_components = ckpt_state["encoder.components"].shape[0]
        n_features = ckpt_state["encoder.components"].shape[1]
        from torch import nn

        layers = [nn.Linear(n_components, encoder.hidden_dim), nn.SiLU()]
        if encoder._dropout_p > 0:
            layers.append(nn.Dropout(encoder._dropout_p))
        layers += [nn.Linear(encoder.hidden_dim, encoder.hidden_dim), nn.SiLU()]
        if encoder._dropout_p > 0:
            layers.append(nn.Dropout(encoder._dropout_p))
        layers.append(nn.Linear(encoder.hidden_dim, encoder.output_dim))
        encoder.net = nn.Sequential(*layers)
        encoder.components = torch.zeros(n_components, n_features)
        encoder.singular_values = torch.zeros(n_components)
        encoder.mean = torch.zeros(n_features)

    bounds_list = []
    prior = hydra.utils.call(cfg.dataset.prior)
    for name in interest_param_names:
        if name in trunc_bounds:
            bounds_list.append(trunc_bounds[name])
        else:
            idx = data.param_names.index(name)
            b = prior.bounds[idx]
            bounds_list.append([float(b[0]), float(b[1])])
    bounds_tensor = torch.tensor(bounds_list).float()
    lo, hi = bounds_tensor[:, 0], bounds_tensor[:, 1]

    sigma_index = data.param_names.index("sigma") if "sigma" in nuisance_names else None
    sigma_lo, sigma_hi = None, None
    if sigma_index is not None:
        if "sigma" in trunc_bounds:
            sigma_lo, sigma_hi = trunc_bounds["sigma"]
        else:
            b = prior.bounds[sigma_index]
            sigma_lo, sigma_hi = float(b[0]), float(b[1])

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
    model.load_state_dict(ckpt_state)
    model = model.to(device)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_checkpoints", type=str, nargs="+", required=True)
    parser.add_argument("--truncated_bounds", type=str, required=True)
    parser.add_argument("--dataset_config", type=str, required=True)
    parser.add_argument("--embeddor", type=str, required=True)
    parser.add_argument(
        "--datasets",
        type=str,
        required=True,
        help="Comma-separated training datasets (needed for encoder normalization)",
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--n_theta",
        type=int,
        default=1_000_000,
        help="Total samples (split equally across models)",
    )
    parser.add_argument("--sample_batch_size", type=int, default=2048)
    parser.add_argument("--d_omega_slice", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    n_models = len(args.model_checkpoints)
    n_per_model = args.n_theta // n_models

    with hydra.initialize(version_base=None, config_path="../configs"):
        overrides = [
            f"dataset={args.dataset_config}",
            f"embeddor={args.embeddor}",
            f"dataset.data.datasets=[{args.datasets}]",
            "dataset.data.norm=sum",
        ]
        if args.d_omega_slice is not None:
            overrides.append(f"dataset.data.d_omega_slice={args.d_omega_slice}")
        cfg = hydra.compose(
            config_name="config",
            overrides=overrides,
        )

    data: SBIDataset = hydra.utils.call(cfg.dataset.data)

    nuisance_names = (
        OmegaConf.select(cfg, "dataset.nuisance_param_names", default=None) or []
    )
    nuisance_indices = {data.param_names.index(n) for n in nuisance_names}
    interest_indices = [
        i for i in range(len(data.param_names)) if i not in nuisance_indices
    ]
    interest_param_names = [data.param_names[i] for i in interest_indices]

    with open(args.truncated_bounds) as f:
        trunc_bounds = json.load(f)

    # Load observed data (the run_flow_matching.py pipeline uses the last entry
    # in the dataset as the observation — replicate that here by loading the
    # obs from the model's measure_dir). For simplicity, we use the data loader's
    # built-in obs handling via the config.
    obs_image = data.data_obs
    if obs_image is None:
        raise RuntimeError("No observed data found in dataset config")

    log.info(
        f"Ensemble posterior: {n_models} models × {n_per_model} samples = {args.n_theta} total"
    )

    all_samples = []
    for ckpt_path in args.model_checkpoints:
        log.info(f"Loading and sampling from: {ckpt_path}")
        model = load_model(ckpt_path, cfg, data, interest_indices, trunc_bounds, device)
        samples = euler_sample(
            model=model,
            obs_image=obs_image,
            n_samples=n_per_model,
            n_steps=100,
            device=device,
            mc_dropout=False,
            batch_size=args.sample_batch_size,
        )
        all_samples.append(samples.cpu().numpy())
        del model
        torch.cuda.empty_cache()

    theta_estimates = np.concatenate(all_samples, axis=0)
    np.save(output_dir / "theta_estimates.npy", theta_estimates)

    with open(output_dir / "interest_params.json", "w") as f:
        json.dump({"param_names": interest_param_names}, f)

    log.info(
        f"Saved {theta_estimates.shape[0]} pooled samples to {output_dir}/theta_estimates.npy"
    )


if __name__ == "__main__":
    main()
