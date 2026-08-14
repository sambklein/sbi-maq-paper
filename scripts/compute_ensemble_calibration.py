"""Compute marginal calibration for an ensemble of seed-study models.

For each held-out simulation (θ*, x*), draws posterior samples from each seed
model and pools them. Computes per-parameter marginal rank calibration and
joint TARP on the pooled ensemble.
"""

import argparse
import json
import logging
from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

from sbi_maq.data.base import SBIDataset
from sbi_maq.models.flow_matching import (
    FlowMatchingPosterior,
    VelocityNetwork,
    euler_sample,
)
from sbi_maq.utils.closure import plot_marginal_calibration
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
    for name in interest_param_names:
        if name in trunc_bounds:
            bounds_list.append(trunc_bounds[name])
        else:
            prior = hydra.utils.call(cfg.dataset.prior)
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
            prior = hydra.utils.call(cfg.dataset.prior)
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


def compute_tarp(
    posterior_samples, theta_true, bounds, param_names, n_references=100, seed=42
):
    """Compute TARP credibility levels on pooled ensemble samples."""
    rng = np.random.default_rng(seed)
    n_test, n_samples, n_params = posterior_samples.shape

    lo = np.array([bounds[name][0] for name in param_names])
    hi = np.array([bounds[name][1] for name in param_names])
    scale = hi - lo

    # One reference per test point (matches TARP paper)
    refs = rng.uniform(lo, hi, size=(n_test, n_params))

    # Distances in normalized space
    dist_samples = np.linalg.norm(
        (posterior_samples - refs[:, None, :]) / scale, axis=-1
    )
    dist_true = np.linalg.norm((theta_true - refs) / scale, axis=-1)

    credibility = (dist_samples < dist_true[:, None]).mean(axis=1)
    return credibility


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_checkpoints", type=str, nargs="+", required=True)
    parser.add_argument("--held_out_data", type=str, nargs="+", required=True)
    parser.add_argument("--truncated_bounds", type=str, required=True)
    parser.add_argument("--dataset_config", type=str, required=True)
    parser.add_argument("--embeddor", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--n_posterior_samples",
        type=int,
        default=1000,
        help="Samples per model (total ensemble samples = n_models × this)",
    )
    parser.add_argument("--n_references", type=int, default=100)
    parser.add_argument("--sample_batch_size", type=int, default=2048)
    parser.add_argument("--d_omega_slice", type=int, default=None)
    parser.add_argument("--max_test_points", type=int, default=5000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    n_models = len(args.model_checkpoints)

    with hydra.initialize(version_base=None, config_path="../configs"):
        overrides = [
            f"dataset={args.dataset_config}",
            f"embeddor={args.embeddor}",
            f"dataset.data.datasets=[{','.join(args.held_out_data)}]",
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

    # Load all seed models
    models = []
    for ckpt_path in args.model_checkpoints:
        log.info(f"Loading model: {ckpt_path}")
        model = load_model(ckpt_path, cfg, data, interest_indices, trunc_bounds, device)
        models.append(model)

    # Extract held-out data
    theta_true = data.labels[:, interest_indices].numpy()
    images = data.images

    n_test = min(args.max_test_points, len(theta_true))
    if n_test < len(theta_true):
        rng = np.random.default_rng(0)
        idx = rng.choice(len(theta_true), size=n_test, replace=False)
        theta_true = theta_true[idx]
        images = images[idx]
        log.info(f"Subsampled to {n_test} test points")

    n_ensemble_samples = n_models * args.n_posterior_samples
    log.info(
        f"Ensemble calibration: {n_test} test points × {n_models} models × "
        f"{args.n_posterior_samples} samples = {n_ensemble_samples} total samples/point"
    )

    # Generate pooled posterior samples
    posterior_samples = np.zeros((n_test, n_ensemble_samples, len(interest_indices)))
    for i in range(n_test):
        obs = images[i : i + 1]
        for m, model in enumerate(models):
            samples = euler_sample(
                model=model,
                obs_image=obs,
                n_samples=args.n_posterior_samples,
                n_steps=100,
                device=device,
                mc_dropout=False,
                batch_size=args.sample_batch_size,
            )
            start = m * args.n_posterior_samples
            end = start + args.n_posterior_samples
            posterior_samples[i, start:end] = samples.cpu().numpy()
        if (i + 1) % 100 == 0:
            log.info(f"  Completed {i + 1}/{n_test} test points")

    # Joint TARP
    credibility = compute_tarp(
        posterior_samples=posterior_samples,
        theta_true=theta_true,
        bounds=trunc_bounds,
        param_names=interest_param_names,
        n_references=args.n_references,
    )

    sorted_cred = np.sort(credibility)
    ecdf = np.arange(1, n_test + 1) / n_test
    area_deviation = np.abs(sorted_cred - ecdf).mean()

    np.save(output_dir / "tarp_credibility.npy", credibility)
    with open(output_dir / "tarp_summary.json", "w") as f:
        json.dump(
            {
                "mode": "ensemble",
                "n_models": n_models,
                "n_test": n_test,
                "n_posterior_samples_per_model": args.n_posterior_samples,
                "n_total_samples": n_ensemble_samples,
                "n_references": args.n_references,
                "area_deviation": float(area_deviation),
            },
            f,
            indent=2,
        )

    # TARP plot
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.plot(sorted_cred, ecdf, lw=2, label=f"Ensemble ({n_models} seeds)")
    ax.set_xlabel("Credibility level")
    ax.set_ylabel("Fraction of test points")
    ax.set_title("TARP Calibration — Ensemble")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "tarp_coverage.pdf", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Per-parameter marginal rank calibration
    marginal_ranks = np.zeros((n_test, len(interest_indices)))
    for d in range(len(interest_indices)):
        for i in range(n_test):
            marginal_ranks[i, d] = (
                posterior_samples[i, :, d] < theta_true[i, d]
            ).mean()
    np.save(output_dir / "marginal_ranks.npy", marginal_ranks)
    plot_marginal_calibration(
        torch.from_numpy(marginal_ranks).float(),
        output_dir,
        labels=interest_param_names,
    )

    # Save interest param names for downstream use
    with open(output_dir / "interest_params.json", "w") as f:
        json.dump({"param_names": interest_param_names}, f)

    log.info(
        f"Ensemble calibration complete: area_deviation={area_deviation:.4f}, "
        f"saved to {output_dir}"
    )


if __name__ == "__main__":
    main()
