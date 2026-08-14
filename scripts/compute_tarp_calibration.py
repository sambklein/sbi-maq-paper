"""Compute TARP calibration (Lemos et al. 2023) for a trained flow matching model.

For each held-out simulation (θ*, x*), draws posterior samples and computes
the credibility level using random reference points from the restricted prior.
Well-calibrated models produce uniform credibility levels.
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


def compute_tarp(
    posterior_samples: np.ndarray,
    theta_true: np.ndarray,
    bounds: dict[str, list[float]],
    param_names: list[str],
    n_references: int = 100,
    seed: int = 42,
) -> np.ndarray:
    """Compute TARP credibility levels.

    Args:
        posterior_samples: [n_test, n_samples, n_params] posterior samples per test point.
        theta_true: [n_test, n_params] true parameter values.
        bounds: restricted prior bounds (dict of param_name -> [lo, hi]).
        param_names: parameter names (matching columns of theta_true).
        n_references: number of random reference points to average over.
        seed: random seed for reference points.

    Returns:
        credibility: [n_test] credibility level per test point.
    """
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


def plot_tarp(credibility: np.ndarray, output_path: Path, label: str = ""):
    """Plot TARP coverage curve (empirical CDF of credibility vs diagonal)."""
    n = len(credibility)
    sorted_cred = np.sort(credibility)
    ecdf = np.arange(1, n + 1) / n

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.plot(sorted_cred, ecdf, lw=2, label=label or "Model")
    ax.set_xlabel("Credibility level")
    ax.set_ylabel("Fraction of test points")
    ax.set_title("TARP Calibration")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_checkpoint", type=str, required=True)
    parser.add_argument("--held_out_data", type=str, nargs="+", required=True)
    parser.add_argument("--truncated_bounds", type=str, required=True)
    parser.add_argument("--dataset_config", type=str, required=True)
    parser.add_argument("--embeddor", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--mc_dropout", action="store_true")
    parser.add_argument("--n_posterior_samples", type=int, default=1000)
    parser.add_argument("--n_references", type=int, default=100)
    parser.add_argument("--sample_batch_size", type=int, default=2048)
    parser.add_argument("--d_omega_slice", type=int, default=40)
    parser.add_argument("--max_test_points", type=int, default=5000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()

    # Load config and build data loader for held-out data
    with hydra.initialize(version_base=None, config_path="../configs"):
        cfg = hydra.compose(
            config_name="config",
            overrides=[
                f"dataset={args.dataset_config}",
                f"embeddor={args.embeddor}",
                f"dataset.data.datasets=[{','.join(args.held_out_data)}]",
                f"dataset.data.d_omega_slice={args.d_omega_slice}",
                "dataset.data.norm=sum",
            ],
        )

    prior = hydra.utils.call(cfg.dataset.prior)
    data: SBIDataset = hydra.utils.call(cfg.dataset.data)

    # Resolve interest/nuisance indices
    nuisance_names = (
        OmegaConf.select(cfg, "dataset.nuisance_param_names", default=None) or []
    )
    nuisance_indices = {data.param_names.index(n) for n in nuisance_names}
    interest_indices = [
        i for i in range(len(data.param_names)) if i not in nuisance_indices
    ]
    interest_param_names = [data.param_names[i] for i in interest_indices]

    # Load truncated bounds
    with open(args.truncated_bounds) as f:
        trunc_bounds = json.load(f)

    # Build encoder and model architecture (to load checkpoint into).
    # Peek at checkpoint to get correct architecture dimensions (e.g. PCA n_components
    # depends on training data, not held-out data).
    encoder = hydra.utils.instantiate(cfg.embeddor, context_dims=data.context_dims)
    encoder.fit_norm(data.images)
    ckpt_state = torch.load(args.model_checkpoint, map_location="cpu")
    # If encoder has a data-dependent architecture (PCA), rebuild net and buffers to
    # match checkpoint dims. The actual values are overwritten by load_state_dict below.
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

    # Resolve bounds
    bounds_list = []
    for name in interest_param_names:
        if name in trunc_bounds:
            bounds_list.append(trunc_bounds[name])
        else:
            idx = data.param_names.index(name)
            b = prior.bounds[idx]
            bounds_list.append([float(b[0]), float(b[1])])
    bounds_tensor = torch.tensor(bounds_list).float()
    lo, hi = bounds_tensor[:, 0], bounds_tensor[:, 1]

    # Sigma conditioning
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

    # Extract held-out theta (interest params only) and images
    theta_true = data.labels[:, interest_indices].numpy()
    images = data.images

    # Subsample if too many test points
    n_test = min(args.max_test_points, len(theta_true))
    if n_test < len(theta_true):
        rng = np.random.default_rng(0)
        idx = rng.choice(len(theta_true), size=n_test, replace=False)
        theta_true = theta_true[idx]
        images = images[idx]
        log.info(f"Subsampled to {n_test} test points")

    log.info(
        f"Running TARP: {n_test} test points × {args.n_posterior_samples} samples, mc_dropout={args.mc_dropout}"
    )

    # Generate posterior samples for each test point
    posterior_samples = np.zeros(
        (n_test, args.n_posterior_samples, len(interest_indices))
    )
    for i in range(n_test):
        obs = images[i : i + 1]
        samples = euler_sample(
            model=model,
            obs_image=obs,
            n_samples=args.n_posterior_samples,
            n_steps=100,
            device=device,
            mc_dropout=args.mc_dropout,
            batch_size=args.sample_batch_size,
        )
        posterior_samples[i] = samples.cpu().numpy()
        if (i + 1) % 100 == 0:
            log.info(f"  Completed {i + 1}/{n_test} test points")

    # Compute TARP credibility levels
    credibility = compute_tarp(
        posterior_samples=posterior_samples,
        theta_true=theta_true,
        bounds=trunc_bounds,
        param_names=interest_param_names,
        n_references=args.n_references,
    )

    # Compute summary metric: area between coverage curve and diagonal
    sorted_cred = np.sort(credibility)
    ecdf = np.arange(1, n_test + 1) / n_test
    area_deviation = np.abs(sorted_cred - ecdf).mean()

    # Save results
    mode_label = "mc_dropout" if args.mc_dropout else "deterministic"
    np.save(output_dir / "tarp_credibility.npy", credibility)
    with open(output_dir / "tarp_summary.json", "w") as f:
        json.dump(
            {
                "mode": mode_label,
                "n_test": n_test,
                "n_posterior_samples": args.n_posterior_samples,
                "n_references": args.n_references,
                "area_deviation": float(area_deviation),
            },
            f,
            indent=2,
        )

    plot_tarp(credibility, output_dir / "tarp_coverage.pdf", label=mode_label)

    # Per-parameter marginal rank calibration
    # For each param d, rank of theta_true[i, d] among posterior_samples[i, :, d]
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
    log.info(f"Saved marginal_calibration.pdf to {output_dir}")

    log.info(
        f"TARP complete: area_deviation={area_deviation:.4f}, saved to {output_dir}"
    )


if __name__ == "__main__":
    main()
