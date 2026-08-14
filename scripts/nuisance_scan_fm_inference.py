"""Sigma-conditioned posterior scan for flow matching ensemble.

Scans sigma over its prior range, sampling p(theta_interest | x_obs, sigma)
at each fixed sigma value. Produces marginal KDE plots and MAP thetas for
forward simulation (spectral grid comparison).

Works with FlowMatchingPosterior models that have has_sigma=True.
"""

import argparse
import json
import logging
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from omegaconf import OmegaConf
from scipy.stats import gaussian_kde
from torch import nn

from sbi_maq.data.base import SBIDataset
from sbi_maq.models.flow_matching import (
    FlowMatchingPosterior,
    VelocityNetwork,
)
from sbi_maq.utils.torch_utils import get_device

log = logging.getLogger(__name__)


def _estimate_kde_map(samples: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (map_sample, kde_density) via multivariate KDE evaluated at each sample."""
    kde = gaussian_kde(samples.T, bw_method="scott")
    densities = kde(samples.T)
    idx = int(np.argmax(densities))
    return samples[idx], float(densities[idx])


def _euler_sample_fixed_sigma(
    model: FlowMatchingPosterior,
    obs_image: torch.Tensor,
    sigma_value: float,
    n_samples: int,
    n_steps: int = 100,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 2048,
) -> torch.Tensor:
    """Euler ODE sampling with sigma fixed (not marginalized)."""
    model = model.to(device)
    obs = obs_image.to(device)
    if obs.dim() < 2 or obs.shape[0] != 1:
        obs = obs.unsqueeze(0)

    model.velocity_net.eval()
    sigma_raw = torch.full((1,), sigma_value, device=device)
    sigma_norm = model.normalize_sigma(sigma_raw)

    all_samples = []
    remaining = n_samples
    while remaining > 0:
        B = min(batch_size, remaining)
        context = model.encoder(obs).expand(B, -1)
        sigma_batch = sigma_norm.expand(B)
        x = torch.randn(B, model.param_dim, device=device)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t = torch.full((B,), i * dt, device=device)
            x = x + model.velocity_net(x, t, context, sigma_batch) * dt
        all_samples.append(model.unnormalize(x))
        remaining -= B

    return torch.cat(all_samples, dim=0)


def load_fm_model(checkpoint_path, cfg, data, interest_indices, trunc_bounds, device):
    """Load a trained FlowMatchingPosterior from checkpoint."""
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

    prior = hydra.utils.call(cfg.dataset.prior)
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
    return model, sigma_lo, sigma_hi, sigma_index


def _plot_nuisance_scan_marginals(
    all_samples,
    scan_values,
    param_names,
    nuisance_name,
    prior_bounds,
    save_path,
    ref_angles=None,
):
    """Overlay 1-D KDE marginals for each interest parameter, one curve per sigma."""
    from matplotlib.gridspec import GridSpec

    n_params = len(param_names)
    ncols = min(6, n_params)
    nrows = int(np.ceil(n_params / ncols))

    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=float(scan_values[0]), vmax=float(scan_values[-1]))
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    fig = plt.figure(figsize=(3.0 * ncols + 0.5, 2.5 * nrows))
    gs = GridSpec(
        nrows,
        ncols,
        figure=fig,
        wspace=0.35,
        hspace=0.45,
        right=0.92,
    )

    axes_flat = []
    for row in range(nrows):
        for col in range(ncols):
            axes_flat.append(fig.add_subplot(gs[row, col]))

    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])

    for i, ax in enumerate(axes_flat):
        if i >= n_params:
            ax.set_visible(False)
            continue

        lo, hi = float(prior_bounds[i][0]), float(prior_bounds[i][1])
        grid = np.linspace(lo, hi, 200)

        for j, (samples, val) in enumerate(zip(all_samples, scan_values)):
            col_arr = samples[:, i]
            if col_arr.std() < 1e-10:
                continue
            kde = gaussian_kde(col_arr, bw_method="scott")
            ax.plot(grid, kde(grid), color=cmap(norm(val)), alpha=0.8, linewidth=1.0)

        if ref_angles is not None:
            ax.axvline(ref_angles[i], color="red", linestyle="--", linewidth=0.8)

        ax.set_xlabel(param_names[i], fontsize=14)
        ax.set_xlim(lo, hi)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=14)

    fig.colorbar(sm, cax=cbar_ax, label=nuisance_name)
    cbar_ax.yaxis.label.set_size(14)
    cbar_ax.tick_params(labelsize=14)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved marginal plot to %s", save_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_checkpoints", type=str, nargs="+", required=True)
    parser.add_argument("--truncated_bounds", type=str, required=True)
    parser.add_argument("--dataset_config", type=str, required=True)
    parser.add_argument("--embeddor", type=str, required=True)
    parser.add_argument(
        "--datasets", type=str, required=True, help="Comma-separated training datasets"
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--n_scan", type=int, default=9)
    parser.add_argument("--n_posterior_samples", type=int, default=2000)
    parser.add_argument("--d_omega_slice", type=int, default=None)
    parser.add_argument("--ref_sigma", type=float, default=0.033)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()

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
    prior = hydra.utils.call(cfg.dataset.prior)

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

    obs_image = data.data_obs
    if obs_image is None:
        raise RuntimeError("No observed data found in dataset config")

    interest_prior_bounds = []
    for name in interest_param_names:
        if name in trunc_bounds:
            interest_prior_bounds.append(trunc_bounds[name])
        else:
            idx = data.param_names.index(name)
            b = prior.bounds[idx]
            interest_prior_bounds.append([float(b[0]), float(b[1])])

    raw_param_labels = dict(cfg.dataset.get("param_labels", {}))
    interest_param_labels = [raw_param_labels.get(n, n) for n in interest_param_names]

    ref_angles_interest = None
    if data.ref_angles is not None:
        ref_angles_interest = (
            data.ref_angles[:, interest_indices].cpu().numpy().squeeze(0)
        )

    # Determine sigma scan range from truncated bounds or prior
    sigma_index = data.param_names.index("sigma")
    if "sigma" in trunc_bounds:
        sigma_lo, sigma_hi = trunc_bounds["sigma"]
    else:
        b = prior.bounds[sigma_index]
        sigma_lo, sigma_hi = float(b[0]), float(b[1])

    scan_values = np.linspace(sigma_lo, sigma_hi, args.n_scan).astype(np.float32)

    log.info(
        "Scanning sigma over [%.4g, %.4g] with %d values, "
        "%d posterior samples each, %d model(s)",
        sigma_lo,
        sigma_hi,
        args.n_scan,
        args.n_posterior_samples,
        len(args.model_checkpoints),
    )

    # Load all models
    models = []
    for ckpt_path in args.model_checkpoints:
        model, _, _, _ = load_fm_model(
            ckpt_path, cfg, data, interest_indices, trunc_bounds, device
        )
        models.append(model)
    log.info("Loaded %d ensemble models", len(models))

    n_per_model = args.n_posterior_samples // len(models)

    # Sample at each sigma value
    all_samples = []
    map_interest_list = []
    for idx, sigma_val in enumerate(scan_values):
        model_samples = []
        for model in models:
            with torch.no_grad():
                samples = _euler_sample_fixed_sigma(
                    model,
                    obs_image,
                    float(sigma_val),
                    n_samples=n_per_model,
                    device=device,
                )
            model_samples.append(samples.cpu().numpy())

        combined = np.concatenate(model_samples, axis=0)
        all_samples.append(combined)

        map_sample, _ = _estimate_kde_map(combined)
        map_interest_list.append(map_sample)

        log.info(
            "  [%d/%d] sigma=%.4g → mean interest: %s",
            idx + 1,
            args.n_scan,
            sigma_val,
            np.array2string(combined.mean(axis=0), precision=3, suppress_small=True),
        )

    # Save scan samples for replotting
    meta = dict(
        scan_values=scan_values,
        param_names=np.array(interest_param_names),
        param_labels=np.array(interest_param_labels),
        nuisance_name="sigma",
        nuisance_label=raw_param_labels.get("sigma", "σ"),
    )
    if ref_angles_interest is not None:
        meta["ref_angles"] = np.asarray(ref_angles_interest)
    np.savez(
        output_dir / "nuisance_scan_sigma.npz",
        **meta,
        **{f"samples_{i}": s for i, s in enumerate(all_samples)},
    )

    # Plot marginals
    nuisance_label = raw_param_labels.get("sigma", "σ")
    _plot_nuisance_scan_marginals(
        all_samples=all_samples,
        scan_values=scan_values,
        param_names=interest_param_labels,
        nuisance_name=nuisance_label,
        prior_bounds=interest_prior_bounds,
        save_path=output_dir / "nuisance_scan_sigma_marginals.pdf",
        ref_angles=ref_angles_interest,
    )

    # Build MAP theta array for forward simulation
    n_full = len(data.param_names)
    map_interest = np.array(map_interest_list, dtype=np.float32)
    map_thetas = np.zeros((args.n_scan, n_full), dtype=np.float32)
    map_thetas[:, interest_indices] = map_interest
    for ni in nuisance_indices:
        if data.param_names[ni] == "sigma":
            map_thetas[:, ni] = scan_values
        else:
            mid = (prior.bounds[ni, 0] + prior.bounds[ni, 1]).item() / 2
            map_thetas[:, ni] = mid

    log_prob_ranks = np.arange(1, args.n_scan + 1, dtype=np.float32)

    np.save(output_dir / "sigma_map_thetas.npy", map_thetas)
    np.save(output_dir / "sigma_map_log_probs.npy", log_prob_ranks)
    np.save(output_dir / "sigma_scan_values.npy", scan_values)
    log.info("Saved MAP thetas %s to %s", map_thetas.shape, output_dir)

    # Fixed-ref variant: same interest-param MAPs, sigma pinned to reference
    fixed_sigma_thetas = map_thetas.copy()
    fixed_sigma_thetas[:, sigma_index] = args.ref_sigma
    np.save(output_dir / "sigma_fixed_ref_map_thetas.npy", fixed_sigma_thetas)
    np.save(output_dir / "sigma_fixed_ref_map_log_probs.npy", log_prob_ranks)
    log.info("Saved fixed-sigma (ref=%g) MAP thetas", args.ref_sigma)


if __name__ == "__main__":
    main()
