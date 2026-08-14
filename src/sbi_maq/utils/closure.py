# Scripts for performing SBI closure experiments
import logging
from typing import Dict, List, Optional, Union
import torch
from torch.distributions.distribution import Distribution
import matplotlib.pyplot as plt
from sbi_maq.utils.sbi_utils import plot_posterior
from sbi_maq.models.base import NuisanceConcatEncoder
from sbi_maq.data.noise import NoiseConfig, apply_noise
from pathlib import Path

log = logging.getLogger(__name__)


def _sample_marginal_posterior(
    posterior,
    img_context: Union[torch.Tensor, Dict[str, torch.Tensor]],
    nuisance_prior: Distribution,
    nuisance_indices: List[int],
    n_samples: int,
    device: torch.device,
    use_dropout: bool = True,
    sub_batch_size: int = 2048,
) -> torch.Tensor:
    """Sample from the marginal posterior p(θ|x) = ∫ p(θ|x,σ) p(σ) dσ.

    For each sample, draws a fresh σ from the nuisance prior and samples θ
    conditioned on (x, σ). When use_dropout=True, re-encodes the observation
    per sub-batch so each embedding is stochastic (MC dropout).

    Returns:
        [n_samples, D_interest] tensor of interest parameter samples.
    """
    encoder = posterior._embedding_net

    if isinstance(img_context, dict):
        obs_input = {k: v.to(device) for k, v in img_context.items()}
    else:
        obs_input = img_context.to(device)

    sigma_samples = nuisance_prior.sample((n_samples,))
    if sigma_samples.ndim == 1:
        sigma_samples = sigma_samples.unsqueeze(-1)
    sigma_samples = sigma_samples.to(device)
    norm_sigma = encoder.normalize_nuisance(sigma_samples)

    all_samples = []
    with torch.no_grad():
        for start in range(0, n_samples, sub_batch_size):
            end = min(start + sub_batch_size, n_samples)
            batch_n = end - start

            if use_dropout:
                if isinstance(obs_input, dict):
                    obs_batch = {
                        k: v.expand(batch_n, *v.shape[1:]) for k, v in obs_input.items()
                    }
                else:
                    obs_batch = obs_input.expand(batch_n, *obs_input.shape[1:])
                obs_emb = encoder.base_encoder(obs_batch)
            else:
                obs_emb = encoder.base_encoder(obs_input).expand(batch_n, -1)

            norm_sigma_batch = norm_sigma[start:end]
            full_context = torch.cat([obs_emb, norm_sigma_batch], dim=-1)

            noise = posterior._distribution.sample(1, context=full_context)
            noise = noise.squeeze(1)
            samples, _ = posterior._transform.inverse(noise, context=full_context)
            all_samples.append(samples.cpu())

    return torch.cat(all_samples, dim=0)


def _sample_with_dropout(
    posterior,
    img_context: Union[torch.Tensor, Dict[str, torch.Tensor]],
    n_samples: int,
    device: torch.device,
    nuisance: Optional[torch.Tensor] = None,
    sub_batch_size: int = 2048,
) -> torch.Tensor:
    """Sample from posterior with MC dropout active on the encoder.

    Re-encodes the observation per sub-batch so each group of samples gets a
    stochastic embedding. For NuisanceConcatEncoder, nuisance is expanded and
    concatenated per batch.
    """
    encoder = posterior._embedding_net

    if isinstance(img_context, dict):
        obs_input = {k: v.to(device) for k, v in img_context.items()}
    else:
        obs_input = img_context.to(device)

    all_samples = []
    with torch.no_grad():
        for start in range(0, n_samples, sub_batch_size):
            end = min(start + sub_batch_size, n_samples)
            batch_n = end - start

            if isinstance(obs_input, dict):
                obs_batch = {
                    k: v.expand(batch_n, *v.shape[1:]) for k, v in obs_input.items()
                }
            else:
                obs_batch = obs_input.expand(batch_n, *obs_input.shape[1:])

            if isinstance(encoder, NuisanceConcatEncoder):
                obs_emb = encoder.base_encoder(obs_batch)
                nuis_expanded = nuisance.expand(batch_n, -1)
                norm_nuis = encoder.normalize_nuisance(nuis_expanded)
                full_context = torch.cat([obs_emb, norm_nuis], dim=-1)
            else:
                full_context = encoder(obs_batch)

            noise = posterior._distribution.sample(1, context=full_context)
            noise = noise.squeeze(1)
            samples, _ = posterior._transform.inverse(noise, context=full_context)
            all_samples.append(samples.cpu())

    return torch.cat(all_samples, dim=0)


def compute_hpd_coverage(
    posterior,
    all_log_probs_star: torch.Tensor,
    contexts: list,
    device: torch.device,
    n_hpd_samples: int = 5000,
    sub_batch_size: int = 1024,
) -> torch.Tensor:
    """
    Compute HPD ranks for N test simulations.

    For each simulation i, draws n_hpd_samples fresh posterior samples, computes their
    log-probs, then ranks the true parameter θ* relative to those samples.

    rank_i = fraction of posterior samples with log_prob < log_prob(θ*|x_i)

    For a perfectly calibrated posterior, ranks are uniform on [0, 1]. A posterior
    that is conservative (broader than truth) has ranks skewed toward 1.

    Args:
        posterior:           Trained flow model.
        all_log_probs_star:  [N] log p(θ*|x) for each test simulation (already computed).
        contexts:            List of N context tensors/tuples used during the closure loop.
        device:              Compute device.
        n_hpd_samples:       Samples drawn per simulation to estimate the rank.
        sub_batch_size:      Sub-batch size for log-prob computation (avoid OOM).

    Returns:
        ranks: [N] tensor of HPD ranks in [0, 1].
    """
    ranks = []
    with torch.no_grad():
        for i, context in enumerate(contexts):
            samples = posterior._sample(n_hpd_samples, context=context).squeeze(0).cpu()

            log_probs_list = []
            for start in range(0, n_hpd_samples, sub_batch_size):
                end = min(start + sub_batch_size, n_hpd_samples)
                batch = samples[start:end]
                n_batch = batch.shape[0]

                if isinstance(context, tuple):
                    img_ctx, nuisance_ctx = context
                    if isinstance(img_ctx, dict):
                        ctx_img = {
                            k: v.repeat_interleave(n_batch, dim=0)
                            for k, v in img_ctx.items()
                        }
                    else:
                        ctx_img = img_ctx.repeat_interleave(n_batch, dim=0)
                    ctx = (ctx_img, nuisance_ctx.repeat_interleave(n_batch, dim=0))
                elif isinstance(context, dict):
                    ctx = {
                        k: v.repeat_interleave(n_batch, dim=0)
                        for k, v in context.items()
                    }
                else:
                    ctx = context.repeat_interleave(n_batch, dim=0)

                lp = posterior._log_prob(batch.to(device), context=ctx)
                log_probs_list.append(lp.cpu())

            log_probs_samples = torch.cat(log_probs_list)
            rank_i = (log_probs_samples < all_log_probs_star[i].cpu()).float().mean()
            ranks.append(rank_i)

    return torch.stack(ranks)


def compute_marginal_ranks(
    all_samples: torch.Tensor,
    true_params: torch.Tensor,
) -> torch.Tensor:
    """
    Compute 1D marginal quantile ranks for each parameter dimension.

    rank[i, d] = fraction of posterior samples[:,d] that are less than true_params[i, d].

    For a calibrated marginal posterior, ranks are uniform on [0, 1] per dimension.
    A dimension where the posterior is too narrow (overconfident) will have ranks
    clustered near 0 or 1. A dimension where it ignores the data and matches the
    prior will appear uniform (conservative or well-calibrated).

    Args:
        all_samples:  [N, n_samples, D] posterior samples for each test case.
        true_params:  [N, D] true parameter values.

    Returns:
        ranks: [N, D] marginal ranks in [0, 1].
    """
    # all_samples: [N, S, D], true_params: [N, D]
    ranks = (all_samples < true_params.unsqueeze(1)).float().mean(dim=1)  # [N, D]
    return ranks


def plot_marginal_calibration(
    marginal_ranks: torch.Tensor,
    measure_dir: Path,
    labels: List[str] = None,
) -> None:
    """
    Plot per-dimension marginal calibration curves (empirical vs nominal CDF).

    Saves marginal_calibration.pdf to measure_dir. Each panel corresponds to one
    parameter dimension. Overconfident dimensions have ranks clustered away from
    the diagonal; dimensions where the posterior ignores the data will look uniform.
    """
    N, D = marginal_ranks.shape
    alpha_levels = torch.linspace(0, 1, 101)

    ncols = min(4, D)
    nrows = (D + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4 * ncols, 4 * nrows), squeeze=False
    )

    for d in range(D):
        row, col = divmod(d, ncols)
        ax = axes[row][col]
        ranks_d = marginal_ranks[:, d]
        empirical = torch.tensor(
            [(ranks_d <= alpha.item()).float().mean().item() for alpha in alpha_levels]
        )
        ax.plot(alpha_levels.numpy(), empirical.numpy(), color="steelblue", lw=2)
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1.5)
        ax.fill_between(
            alpha_levels.numpy(),
            alpha_levels.numpy(),
            empirical.numpy(),
            where=(empirical >= alpha_levels).numpy(),
            alpha=0.15,
            color="green",
        )
        ax.fill_between(
            alpha_levels.numpy(),
            alpha_levels.numpy(),
            empirical.numpy(),
            where=(empirical < alpha_levels).numpy(),
            alpha=0.15,
            color="red",
        )
        title = labels[d] if labels is not None and d < len(labels) else f"dim {d}"
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Nominal", fontsize=8)
        ax.set_ylabel("Empirical", fontsize=8)

    for d in range(D, nrows * ncols):
        row, col = divmod(d, ncols)
        axes[row][col].set_visible(False)

    fig.suptitle(
        "Per-dimension Marginal Coverage (green=conservative, red=overconfident)"
    )
    fig.tight_layout()
    fig.savefig(measure_dir / "marginal_calibration.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_hpd_calibration(
    ranks: torch.Tensor,
    measure_dir: Path,
    warn_overconfidence: bool = True,
) -> None:
    """
    Plot HPD coverage calibration curve (empirical vs nominal).

    Saves hpd_calibration.pdf to measure_dir.

    The empirical coverage at level α is the fraction of test simulations where
    rank ≥ (1 - α), i.e., where θ* falls within the top-α probability mass.
    For TSNPE correctness, this curve should lie on or above the diagonal.
    """
    alpha_levels = torch.linspace(0, 1, 101)
    empirical_coverage = torch.tensor(
        [
            (ranks >= (1.0 - alpha.item())).float().mean().item()
            for alpha in alpha_levels
        ]
    )

    if warn_overconfidence:
        mask = alpha_levels >= 0.9
        high_alpha = alpha_levels[mask]
        high_empirical = empirical_coverage[mask]
        if (high_empirical < high_alpha).any():
            gap = (high_empirical - high_alpha).min().item()
            log.warning(
                "Overconfident posterior: empirical HPD coverage < nominal at α ≥ 0.9 "
                f"(minimum gap = {gap:.3f}). True parameters may be falsely excluded from "
                "the HPR. Do not use this posterior as a TSNPE proposal without investigation."
            )

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(
        alpha_levels.numpy(),
        empirical_coverage.numpy(),
        label="Empirical",
        color="steelblue",
        lw=2,
    )
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Ideal (diagonal)", lw=1.5)
    ax.fill_between(
        alpha_levels.numpy(),
        alpha_levels.numpy(),
        empirical_coverage.numpy(),
        where=(empirical_coverage >= alpha_levels).numpy(),
        alpha=0.15,
        color="green",
        label="Conservative",
    )
    ax.fill_between(
        alpha_levels.numpy(),
        alpha_levels.numpy(),
        empirical_coverage.numpy(),
        where=(empirical_coverage < alpha_levels).numpy(),
        alpha=0.15,
        color="red",
        label="Overconfident",
    )
    ax.set_xlabel("Nominal coverage α")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("HPD Coverage Calibration")
    ax.legend(loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(measure_dir / "hpd_calibration.pdf", bbox_inches="tight")
    plt.close(fig)


def simulation_closure_test(
    posterior,
    sim_images: Union[torch.Tensor, Dict[str, torch.Tensor]],
    sim_params: torch.Tensor,
    device: torch.device,
    labels: List[str],
    prior_bounds: List[Union[float, None]],
    measure_dir: Path,
    n_samples: int = 1000,
    n_hpd_samples: int = 5000,
    quantiles: List[float] = None,
    save_sim: bool = False,
    nuisance_indices: List[int] = None,
    interest_indices: List[int] = None,
    noise_config: Optional[NoiseConfig] = None,
    norm: str = "none",
    nuisance_prior: Optional[Distribution] = None,
    compute_hpd: bool = False,
    use_dropout: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Run simulation-based closure test on posterior.

    For each simulated image, sample from posterior and compute:
    - Equal-tailed credible interval coverage at each quantile level
    - HPD calibration via log-probability ranking (n_hpd_samples controls cost)

    When ``nuisance_indices`` and ``interest_indices`` are supplied and the model
    uses a NuisanceConcatEncoder:
      - If ``nuisance_prior`` is provided, samples are drawn from the marginal
        posterior p(θ|x) = ∫ p(θ|x,σ) p(σ) dσ by drawing a fresh σ ~ prior for
        each posterior sample. This matches the actual inference procedure.
      - If ``nuisance_prior`` is None, falls back to conditioning on the true σ
        from each simulation (legacy behaviour).

    Args:
        posterior: Trained posterior model (raw Flow with NuisanceConcatEncoder).
        sim_images: Simulated images [N, C, H, W].
        sim_params: True parameters for simulations [N, D] (all params).
        device: Computation device.
        n_samples: Number of samples to draw from posterior per image (credible intervals).
        n_hpd_samples: Number of samples drawn per simulation for HPD rank estimation.
        quantiles: Quantile levels for credible regions (default: [0.68, 0.95]).
        measure_dir: Directory to save results.
        prior_bounds: List of (min, max) bounds for each parameter dimension.
        labels: List of parameter names (interest params only when nuisance_indices set).
        save_sim: Whether to save posterior samples for each simulation.
        nuisance_indices: Column indices in sim_params that are nuisance parameters.
        interest_indices: Column indices in sim_params that are interest parameters.
        nuisance_prior: Distribution over nuisance parameters. When provided,
            marginalizes over nuisance instead of conditioning on truth.

    Returns:
        Dict with keys:
            - 'coverage': Coverage per quantile [len(quantiles), N]
            - 'samples': All posterior samples [N, n_samples, D]
            - 'log_probs': Log probs of true params [N]
            - 'hpd_ranks': HPD ranks [N] (uniform on [0,1] for well-calibrated posterior)
    """
    if quantiles is None:
        quantiles = [0.68, 0.95]

    has_nuisance = nuisance_indices is not None and len(nuisance_indices) > 0
    uses_nuisance_context = has_nuisance and isinstance(
        posterior._embedding_net, NuisanceConcatEncoder
    )
    marginalize_nuisance = uses_nuisance_context and nuisance_prior is not None

    if marginalize_nuisance:
        log.info(
            "Marginalizing over nuisance parameters (sampling σ ~ prior per sample)"
        )
    elif uses_nuisance_context:
        log.info(
            "Conditioning on true nuisance values (legacy mode — no nuisance_prior)"
        )

    # Make a directory for these checks
    top_dir = measure_dir / "simulation_closure"
    top_dir.mkdir(parents=True, exist_ok=True)

    # Enable MC dropout on the encoder if requested
    if use_dropout:
        encoder = posterior._embedding_net
        if isinstance(encoder, NuisanceConcatEncoder):
            encoder.base_encoder.train()
        else:
            encoder.train()
        log.info("MC dropout enabled for closure test (encoder in train mode)")

    with torch.no_grad():
        n_sims = len(sim_params)

        all_samples = []
        all_log_probs = []
        all_contexts = []

        _apply_noise = noise_config is not None and noise_config.type != "none"

        for i in range(n_sims):
            # Prepare image context
            if isinstance(sim_images, dict):
                img_context = {
                    key: sim_images[key][i : i + 1].to(device)
                    for key in sim_images.keys()
                }
            else:
                img_context = sim_images[i : i + 1].to(device)

            if _apply_noise:
                if isinstance(img_context, dict):
                    img_context = {
                        k: apply_noise(v.squeeze(0), noise_config, norm).unsqueeze(0)
                        for k, v in img_context.items()
                    }
                else:
                    img_context = apply_noise(
                        img_context.squeeze(0), noise_config, norm
                    ).unsqueeze(0)

            if has_nuisance:
                true_param = sim_params[i : i + 1, interest_indices].to(device)
            else:
                true_param = sim_params[i : i + 1].to(device)

            if marginalize_nuisance:
                # Sample from marginal posterior: draw fresh σ ~ prior per sample
                theta_estimates = _sample_marginal_posterior(
                    posterior,
                    img_context,
                    nuisance_prior,
                    nuisance_indices,
                    n_samples,
                    device,
                    use_dropout=use_dropout,
                )  # [n_samples, D]
                # Store context with a single prior sigma for HPD (approximate)
                sigma_for_hpd = nuisance_prior.sample((1,))
                if sigma_for_hpd.ndim == 1:
                    sigma_for_hpd = sigma_for_hpd.unsqueeze(0)
                context = (img_context, sigma_for_hpd.to(device))
            elif uses_nuisance_context:
                sim_nuisance = sim_params[i : i + 1, nuisance_indices].to(device)
                context = (img_context, sim_nuisance)
                if use_dropout:
                    theta_estimates = _sample_with_dropout(
                        posterior,
                        img_context,
                        n_samples,
                        device,
                        nuisance=sim_nuisance,
                    )
                else:
                    theta_estimates = (
                        posterior._sample(n_samples, context=context).squeeze(0).cpu()
                    )  # [n_samples, D]
            else:
                context = img_context
                if use_dropout:
                    theta_estimates = _sample_with_dropout(
                        posterior,
                        img_context,
                        n_samples,
                        device,
                    )
                else:
                    theta_estimates = (
                        posterior._sample(n_samples, context=context).squeeze(0).cpu()
                    )  # [n_samples, D]

            if compute_hpd:
                all_contexts.append(context)
            all_samples.append(theta_estimates)
            # Save samples if desired
            if save_sim:
                # Make a directory for this simulation
                sim_dir = top_dir / f"sim_{i}"
                sim_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    theta_estimates,
                    sim_dir / "posterior_samples.pt",
                    weights_only=True,
                )

                # Plot the posterior samples with the true parameter (only if saving)
                plot_posterior(
                    theta_estimates,
                    prior_bounds,
                    true_param,
                    sim_dir,
                    labels=labels,
                    true_tag="True value",
                )

            if compute_hpd:
                log_prob = posterior._log_prob(true_param, context=context)
                all_log_probs.append(log_prob.cpu())

        # Stack all results
        all_samples = torch.stack(all_samples, dim=0)  # [N, n_samples, D]
        all_log_probs = (
            torch.cat(all_log_probs, dim=0) if compute_hpd else torch.zeros(n_sims)
        )  # [N]

    # Restore eval mode on encoder
    if use_dropout:
        encoder = posterior._embedding_net
        if isinstance(encoder, NuisanceConcatEncoder):
            encoder.base_encoder.eval()
        else:
            encoder.eval()

    # HPD coverage: separate sampling budget (n_hpd_samples) keeps cost manageable.
    # NOTE: invalid when marginalizing over nuisance (log_prob uses a random σ context,
    # not the marginal log prob). Disabled by default; use marginal ranks instead.
    if compute_hpd:
        hpd_ranks = compute_hpd_coverage(
            posterior,
            all_log_probs_star=all_log_probs,
            contexts=all_contexts,
            device=device,
            n_hpd_samples=n_hpd_samples,
        )
        plot_hpd_calibration(hpd_ranks, top_dir)
    else:
        hpd_ranks = torch.zeros(n_sims)

    # Per-dimension marginal coverage — catches per-parameter overconfidence that
    # the joint HPD test can miss when other dimensions are conservative.
    true_params_stacked = (
        sim_params[:, interest_indices] if has_nuisance else sim_params
    )
    marginal_ranks = compute_marginal_ranks(all_samples, true_params_stacked.cpu())
    plot_marginal_calibration(marginal_ranks, top_dir, labels=labels)

    # Per-parameter coverage from marginal ranks.
    # For level q, a parameter is covered when its rank falls in [(1-q)/2, (1+q)/2].
    # This avoids the joint (.all()) criterion, which gives ~q^D coverage for D parameters.
    coverage = torch.stack(
        [
            ((marginal_ranks >= (1 - q) / 2) & (marginal_ranks <= (1 + q) / 2)).float()
            for q in quantiles
        ]
    )  # [n_q, N, D]

    # log_prob-based joint coverage: simulation covered at level q when HPD rank >= 1-q.
    hpd_coverage = torch.stack(
        [(hpd_ranks >= 1 - q).float() for q in quantiles]
    )  # [n_q, N]

    return {
        "coverage": coverage,  # [n_q, N, D] per-parameter marginal coverage
        "hpd_coverage": hpd_coverage,  # [n_q, N] log_prob-based joint HPD coverage
        "samples": all_samples,
        "log_probs": all_log_probs,
        "hpd_ranks": hpd_ranks,
        "marginal_ranks": marginal_ranks,
        "quantiles": quantiles,
    }
