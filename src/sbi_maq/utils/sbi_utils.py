from copy import deepcopy
import logging
import time
from pathlib import Path
import torch
import numpy as np
from nflows.flows import Flow
from sbi_maq.models.flows import DeconditionedFlow, NuisanceDeconditionedFlow
from sbi_maq.utils.torch_utils import get_device
from typing import Union, Callable, Any
from sbi_maq.utils.train_flow import train_flow
from sbi_maq.data.noise import NoiseConfig
from torch.distributions.distribution import Distribution
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from matplotlib import gridspec
import matplotlib.patches as mpatches

log = logging.getLogger(__name__)


def check_bound(samples, bounds):
    """
    Check if samples are within the specified bounds.
    """
    # TODO: move these to utils
    return ((samples >= bounds[0]) & (samples <= bounds[1])).all()


def is_in_bounds(samples, bounds):
    """
    Check if samples are within the specified bounds.
    """
    for i in range(samples.shape[1]):
        if not check_bound(samples[:, i], bounds[i]):
            log.warning(
                f"Sample is out of bounds for parameter {i} with bounds {bounds[i]}"
                f" max {samples[:, i].max():.2f} min {samples[:, i].min():.2f}"
            )


def pairplot(
    theta_estimates,
    true_angles=None,
    prior_bounds=None,
    labels=None,
    figsize_per_param=2.5,
    hist_bins=30,
    kde_marginal=False,
    plot_contours=True,
    contour_levels=5,
    contour_colors="Blues",
    n_kde_points=10_000,
    true_color="red",
    true_marker="*",
    true_size=200,
    true_tag="Reference value",
    true_tags=None,
    true_colors=None,
    spine_alpha=0.3,
    grid_alpha=0.1,
    binary_mass=False,
):
    """
    Create a custom pairplot with marginals on diagonal and contours above diagonal.

    Args:
        theta_estimates: (N, n_params) array of posterior samples
        true_angles: (n_params,) array of true parameter values (optional)
        prior_bounds: List of (low, high) tuples for each parameter (optional)
        labels: List of parameter names (optional)
        figsize_per_param: Size of each subplot in inches
        hist_bins: Number of bins for marginal histograms
        kde_marginal: Whether to overlay KDE on marginal histograms
        plot_contours: Whether to plot contours in 2D plots
        contour_levels: Number of contour levels for 2D plots
        contour_colors: Colormap for contours
        n_kde_points: Number of points for KDE grid
        true_color: Color for true parameter markers
        true_marker: Marker style for true parameters
        true_size: Size of true parameter markers
        true_tag: Legend tag for true parameters
        spine_alpha: Alpha for subplot spines
        grid_alpha: Alpha for grid lines
        dpi: DPI for saved figure

    Returns:
        fig, axes: Matplotlib figure and axes array
    """

    n_params = theta_estimates.shape[1]

    # Prepare labels
    if labels is None:
        labels = [f"$\\theta_{{{i}}}$" for i in range(n_params)]

    # Handle both (n_params,) and (n_to_plot, n_params) shapes for true_angles
    # Convert numpy arrays to tensors if needed
    if true_angles is not None:
        if isinstance(true_angles, np.ndarray):
            true_angles = torch.from_numpy(true_angles).float()
        if true_angles.dim() == 1:
            true_angles = true_angles.unsqueeze(0)  # Convert to (1, n_params)

    # Normalize true_tags / true_colors: accept single value or list
    if true_tags is not None and not isinstance(true_tags, (list, tuple)):
        true_tags = [true_tags]
    if true_colors is not None and not isinstance(true_colors, (list, tuple)):
        true_colors = [true_colors]

    # Create figure with proper spacing
    fig = plt.figure(
        figsize=(figsize_per_param * n_params, figsize_per_param * n_params)
    )
    gs = gridspec.GridSpec(n_params, n_params, figure=fig, hspace=0.05, wspace=0.05)

    axes = np.empty((n_params, n_params), dtype=object)

    # Create subplots
    for i in range(n_params):
        for j in range(n_params):
            axes[i, j] = fig.add_subplot(gs[i, j])

            if i < j:
                # Upper triangle: 2D contour plots
                x = theta_estimates[:, j]
                y = theta_estimates[:, i]

                # Compute 2D KDE
                if plot_contours:
                    xy = np.vstack([x, y])
                    # Resample if too many points
                    if xy.shape[1] > n_kde_points:
                        idx = np.random.choice(xy.shape[1], n_kde_points, replace=False)
                        xy = xy[:, idx]
                    kde = gaussian_kde(xy)

                    # Create grid for contour
                    if (
                        prior_bounds is not None
                        and j < len(prior_bounds)
                        and i < len(prior_bounds)
                    ):
                        x_min, x_max = prior_bounds[j]
                        y_min, y_max = prior_bounds[i]
                    else:
                        x_min, x_max = x.min(), x.max()
                        y_min, y_max = y.min(), y.max()

                    # Add padding
                    x_range = x_max - x_min
                    y_range = y_max - y_min
                    x_min -= 0.1 * x_range
                    x_max += 0.1 * x_range
                    y_min -= 0.1 * y_range
                    y_max += 0.1 * y_range

                    xx, yy = np.mgrid[x_min:x_max:100j, y_min:y_max:100j]
                    positions = np.vstack([xx.ravel(), yy.ravel()])
                    z = kde(positions).reshape(xx.shape)

                    # Plot filled contours
                    axes[i, j].contourf(
                        xx, yy, z, levels=contour_levels, cmap=contour_colors, alpha=0.6
                    )
                    # Plot contour lines
                    axes[i, j].contour(
                        xx,
                        yy,
                        z,
                        levels=contour_levels,
                        colors="black",
                        alpha=0.3,
                        linewidths=0.5,
                    )

                else:
                    # Plot a 2D histogram if contours are disabled, set empty bins to transparent
                    hist, xedges, yedges = np.histogram2d(
                        x, y, bins=hist_bins, density=True
                    )
                    if binary_mass:
                        hist = np.ma.masked_where(hist == 0, (hist > 0).astype(float))
                    else:
                        hist = np.ma.masked_where(hist == 0, hist)
                    X, Y = np.meshgrid(xedges, yedges)
                    axes[i, j].pcolormesh(
                        X,
                        Y,
                        hist.T,
                        cmap=contour_colors,
                        alpha=0.6,
                        vmin=0,
                        vmax=1 if binary_mass else None,
                    )

                # Plot true value(s)
                if true_angles is not None:
                    for k, true_angle in enumerate(true_angles):
                        _color = (
                            true_colors[k] if true_colors is not None else true_color
                        )
                        axes[i, j].scatter(
                            true_angle[j],
                            true_angle[i],
                            s=true_size,
                            marker=true_marker,
                            color=_color,
                            edgecolors="black",
                            linewidths=1.5,
                            zorder=10,
                        )

            elif i == j:
                # Diagonal: marginal histograms
                data = theta_estimates[:, i]

                # Plot histogram
                axes[i, j].hist(
                    data,
                    bins=hist_bins,
                    density=True,
                    color="steelblue",
                    alpha=0.7,
                    histtype="step",
                    linewidth=0.5,
                )

                # Optionally overlay KDE
                if kde_marginal:
                    if data.size > n_kde_points:
                        data = np.random.choice(data, n_kde_points, replace=False)
                    kde = gaussian_kde(data)
                    if prior_bounds is not None and i < len(prior_bounds):
                        x_min, x_max = prior_bounds[i]
                    else:
                        x_min, x_max = data.min(), data.max()
                    x_range = x_max - x_min
                    x_min -= 0.1 * x_range
                    x_max += 0.1 * x_range

                    x_plot = np.linspace(x_min, x_max, 200)
                    axes[i, j].plot(
                        x_plot, kde(x_plot), color="darkblue", linewidth=2, alpha=0.8
                    )

                # Plot true value(s)
                if true_angles is not None:
                    y_max = axes[i, j].get_ylim()[1]
                    for k, true_angle in enumerate(true_angles):
                        _color = (
                            true_colors[k] if true_colors is not None else true_color
                        )
                        axes[i, j].axvline(
                            true_angle[i],
                            color=_color,
                            linestyle="--",
                            linewidth=2,
                            alpha=0.8,
                        )
                        axes[i, j].scatter(
                            true_angle[i],
                            y_max * 0.95,
                            s=true_size,
                            marker="v",
                            color=_color,
                            edgecolors="black",
                            linewidths=1.5,
                            zorder=10,
                        )

                # Remove y-axis for diagonal
                axes[i, j].set_yticks([])
                axes[i, j].spines["left"].set_visible(False)

            else:
                # Lower triangle: hide
                axes[i, j].axis("off")

            # Styling
            if i < j or i == j:
                axes[i, j].spines["top"].set_alpha(spine_alpha)
                axes[i, j].spines["right"].set_alpha(spine_alpha)
                axes[i, j].spines["bottom"].set_alpha(spine_alpha)
                axes[i, j].spines["left"].set_alpha(spine_alpha)
                axes[i, j].grid(True, alpha=grid_alpha, linestyle="--")
                axes[i, j].tick_params(labelsize=9)

            # Set limits from prior bounds if available
            if prior_bounds is not None:
                if j < len(prior_bounds) and (i < j or i == j):
                    x_min, x_max = prior_bounds[j]
                    x_range = x_max - x_min
                    axes[i, j].set_xlim(x_min - 0.05 * x_range, x_max + 0.05 * x_range)
                if i < len(prior_bounds) and i < j:
                    y_min, y_max = prior_bounds[i]
                    y_range = y_max - y_min
                    axes[i, j].set_ylim(y_min - 0.05 * y_range, y_max + 0.05 * y_range)

            # Labels only on edges
            if i == j:
                axes[i, j].set_xlabel(labels[j], fontsize=11, fontweight="bold")
            else:
                axes[i, j].set_xticklabels([])

            # No y-axis labels anywhere (since we removed left spines from diagonals
            # and want no labels on upper triangle)
            if i < j:
                axes[i, j].set_yticklabels([])

    # Add legend for true parameters if provided
    if true_angles is not None:
        legend_elements = [
            mpatches.Patch(facecolor="steelblue", alpha=0.7, label="Posterior"),
        ]
        if true_tags is not None:
            for k, tag in enumerate(true_tags):
                _color = true_colors[k] if true_colors is not None else true_color
                legend_elements.append(
                    plt.Line2D(
                        [0],
                        [0],
                        marker=true_marker,
                        color="w",
                        markerfacecolor=_color,
                        markersize=12,
                        markeredgecolor="black",
                        markeredgewidth=1.5,
                        label=tag,
                    )
                )
        else:
            legend_elements.append(
                plt.Line2D(
                    [0],
                    [0],
                    marker=true_marker,
                    color="w",
                    markerfacecolor=true_color,
                    markersize=12,
                    markeredgecolor="black",
                    markeredgewidth=1.5,
                    label=true_tag,
                )
            )
        fig.legend(
            handles=legend_elements,
            loc="center",
            fontsize=20,
            bbox_to_anchor=(0.25, 0.25),
            frameon=False,
        )

    return fig, axes


def scatter_pairplot(
    theta_estimates,
    true_angles=None,
    prior_bounds=None,
    labels=None,
    figsize_per_param=2.5,
    true_color="red",
    true_marker="*",
    true_size=200,
    true_tag="Reference value",
    spine_alpha=0.3,
    grid_alpha=0.1,
    scatter_color="steelblue",
    scatter_alpha=0.6,
    scatter_size=20,
):
    """
    Pairplot variant using raw scatter for 2D panels and a rug plot for diagonals.
    Intended for small sample counts (< ~500) where histograms/KDE are uninformative.

    Args:
        theta_estimates: (N, n_params) array of samples
        true_angles: (n_params,) or (M, n_params) array of reference values (optional)
        prior_bounds: List of (low, high) tuples for axis limits (optional)
        labels: List of parameter names (optional)
        figsize_per_param: Inches per subplot
        true_color: Colour for reference markers
        true_marker: Marker style for reference values
        true_size: Marker size for reference values
        true_tag: Legend label for reference values
        spine_alpha: Alpha for subplot spines
        grid_alpha: Alpha for grid lines
        scatter_color: Colour for sample scatter points
        scatter_alpha: Alpha for sample scatter points
        scatter_size: Size of sample scatter points

    Returns:
        fig, axes: Matplotlib figure and axes array
    """
    n_params = theta_estimates.shape[1]

    if labels is None:
        labels = [f"$\\theta_{{{i}}}$" for i in range(n_params)]

    if true_angles is not None:
        if isinstance(true_angles, np.ndarray):
            true_angles = torch.from_numpy(true_angles).float()
        if true_angles.dim() == 1:
            true_angles = true_angles.unsqueeze(0)

    fig = plt.figure(
        figsize=(figsize_per_param * n_params, figsize_per_param * n_params)
    )
    gs = gridspec.GridSpec(n_params, n_params, figure=fig, hspace=0.05, wspace=0.05)
    axes = np.empty((n_params, n_params), dtype=object)

    for i in range(n_params):
        for j in range(n_params):
            axes[i, j] = fig.add_subplot(gs[i, j])

            if i < j:
                # Upper triangle: raw scatter
                axes[i, j].scatter(
                    theta_estimates[:, j],
                    theta_estimates[:, i],
                    s=scatter_size,
                    alpha=scatter_alpha,
                    color=scatter_color,
                    linewidths=0,
                )
                if true_angles is not None:
                    for true_angle in true_angles:
                        axes[i, j].scatter(
                            true_angle[j],
                            true_angle[i],
                            s=true_size,
                            marker=true_marker,
                            color=true_color,
                            edgecolors="black",
                            linewidths=1.5,
                            zorder=10,
                        )

            elif i == j:
                # Diagonal: rug plot
                axes[i, j].eventplot(
                    theta_estimates[:, i],
                    orientation="horizontal",
                    colors=scatter_color,
                    alpha=scatter_alpha,
                    linewidths=0.8,
                )
                if true_angles is not None:
                    for true_angle in true_angles:
                        axes[i, j].axvline(
                            true_angle[i],
                            color=true_color,
                            linestyle="--",
                            linewidth=2,
                            alpha=0.8,
                        )
                        axes[i, j].scatter(
                            true_angle[i],
                            axes[i, j].get_ylim()[1] * 0.95,
                            s=true_size,
                            marker="v",
                            color=true_color,
                            edgecolors="black",
                            linewidths=1.5,
                            zorder=10,
                        )
                axes[i, j].set_yticks([])
                axes[i, j].spines["left"].set_visible(False)

            else:
                axes[i, j].axis("off")

            if i <= j:
                axes[i, j].spines["top"].set_alpha(spine_alpha)
                axes[i, j].spines["right"].set_alpha(spine_alpha)
                axes[i, j].spines["bottom"].set_alpha(spine_alpha)
                axes[i, j].spines["left"].set_alpha(spine_alpha)
                axes[i, j].grid(True, alpha=grid_alpha, linestyle="--")
                axes[i, j].tick_params(labelsize=9)

            if prior_bounds is not None:
                if j < len(prior_bounds) and (i <= j):
                    x_min, x_max = prior_bounds[j]
                    x_range = x_max - x_min
                    axes[i, j].set_xlim(x_min - 0.05 * x_range, x_max + 0.05 * x_range)
                if i < len(prior_bounds) and i < j:
                    y_min, y_max = prior_bounds[i]
                    y_range = y_max - y_min
                    axes[i, j].set_ylim(y_min - 0.05 * y_range, y_max + 0.05 * y_range)

            if i == j:
                axes[i, j].set_xlabel(labels[j], fontsize=11, fontweight="bold")
            else:
                axes[i, j].set_xticklabels([])

            if i < j:
                axes[i, j].set_yticklabels([])

    if true_angles is not None:
        legend_elements = [
            mpatches.Patch(facecolor=scatter_color, alpha=0.7, label="Samples"),
            plt.Line2D(
                [0],
                [0],
                marker=true_marker,
                color="w",
                markerfacecolor=true_color,
                markersize=12,
                markeredgecolor="black",
                markeredgewidth=1.5,
                label=true_tag,
            ),
        ]
        fig.legend(
            handles=legend_elements,
            loc="center",
            fontsize=20,
            bbox_to_anchor=(0.25, 0.25),
            frameon=False,
        )

    return fig, axes


def plot_posterior(
    theta_estimates,
    prior_bounds,
    true_angles,
    measure_dir,
    labels=None,
    prior_samples=None,
    prior_weights=None,
    true_tag="Reference value",
):
    if torch.is_tensor(theta_estimates):
        theta_estimates = theta_estimates.cpu().numpy()
    if torch.is_tensor(prior_samples):
        prior_samples = prior_samples.cpu().numpy()
    if torch.is_tensor(prior_bounds):
        prior_bounds = prior_bounds.cpu().numpy()
    # If the samples exceed the prior bounds return a warning
    is_in_bounds(theta_estimates, prior_bounds)

    # # Plot the posterior estimates with contours
    # fig, axes = pairplot(
    #     theta_estimates,
    #     true_angles.cpu().numpy().squeeze(),
    #     labels=labels,
    #     prior_bounds=prior_bounds,
    #     kde_marginal=False,
    #     plot_contours=True,
    #     true_tag=true_tag,
    # )
    # # NOTE: leave this name unchanged for compatibility with workflow.
    # fig.savefig(measure_dir / "posterior_theta_sbi.pdf", bbox_inches="tight")
    # plt.close(fig)
    # Plot the posterior estimates without contours
    fig, axes = pairplot(
        theta_estimates,
        np.atleast_2d(true_angles.cpu().numpy().squeeze()),
        labels=labels,
        prior_bounds=prior_bounds,
        kde_marginal=False,
        plot_contours=False,
        true_tag=true_tag,
    )
    fig.savefig(
        measure_dir / "posterior_theta_sbi_no_contours.pdf", bbox_inches="tight"
    )
    plt.close(fig)

    # Plot all of the marginals
    hist_dir = measure_dir / "marginal_posteriors"
    hist_dir.mkdir(parents=True, exist_ok=True)
    for i in range(theta_estimates.shape[1]):
        plt.figure()
        # Compute shared bins based on combined data range
        if prior_samples is not None:
            combined_data = np.concatenate([theta_estimates[:, i], prior_samples[:, i]])
            bins = np.histogram_bin_edges(combined_data, bins=30)
        else:
            bins = 30
        # Plot marginal posterior
        plt.hist(
            theta_estimates[:, i],
            bins=bins,
            density=True,
            alpha=0.7,
            color="blue",
            label="Marginal Posterior",
            histtype="step",
        )
        if prior_samples is not None:
            # Plot marginal prior
            plt.hist(
                prior_samples[:, i],
                bins=bins,
                density=True,
                alpha=0.7,
                color="green",
                label="Prior",
                histtype="step",
                weights=prior_weights if prior_weights is not None else None,
            )
        plt.axvline(
            true_angles.reshape(-1)[i].item(),
            color="red",
            linestyle="dashed",
            linewidth=2,
            label="True Value",
        )
        plt.xlabel(labels[i] if labels is not None else f"Parameter {i}")
        plt.ylabel("Density")
        plt.legend(frameon=False)
        plt.savefig(hist_dir / f"param_{i}.png", bbox_inches="tight")
        plt.close()


def plot_posterior_mass(
    theta_estimates,
    prior_bounds,
    true_angles,
    measure_dir,
    labels=None,
    true_tag="Reference value",
):
    """Corner plot showing binary mass: every non-zero 2D histogram bin is marked
    with a flat color; zero bins are transparent. No density gradient."""
    if torch.is_tensor(theta_estimates):
        theta_estimates = theta_estimates.cpu().numpy()
    if torch.is_tensor(prior_bounds):
        prior_bounds = prior_bounds.cpu().numpy()
    is_in_bounds(theta_estimates, prior_bounds)

    fig, axes = pairplot(
        theta_estimates,
        true_angles.cpu().numpy().squeeze(),
        labels=labels,
        prior_bounds=prior_bounds,
        kde_marginal=False,
        plot_contours=False,
        binary_mass=True,
        true_tag=true_tag,
    )
    fig.savefig(measure_dir / "posterior_theta_sbi_mass.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_marginal_posterior(
    theta_estimates,
    prior_bounds,
    true_angle,
    measure_dir,
    label=None,
    prior_samples=None,
    prior_weights=None,
):
    """Simple single-panel histogram for a 1D marginal posterior."""
    if torch.is_tensor(theta_estimates):
        theta_estimates = theta_estimates.cpu().numpy()
    theta_estimates = np.asarray(theta_estimates).ravel()

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(
        theta_estimates,
        bins=50,
        density=True,
        color="darkblue",
        histtype="step",
        label="Posterior",
    )
    if prior_samples is not None:
        prior_samples = np.asarray(prior_samples).ravel()
        ax.hist(
            prior_samples,
            bins=50,
            density=True,
            color="green",
            histtype="step",
            weights=prior_weights,
            label="Prior",
            alpha=0.7,
        )
    if true_angle is not None:
        if torch.is_tensor(true_angle):
            true_angle = true_angle.cpu().item()
        ax.axvline(
            float(np.asarray(true_angle).ravel()[0]),
            color="red",
            linestyle="--",
            linewidth=2,
            label="True value",
        )
    if prior_bounds is not None:
        bounds = np.asarray(prior_bounds).ravel()
        ax.set_xlim(bounds[0], bounds[1])
    ax.set_xlabel(label or "Parameter")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(measure_dir / "marginal_posterior.pdf", bbox_inches="tight")
    plt.close(fig)


def run_sbi(
    model: Flow,
    data: Union[dict[str, torch.Tensor], torch.Tensor],
    thetas: torch.Tensor,
    weights: torch.Tensor,
    sbi_bs: int = 512,
    sbi_lr: float = 1e-3,
    max_epochs: int = 100,
    stop_after_epochs: int = 20,
    validation_fraction: float = 0.2,
    measure_dir: Path = Path("measurements"),
    prior_bounds: list = [0, 1],
    true_angles: torch.Tensor = None,
    data_obs: Union[dict[str, torch.Tensor], torch.Tensor] = None,
    from_scratch: bool = True,
    labels: list = None,
    n_theta: int = 20_000,
    nuisance_labels: torch.Tensor | None = None,
    nuisance_prior: Distribution | None = None,
    interest_bounds: torch.Tensor | None = None,
    skip_plot: bool = False,
    wandb_run=None,
    noise_config: NoiseConfig | None = None,
    norm: str = "none",
    mask_stack: "torch.Tensor | None" = None,
    always_apply_mask: bool = False,
    mask_id_obs: int = 0,
    gap_threshold: float | None = None,
    encoder_lr_factor: float = 0.1,
    encoder_warmup_frac: float = 0.25,
    encoder_weight_decay: float = 0.01,
):
    """Train a normalizing flow posterior and sample from it.

    When ``nuisance_labels`` is provided the flow models p(θ_interest | x, θ_nuisance).
    Posterior samples are obtained by marginalizing over nuisance via the prior.

    Args:
        nuisance_labels:  [N, n_nuisance] nuisance parameter values for each training
                          sample.  Must be supplied together with ``nuisance_prior``.
        nuisance_prior:   Distribution over nuisance parameters; used to draw nuisance
                          values at inference time when none are supplied.
        interest_bounds:  [n_interest, 2] tensor of (low, high) for rejection sampling
                          of interest parameters.  If None, no rejection sampling is done.
    """
    # Get the computation device
    device = get_device()
    # If from_scratch is True or model does not exist, train a new model
    log.info("Training SBI posterior from scratch")

    has_nuisance = nuisance_labels is not None

    # Train the inference object
    model, train_set, val_set = train_flow(
        flow=model,
        data=thetas,
        condition=data,
        weights=weights,
        device=device,
        batch_size=sbi_bs,
        lr=sbi_lr,
        max_epochs=max_epochs,
        stop_after_epochs=stop_after_epochs,
        validation_fraction=validation_fraction,
        work_dir=measure_dir,
        from_scratch=from_scratch,
        nuisance=nuisance_labels,
        wandb_run=wandb_run,
        noise_config=noise_config,
        norm=norm,
        mask_stack=mask_stack,
        always_apply_mask=always_apply_mask,
        gap_threshold=gap_threshold,
        encoder_lr_factor=encoder_lr_factor,
        encoder_warmup_frac=encoder_warmup_frac,
        encoder_weight_decay=encoder_weight_decay,
    )
    model.eval()  # Set to eval mode for sampling

    # Generate samples from the posterior
    if data_obs is not None:
        batch_size = 10_000
        all_theta, all_lps = [], []

        # Bundle mask_id with the observation so the encoder knows which mask was applied
        obs_on_device = data_obs.to(device)
        if mask_id_obs > 0:
            _mask_id_tensor = torch.full(
                (obs_on_device.shape[0],), mask_id_obs, dtype=torch.long, device=device
            )
            obs_ctx = (obs_on_device, _mask_id_tensor)
        else:
            obs_ctx = obs_on_device

        if has_nuisance:
            # Build a NuisanceDeconditionedFlow that fixes the observation embedding
            # and marginalizes over nuisance by drawing from the prior
            nuisance_dcflow = NuisanceDeconditionedFlow(
                flow=model,
                obs_condition=obs_ctx,
                nuisance_encoder=model._embedding_net,
                nuisance_prior=nuisance_prior,
                interest_bounds=interest_bounds,
            )
            with torch.no_grad():
                for start in range(0, n_theta, batch_size):
                    n_batch = min(batch_size, n_theta - start)
                    t, lp = nuisance_dcflow.sample_and_log_prob(n_batch)
                    all_theta.append(t.cpu())
                    all_lps.append(lp.cpu())
            theta_estimates = torch.cat(all_theta, dim=0).numpy()
            lps = torch.cat(all_lps, dim=0).numpy()
        else:
            with torch.no_grad():
                for start in range(0, n_theta, batch_size):
                    n_batch = min(batch_size, n_theta - start)
                    t, lp = model.sample_and_log_prob(n_batch, context=obs_ctx)
                    all_theta.append(t.cpu())
                    all_lps.append(lp.cpu())
            theta_estimates = torch.cat(all_theta, dim=1).numpy().squeeze(0)
            lps = torch.cat(all_lps, dim=1).numpy().squeeze(0)

        if not skip_plot:
            plot_posterior(
                theta_estimates,
                prior_bounds,
                true_angles,
                measure_dir,
                labels=labels,
                prior_samples=thetas.numpy(),
                prior_weights=weights.numpy(),
            )
            log.info(f"Saved posterior plots to {measure_dir}")
    else:
        theta_estimates = None
        lps = None

    return model, theta_estimates, lps, train_set, val_set


def log_dataset_stats(data, logger=None):
    """
    Log statistics about a dataset including effective sample size and parameter info.

    Args:
        data: Dataset object with attributes:
            - weights: Sample weights (torch.Tensor)
            - images: Image data (torch.Tensor)
            - labels: Parameter labels (torch.Tensor)
        logger: Optional logger instance. If None, uses the module logger.
    """
    if logger is None:
        logger = log

    # Calculate effective sample size
    ess = (data.weights.sum() ** 2) / (data.weights**2).sum()
    ess_percent = ess / len(data.labels) * 100

    # Get unique parameter sets
    unique_params = np.unique(data.labels.numpy(), axis=0)

    # Log all statistics
    logger.info("\nCombined dataset:")
    logger.info(f"  Effective sample size: {ess:.1f} ({ess_percent:.1f}%)")
    logger.info(f"  Loaded {len(data.labels)} total samples.")
    logger.info(f"  Labels shape: {data.labels.shape}")
    logger.info(f"  Number of unique parameter sets: {len(unique_params)}")


def extract_prior_bounds(labels):
    """
    Extract prior bounds from label data.

    Args:
        labels: Parameter labels tensor

    Returns:
        List of (min, max) tuples for each parameter
    """
    low = labels.min(0)[0]
    high = labels.max(0)[0]
    return [(low[i].item(), high[i].item()) for i in range(len(low))]


def compute_log_probs(
    posterior,
    labels: torch.Tensor,
    context,
    device: torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    """
    Compute log probabilities for all samples under the posterior.

    Args:
        posterior: Posterior model with log_prob method.
        labels:    Parameter labels [N, D] (interest params only when nuisance is used).
        context:   Either a single observation tensor (broadcast to all samples) or a
                   (obs, nuisance_labels) tuple where nuisance_labels is [N, n_nuisance]
                   and is batched alongside labels.
        device:    Device to compute on.
        batch_size: Batch size for processing (to avoid OOM).

    Returns:
        Log probabilities for all samples [N].
    """
    with torch.no_grad():
        all_log_probs = []

        if isinstance(context, tuple):
            # Nuisance case: obs is fixed, nuisance varies per sample
            obs_context, nuisance_labels = context
            dataset = torch.utils.data.TensorDataset(labels, nuisance_labels)
            dataloader = torch.utils.data.DataLoader(
                dataset, batch_size=batch_size, shuffle=False
            )
            for batch_labels, batch_nuisance in dataloader:
                ctx = (
                    obs_context.repeat_interleave(batch_labels.size(0), dim=0).to(
                        device
                    ),
                    batch_nuisance.to(device),
                )
                log_probs = posterior._log_prob(batch_labels.to(device), context=ctx)
                all_log_probs.append(log_probs.cpu())
        else:
            # Standard case: obs is a single tensor broadcast to all samples
            dataloader = torch.utils.data.DataLoader(
                labels, batch_size=batch_size, shuffle=False
            )
            for batch_labels in dataloader:
                log_probs = posterior._log_prob(
                    batch_labels.to(device),
                    context=context.repeat_interleave(batch_labels.size(0), dim=0).to(
                        device
                    ),
                )
                all_log_probs.append(log_probs.cpu())

        return torch.cat(all_log_probs, dim=0)


def _threshold_single_flow(
    deconditioned_flow,
    quantile: float,
    num_samples_to_estimate_support: int,
    max_sample: int,
    prior_bounds: list,
    n_bins: int,
) -> tuple[float, list | None]:
    """Estimate the log-prob threshold and marginal bounds for one deconditioned flow.

    Returns (log_prob_threshold, marginal_bounds) where marginal_bounds is a list of
    (low, high) per parameter (or None if prior_bounds is None).
    """
    if prior_bounds is not None:
        n_params = len(prior_bounds)
        max_logprob_bins = [
            torch.full((n_bins,), float("-inf")) for _ in range(n_params)
        ]

    all_log_probs = []
    samples_generated = 0
    while samples_generated < num_samples_to_estimate_support:
        batch_size = min(
            max_sample, num_samples_to_estimate_support - samples_generated
        )
        samples, log_probs = deconditioned_flow.sample_and_log_prob(
            batch_size, context=None
        )
        log_probs_cpu = log_probs.cpu().reshape(-1)
        all_log_probs.append(log_probs_cpu)

        if prior_bounds is not None:
            samples_cpu = samples.cpu().reshape(-1, samples.shape[-1])
            for i, (low, high) in enumerate(prior_bounds):
                bin_idx = (
                    ((samples_cpu[:, i].float() - low) / (high - low) * n_bins)
                    .long()
                    .clamp(0, n_bins - 1)
                )
                max_logprob_bins[i].scatter_reduce_(
                    0, bin_idx, log_probs_cpu, reduce="amax", include_self=True
                )

        del log_probs, log_probs_cpu
        samples_generated += batch_size

    all_lp = torch.cat(all_log_probs, dim=0)
    sorted_lp, _ = torch.sort(all_lp)
    threshold = sorted_lp[int(quantile * len(sorted_lp))].item()

    if prior_bounds is not None:
        marginal_bounds = []
        for i, (low, high) in enumerate(prior_bounds):
            above = (max_logprob_bins[i] >= threshold).nonzero(as_tuple=True)[0]
            if len(above) == 0:
                raise RuntimeError(
                    f"Param {i}: no bins above log_prob_threshold ({threshold:.2f}). "
                    "Check posterior/prior configuration."
                )
            bin_width = (high - low) / n_bins
            bound_low = low + above[0].item() * bin_width
            bound_high = low + (above[-1].item() + 1) * bin_width
            marginal_bounds.append((bound_low, bound_high))
    else:
        marginal_bounds = None

    return threshold, marginal_bounds


def get_density_thresholder(
    posterior: Any,
    data_obs,
    quantile: float = 1e-4,
    num_samples_to_estimate_support: int = 1_000_000,
    max_sample: int = 10_000,
    prior_bounds: list = None,
    n_bins: int = 200,
    deconditioned_flow=None,
    use_dropout: bool = True,
) -> tuple[Callable, list[tuple[float, float]] | None]:
    """Returns density thresholder function and per-parameter marginal bounds.

    Reference:
    Deistler et al. (2022): "Truncated proposals for scalable and hassle-free
    simulation-based inference"

    Draws samples from the posterior to estimate the log-prob threshold corresponding
    to the given quantile. Simultaneously builds per-parameter histograms (if
    prior_bounds provided) to estimate the support of the high-probability region,
    without storing the full sample batch in memory.

    Supports multiple observations: pass ``data_obs`` as a list of tensors to build a
    union thresholder covering the HPR of every observation. A sample θ is accepted if
    it falls in the high-probability region of **any** observation. Marginal bounds are
    returned as a list-of-lists ``marginal_bounds[obs_idx][param_idx]`` in this case.

    Args:
        posterior: Posterior model with sample_and_log_prob and _log_prob methods.
        data_obs:  Single observation tensor, or list of tensors for union support.
                   Ignored for individual observations when ``deconditioned_flow`` is
                   supplied (single-obs case only).
        quantile:  The returned function will be ``True`` for θ within the
                   ``1-quantile`` high-probability region of the distribution.
        num_samples_to_estimate_support: Samples drawn per observation to estimate threshold.
        max_sample: Max batch size (keep small to avoid OOM).
        prior_bounds: List of (low, high) per parameter, used as histogram bin edges.
            If provided, marginal_bounds are returned. If None, returns None.
        n_bins: Number of histogram bins per parameter.
        deconditioned_flow: Pre-built deconditioned flow (single-obs case only). Ignored
            when data_obs is a list. Must implement sample_and_log_prob(n) and
            _log_prob(theta, context=None).

    Returns:
        density_thresholder: Callable — True for theta in the 1-quantile high-prob region.
        marginal_bounds:
            Single obs: List of (low, high) per parameter, or None.
            Multi obs:  List of per-observation bounds lists, or None.
    """
    # Normalize to list for uniform handling
    multi_obs = isinstance(data_obs, list)
    if not multi_obs:
        obs_list = [data_obs]
        flow_list = [deconditioned_flow]
    else:
        obs_list = data_obs
        flow_list = [None] * len(obs_list)

    # Build DeconditionedFlow for each observation if not already provided
    flows = []
    for obs, flow in zip(obs_list, flow_list):
        if flow is None:
            flows.append(
                DeconditionedFlow(posterior, condition=obs, use_dropout=use_dropout)
            )
        else:
            flows.append(flow)

    # Estimate threshold and marginal bounds separately per observation
    thresholds = []
    per_obs_marginal_bounds = []
    for flow in flows:
        threshold, mb = _threshold_single_flow(
            flow,
            quantile,
            num_samples_to_estimate_support,
            max_sample,
            prior_bounds,
            n_bins,
        )
        thresholds.append(threshold)
        per_obs_marginal_bounds.append(mb)

    # Union thresholder: accept θ if it passes the HPR test for ANY observation
    def density_thresholder(theta: torch.Tensor) -> torch.Tensor:
        accepted = torch.zeros(theta.shape[0], dtype=torch.bool, device=theta.device)
        for flow, threshold in zip(flows, thresholds):
            lp = flow._log_prob(theta, context=None)
            accepted = accepted | (lp > threshold)
        return accepted

    # Return format matches input format for backward compatibility
    if not multi_obs:
        return density_thresholder, per_obs_marginal_bounds[0]
    else:
        return density_thresholder, per_obs_marginal_bounds


class UniformPrior:
    def __init__(self, bounds, device):
        # TODO: do better than this
        self.bounds = bounds
        self.device = device

    def _sample(self, sample_shape):
        samples = []
        for low, high in self.bounds:
            samples.append(
                torch.rand(sample_shape, device=self.device) * (high - low) + low
            )
        return torch.stack(samples, dim=-1)

    def _log_prob(self, theta):
        log_probs = []
        for i in range(theta.shape[1]):
            low, high = self.bounds[i]
            log_prob = torch.where(
                (theta[:, i] >= low) & (theta[:, i] <= high),
                -torch.log(torch.tensor(high - low, device=self.device)),
                torch.tensor(float("-inf"), device=self.device),
            )
            log_probs.append(log_prob)
        return torch.stack(log_probs, dim=-1).sum(dim=-1)


def _estimate_rejection_time(
    prior,
    rejection_fn: Callable,
    device: torch.device,
    n_pilot_batches: int = 5,
    batch_size: int = 200_000,
    target_n_samples: int = 1,
) -> tuple[float, float]:
    """
    Estimate acceptance rate and projected wall-clock time for rejection sampling.

    Runs n_pilot_batches batches through the rejection function, measures throughput,
    and projects how long collecting target_n_samples accepted samples would take.

    Args:
        prior:             Prior distribution with a .sample() method.
        rejection_fn:      Callable: theta -> bool mask (True = accept).
        device:            Compute device for rejection_fn.
        n_pilot_batches:   Number of pilot batches to time.
        batch_size:        Samples per pilot batch.
        target_n_samples:  Desired number of accepted samples for the projection.

    Returns:
        acceptance_rate:         Fraction of candidates accepted (float).
        estimated_total_seconds: Projected seconds to collect target_n_samples.
    """
    total_accepted = 0
    total_elapsed = 0.0
    for _ in range(n_pilot_batches):
        candidates = prior.sample((batch_size,))
        t0 = time.perf_counter()
        mask = rejection_fn(candidates.to(device)).cpu()
        total_elapsed += time.perf_counter() - t0
        total_accepted += int(mask.sum().item())

    acceptance_rate = total_accepted / (n_pilot_batches * batch_size)
    time_per_batch = total_elapsed / n_pilot_batches
    if acceptance_rate == 0:
        return 0.0, float("inf")
    n_batches_needed = target_n_samples / (acceptance_rate * batch_size)
    estimated_total_seconds = n_batches_needed * time_per_batch
    return acceptance_rate, estimated_total_seconds


def _sir_sample(
    posterior,
    prior,
    data_obs: torch.Tensor,
    n_samples: int,
    device: torch.device,
    K: int = 1024,
    deconditioned_flow=None,
    use_dropout: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Sequential Importance Resampling from the posterior truncated to the prior support.

    For each desired output sample, draws K candidates from the approximate posterior
    q_φ(θ|x), computes importance weights w_i = p(θ_i) / q_φ(θ_i|x), normalizes them,
    and resamples one index. Returns exact samples from the truncated proposal as K → ∞.

    Weights use the log-prior as numerator; candidates outside the prior support receive
    weight 0 (log-prior = -inf). The Effective Sample Size (ESS) per call diagnoses
    weight degeneracy: low ESS indicates the approximate posterior is too narrow relative
    to the truncated prior and K should be increased.

    Reference: Deistler et al. (2022), Appendix Sec. 6.12.

    Args:
        posterior:          Trained flow model.
        prior:              Prior distribution (for log_prob).
        data_obs:           Observation tensor for conditioning.
        n_samples:          Number of output samples desired.
        device:             Compute device.
        K:                  SIR pool size per output sample (paper recommends K=1024).
        deconditioned_flow: Pre-built DeconditionedFlow; built internally if None.

    Returns:
        samples:     [n_samples, D] sampled parameters.
        log_probs:   [n_samples] prior log-probs at accepted samples.
        diagnostics: Dict with 'mean_ess', 'min_ess', 'frac_low_ess', 'ess_per_call'.
    """
    if deconditioned_flow is None:
        deconditioned_flow = DeconditionedFlow(
            posterior, condition=data_obs, use_dropout=use_dropout
        )

    all_samples = []
    all_log_probs = []
    ess_per_call = []

    with torch.no_grad():
        # Process in chunks to avoid drawing n_samples*K candidates at once (OOM risk)
        chunk = min(n_samples, max(1, 8192 // K))
        remaining = n_samples
        while remaining > 0:
            n_chunk = min(chunk, remaining)
            # Draw n_chunk * K candidates: [n_chunk * K, D]
            candidates, log_q = deconditioned_flow.sample_and_log_prob(n_chunk * K)
            candidates = candidates.reshape(n_chunk, K, -1)
            log_q = log_q.reshape(n_chunk, K)

            # Log-prior for each candidate; -inf outside support
            log_p = prior.log_prob(candidates.reshape(-1, candidates.shape[-1]).cpu())
            log_p = log_p.reshape(n_chunk, K).to(device)

            # Importance weights in log-space: w ∝ p(θ) / q(θ|x)
            log_w = log_p - log_q
            # Normalize per row
            log_w = log_w - torch.logsumexp(log_w, dim=1, keepdim=True)
            w = log_w.exp()  # [n_chunk, K], rows sum to 1

            # ESS per SIR call: 1 / sum(w_i^2)
            ess = 1.0 / (w**2).sum(dim=1)  # [n_chunk]
            ess_per_call.append(ess.cpu())

            # Resample one index per row
            indices = torch.multinomial(w, num_samples=1).squeeze(1)  # [n_chunk]
            selected = candidates[
                torch.arange(n_chunk, device=device), indices
            ]  # [n_chunk, D]
            selected_lp = log_p[torch.arange(n_chunk, device=device), indices]

            all_samples.append(selected.cpu())
            all_log_probs.append(selected_lp.cpu())
            remaining -= n_chunk

    samples = torch.cat(all_samples, dim=0)
    log_probs = torch.cat(all_log_probs, dim=0)
    ess_all = torch.cat(ess_per_call)

    diagnostics = {
        "mean_ess": ess_all.mean().item(),
        "min_ess": ess_all.min().item(),
        "frac_low_ess": (ess_all < K / 10).float().mean().item(),
        "ess_per_call": ess_all,
    }
    return samples, log_probs, diagnostics


_REJECTION_TIMEOUT_SECONDS = 60 * 60  # 60 minutes


def get_proposal_thetas(
    posterior,
    n_samples: int,
    device: torch.device,
    prior: Distribution,
    data_obs=None,
    use_adaptive_bounds: bool = True,
    margin_fraction: float = 0.05,
    sir_K: int = 1024,
    rejection_timeout_seconds: float = _REJECTION_TIMEOUT_SECONDS,
    deconditioned_flow=None,
    use_dropout: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Sample proposal thetas via rejection sampling from the prior (TNS approach),
    with automatic fallback to SIR when rejection sampling is too slow.

    First runs a short pilot (5 batches) to estimate the rejection sampling acceptance
    rate and project wall-clock time. If the projected time exceeds
    ``rejection_timeout_seconds`` (default 30 min), falls back to SIR with K=sir_K
    (paper recommends K=1024).

    Args:
        posterior:           Trained posterior model.
        n_samples:           Number of proposal samples to generate.
        device:              Device to compute on.
        prior:               Prior distribution over parameters.
        data_obs:            Observation(s) for conditioning. Pass a list of tensors to
                             target the union of HPRs for multiple observations.
        use_adaptive_bounds: Use tight per-parameter bounds estimated from posterior.
        margin_fraction:     Padding added to each side of the estimated bounds.
        sir_K:               SIR pool size when falling back (paper recommends 1024).
        rejection_timeout_seconds: Projected-time threshold for falling back to SIR.

    Returns:
        proposal_thetas:    [n_samples, n_params] proposal parameter samples.
        proposal_log_probs: Log probabilities under the prior [n_samples].
        diagnostics:        Empty dict if rejection sampling was used; SIR ESS stats
                            ('mean_ess', 'min_ess', 'frac_low_ess', 'ess_per_call')
                            if SIR was used.
    """
    # Normalize prior.bounds to list of (float, float) tuples
    if hasattr(prior.bounds, "shape"):
        effective_prior_bounds_list = [
            (prior.bounds[i, 0].item(), prior.bounds[i, 1].item())
            for i in range(prior.bounds.shape[0])
        ]
    else:
        effective_prior_bounds_list = prior.bounds

    # Build DeconditionedFlow(s) once — reused by get_density_thresholder and _sir_sample
    if deconditioned_flow is not None:
        dcflow = deconditioned_flow
        sir_dcflow = deconditioned_flow
        sir_data_obs = data_obs if not isinstance(data_obs, list) else data_obs[0]
    elif isinstance(data_obs, list):
        # Move all observations to device so DeconditionedFlow (built inside
        # get_density_thresholder) can run the embedding net without device mismatch.
        data_obs = [obs.to(device) for obs in data_obs]
        dcflow = None  # multi-obs: get_density_thresholder builds flows internally
        sir_data_obs = data_obs[0]  # SIR conditions on first obs (most constraining)
        sir_dcflow = DeconditionedFlow(
            posterior, condition=data_obs[0], use_dropout=use_dropout
        )
    else:
        dcflow = DeconditionedFlow(
            posterior, condition=data_obs.to(device), use_dropout=use_dropout
        )
        sir_data_obs = data_obs
        sir_dcflow = dcflow

    with torch.no_grad():
        rejection_fn, marginal_bounds = get_density_thresholder(
            posterior,
            data_obs=data_obs,
            quantile=1e-4,
            max_sample=200_000,
            num_samples_to_estimate_support=10_000_000,
            prior_bounds=effective_prior_bounds_list if use_adaptive_bounds else None,
            deconditioned_flow=dcflow,
            use_dropout=use_dropout,
        )

        if use_adaptive_bounds and marginal_bounds is not None:
            if isinstance(marginal_bounds[0], list):
                # Multi-obs: marginal_bounds is list of per-obs bounds; take union
                n_params = len(marginal_bounds[0])
                union_bounds = []
                for p in range(n_params):
                    low = min(b[p][0] for b in marginal_bounds)
                    high = max(b[p][1] for b in marginal_bounds)
                    union_bounds.append((low, high))
                marginal_bounds_for_pilot = union_bounds
            else:
                marginal_bounds_for_pilot = marginal_bounds

            proposal_bounds = []
            for i, (low, high) in enumerate(marginal_bounds_for_pilot):
                margin = (high - low) * margin_fraction
                prior_low, prior_high = effective_prior_bounds_list[i]
                low = max(low - margin, prior_low)
                high = min(high + margin, prior_high)
                reduction = (1 - (high - low) / (prior_high - prior_low)) * 100
                log.info(
                    f"Param {i}: [{low:.4f}, {high:.4f}] "
                    f"(prior: [{prior_low:.4f}, {prior_high:.4f}], reduction: {reduction:.1f}%)"
                )
                proposal_bounds.append((low, high))
            proposal_prior = deepcopy(prior)
            proposal_prior.bounds = proposal_bounds
        else:
            proposal_prior = prior

        # Pilot: estimate acceptance rate and project total wall-clock time
        acceptance_rate, estimated_seconds = _estimate_rejection_time(
            proposal_prior, rejection_fn, device, target_n_samples=n_samples
        )
        log.info(
            f"Pilot rejection sampling: acceptance_rate={acceptance_rate:.4f}, "
            f"estimated_time={estimated_seconds / 60:.1f} min"
        )

        if estimated_seconds > rejection_timeout_seconds:
            log.warning(
                f"Rejection sampling projected to take {estimated_seconds / 60:.1f} min "
                f"(limit {rejection_timeout_seconds / 60:.0f} min). Falling back to SIR "
                f"(K={sir_K})."
            )
            proposal_thetas, proposal_log_probs, sir_diag = _sir_sample(
                posterior,
                prior,
                sir_data_obs,
                n_samples,
                device,
                K=sir_K,
                deconditioned_flow=sir_dcflow,
                use_dropout=use_dropout,
            )
            log.info(
                f"SIR diagnostics: mean_ess={sir_diag['mean_ess']:.1f}, "
                f"min_ess={sir_diag['min_ess']:.1f}, "
                f"frac_low_ess={sir_diag['frac_low_ess']:.3f}"
            )
            return proposal_thetas, proposal_log_probs, sir_diag

        # Rejection sampling path
        proposal_thetas = []
        proposal_log_probs = []
        batch_size = 200_000
        total_samples = 0
        while total_samples < n_samples:
            batch_samples = proposal_prior.sample((batch_size,))
            batch_log_probs = prior.log_prob(batch_samples)
            accept_mask = rejection_fn(batch_samples.to(device)).cpu()
            accepted_samples = batch_samples[accept_mask]
            accepted_log_probs = batch_log_probs[accept_mask]
            proposal_thetas.append(accepted_samples.cpu())
            proposal_log_probs.append(accepted_log_probs.cpu())
            del (
                batch_samples,
                batch_log_probs,
                accept_mask,
                accepted_samples,
                accepted_log_probs,
            )
            total_samples += proposal_thetas[-1].shape[0]

        proposal_thetas = torch.cat(proposal_thetas, dim=0)[:n_samples]
        proposal_log_probs = torch.cat(proposal_log_probs, dim=0)[:n_samples]

    return proposal_thetas, proposal_log_probs, {}


def find_posterior_peaks(
    posterior,
    context=None,
    nuisance=None,
    lr=1e-3,
    n_steps=100,
    atol=1e-3,
    n_restarts=50,
    n_log_prob_avg=50,
    device="cuda",
    workdir=None,
):
    """
    Find local maxima of posterior using gradient-based optimization (Adam).

    Uses Adam (compatible with stochastic MC-dropout objectives) and averages
    log-prob over multiple forward passes for stable peak ranking.

    Args:
        posterior: Deconditioned flow (DeconditionedFlow or NuisanceDeconditionedFlow).
        context:   Context for DeconditionedFlow._log_prob (ignored by nuisance variant).
        nuisance:  Fixed nuisance tensor for NuisanceDeconditionedFlow. When provided,
                   peaks are found at this fixed nuisance value.
        lr:        Adam learning rate.
        n_steps:   Optimization steps per restart.
        atol:      Tolerance for duplicate peak detection.
        n_restarts: Number of random restarts.
        n_log_prob_avg: Number of forward passes to average for final peak ranking.
        device:    Computation device.
        workdir:   Directory to save loss curves (optional).

    Returns:
        peaks: Tensor of shape (n_unique_peaks, n_params) with peak locations
        log_probs: Tensor of shape (n_unique_peaks,) with log probabilities at peaks
    """
    if nuisance is not None:
        nuisance = nuisance.to(device)

    peaks = []
    losses = []
    lps = []

    for _ in range(n_restarts):
        with torch.no_grad():
            theta = posterior.sample(1, nuisance=nuisance).to(device).squeeze(0)
        theta.requires_grad = True

        optimizer = torch.optim.Adam([theta], lr=lr)
        loss_local = []

        for _step in range(n_steps):
            optimizer.zero_grad()
            loss = -posterior._log_prob(theta, context=context, nuisance=nuisance)
            loss.backward()
            optimizer.step()
            loss_local.append(loss.item())

        # Rank peaks by averaged log-prob (stable under stochastic dropout)
        with torch.no_grad():
            avg_lp = (
                torch.stack(
                    [
                        posterior._log_prob(
                            theta.detach(), context=context, nuisance=nuisance
                        )
                        for _ in range(n_log_prob_avg)
                    ]
                )
                .mean()
                .item()
            )

        peak = theta.detach().cpu().view(1, -1)
        if not torch.isnan(peak).any() and avg_lp == avg_lp:
            peaks.append(peak)
            losses.append(loss_local)
            lps.append(avg_lp)

    if workdir is not None:
        plt.figure(figsize=(8, 5))
        for loss in losses:
            plt.plot(loss, "b-", linewidth=2)
        plt.xlabel("Iteration", fontsize=11)
        plt.ylabel("Loss (negative log probability)", fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(workdir / "restart_losses.png", dpi=150)
        plt.close()

    # Remove duplicates (peaks within tolerance)
    unique_peaks = []
    unique_lps = []
    for peak, lp in zip(peaks, lps):
        is_duplicate = False
        for unique_peak in unique_peaks:
            if torch.allclose(peak, unique_peak, atol=atol):
                is_duplicate = True
                break
        if not is_duplicate:
            unique_peaks.append(peak)
            unique_lps.append(lp)

    if len(unique_peaks) == 0:
        raise RuntimeError(
            "All optimization restarts produced NaN peaks. Consider lowering lr or checking the posterior."
        )

    return torch.cat(unique_peaks, dim=0), torch.tensor(unique_lps)


def select_peaks(
    peaks: torch.Tensor,
    log_probs: torch.Tensor,
    n_peaks: int = 10,
    n_clusters: int = 10,
):
    """
    Select a subset of peaks by clustering and taking the highest log prob peak from each cluster.
    Selected peaks are sorted by log probability (highest first).

    Args:
        peaks: Tensor of shape (n_peaks, n_params) with peak locations
        log_probs: Tensor of shape (n_peaks,) with log probabilities at peaks
        n_peaks: Number of peaks to select
        n_clusters: Number of clusters to use for selection
    Returns:
        selected_peaks: Tensor of shape (n_peaks, n_params) with selected peak locations (sorted by log prob)
    """
    if len(peaks) <= n_peaks:
        # Sort by log prob and return top n_peaks
        sorted_indices = torch.argsort(log_probs, descending=True)
        return peaks[sorted_indices[:n_peaks]], log_probs[sorted_indices[:n_peaks]]

    from sklearn.cluster import KMeans

    # Filter out any NaN-containing peaks before clustering
    valid_mask = ~torch.isnan(peaks).any(dim=1)
    peaks = peaks[valid_mask]
    log_probs = log_probs[valid_mask]

    # Cluster peaks using KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=0).fit(peaks.numpy())
    cluster_labels = torch.from_numpy(kmeans.labels_).long()  # Convert to tensor

    selected_peaks = []
    selected_log_probs = []
    for cluster in range(n_clusters):
        cluster_indices = torch.where(cluster_labels == cluster)[0]
        if len(cluster_indices) == 0:
            continue
        cluster_log_probs = log_probs[cluster_indices]
        best_index = cluster_indices[torch.argmax(cluster_log_probs)]
        selected_peaks.append(peaks[best_index])
        selected_log_probs.append(log_probs[best_index])

    # Stack selected peaks and log probs
    selected_peaks = torch.stack(selected_peaks, dim=0)
    selected_log_probs = torch.stack(selected_log_probs, dim=0)

    # Sort by log probability (descending) and take top n_peaks
    sorted_indices = torch.argsort(selected_log_probs, descending=True)
    selected_peaks = selected_peaks[sorted_indices]
    selected_log_probs = selected_log_probs[sorted_indices]

    return selected_peaks[:n_peaks], selected_log_probs[:n_peaks]
