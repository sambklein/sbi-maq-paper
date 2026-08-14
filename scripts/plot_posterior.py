"""Generate publication-quality posterior pairplot from saved theta estimates.

Saves the full corner grid plus each 2-D off-diagonal panel individually so
that panels can be cherry-picked for a paper.  Two variants are produced:

  • Standard  – axis limits from prior bounds, reference value overlaid.
  • Zoomed    – axis limits from 5/95 % quantiles, no reference overlay.
                Histogram bins are also computed within the quantile window so
                that density is concentrated where the posterior mass lives.
"""

import json
import logging
from pathlib import Path

import hydra
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import gridspec
from omegaconf import DictConfig

from sbi_maq.data.base import SBIDataset
from sbi_maq.utils.model_utils import load_flow
from sbi_maq.utils.plot_utils import (
    RCPARAMS,
    hist2d as _hist2d,
    make_cmap as _make_cmap,
    marginal as _marginal,
    mark_true as _mark_true,
    plot_marginal_grid,
    quantile_bounds,
    style_ax as _style_ax,
)
from sbi_maq.utils.torch_utils import get_device

log = logging.getLogger(__name__)

mpl.rcParams.update(RCPARAMS)


# ---------------------------------------------------------------------------
# Corner grid
# ---------------------------------------------------------------------------


def paper_pairplot(
    samples: np.ndarray,
    param_names: list[str],
    axis_bounds: list[tuple[float, float]],
    true_angles: np.ndarray | None = None,
    bins: int = 60,
    cmap_name: str = "viridis",
    figsize_per_param: float = 2.2,
    true_color: str = "red",
    extra_vlines: list[dict] | None = None,
) -> tuple:
    """Full corner grid.

    Parameters
    ----------
    axis_bounds : list of (lo, hi)
        Axis limits for each parameter; also used as the histogram range so
        that bin density is concentrated within the displayed window.
    true_angles : optional
        If provided, reference marker is overlaid on every panel.
    """
    n = samples.shape[1]
    cmap = _make_cmap(cmap_name)
    fig = plt.figure(figsize=(figsize_per_param * n, figsize_per_param * n))
    gs = gridspec.GridSpec(n, n, figure=fig, hspace=0.05, wspace=0.05)
    axes = np.empty((n, n), dtype=object)

    for i in range(n):
        for j in range(n):
            ax = fig.add_subplot(gs[i, j])
            axes[i, j] = ax
            xb = axis_bounds[j] if axis_bounds else None
            yb = axis_bounds[i] if axis_bounds else None

            if i < j:
                _hist2d(ax, samples[:, j], samples[:, i], bins, cmap, xb, yb)
                if true_angles is not None:
                    _mark_true(ax, true_angles[j], true_angles[i], color=true_color)
                if extra_vlines:
                    for vl in extra_vlines:
                        _mark_true(
                            ax, vl["angles"][j], vl["angles"][i], color=vl["color"]
                        )
                ax.set_xticklabels([])
                ax.set_yticklabels([])
                _style_ax(ax)

            elif i == j:
                _marginal(ax, samples[:, i], bins, xb)
                if true_angles is not None:
                    _mark_true(ax, true_angles[i], color=true_color)
                if extra_vlines:
                    for vl in extra_vlines:
                        _mark_true(ax, vl["angles"][i], color=vl["color"])
                ax.set_xlabel(param_names[j])
                ax.set_yticklabels([])
                _style_ax(ax)

            else:
                ax.axis("off")

            if i != j and i != n - 1:
                ax.set_xticklabels([])

    return fig, axes


# ---------------------------------------------------------------------------
# Individual panel saving
# ---------------------------------------------------------------------------


def save_individual_panels(
    samples: np.ndarray,
    param_names: list[str],
    raw_param_names: list[str],
    axis_bounds: list[tuple[float, float]],
    out_dir: Path,
    true_angles: np.ndarray | None = None,
    bins: int = 60,
    cmap_name: str = "viridis",
    true_color: str = "red",
    extra_vlines: list[dict] | None = None,
):
    """Save each upper-triangle 2-D panel and each diagonal marginal as standalone files."""
    cmap = _make_cmap(cmap_name)
    n = samples.shape[1]
    pdf_dir = out_dir / "pdf"
    png_dir = out_dir / "png"

    # 2-D off-diagonal panels
    for i in range(n):
        for j in range(n):
            if i >= j:
                continue
            xb = axis_bounds[j] if axis_bounds else None
            yb = axis_bounds[i] if axis_bounds else None

            fig, ax = plt.subplots(figsize=(2.5, 2.5))
            _hist2d(ax, samples[:, j], samples[:, i], bins, cmap, xb, yb)
            if true_angles is not None:
                _mark_true(ax, true_angles[j], true_angles[i], color=true_color)
            if extra_vlines:
                for vl in extra_vlines:
                    _mark_true(ax, vl["angles"][j], vl["angles"][i], color=vl["color"])
            ax.set_xlabel(param_names[j])
            ax.set_ylabel(param_names[i])
            _style_ax(ax)

            stem = f"panel_{raw_param_names[i]}_vs_{raw_param_names[j]}"
            _save(fig, pdf_dir / f"{stem}.pdf")
            _save(fig, png_dir / f"{stem}.png")
            plt.close(fig)

    # 1-D marginals
    for i in range(n):
        xb = axis_bounds[i] if axis_bounds else None
        fig, ax = plt.subplots(figsize=(2.5, 2.0))
        _marginal(ax, samples[:, i], bins, xb)
        if true_angles is not None:
            _mark_true(ax, true_angles[i], color=true_color)
        if extra_vlines:
            for vl in extra_vlines:
                _mark_true(ax, vl["angles"][i], color=vl["color"])
        ax.set_xlabel(param_names[i])
        _style_ax(ax)

        stem = f"marginal_{raw_param_names[i]}"
        _save(fig, pdf_dir / f"{stem}.pdf")
        _save(fig, png_dir / f"{stem}.png")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    log.info(f"Saved {path}")


def _run_variant(
    samples: np.ndarray,
    param_names: list[str],
    raw_param_names: list[str],
    axis_bounds: list[tuple],
    out_dir: Path,
    cmap_name: str,
    bins: int,
    true_angles: np.ndarray | None,
    suffix: str,
    true_color: str = "red",
    extra_vlines: list[dict] | None = None,
):
    """Save full corner grid for one variant."""
    fig, _ = paper_pairplot(
        samples,
        param_names,
        axis_bounds,
        true_angles=true_angles,
        bins=bins,
        cmap_name=cmap_name,
        true_color=true_color,
        extra_vlines=extra_vlines,
    )
    stem = f"posterior_pairplot_{cmap_name}{suffix}"
    _save(fig, out_dir / "pdf" / f"{stem}.pdf")
    _save(fig, out_dir / "png" / f"{stem}.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    logging.basicConfig(level=logging.INFO)

    measure_dir = Path(cfg.measure_dir)
    plot_dir = measure_dir / "posterior_plots"

    data: SBIDataset = hydra.utils.call(cfg.dataset.data)
    prior = hydra.utils.call(cfg.dataset.prior)
    device = get_device()

    checkpoint_path = measure_dir / "best_flow.pt"
    params_json_path = measure_dir / "interest_params.json"
    if checkpoint_path.exists():
        _, interest_indices, nuisance_indices = load_flow(
            cfg, data, device, checkpoint_path
        )
        has_nuisance = len(nuisance_indices) > 0
        interest_param_names = [data.param_names[i] for i in interest_indices]
    elif params_json_path.exists():
        with open(params_json_path) as f:
            interest_param_names = json.load(f)["param_names"]
        interest_indices = [data.param_names.index(n) for n in interest_param_names]
        nuisance_indices = [
            i for i in range(len(data.param_names)) if i not in interest_indices
        ]
        has_nuisance = len(nuisance_indices) > 0
    else:
        raise FileNotFoundError(
            f"Neither checkpoint ({checkpoint_path}) nor interest_params.json "
            f"({params_json_path}) found in {measure_dir}"
        )

    raw_param_labels = dict(cfg.dataset.get("param_labels", {}))
    param_labels = [raw_param_labels.get(n, n) for n in interest_param_names]

    interest_prior_bounds_t = prior.bounds[interest_indices]  # (n, 2)
    prior_bounds_list = [
        (interest_prior_bounds_t[k, 0].item(), interest_prior_bounds_t[k, 1].item())
        for k in range(len(interest_indices))
    ]

    ref_angles_interest = (
        data.ref_angles[:, interest_indices]
        if (has_nuisance and data.ref_angles is not None)
        else data.ref_angles
    )
    true_angles = (
        ref_angles_interest.cpu().numpy().squeeze()
        if ref_angles_interest is not None
        else None
    )

    theta_file = Path(cfg.get("theta_file", str(measure_dir / "theta_estimates.npy")))
    if not theta_file.exists():
        raise FileNotFoundError(f"Theta file not found: {theta_file}")
    theta_samples = np.load(theta_file)
    log.info(f"Loaded {theta_samples.shape[0]} samples from {theta_file}")

    if theta_samples.shape[1] == len(data.param_names) and has_nuisance:
        theta_samples = theta_samples[:, interest_indices]

    # Compute derived parameters (e.g. JH) and append as extra columns
    param_comb_cfg = cfg.dataset.get("param_combinations", None)
    param_comb_fn = (
        hydra.utils.instantiate(param_comb_cfg, _partial_=True)
        if param_comb_cfg is not None
        else None
    )
    if param_comb_fn is not None:
        derived_tensor, derived_raw_names = param_comb_fn(torch.tensor(theta_samples))
        derived_np = derived_tensor.cpu().numpy()
        derived_labels = [raw_param_labels.get(n, n) for n in derived_raw_names]
        theta_samples = np.concatenate([theta_samples, derived_np], axis=1)
        param_labels = param_labels + derived_labels
        n_derived = derived_np.shape[1]
        prior_bounds_list = (
            prior_bounds_list + [(float("nan"), float("nan"))] * n_derived
        )
        if true_angles is not None:
            derived_true, _ = param_comb_fn(torch.tensor(true_angles).unsqueeze(0))
            true_angles = np.concatenate(
                [true_angles, derived_true.cpu().numpy().reshape(-1)]
            )
        log.info(f"Appended derived params: {derived_raw_names}")

    # Filter out any parameters specified to be dropped
    all_raw_names = interest_param_names.copy()
    if param_comb_fn is not None:
        all_raw_names.extend(derived_raw_names)

    drop_params = list(cfg.get("drop_params", []))
    if drop_params:
        keep_indices = [
            i for i, name in enumerate(all_raw_names) if name not in drop_params
        ]

        theta_samples = theta_samples[:, keep_indices]
        param_labels = [param_labels[i] for i in keep_indices]
        prior_bounds_list = [prior_bounds_list[i] for i in keep_indices]
        all_raw_names = [all_raw_names[i] for i in keep_indices]
        if true_angles is not None:
            true_angles = true_angles[keep_indices]

        log.info(f"Dropped params {drop_params}. Remaining: {all_raw_names}")

    cmap_name = cfg.get("cmap", "viridis")
    bins = int(cfg.get("hist_bins", 60))
    q_lo = float(cfg.get("q_lo", 0.01))
    q_hi = float(cfg.get("q_hi", 99.99))
    true_color = str(cfg.get("true_color", "red"))

    # Load extra vertical-line reference thetas (e.g. Hand Fit / Bayesian Opt.)
    raw_vlines_paths = cfg.get("extra_vlines_paths", None)
    extra_vlines = None
    if raw_vlines_paths is not None:
        vlines_paths = list(raw_vlines_paths)
        raw_vlines_labels = cfg.get("extra_vlines_labels", None)
        raw_vlines_colors = cfg.get("extra_vlines_colors", None)
        vlines_labels = (
            list(raw_vlines_labels)
            if raw_vlines_labels is not None
            else [None] * len(vlines_paths)
        )
        _fallback_colors = ["tab:orange", "tab:green", "tab:purple"]
        vlines_colors = (
            list(raw_vlines_colors)
            if raw_vlines_colors is not None
            else _fallback_colors[: len(vlines_paths)]
        )
        extra_vlines = []
        for vp, vl, vc in zip(vlines_paths, vlines_labels, vlines_colors):
            vt = np.load(Path(vp))
            if vt.ndim == 1:
                vt = vt[np.newaxis]
            if vt.shape[1] == len(data.param_names) and has_nuisance:
                vt = vt[:, interest_indices]
            if param_comb_fn is not None:
                derived_vt, _ = param_comb_fn(torch.tensor(vt))
                vt = np.concatenate([vt, derived_vt.cpu().numpy()], axis=1)
            if drop_params:
                vt_all_names = interest_param_names.copy()
                if param_comb_fn is not None:
                    vt_all_names.extend(derived_raw_names)
                vt_keep = [
                    i for i, name in enumerate(vt_all_names) if name not in drop_params
                ]
                vt = vt[:, vt_keep]
            extra_vlines.append({"angles": vt[0], "color": vc, "label": vl})
            log.info(f"Extra vline '{vl}' loaded from {vp}")

    # --- Variant 1: prior bounds (quantile fallback for derived params), with reference overlay ---
    variant1_bounds = []
    for k, (lo, hi) in enumerate(prior_bounds_list):
        if np.isnan(lo) or np.isnan(hi):
            col = theta_samples[:, k]
            variant1_bounds.append(
                (float(np.percentile(col, q_lo)), float(np.percentile(col, q_hi)))
            )
        else:
            variant1_bounds.append((lo, hi))

    _run_variant(
        theta_samples,
        param_labels,
        all_raw_names,
        variant1_bounds,
        out_dir=plot_dir,
        cmap_name=cmap_name,
        bins=bins,
        true_angles=true_angles,
        suffix="",
        true_color=true_color,
        extra_vlines=extra_vlines,
    )

    # --- Variant 2: quantile bounds, no reference overlay ---
    # Hard clip ranges for specific parameters in the zoomed view
    zoomed_clip_ranges = {
        "xoffset": (-5.0, 5.0),
        "F4_dd": (3.5, 10.0),
    }
    mask = np.ones(len(theta_samples), dtype=bool)
    for pname, (clip_lo, clip_hi) in zoomed_clip_ranges.items():
        if pname in all_raw_names:
            idx = all_raw_names.index(pname)
            mask &= (theta_samples[:, idx] >= clip_lo) & (
                theta_samples[:, idx] <= clip_hi
            )
    zoomed_samples = theta_samples[mask]
    log.info(
        f"Zoomed view: kept {mask.sum()}/{len(theta_samples)} samples after clipping "
        f"{list(zoomed_clip_ranges.keys())}"
    )

    q_bounds = quantile_bounds(zoomed_samples, q_lo=q_lo, q_hi=q_hi)
    log.info(f"Quantile bounds ({q_lo}%–{q_hi}%): {q_bounds}")
    _run_variant(
        zoomed_samples,
        param_labels,
        all_raw_names,
        q_bounds,
        out_dir=plot_dir / "zoomed",
        cmap_name=cmap_name,
        bins=bins,
        true_angles=None,
        suffix="_zoomed",
    )

    # --- Variant 3: marginal grids with reference overlay ---
    for mg_bounds, mg_suffix in [
        (variant1_bounds, "prior"),
        (q_bounds, "zoomed"),
    ]:
        fig_mg, _ = plot_marginal_grid(
            theta_samples,
            param_labels,
            mg_bounds,
            true_angles=true_angles,
            bins=bins,
        )
        _save(fig_mg, plot_dir / "pdf" / f"marginals_{mg_suffix}.pdf")
        _save(fig_mg, plot_dir / "png" / f"marginals_{mg_suffix}.png")
        plt.close(fig_mg)


if __name__ == "__main__":
    main()
