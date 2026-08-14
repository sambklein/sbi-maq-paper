"""Overlay marginal grids from two pre-saved theta files.

Produces a single figure with all 1-D marginals overlaid for two posterior
distributions, clipped to prior bounds (with quantile fallback for derived
params), with the true parameter value overlaid if available.

Typical use: compare the plain final-round model against the
nuisance-conditioned model from the same workflow.
"""

import json
import logging
from pathlib import Path

import hydra
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig

from sbi_maq.data.base import SBIDataset
from sbi_maq.utils.model_utils import load_flow
from sbi_maq.utils.plot_utils import (
    RCPARAMS,
    plot_marginal_grid_overlay,
)
from sbi_maq.utils.torch_utils import get_device

log = logging.getLogger(__name__)

mpl.rcParams.update(RCPARAMS)
mpl.rcParams.update(
    {
        "font.size": 18,
        "axes.labelsize": 18,
        "axes.titlesize": 18,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "legend.fontsize": 15,
    }
)


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    log.info(f"Saved {path}")


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    logging.basicConfig(level=logging.INFO)

    theta_a_path = Path(cfg.theta_a_path)
    theta_b_path_str = cfg.get("theta_b_path", None)
    label_a = cfg.get("label_a", "plain")
    label_b = cfg.get("label_b", "nuisance")
    true_label = cfg.get("true_label", None)
    true_color = cfg.get("true_color", "tab:red")
    out_dir = Path(cfg.out_dir)
    bins = int(cfg.get("hist_bins", 60))
    q_lo = float(cfg.get("q_lo", 1.0))
    q_hi = float(cfg.get("q_hi", 99.0))

    # Load param metadata from the model checkpoint
    measure_dir = Path(cfg.measure_dir)
    data: SBIDataset = hydra.utils.call(cfg.dataset.data)
    prior = hydra.utils.call(cfg.dataset.prior)
    device = get_device()

    checkpoint_path = measure_dir / "best_flow.pt"
    params_json_path = measure_dir / "interest_params.json"
    if checkpoint_path.exists():
        _, interest_indices, _ = load_flow(cfg, data, device, checkpoint_path)
        interest_param_names = [data.param_names[i] for i in interest_indices]
    elif params_json_path.exists():
        with open(params_json_path) as f:
            interest_param_names = json.load(f)["param_names"]
        interest_indices = [data.param_names.index(n) for n in interest_param_names]
    else:
        raise FileNotFoundError(
            f"Neither checkpoint ({checkpoint_path}) nor interest_params.json "
            f"({params_json_path}) found in {measure_dir}"
        )
    raw_param_labels = dict(cfg.dataset.get("param_labels", {}))
    param_labels = [raw_param_labels.get(n, n) for n in interest_param_names]

    interest_prior_bounds_t = prior.bounds[interest_indices]
    prior_bounds_list = [
        (interest_prior_bounds_t[k, 0].item(), interest_prior_bounds_t[k, 1].item())
        for k in range(len(interest_indices))
    ]

    ref_angles_interest = (
        data.ref_angles[:, interest_indices]
        if (
            len(interest_indices) < len(data.param_names)
            and data.ref_angles is not None
        )
        else data.ref_angles
    )
    true_angles = (
        ref_angles_interest.cpu().numpy().squeeze()
        if ref_angles_interest is not None
        else None
    )

    raw_linestyles = cfg.get("linestyles", None)
    linestyles = list(raw_linestyles) if raw_linestyles is not None else None

    raw_colors = cfg.get("colors", None)
    colors = list(raw_colors) if raw_colors is not None else None

    theta_a = np.load(theta_a_path)
    log.info(f"Loaded {theta_a.shape[0]} samples from {theta_a_path}")

    theta_b = None
    if theta_b_path_str is not None:
        theta_b = np.load(Path(theta_b_path_str))
        log.info(f"Loaded {theta_b.shape[0]} samples from {theta_b_path_str}")

    # Slice to interest params if needed
    if theta_a.shape[1] == len(data.param_names):
        theta_a = theta_a[:, interest_indices]
    if theta_b is not None and theta_b.shape[1] == len(data.param_names):
        theta_b = theta_b[:, interest_indices]

    # Handle derived params (param_combinations)
    param_comb_cfg = cfg.dataset.get("param_combinations", None)
    param_comb_fn = (
        hydra.utils.instantiate(param_comb_cfg, _partial_=True)
        if param_comb_cfg is not None
        else None
    )
    if param_comb_fn is not None:
        derived_a, derived_raw_names = param_comb_fn(torch.tensor(theta_a))
        derived_labels = [raw_param_labels.get(n, n) for n in derived_raw_names]
        theta_a = np.concatenate([theta_a, derived_a.cpu().numpy()], axis=1)
        param_labels = param_labels + derived_labels
        n_derived = derived_a.shape[1]
        prior_bounds_list = (
            prior_bounds_list + [(float("nan"), float("nan"))] * n_derived
        )
        if true_angles is not None:
            derived_true, _ = param_comb_fn(torch.tensor(true_angles).unsqueeze(0))
            true_angles = np.concatenate(
                [true_angles, derived_true.cpu().numpy().reshape(-1)]
            )
        if theta_b is not None:
            derived_b, _ = param_comb_fn(torch.tensor(theta_b))
            theta_b = np.concatenate([theta_b, derived_b.cpu().numpy()], axis=1)

    # Load extra vertical-line reference thetas (e.g. Table I Ref. / Pt. est.)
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
            if vt.shape[1] == len(data.param_names):
                vt = vt[:, interest_indices]
            if param_comb_fn is not None:
                derived_vt, _ = param_comb_fn(torch.tensor(vt))
                vt = np.concatenate([vt, derived_vt.cpu().numpy()], axis=1)
            extra_vlines.append({"angles": vt[0], "color": vc, "label": vl})
            log.info(f"Extra vline '{vl}' loaded from {vp}")

    samples_list = [theta_a] + ([theta_b] if theta_b is not None else [])
    labels_list = [label_a] + ([label_b] if theta_b is not None else [])
    n_samples = len(samples_list)
    linestyles_used = (linestyles or ["solid"] * n_samples)[:n_samples]
    colors_used = colors or None

    # Axis bounds: prior bounds with quantile fallback for derived params.
    # For J_H, extend bounds to include all reference values (true + extra vlines).
    combined = np.concatenate(samples_list, axis=0)
    axis_bounds = []
    for k, (lo, hi) in enumerate(prior_bounds_list):
        if np.isnan(lo) or np.isnan(hi):
            q_bound_lo = float(np.percentile(combined[:, k], q_lo))
            q_bound_hi = float(np.percentile(combined[:, k], q_hi))
            if param_labels[k] == "$J_H$ (eV)":
                ref_vals = []
                if true_angles is not None:
                    ref_vals.append(float(true_angles[k]))
                if extra_vlines is not None:
                    for vline in extra_vlines:
                        ref_vals.append(float(vline["angles"][k]))
                if ref_vals:
                    q_bound_lo = min(q_bound_lo, min(ref_vals))
                    q_bound_hi = max(q_bound_hi, max(ref_vals))
                    margin = 0.05 * (q_bound_hi - q_bound_lo)
                    q_bound_lo -= margin
                    q_bound_hi += margin
            axis_bounds.append((q_bound_lo, q_bound_hi))
        else:
            axis_bounds.append((lo, hi))

    n_interest = len(interest_param_names)
    n_total = samples_list[0].shape[1]
    derived_mask = [False] * n_interest + [True] * (n_total - n_interest)

    overlay_kwargs = dict(
        samples_list=samples_list,
        param_names=param_labels,
        axis_bounds=axis_bounds,
        labels=labels_list,
        colors=colors_used,
        linestyles=linestyles_used,
        true_angles=true_angles,
        true_label=true_label,
        true_color=true_color,
        bins=bins,
        extra_vlines=extra_vlines,
        derived_mask=derived_mask,
    )

    fig, _ = plot_marginal_grid_overlay(**overlay_kwargs)
    _save(fig, out_dir / "pdf" / "marginal_comparison.pdf")
    _save(fig, out_dir / "png" / "marginal_comparison.png")
    plt.close(fig)

    fig2, _ = plot_marginal_grid_overlay(**overlay_kwargs, legend_mode="figure")
    _save(fig2, out_dir / "pdf" / "marginal_comparison_single_legend.pdf")
    _save(fig2, out_dir / "png" / "marginal_comparison_single_legend.png")
    plt.close(fig2)


if __name__ == "__main__":
    main()
