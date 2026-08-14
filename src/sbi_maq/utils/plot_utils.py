"""Shared matplotlib utilities for posterior marginal plots."""

import copy
import math

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

RCPARAMS = {
    "font.family": "serif",
    "font.size": 13,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "lines.linewidth": 1.2,
}

_DEFAULT_COLORS = ["#377eb8", "#e41a1c", "#4daf4a", "#984ea3", "#ff7f00", "#a65628"]


def make_cmap(name: str) -> mcolors.Colormap:
    """Return a copy of a named colormap with bad/under values set to white.

    Custom shorthands:
        "white_blue"   – white → dark blue
        "white_red"    – white → dark red
        "white_purple" – white → dark purple
    """
    _custom = {
        "white_blue": ["white", "#08519c"],
        "white_red": ["white", "#a50026"],
        "white_purple": ["white", "#3f007d"],
    }
    if name in _custom:
        cmap = mcolors.LinearSegmentedColormap.from_list(name, _custom[name], N=256)
    else:
        cmap = copy.copy(plt.get_cmap(name))
    cmap.set_bad("white")
    cmap.set_under("white")
    return cmap


def quantile_bounds(
    samples: np.ndarray,
    q_lo: float = 1.0,
    q_hi: float = 99.0,
) -> list[tuple[float, float]]:
    """Per-parameter (q_lo%, q_hi%) bounds from the sample distribution."""
    lo = np.percentile(samples, q_lo, axis=0)
    hi = np.percentile(samples, q_hi, axis=0)
    return [(float(lo[k]), float(hi[k])) for k in range(samples.shape[1])]


def hist2d(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    bins: int,
    cmap: mcolors.Colormap,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
):
    """2-D density histogram; xlim/ylim set both the histogram range and axis limits."""
    hist_range = [
        list(xlim) if xlim is not None else [float(x.min()), float(x.max())],
        list(ylim) if ylim is not None else [float(y.min()), float(y.max())],
    ]
    h, xe, ye = np.histogram2d(x, y, bins=bins, density=True, range=hist_range)
    h = np.ma.masked_where(h == 0, h)
    X, Y = np.meshgrid(xe, ye)
    mesh = ax.pcolormesh(X, Y, h.T, cmap=cmap, vmin=np.finfo(float).tiny)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    return mesh


def marginal(
    ax,
    x: np.ndarray,
    bins: int,
    xlim: tuple[float, float] | None = None,
    color: str = "steelblue",
    label: str | None = None,
    linestyle: str = "solid",
):
    """1-D marginal histogram; xlim sets both histogram range and axis limits."""
    hist_range = list(xlim) if xlim is not None else None
    ax.hist(
        x,
        bins=bins,
        density=True,
        color=color,
        histtype="step",
        linewidth=1.8,
        linestyle=linestyle,
        range=hist_range,
        label=label,
    )
    ax.set_yticks([])
    ax.tick_params(axis="y", length=0, pad=0, labelleft=False)
    if xlim is not None:
        ax.set_xlim(*xlim)


def mark_true(ax, x_val, y_val=None, color="red", marker="*", size=150, label=None):
    """Overlay reference / true-value marker."""
    if y_val is None:
        ax.axvline(
            x_val, color=color, linestyle="--", linewidth=1.8, alpha=0.9, label=label
        )
    else:
        ax.scatter(
            x_val,
            y_val,
            s=size,
            marker=marker,
            color=color,
            edgecolors="black",
            linewidths=1.2,
            zorder=10,
            label=label,
        )


def style_ax(ax, spine_alpha: float = 0.7):
    for spine in ax.spines.values():
        if not spine.get_visible():
            continue
        spine.set_alpha(spine_alpha)
        spine.set_linewidth(1.0)
    ax.grid(True, alpha=0.15, linestyle="--")
    ax.tick_params(direction="in")


def plot_marginal_grid(
    samples: np.ndarray,
    param_names: list[str],
    axis_bounds: list[tuple[float, float]],
    true_angles: np.ndarray | None = None,
    bins: int = 60,
    color: str = "steelblue",
    true_color: str = "red",
) -> tuple:
    """Grid of all 1-D marginals zoomed to axis_bounds with optional true-value overlay."""
    n = samples.shape[1]
    ncols = min(6, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.0 * nrows))
    axes = np.array(axes).flatten()

    for i, ax in enumerate(axes):
        if i >= n:
            ax.set_visible(False)
            continue
        xb = axis_bounds[i] if axis_bounds else None
        marginal(ax, samples[:, i], bins, xb, color=color, label="Posterior")
        if true_angles is not None:
            mark_true(ax, true_angles[i], color=true_color, label="Ref. param.")
        ax.legend(fontsize=7)
        ax.set_xlabel(param_names[i])
        style_ax(ax)

    fig.tight_layout(pad=0.4)
    return fig, axes


def plot_marginal_grid_overlay(
    samples_list: list[np.ndarray],
    param_names: list[str],
    axis_bounds: list[tuple[float, float]],
    labels: list[str] | None = None,
    colors: list[str] | None = None,
    linestyles: list[str] | None = None,
    true_angles: np.ndarray | None = None,
    true_label: str | None = None,
    bins: int = 60,
    true_color: str = "tab:red",
    extra_vlines: list[dict] | None = None,
    derived_mask: list[bool] | None = None,
    legend_mode: str = "per_panel",
) -> tuple:
    """Grid of all 1-D marginals with multiple overlaid distributions.

    extra_vlines: list of dicts with keys ``angles`` (1-D array, one value per
    param), ``color`` (str), and ``label`` (str | None).  Each entry is drawn
    as a dashed vertical line on every marginal panel.

    derived_mask: list of bools (one per param).  True marks a parameter as
    derived (not free); those panels are drawn with reduced alpha on spines,
    ticks, and labels to visually distinguish them.
    """
    if colors is None:
        colors = _DEFAULT_COLORS[: len(samples_list)]
    if labels is None:
        labels = [None] * len(samples_list)
    if linestyles is None:
        linestyles = ["solid"] * len(samples_list)

    n = samples_list[0].shape[1]
    if derived_mask is None:
        derived_mask = [False] * n
    ncols = min(6, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.0 * nrows))
    axes = np.array(axes).flatten()

    for i, ax in enumerate(axes):
        if i >= n:
            ax.set_visible(False)
            continue
        xb = axis_bounds[i] if axis_bounds else None
        is_derived = derived_mask[i]
        for s, c, lbl, ls in zip(samples_list, colors, labels, linestyles):
            marginal(ax, s[:, i], bins, xb, color=c, label=lbl, linestyle=ls)
        if true_angles is not None:
            mark_true(ax, true_angles[i], color=true_color, label=true_label)
        for vl in extra_vlines or []:
            mark_true(ax, vl["angles"][i], color=vl["color"], label=vl.get("label"))
        ax.set_xlabel(param_names[i])
        spine_alpha = 0.3 if is_derived else 0.7
        style_ax(ax, spine_alpha=spine_alpha)
        if is_derived:
            ax.tick_params(colors=(0, 0, 0, 0.4))
            ax.xaxis.label.set_alpha(0.5)
        if legend_mode == "per_panel":
            if labels[0] is not None or true_angles is not None or extra_vlines:
                ax.legend(frameon=False)

    fig.tight_layout(pad=0.6)

    if legend_mode == "figure":
        handles, leg_labels = [], []
        for ax in axes:
            if not ax.get_visible():
                continue
            h, labels = ax.get_legend_handles_labels()
            for hi, li in zip(h, labels):
                if li not in leg_labels:
                    handles.append(hi)
                    leg_labels.append(li)
            break
        if handles:
            fig.legend(
                handles,
                leg_labels,
                loc="upper right",
                ncol=len(handles),
                frameon=False,
                bbox_to_anchor=(1.0, 1.07),
                fontsize=18,
            )

    return fig, axes
