"""Standalone selected-panels grid from saved theta estimates.

Produces a 1x2 grid of 2-D density panels with matched axis scales
and an external colorbar.
"""

import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from sbi_maq.utils.plot_utils import (
    RCPARAMS,
    hist2d as _hist2d,
    make_cmap as _make_cmap,
    quantile_bounds,
    style_ax as _style_ax,
)

log = logging.getLogger(__name__)
mpl.rcParams.update(RCPARAMS)

PANEL_PAIRS = [
    ("xoffset", "soc_c"),
    ("F4_dd", "F2_dd"),
]

PARAM_NAMES = [
    "F2_dd",
    "F2_dp",
    "F4_dd",
    "G1_dp",
    "G3_dp",
    "Gam_c",
    "soc_c",
    "soc_v_i",
    "soc_v_n",
    "tenDq",
    "xoffset",
]

PARAM_LABELS = {
    "F2_dd": r"$F^2_{dd}$",
    "F2_dp": r"$F^2_{dp}$",
    "F4_dd": r"$F^4_{dd}$",
    "G1_dp": r"$G^1_{dp}$",
    "G3_dp": r"$G^3_{dp}$",
    "Gam_c": r"$\Gamma_c$",
    "soc_c": r"$\zeta_c$",
    "soc_v_i": r"$\zeta_{v,i}$",
    "soc_v_n": r"$\zeta_{v,n}$",
    "tenDq": r"$10D_q$",
    "xoffset": r"$\Delta\omega_{\rm in}$ (eV)",
}

ZOOMED_CLIP_RANGES = {
    "xoffset": (-5.0, 5.0),
    "F4_dd": (3.5, 10.0),
}


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--theta_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--cmap", default="viridis")
    parser.add_argument("--bins", type=int, default=60)
    parser.add_argument("--q_lo", type=float, default=0.01)
    parser.add_argument("--q_hi", type=float, default=99.99)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    theta = np.load(args.theta_file)
    log.info(f"Loaded {theta.shape[0]} samples from {args.theta_file}")

    # Map columns to param names
    assert theta.shape[1] == len(PARAM_NAMES), (
        f"Expected {len(PARAM_NAMES)} columns, got {theta.shape[1]}"
    )

    # Clip for zoomed view
    mask = np.ones(len(theta), dtype=bool)
    for pname, (lo, hi) in ZOOMED_CLIP_RANGES.items():
        idx = PARAM_NAMES.index(pname)
        mask &= (theta[:, idx] >= lo) & (theta[:, idx] <= hi)
    samples = theta[mask]
    log.info(f"Zoomed: {mask.sum()}/{len(theta)} samples after clipping")

    q_bounds = quantile_bounds(samples, q_lo=args.q_lo, q_hi=args.q_hi)
    cmap = _make_cmap(args.cmap)

    # Determine shared axis extent so both panels use the same scale
    available = []
    for px, py in PANEL_PAIRS:
        if px in PARAM_NAMES and py in PARAM_NAMES:
            available.append((px, py))

    n_panels = len(available)
    panel_size = 3.0
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(panel_size * n_panels + 1.0, panel_size),
    )
    if n_panels == 1:
        axes = [axes]

    mesh = None
    for col, (px, py) in enumerate(available):
        ix = PARAM_NAMES.index(px)
        iy = PARAM_NAMES.index(py)
        ax = axes[col]
        xb = q_bounds[ix]
        yb = q_bounds[iy]

        if px == "F4_dd" and py == "F2_dd":
            xb = (3.7, 5.4)
            yb = (4.45, 6.15)

        ax.set_box_aspect(1)
        mesh = _hist2d(ax, samples[:, ix], samples[:, iy], args.bins, cmap, xb, yb)

        # Overlay guide line with atomic ridge slope through posterior center
        if px == "F4_dd" and py == "F2_dd":
            # prior_ratio = 0.625
            # slope = 1.0 / prior_ratio  # dF2/dF4
            # f4_center = np.median(samples[:, ix])
            # f2_center = np.median(samples[:, iy])
            # f4_line = np.linspace(xb[0], xb[1], 50)
            # f2_line = f2_center + slope * (f4_line - f4_center)
            # ax.plot(
            #     f4_line,
            #     f2_line,
            #     ls="--",
            #     lw=1.5,
            #     color="black",
            #     alpha=0.8,
            # )
            ax.set_xlim(xb)
            ax.set_ylim(yb)

        ax.set_xlabel(PARAM_LABELS.get(px, px), fontsize=12)
        ax.set_ylabel(PARAM_LABELS.get(py, py), fontsize=12)
        ax.tick_params(labelsize=10)
        _style_ax(ax)

    fig.tight_layout(rect=[0, 0, 0.82, 1])
    if mesh is not None:
        bbox = axes[-1].get_position()
        cax = fig.add_axes([bbox.x1 + 0.01, bbox.y0, 0.02, bbox.height])
        cbar = fig.colorbar(mesh, cax=cax)
        cbar.set_label(r"$p(\theta \mid x_{\mathrm{obs}})$", fontsize=12)

    out_dir = Path(args.output_dir)
    for fmt in ("pdf", "png"):
        d = out_dir / fmt
        d.mkdir(parents=True, exist_ok=True)
        out_path = d / f"selected_panels_grid.{fmt}"
        fig.savefig(out_path, bbox_inches="tight")
        log.info(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
