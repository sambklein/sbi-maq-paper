"""Overlay marginal posteriors from multiple seed runs."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from sbi_maq.utils.plot_utils import RCPARAMS, plot_marginal_grid_overlay

mpl.rcParams.update(RCPARAMS)
mpl.rcParams.update({"font.size": 14, "axes.labelsize": 14, "legend.fontsize": 10})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--theta_files", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--param_names_json", required=True)
    parser.add_argument("--truncated_bounds", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bins", type=int, default=60)
    args = parser.parse_args()

    with open(args.param_names_json) as f:
        param_names = json.load(f)["param_names"]

    with open(args.truncated_bounds) as f:
        bounds_dict = json.load(f)

    axis_bounds = []
    for name in param_names:
        if name in bounds_dict:
            axis_bounds.append(tuple(bounds_dict[name]))
        else:
            axis_bounds.append((float("nan"), float("nan")))

    samples_list = []
    for path in args.theta_files:
        theta = np.load(path)
        if theta.shape[1] > len(param_names):
            theta = theta[:, : len(param_names)]
        samples_list.append(theta)

    labels = args.labels or [f"seed {i}" for i in range(len(samples_list))]

    # Use quantile fallback for any nan bounds
    combined = np.concatenate(samples_list, axis=0)
    for k, (lo, hi) in enumerate(axis_bounds):
        if np.isnan(lo) or np.isnan(hi):
            axis_bounds[k] = (
                float(np.percentile(combined[:, k], 1.0)),
                float(np.percentile(combined[:, k], 99.0)),
            )

    fig, _ = plot_marginal_grid_overlay(
        samples_list,
        param_names,
        axis_bounds,
        labels=labels,
        bins=args.bins,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
