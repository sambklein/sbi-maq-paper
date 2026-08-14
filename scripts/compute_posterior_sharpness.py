"""Compute posterior sharpness: per-parameter 90% CI width normalised by prior range."""

import argparse
import json

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--theta_estimates", required=True)
    parser.add_argument("--truncated_bounds", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--ci_level", type=float, default=0.9)
    args = parser.parse_args()

    thetas = np.load(args.theta_estimates)
    with open(args.truncated_bounds) as f:
        bounds = json.load(f)

    param_names = [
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

    alpha = 1.0 - args.ci_level
    lo_q = alpha / 2
    hi_q = 1.0 - alpha / 2

    widths = {}
    contractions = {}
    for i, name in enumerate(param_names):
        if name not in bounds:
            continue
        prior_lo, prior_hi = bounds[name]
        prior_range = prior_hi - prior_lo

        post_lo = np.quantile(thetas[:, i], lo_q)
        post_hi = np.quantile(thetas[:, i], hi_q)
        ci_width = post_hi - post_lo

        widths[name] = float(ci_width)
        contractions[name] = float(ci_width / prior_range)

    result = {
        "label": args.label,
        "ci_level": args.ci_level,
        "widths": widths,
        "contractions": contractions,
        "mean_contraction": float(np.mean(list(contractions.values()))),
        "geomean_contraction": float(
            np.exp(np.mean(np.log(list(contractions.values()))))
        ),
    }

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Mean contraction: {result['mean_contraction']:.4f}")
    print(f"Geometric mean contraction: {result['geomean_contraction']:.4f}")


if __name__ == "__main__":
    main()
