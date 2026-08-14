"""Sample from the prior distribution, restricted to TMNRE-truncated bounds.

Rejection-samples from the original unrestricted prior within the truncated bounds.
Never modifies prior.bounds, so taper shape and ratio constraints are preserved exactly.
"""

import argparse
import json
import sys
from pathlib import Path

import hydra
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.utils.restricted_prior_sample import restricted_prior_sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_config", type=str, required=True)
    parser.add_argument("--bounds_file", type=str, required=True)
    parser.add_argument("--n_propose", type=int, default=50_000)
    parser.add_argument("--output_thetas", type=str, required=True)
    parser.add_argument("--output_log_probs", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    with open(args.bounds_file) as f:
        truncated_bounds = json.load(f)

    with hydra.initialize(version_base=None, config_path="../configs"):
        cfg = hydra.compose(
            config_name="config", overrides=[f"dataset={args.dataset_config}"]
        )

    prior = hydra.utils.call(cfg.dataset.prior)

    thetas, log_probs = restricted_prior_sample(
        prior, truncated_bounds, args.n_propose, seed=args.seed
    )
    np.save(args.output_thetas, thetas)
    np.save(args.output_log_probs, log_probs)
    print(f"Saved {args.n_propose} samples to {args.output_thetas}")


if __name__ == "__main__":
    main()
