"""Write the initial prior bounds from the dataset config to a JSON file."""

import argparse
import json
import os
from hydra import compose, initialize_config_dir
from hydra.utils import call


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--param_names", nargs="+", required=True)
    args = parser.parse_args()

    with initialize_config_dir(
        config_dir=os.path.abspath("configs/dataset"), version_base=None
    ):
        cfg = compose(config_name=args.dataset_config)

    prior = call(cfg.prior)
    bounds = prior._bounds.numpy()
    param_names = args.param_names
    assert len(param_names) == bounds.shape[0], (
        f"Expected {bounds.shape[0]} param names, got {len(param_names)}"
    )
    bounds_dict = {
        n: [float(bounds[i, 0]), float(bounds[i, 1])] for i, n in enumerate(param_names)
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(bounds_dict, f, indent=2)
    print(f"Wrote initial prior bounds to {args.output}")


if __name__ == "__main__":
    main()
