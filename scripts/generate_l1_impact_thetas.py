"""Generate impact-grid thetas anchored at the L1-best posterior predictive sample.

Takes the L1 distance JSON (to identify the best sample index), the predictive
thetas file (to get the anchor parameter values), and the truncated bounds (to
define the scan range for the varied parameter).

Produces:
  - impact_thetas.npy: [n_grid, n_total_params] array with sigma inserted
  - impact_log_probs.npy: zeros (placeholder for run_simulation.py)
  - impact_metadata.json: row-level metadata + anchor info
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--l1_json", required=True, help="L1 distance JSON from compute_map_l1.py"
    )
    parser.add_argument(
        "--predictive_thetas",
        required=True,
        help="Predictive thetas .npy (with sigma inserted)",
    )
    parser.add_argument(
        "--truncated_bounds", required=True, help="Truncated bounds JSON"
    )
    parser.add_argument(
        "--vary_param", required=True, help="Parameter to vary (e.g. G3_dp)"
    )
    parser.add_argument("--n_grid", type=int, default=100, help="Number of grid points")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument(
        "--param_names",
        nargs="+",
        default=[
            "F2_dd",
            "F2_dp",
            "F4_dd",
            "G1_dp",
            "G3_dp",
            "Gam_c",
            "sigma",
            "soc_c",
            "soc_v_i",
            "soc_v_n",
            "tenDq",
            "xoffset",
        ],
        help="Full parameter names (including sigma) matching predictive_thetas columns",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.l1_json) as f:
        l1_data = json.load(f)
    best_idx = l1_data["l1_best_index"]
    log.info(f"L1-best sample index: {best_idx} (L1={l1_data['l1_best']:.4f})")

    thetas = np.load(args.predictive_thetas)
    anchor = thetas[best_idx].copy()
    log.info(f"Anchor theta (L1-best): {dict(zip(args.param_names, anchor.tolist()))}")

    with open(args.truncated_bounds) as f:
        bounds = json.load(f)

    if args.vary_param not in bounds:
        raise ValueError(f"Parameter '{args.vary_param}' not in truncated bounds")

    param_idx = args.param_names.index(args.vary_param)
    lo, hi = bounds[args.vary_param]
    grid_values = np.linspace(lo, hi, args.n_grid)
    log.info(
        f"Varying {args.vary_param} (idx={param_idx}) over [{lo:.4f}, {hi:.4f}] with {args.n_grid} points"
    )

    grid_thetas = np.tile(anchor, (args.n_grid, 1))
    grid_thetas[:, param_idx] = grid_values

    metadata = {
        "rows": {},
        "all_param_names": args.param_names,
        "anchor": anchor.tolist(),
        "vary_param": args.vary_param,
        "vary_param_idx": param_idx,
        "n_grid": args.n_grid,
        "l1_best_index": best_idx,
        "l1_best_value": l1_data["l1_best"],
    }
    for i, gv in enumerate(grid_values):
        metadata["rows"][str(i)] = {
            "param_idx": param_idx,
            "param_name": args.vary_param,
            "grid_idx": i,
            "grid_value": float(gv),
            "is_nuisance": False,
        }

    np.save(out_dir / "impact_thetas.npy", grid_thetas.astype(np.float32))
    np.save(out_dir / "impact_log_probs.npy", np.zeros(args.n_grid, dtype=np.float32))
    with open(out_dir / "impact_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    log.info(f"Saved {grid_thetas.shape} thetas and metadata to {out_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
