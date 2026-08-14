"""Compute L1 distance between MAP simulation(s) and observed data.

Loads forward-simulated MAP spectra and the real observed spectrum,
applies the same sum-normalisation and omega slicing used during training,
and outputs per-sample and summary L1 distances to a JSON file.
"""

import argparse
import json
import logging
from pathlib import Path

import h5py
import numpy as np

log = logging.getLogger(__name__)


def _load_spectra(h5_path: Path, d_omega_slice: int | None = None) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        spectra = f["spectra"][:].astype(np.float32)
    if d_omega_slice is not None:
        spectra = spectra[..., :d_omega_slice]
    spectra /= spectra.sum(axis=(-2, -1), keepdims=True)
    return spectra


def _load_observed(path: str | Path, d_omega_slice: int | None = None) -> np.ndarray:
    path = Path(path)
    if path.suffix in (".h5", ".hdf5"):
        with h5py.File(path, "r") as f:
            obs = f["spectra"][:].astype(np.float32)
        if obs.ndim == 3:
            obs = obs[0]
        obs = obs.T
    else:
        obs = np.loadtxt(path).astype(np.float32)
    if d_omega_slice is not None:
        obs = obs[..., :d_omega_slice]
    obs /= obs.sum()
    return obs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--map_sim", required=True, help="HDF5 with MAP forward simulations"
    )
    parser.add_argument(
        "--obs_file",
        required=True,
        help="Observed spectrum (loadtxt-compatible text file)",
    )
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--d_omega_slice", type=int, default=40)
    parser.add_argument(
        "--label", default="map", help="Label for this estimate in the JSON"
    )
    parser.add_argument(
        "--filter_sigma",
        type=float,
        default=None,
        help="If set, filter to samples within this sigma value (±0.001)",
    )
    parser.add_argument(
        "--sample_index",
        type=int,
        default=None,
        help="If set, select only this row index from the HDF5",
    )
    args = parser.parse_args()

    map_spectra = _load_spectra(args.map_sim, args.d_omega_slice)
    obs = _load_observed(args.obs_file, args.d_omega_slice)

    if map_spectra.size == 0:
        log.warning(f"No spectra in {args.map_sim} — writing NaN results")
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result = {
            "label": args.label,
            "map_sim_path": str(args.map_sim),
            "obs_file_path": str(args.obs_file),
            "d_omega_slice": args.d_omega_slice,
            "n_samples": 0,
            "l1_per_sample": [],
            "l1_best": float("nan"),
            "l1_best_index": -1,
            "l1_mean": float("nan"),
            "l1_median": float("nan"),
            "l1_std": float("nan"),
            "mean_l1": float("nan"),
            "best_l1": float("nan"),
            "median_l1": float("nan"),
        }
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"No spectra available ({args.label})")
        return

    # Select a single sample by index if requested
    if args.sample_index is not None:
        map_spectra = map_spectra[args.sample_index : args.sample_index + 1]

    l1_per_sample = np.abs(map_spectra - obs[None]).sum(axis=(1, 2))

    # Filter by sigma if requested — use closest sample if exact match unavailable
    sigma_filter = None
    if args.filter_sigma is not None:
        with h5py.File(args.map_sim, "r") as f:
            if "params/sigma" in f:
                sigmas = f["params/sigma"][:]
                mask = np.abs(sigmas - args.filter_sigma) < 0.001
                if mask.sum() == 0:
                    closest_idx = int(np.argmin(np.abs(sigmas - args.filter_sigma)))
                    mask = np.zeros(len(sigmas), dtype=bool)
                    mask[closest_idx] = True
                    log.warning(
                        f"No samples at σ={args.filter_sigma:.4f}; "
                        f"using closest σ={sigmas[closest_idx]:.4f}"
                    )
                sigma_filter = {
                    "target_sigma": args.filter_sigma,
                    "n_total": len(sigmas),
                    "n_filtered": int(mask.sum()),
                    "sigma_values": sigmas[mask].tolist(),
                }
                # Filter the spectra alongside the distances, otherwise
                # l1_best_index refers to the filtered array while map_spectra
                # is still full-length and the two no longer line up.
                l1_per_sample = l1_per_sample[mask]
                map_spectra = map_spectra[mask]

    best_idx = int(np.argmin(l1_per_sample))
    result = {
        "label": args.label,
        "map_sim_path": str(args.map_sim),
        "obs_file_path": str(args.obs_file),
        "d_omega_slice": args.d_omega_slice,
        "n_samples": int(l1_per_sample.shape[0]),
        "l1_per_sample": l1_per_sample.tolist(),
        "l1_best": float(l1_per_sample[best_idx]),
        "l1_best_index": best_idx,
        "l1_mean": float(l1_per_sample.mean()),
        "l1_median": float(np.median(l1_per_sample)),
        "l1_std": float(l1_per_sample.std()),
    }
    if sigma_filter is not None:
        result["sigma_filter"] = sigma_filter

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    # Signed per-pixel residual for the best-matching sample.
    residual = map_spectra[best_idx] - obs
    if str(out_path) != "/dev/stdout":
        residual_path = out_path.with_name(out_path.stem + "_residual.npy")
        np.save(residual_path, residual.astype(np.float32))
        log.info(
            f"Saved signed residual (sim - obs) for sample {best_idx} "
            f"{residual.shape} to {residual_path}"
        )

    summary = (
        f"L1 best={result['l1_best']:.4f}, mean={result['l1_mean']:.4f}"
        f" (n={result['n_samples']})"
    )
    if sigma_filter:
        summary += f" @ σ={args.filter_sigma:.3f}"
    log.info(f"{summary} -> {out_path}")
    print(f"{summary} ({args.label})")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
