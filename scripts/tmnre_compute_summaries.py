"""Compute summary statistics (PCA + energy-loss centroids) for TMNRE."""

import argparse
import numpy as np
import h5py
from sklearn.decomposition import PCA
from pathlib import Path


def load_simulations(data_files, n_sims=None, seed=42, expected_shape=None):
    """Load spectra and params from HDF5 files, subsample if needed.

    If expected_shape is given as (n_eloss, n_omega), files whose spatial dims
    are transposed will be flipped to match.
    """
    all_spectra = []
    all_params = {}

    for fpath in data_files:
        with h5py.File(fpath, "r") as f:
            spectra = f["spectra"][:]
            if expected_shape is not None and spectra.shape[1:] == expected_shape[::-1]:
                spectra = spectra.transpose(0, 2, 1)
            for pname in f["params"]:
                if pname not in all_params:
                    all_params[pname] = []
                all_params[pname].append(f["params"][pname][:])
            all_spectra.append(spectra)

    spectra = np.concatenate(all_spectra, axis=0)
    params = {k: np.concatenate(v) for k, v in all_params.items()}

    # Drop NaN/Inf/all-zero spectra
    valid = np.isfinite(spectra).all(axis=(1, 2)) & (spectra.sum(axis=(1, 2)) > 0)
    spectra = spectra[valid]
    params = {k: v[valid] for k, v in params.items()}

    # Subsample
    if n_sims is not None and len(spectra) > n_sims:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(spectra), size=n_sims, replace=False)
        spectra = spectra[idx]
        params = {k: v[idx] for k, v in params.items()}

    return spectra, params


def compute_centroids(spectra, eloss, n_omega_slices):
    """Compute energy-loss centroid in each omega slice."""
    n_samples, n_eloss, n_omega = spectra.shape
    slice_size = n_omega // n_omega_slices
    centroids = np.zeros((n_samples, n_omega_slices))

    for s in range(n_omega_slices):
        start = s * slice_size
        end = start + slice_size if s < n_omega_slices - 1 else n_omega
        # Sum over omega within this slice → energy-loss profile
        profile = spectra[:, :, start:end].sum(axis=2)  # (N, n_eloss)
        # Weighted centroid
        total = profile.sum(axis=1, keepdims=True)
        total = np.maximum(total, 1e-10)
        centroids[:, s] = (profile * eloss[None, :]).sum(axis=1) / total.squeeze()

    return centroids


def compute_widths(spectra, eloss, n_omega_slices):
    """Compute energy-loss RMS width (2nd central moment) in each omega slice."""
    n_samples, n_eloss, n_omega = spectra.shape
    slice_size = n_omega // n_omega_slices
    widths = np.zeros((n_samples, n_omega_slices))

    for s in range(n_omega_slices):
        start = s * slice_size
        end = start + slice_size if s < n_omega_slices - 1 else n_omega
        profile = spectra[:, :, start:end].sum(axis=2)  # (N, n_eloss)
        total = profile.sum(axis=1, keepdims=True)
        total = np.maximum(total, 1e-10)
        centroid = (profile * eloss[None, :]).sum(axis=1) / total.squeeze()
        variance = (profile * (eloss[None, :] - centroid[:, None]) ** 2).sum(
            axis=1
        ) / total.squeeze()
        widths[:, s] = np.sqrt(np.maximum(variance, 0.0))

    return widths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_files", nargs="+", required=True)
    parser.add_argument("--obs_file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n_sims", type=int, default=None)
    parser.add_argument(
        "--pca_variance_threshold",
        type=float,
        default=0.95,
        help="Keep PCA components until this cumulative explained variance",
    )
    parser.add_argument(
        "--pca_max_components",
        type=int,
        default=64,
        help="Hard cap on number of PCA components",
    )
    parser.add_argument("--n_omega_slices", type=int, default=5)
    parser.add_argument("--d_omega_max", type=int, default=40)
    parser.add_argument(
        "--expected_shape",
        type=int,
        nargs=2,
        default=None,
        help="Expected (n_eloss, n_omega) shape; files with transposed dims are auto-corrected",
    )
    parser.add_argument(
        "--eloss_min",
        type=float,
        default=None,
        help="Crop eloss axis below this value before computing summaries (removes elastic line)",
    )
    args = parser.parse_args()

    # Load training data
    expected_shape = tuple(args.expected_shape) if args.expected_shape else None
    spectra, params = load_simulations(
        args.data_files, n_sims=args.n_sims, expected_shape=expected_shape
    )
    n_samples, n_eloss, n_omega = spectra.shape

    # Slice omega if needed
    n_omega_use = min(args.d_omega_max, n_omega)
    spectra = spectra[:, :, :n_omega_use]

    # Load observed spectrum
    with h5py.File(args.obs_file, "r") as f:
        obs_spectrum = f["spectra"][0, :, :n_omega_use]
        eloss = f["eloss"][:]

    # Crop elastic line region if requested
    if args.eloss_min is not None:
        cut_idx = np.searchsorted(eloss, args.eloss_min)
        spectra = spectra[:, cut_idx:, :]
        obs_spectrum = obs_spectrum[cut_idx:]
        eloss = eloss[cut_idx:]
        n_eloss = len(eloss)
        print(
            f"Cropped elastic line: eloss >= {args.eloss_min} eV ({n_eloss} bins remaining)"
        )

    # Sum-normalize
    spec_sums = spectra.sum(axis=(1, 2), keepdims=True)
    spec_sums = np.maximum(spec_sums, 1e-10)
    spectra = spectra / spec_sums

    obs_sum = obs_spectrum.sum()
    obs_spectrum = obs_spectrum / max(obs_sum, 1e-10)

    # Compute centroids and widths (1st and 2nd moments) per omega slice
    centroids = compute_centroids(spectra, eloss, args.n_omega_slices)
    obs_centroids = compute_centroids(obs_spectrum[None], eloss, args.n_omega_slices)[0]

    widths = compute_widths(spectra, eloss, args.n_omega_slices)
    obs_widths = compute_widths(obs_spectrum[None], eloss, args.n_omega_slices)[0]

    # PCA on flattened spectra — keep components until variance threshold
    spectra_flat = spectra.reshape(n_samples, -1)
    max_k = min(args.pca_max_components, spectra_flat.shape[1], n_samples)
    pca_full = PCA(n_components=max_k)
    pca_full.fit(spectra_flat)

    # Find number of components for desired explained variance
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumvar, args.pca_variance_threshold) + 1)
    n_components = min(n_components, max_k)

    # Refit with the chosen number (or just slice — equivalent)
    pca = PCA(n_components=n_components)
    pca_scores = pca.fit_transform(spectra_flat)

    obs_flat = obs_spectrum.reshape(1, -1)
    obs_pca = pca.transform(obs_flat)[0]

    print(
        f"PCA: {n_components} components for {cumvar[n_components - 1]:.1%} variance "
        f"(threshold={args.pca_variance_threshold}, max={args.pca_max_components})"
    )

    # Combine summaries: [centroids, widths, pca_scores]
    train_summaries = np.concatenate([centroids, widths, pca_scores], axis=1)
    obs_summary = np.concatenate([obs_centroids, obs_widths, obs_pca])

    # Stack params into array (preserving key order)
    param_names = sorted(params.keys())
    params_array = np.stack([params[k] for k in param_names], axis=1)

    # Save
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        train_summaries=train_summaries.astype(np.float32),
        obs_summary=obs_summary.astype(np.float32),
        params=params_array.astype(np.float32),
        param_names=param_names,
        pca_explained_variance=pca.explained_variance_ratio_,
        pca_components=pca.components_,
        pca_mean=pca.mean_,
    )
    print(
        f"Saved summaries: {train_summaries.shape[0]} samples, {train_summaries.shape[1]}D summary"
    )
    print(f"PCA explained variance: {pca.explained_variance_ratio_}")


if __name__ == "__main__":
    main()
