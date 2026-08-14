"""Plot incident-energy and energy-loss slice profiles from a single-parameter impact grid.

Reads the impact grid simulations (one parameter varied), the observed spectrum,
and the anchor (L1-best) simulation. Produces the same style of figure as
plot_impact_slices.py: colored by parameter value, with data in black and
anchor in dashed red.
"""

import argparse
import json
import logging
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

log = logging.getLogger(__name__)

DEFAULT_ELOSS_WINDOWS = [[0.8, 1.1], [1.1, 1.4], [1.4, 1.7], [1.7, 2.0]]
DEFAULT_OMEGA_WINDOWS = [[0.0, 4.0], [4.0, 8.0], [8.0, 12.0]]


def _normalize(spectra: np.ndarray, d_omega_slice: int | None = None) -> np.ndarray:
    if d_omega_slice is not None:
        spectra = spectra[..., :d_omega_slice]
    spectra = spectra / spectra.sum(axis=(-2, -1), keepdims=True)
    return spectra


def _incident_profile(
    spectrum: np.ndarray, eloss: np.ndarray, lo: float, hi: float
) -> np.ndarray:
    mask = (eloss >= lo) & (eloss <= hi)
    return spectrum[mask].sum(axis=0)


def _eloss_profile(
    spectrum: np.ndarray, omega: np.ndarray, lo: float, hi: float
) -> np.ndarray:
    mask = (omega >= lo) & (omega <= hi)
    return spectrum[:, mask].sum(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--impact_sims", required=True, help="HDF5 with impact grid simulations"
    )
    parser.add_argument("--impact_meta", required=True, help="Impact metadata JSON")
    parser.add_argument(
        "--anchor_sims",
        required=True,
        help="HDF5 with predictive simulations (for anchor overlay)",
    )
    parser.add_argument(
        "--anchor_index",
        type=int,
        required=True,
        help="Index of anchor sample in anchor_sims",
    )
    parser.add_argument(
        "--obs_file", required=True, help="Observed spectrum (text file)"
    )
    parser.add_argument(
        "--output_dir", required=True, help="Output directory for plots"
    )
    parser.add_argument("--d_omega_slice", type=int, default=40)
    parser.add_argument(
        "--eloss_windows", type=str, default=None, help="JSON list of [lo,hi] windows"
    )
    parser.add_argument(
        "--omega_windows", type=str, default=None, help="JSON list of [lo,hi] windows"
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eloss_windows = (
        json.loads(args.eloss_windows) if args.eloss_windows else DEFAULT_ELOSS_WINDOWS
    )
    omega_windows = (
        json.loads(args.omega_windows) if args.omega_windows else DEFAULT_OMEGA_WINDOWS
    )

    with open(args.impact_meta) as f:
        meta = json.load(f)
    vary_param = meta["vary_param"]

    with h5py.File(args.impact_sims, "r") as f:
        impact_spectra = _normalize(
            f["spectra"][:].astype(np.float32), args.d_omega_slice
        )
        grid_values = f[f"params/{vary_param}"][:].astype(np.float32)
    n_grid = len(impact_spectra)

    with h5py.File(args.anchor_sims, "r") as f:
        anchor_spectrum = _normalize(
            f["spectra"][args.anchor_index : args.anchor_index + 1].astype(np.float32),
            args.d_omega_slice,
        )[0]

    obs = np.loadtxt(args.obs_file).astype(np.float32)
    if args.d_omega_slice:
        obs = obs[..., : args.d_omega_slice]
    obs = obs / obs.sum()

    n_eloss, n_omega = obs.shape
    eloss = np.linspace(0.5, 2.0, n_eloss)
    omega = np.linspace(0.0, 12.0, n_omega)

    # grid_values already loaded from HDF5 params above
    vmin, vmax = grid_values.min(), grid_values.max()
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=vmin, vmax=vmax)

    # --- Eloss-window slices (incident-energy profiles) ---
    n_ewin = len(eloss_windows)
    fig, axes = plt.subplots(1, n_ewin, figsize=(4.0 * n_ewin, 3.5), squeeze=False)

    for col_j, (lo, hi) in enumerate(eloss_windows):
        ax = axes[0, col_j]
        for gi in range(n_grid):
            profile = _incident_profile(impact_spectra[gi], eloss, lo, hi)
            ax.plot(
                omega, profile, color=cmap(norm(grid_values[gi])), lw=0.8, alpha=0.6
            )

        obs_profile = _incident_profile(obs, eloss, lo, hi)
        ax.plot(omega, obs_profile, color="black", lw=1.8, label="data", zorder=5)

        anchor_profile = _incident_profile(anchor_spectrum, eloss, lo, hi)
        ax.plot(
            omega,
            anchor_profile,
            color="crimson",
            lw=1.8,
            ls="--",
            label="anchor",
            zorder=5,
        )

        ax.set_xlabel("Incident energy (rel. edge, eV)", fontsize=8)
        if col_j == 0:
            ax.set_ylabel("Summed intensity", fontsize=8)
        ax.set_title(f"{vary_param}  |  ΔE ∈ [{lo}, {hi}] eV", fontsize=8)
        ax.tick_params(labelsize=7)
        if col_j == 0:
            ax.legend(fontsize=7)

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[0, -1], shrink=0.8, pad=0.05)
    cbar.set_label(vary_param, fontsize=8)

    fig.suptitle(
        f"Incident-energy profiles varying {vary_param}\n"
        "(grid: coloured by parameter value; black = data; dashed red = anchor)",
        fontsize=9,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    eloss_path = out_dir / "impact_slices.png"
    fig.savefig(eloss_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved eloss-window impact slices to {eloss_path}")

    # --- Omega-window slices (energy-loss profiles) ---
    n_owin = len(omega_windows)
    fig2, axes2 = plt.subplots(1, n_owin, figsize=(4.0 * n_owin, 3.5), squeeze=False)

    for col_j, (lo, hi) in enumerate(omega_windows):
        ax = axes2[0, col_j]
        for gi in range(n_grid):
            profile = _eloss_profile(impact_spectra[gi], omega, lo, hi)
            ax.plot(
                eloss, profile, color=cmap(norm(grid_values[gi])), lw=0.8, alpha=0.6
            )

        obs_profile = _eloss_profile(obs, omega, lo, hi)
        ax.plot(eloss, obs_profile, color="black", lw=1.8, label="data", zorder=5)

        anchor_profile = _eloss_profile(anchor_spectrum, omega, lo, hi)
        ax.plot(
            eloss,
            anchor_profile,
            color="crimson",
            lw=1.8,
            ls="--",
            label="anchor",
            zorder=5,
        )

        ax.set_xlabel("Energy loss (eV)", fontsize=8)
        if col_j == 0:
            ax.set_ylabel("Summed intensity", fontsize=8)
        ax.set_title(f"{vary_param}  |  δω ∈ [{lo}, {hi}] eV", fontsize=8)
        ax.tick_params(labelsize=7)
        if col_j == 0:
            ax.legend(fontsize=7)

    sm2 = ScalarMappable(cmap=cmap, norm=norm)
    sm2.set_array([])
    cbar2 = fig2.colorbar(sm2, ax=axes2[0, -1], shrink=0.8, pad=0.05)
    cbar2.set_label(vary_param, fontsize=8)

    fig2.suptitle(
        f"Energy-loss profiles varying {vary_param}\n"
        "(grid: coloured by parameter value; black = data; dashed red = anchor)",
        fontsize=9,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    omega_path = out_dir / "impact_slices_domega.png"
    fig2.savefig(omega_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    log.info(f"Saved omega-window impact slices to {omega_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
