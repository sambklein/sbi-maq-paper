"""Plot a grid of forward-simulated spectra from the nuisance scan.

One panel per sigma scan value, ordered lowest-to-highest.  Each panel title
is coloured by the viridis scan colormap to match the marginal-KDE plots.
"""

import argparse
import logging
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from sbi_maq.utils.plot_images import turbo_w

log = logging.getLogger(__name__)

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 16,
        "axes.labelsize": 16,
        "axes.titlesize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
    }
)


def _load_spectra(h5_path: Path, d_omega_max: int | None = None):
    """Return (spectra, eloss, ombounds) for all stored spectra in the HDF5."""
    with h5py.File(h5_path, "r") as f:
        specs = f["spectra"][:]  # (N, n_eloss, n_omega)
        eloss = f["eloss"][:]
        ombounds = f["omega_bounds"][:]

    if specs.ndim == 2:
        specs = specs[np.newaxis]

    n_omega_full = specs.shape[-1]
    if d_omega_max is not None and d_omega_max < n_omega_full:
        omega_full = np.linspace(ombounds[0], ombounds[1], n_omega_full)
        specs = specs[..., :d_omega_max]
        ombounds = np.array([omega_full[0], omega_full[d_omega_max - 1]])

    return specs.astype(np.float32), eloss, ombounds


def _plot_grid(
    spectra: np.ndarray,
    scan_values: np.ndarray,
    nuisance_label: str,
    eloss: np.ndarray,
    ombounds: np.ndarray,
    out_path: Path,
) -> None:
    n = len(spectra)
    cmap_spec = turbo_w()
    cmap_scan = plt.get_cmap("viridis")
    norm = Normalize(vmin=float(scan_values[0]), vmax=float(scan_values[-1]))

    n_eloss, n_omega = spectra[0].shape
    eloss_range = float(eloss.max()) - float(eloss.min())
    omega_range = float(ombounds[1]) - float(ombounds[0])
    pixel_aspect = (omega_range / n_omega) / (eloss_range / n_eloss)

    extent = [
        float(ombounds[0]),
        float(ombounds[1]),
        float(eloss.min()),
        float(eloss.max()),
    ]

    import math
    from matplotlib.gridspec import GridSpec

    ncols = math.ceil(math.sqrt(n))
    nrows = math.ceil(n / ncols)

    panel_height = 3.5
    panel_width = panel_height * n_omega / n_eloss

    fig = plt.figure(figsize=(panel_width * ncols + 0.6, panel_height * nrows))
    gs = GridSpec(
        nrows,
        ncols + 1,
        figure=fig,
        width_ratios=[1] * ncols + [0.03],
        wspace=0.05,
        hspace=0.35,
    )

    axes = np.empty((nrows, ncols), dtype=object)
    for row in range(nrows):
        for col in range(ncols):
            share_y = axes[0, 0] if (row > 0 or col > 0) else None
            share_x = axes[0, 0] if (row > 0 or col > 0) else None
            axes[row, col] = fig.add_subplot(
                gs[row, col], sharey=share_y, sharex=share_x
            )

    cbar_ax = fig.add_subplot(gs[:, -1])

    im = None
    for idx in range(nrows * ncols):
        row, col = divmod(idx, ncols)
        ax = axes[row, col]
        if idx >= n:
            ax.set_visible(False)
            continue
        spec = spectra[idx]
        val = scan_values[idx]
        spec_norm = spec / np.nanmax(spec)
        im = ax.imshow(
            spec_norm,
            interpolation=None,
            aspect=pixel_aspect,
            origin="lower",
            cmap=cmap_spec,
            rasterized=True,
            extent=extent,
        )
        ax.set_xlim(ombounds[0], ombounds[1])
        ax.set_ylim(float(eloss.min()), float(eloss.max()))
        ax.tick_params(direction="in", top=True, right=True)
        title_color = cmap_scan(norm(float(val)))
        ax.set_title(f"{nuisance_label}={val:.4g}", color=title_color)
        if col == 0:
            ax.set_ylabel(r"$\hbar\Omega\:(\mathrm{eV})$")
        else:
            ax.tick_params(labelleft=False)
        if row == nrows - 1:
            ax.set_xlabel(r"$\Delta\omega_{\rm in}\:(\mathrm{eV})$")
        else:
            ax.tick_params(labelbottom=False)

    if im is not None:
        fig.colorbar(im, cax=cbar_ax)
        cbar_ax.set_ylabel("Normalized intensity", fontsize=14)
        cbar_ax.tick_params(labelsize=14)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    png_path = out_path.with_suffix(".png")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    log.info("Saved spectral grid to %s", out_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser()
    parser.add_argument("--simulations_file", required=True)
    parser.add_argument("--scan_values_file", required=True)
    parser.add_argument("--out_path", required=True)
    parser.add_argument("--d_omega_max", type=int, default=None)
    parser.add_argument("--nuisance_label", default=r"$\sigma$")
    args = parser.parse_args()

    scan_values = np.load(args.scan_values_file)
    spectra, eloss, ombounds = _load_spectra(
        Path(args.simulations_file), args.d_omega_max
    )

    if len(spectra) != len(scan_values):
        log.warning(
            "spectra count (%d) != scan_values count (%d); truncating to min",
            len(spectra),
            len(scan_values),
        )
        n = min(len(spectra), len(scan_values))
        spectra, scan_values = spectra[:n], scan_values[:n]

    _plot_grid(
        spectra=spectra,
        scan_values=scan_values,
        nuisance_label=args.nuisance_label,
        eloss=eloss,
        ombounds=ombounds,
        out_path=Path(args.out_path),
    )


if __name__ == "__main__":
    main()
