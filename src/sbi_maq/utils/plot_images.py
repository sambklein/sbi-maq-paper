import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from typing import Tuple


def plot_image(
    image, save_path, label=None, true_thetas=None, param_names=None, vmax=None
):
    plt.figure(figsize=(4, 4))
    plt.imshow(image.squeeze(), cmap="viridis", vmax=vmax)
    plt.axis("off")
    title = ""
    if label is not None and param_names is not None:
        title += " | ".join(
            [f"{name}: {val:.2f}" for name, val in zip(param_names, label)]
        )
    if true_thetas is not None and param_names is not None:
        if title:
            title += "\n"
        title += "True: " + " | ".join(
            [f"{name}: {val:.2f}" for name, val in zip(param_names, true_thetas)]
        )
    if title:
        plt.title(title, fontsize=5)
    # plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def turbo_w():
    """Modified turbo colormap with white background"""
    try:
        cmap = np.load("/home/raynor/Dropbox/RIXS/dismeas/white_turbo.npy")
        return ListedColormap(cmap)
    except FileNotFoundError:
        # Fallback to standard turbo if custom colormap not available
        return plt.cm.turbo


def plot_rixs(
    spectrum: np.ndarray, eloss: np.ndarray = None, ombounds: Tuple[float, float] = None
):
    if ombounds is None:
        ombounds = [0.0, 12.0]
    if eloss is None:
        eloss = np.linspace(0.5, 2.0, 151)
    # Normalize spectrum for better visualization
    spectrum_norm = spectrum / np.max(spectrum)

    fig, ax = plt.subplots(figsize=(3.4, 4.0))

    # Plot as image
    im = ax.imshow(
        spectrum_norm,
        interpolation=None,
        aspect="auto",
        origin="lower",
        cmap=turbo_w(),
        rasterized=True,
        extent=[ombounds[0], ombounds[1], np.min(eloss), np.max(eloss)],
    )

    ax.set_xlabel(r"$\Delta\omega_{\rm in}\:(\text{eV})$")
    ax.set_ylabel(r"$\hbar\Omega\:(\text{eV})$")
    ax.set_xlim(ombounds[0], ombounds[1])
    ax.set_ylim(np.min(eloss), np.max(eloss))

    # Add colorbar
    plt.colorbar(im, ax=ax, label="Intensity (arb. units)")

    plt.tight_layout()
    return fig, ax
