"""
Standalone spectrum plots for LaTeX grid figures.

Produces one identically styled PNG+PDF per HDF5 simulation file:
  - ref_spectrum       : observed/reference spectrum
  - map_spectrum       : best MAP simulation (posterior_peaks, index 0)
  - map_simple_spectrum: MAP-simple simulation (posterior_peaks_simple, index 0)
  - sbi_refine_spectrum: sbi_refine simulation (index 0)

All panels share the same style as _plot_masked_spectrum in
augmented_data_inference.py (turbo_w colormap, norm to [0,1], 4.0x3.5 in).
"""

import logging
from pathlib import Path

import h5py
import hydra
import matplotlib as mpl
from omegaconf import OmegaConf
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig

from sbi_maq.utils.plot_images import turbo_w

log = logging.getLogger(__name__)

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.labelweight": "normal",
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "lines.linewidth": 1.2,
    }
)


def _savefig(fig, png_path: Path) -> None:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_dir = png_path.parent.parent / "pdf"
    pdf_dir.mkdir(exist_ok=True)
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    fig.savefig(pdf_dir / (png_path.stem + ".pdf"), bbox_inches="tight")


def _build_mask(
    eloss: np.ndarray,
    omega: np.ndarray,
    eloss_lo: float,
    eloss_hi: float,
    omega_lo: float,
    omega_hi: float,
) -> np.ndarray:
    row_mask = (eloss >= eloss_lo) & (eloss <= eloss_hi)
    col_mask = (omega >= omega_lo) & (omega <= omega_hi)
    return np.outer(row_mask, col_mask)


def _mask_to_rect(
    mask: np.ndarray,
    eloss: np.ndarray,
    omega: np.ndarray,
) -> tuple[float, float, float, float] | None:
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return None
    d_eloss_lo = (
        (eloss[rows[0]] - eloss[rows[0] - 1]) / 2
        if rows[0] > 0
        else (eloss[1] - eloss[0]) / 2
    )
    d_eloss_hi = (
        (eloss[rows[-1] + 1] - eloss[rows[-1]]) / 2
        if rows[-1] < len(eloss) - 1
        else (eloss[-1] - eloss[-2]) / 2
    )
    d_omega_lo = (
        (omega[cols[0]] - omega[cols[0] - 1]) / 2
        if cols[0] > 0
        else (omega[1] - omega[0]) / 2
    )
    d_omega_hi = (
        (omega[cols[-1] + 1] - omega[cols[-1]]) / 2
        if cols[-1] < len(omega) - 1
        else (omega[-1] - omega[-2]) / 2
    )
    eloss_lo = float(eloss[rows[0]]) - float(d_eloss_lo)
    eloss_hi = float(eloss[rows[-1]]) + float(d_eloss_hi)
    omega_lo = float(omega[cols[0]]) - float(d_omega_lo)
    omega_hi = float(omega[cols[-1]]) + float(d_omega_hi)
    return omega_lo, eloss_lo, omega_hi - omega_lo, eloss_hi - eloss_lo


def _load_observed_k2nif4(h5_path: Path):
    """Load the K2NiF4 experimental spectrum from K2NiF4_LH.hdf.

    Returns (spec, eloss, omega, ombounds) matching _load_spectrum's contract.
    ``intensity`` is stored as (n_ei, n_eloss); we transpose to (n_eloss, n_ei)
    so eloss is on the y-axis. omega is shifted to start at 0 (ΔΩ_in from edge)
    to match the x-axis convention of ORNL simulations.
    """
    from sbi_maq.data.k2nif4 import EI_BOUNDS, ELOSS_BOUNDS

    with h5py.File(h5_path, "r") as f:
        Ei = f["Ei"][:]
        eloss = f["eloss"][:]
        intensity = f["intensity"][:]  # (n_ei, n_eloss)

    ei_mask = (Ei >= EI_BOUNDS[0]) & (Ei <= EI_BOUNDS[1])
    eloss_mask = (eloss >= ELOSS_BOUNDS[0]) & (eloss <= ELOSS_BOUNDS[1])
    cropped = intensity[np.ix_(ei_mask, eloss_mask)]  # (n_ei, n_eloss)
    spec = cropped.T.astype(np.float32)  # (n_eloss, n_ei)
    omega = Ei[ei_mask] - Ei[ei_mask][0]  # shift to ΔΩ_in from edge
    ombounds = np.array([omega[0], omega[-1]])
    return spec, eloss[eloss_mask], omega, ombounds


def _load_spectrum(
    h5_path: Path, d_omega_slice: int | None = None, transpose: bool = False
):
    """Return (spectrum_2d, eloss, omega, ombounds) from an HDF5 simulation file.

    Always selects the last stored spectrum, which by convention is the simulation
    at the reference sigma value (appended last by augmented_data_inference /
    posterior_peaks).

    Set ``transpose=True`` for K2NiF4 simulations, which store spectra as
    (n_ei, n_eloss) instead of the standard (n_eloss, n_omega). omega is also
    shifted to start at 0 so the x-axis reads as ΔΩ_in from the edge.
    """
    with h5py.File(h5_path, "r") as f:
        specs = f["spectra"][:]  # (N, n_eloss, n_omega_full)
        eloss = f["eloss"][:]
        if "omega_bounds" in f:
            ombounds = f["omega_bounds"][:]
        else:
            n_omega_full = specs.shape[-1]
            ombounds = np.array([0.0, float(n_omega_full)])

    spec = specs if specs.ndim == 2 else specs[-1]

    n_omega_full = spec.shape[-1]
    omega = np.linspace(ombounds[0], ombounds[1], n_omega_full)
    if d_omega_slice is not None:
        spec = spec[..., :d_omega_slice]
        omega = omega[:d_omega_slice]

    if transpose:
        spec = spec.T
        omega = omega - omega[0]

    ombounds_sliced = np.array([omega[0], omega[-1]])
    return spec.astype(np.float32), eloss, omega, ombounds_sliced


def _draw_mask_rects(ax, mask_rects):
    """Draw dashed white rectangles for each mask region onto ax."""
    for rect in mask_rects or []:
        if rect is None:
            continue
        om_lo, el_lo, om_w, el_h = rect
        ax.add_patch(
            mpatches.Rectangle(
                (om_lo, el_lo),
                om_w,
                el_h,
                linewidth=1.0,
                edgecolor="white",
                linestyle="--",
                facecolor="none",
            )
        )


def _spectrum_aspect(
    omega_range: float, eloss_range: float, n_omega: int, n_eloss: int
) -> tuple[float, float]:
    """Return (pixel_aspect, display_wh) for imshow, clamped to at least 1:3 wide:tall.

    pixel_aspect is passed to imshow's ``aspect`` arg.
    display_wh (width/height of the axes box) is at least 1/3 so panels are never strips.
    """
    pixel_aspect = (omega_range / n_omega) / (eloss_range / n_eloss)
    pixel_aspect = min(pixel_aspect, 3.0 * omega_range / eloss_range)
    display_wh = omega_range / (pixel_aspect * eloss_range)
    return pixel_aspect, display_wh


def _plot_spectrum(
    spec: np.ndarray,
    eloss: np.ndarray,
    ombounds: np.ndarray,
    save_path: Path,
    title: str | None = None,
    mask_rects: list | None = None,
) -> None:
    """Save a single normalised spectrum panel as PNG + PDF."""
    spec_norm = spec / np.nanmax(spec)
    extent = [
        float(ombounds[0]),
        float(ombounds[1]),
        float(eloss.min()),
        float(eloss.max()),
    ]
    n_eloss, n_omega = spec.shape
    eloss_range = float(eloss.max()) - float(eloss.min())
    omega_range = float(ombounds[1]) - float(ombounds[0])
    pixel_aspect, _ = _spectrum_aspect(omega_range, eloss_range, n_omega, n_eloss)

    fig, ax = plt.subplots(figsize=(4.0, 3.5))
    im = ax.imshow(
        spec_norm,
        interpolation=None,
        aspect=pixel_aspect,
        origin="lower",
        cmap=turbo_w(),
        rasterized=True,
        extent=extent,
    )
    ax.set_xlabel(r"$\Delta\omega_{\rm in}\:(\mathrm{eV})$")
    ax.set_ylabel(r"$\hbar\Omega\:(\mathrm{eV})$")
    ax.set_xlim(ombounds[0], ombounds[1])
    ax.set_ylim(float(eloss.min()), float(eloss.max()))
    ax.tick_params(direction="in", top=True, right=True)
    _draw_mask_rects(ax, mask_rects)
    fig.colorbar(im, ax=ax, label="Intensity (arb. units)")
    _savefig(fig, save_path)
    plt.close(fig)
    log.info(f"Saved {save_path}")


def _plot_spectrum_strip(
    spec: np.ndarray,
    save_path: Path,
    figsize: tuple[float, float],
    global_max: float | None = None,
) -> None:
    """Save one omega-slice of a spectrum as a borderless transparent image.

    figsize must be pre-computed by the caller so that adjacent strips tile
    seamlessly (each strip's width is proportional to its column count relative
    to the full spectrum).
    """
    norm_max = global_max if global_max is not None else np.nanmax(spec)
    spec_norm = np.clip(spec / norm_max, 0, 1)

    fig = plt.figure(figsize=figsize, frameon=False)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.imshow(
        spec_norm,
        aspect="auto",
        origin="lower",
        cmap=turbo_w(),
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_dir = save_path.parent.parent / "pdf"
    svg_dir = save_path.parent.parent / "svg"
    pdf_dir.mkdir(exist_ok=True)
    svg_dir.mkdir(exist_ok=True)
    fig.savefig(save_path, pad_inches=0, transparent=True, dpi=300)
    fig.savefig(pdf_dir / (save_path.stem + ".pdf"), pad_inches=0, transparent=True)
    fig.savefig(svg_dir / (save_path.stem + ".svg"), pad_inches=0, transparent=True)
    plt.close(fig)
    log.info(f"Saved {save_path}")


def _plot_panel_row(
    obs_np: np.ndarray,
    panels: list[tuple[np.ndarray, str]],
    eloss: np.ndarray,
    ombounds: np.ndarray,
    save_path: Path,
    mask_rects: list | None = None,
) -> None:
    """Multi-panel shared-y-axis figure: observed | configured panels.

    All panels use the same E_loss axis with no whitespace between them.
    Each panel is independently max-normalised.
    """
    n_panels = 1 + len(panels)
    cmap = turbo_w()
    extent = [
        float(ombounds[0]),
        float(ombounds[1]),
        float(eloss.min()),
        float(eloss.max()),
    ]

    n_eloss, n_omega = obs_np.shape
    eloss_range = float(eloss.max()) - float(eloss.min())
    omega_range = float(ombounds[1]) - float(ombounds[0])
    pixel_aspect, display_wh = _spectrum_aspect(
        omega_range, eloss_range, n_omega, n_eloss
    )

    panel_height = 3.5
    panel_width = panel_height * display_wh
    fig, axes = plt.subplots(
        1,
        n_panels,
        sharey=True,
        figsize=(panel_width * n_panels + 0.6, panel_height),
        constrained_layout=True,
    )
    fig.get_layout_engine().set(wspace=0, hspace=0, w_pad=0, h_pad=0)

    im = None
    for col, (spec, title) in enumerate([(obs_np, "Observed")] + panels):
        ax = axes[col]
        spec_norm = spec / np.nanmax(spec)
        im = ax.imshow(
            spec_norm,
            interpolation=None,
            aspect=pixel_aspect,
            origin="lower",
            cmap=cmap,
            rasterized=True,
            extent=extent,
        )
        ax.set_xlim(ombounds[0], ombounds[1])
        ax.set_ylim(float(eloss.min()), float(eloss.max()))
        ax.tick_params(direction="in", top=True, right=True)
        ax.set_xlabel(r"$\Delta\omega_{\rm in}\:(\mathrm{eV})$")
        if col == 0:
            ax.set_ylabel(r"$\hbar\Omega\:(\mathrm{eV})$")
        else:
            ax.tick_params(labelleft=False)
        _draw_mask_rects(ax, mask_rects)

    fig.colorbar(im, ax=axes.tolist(), label="Intensity (a.u.)", shrink=0.9)

    _savefig(fig, save_path)
    plt.close(fig)
    log.info(f"Saved {save_path}")


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO)

    measure_dir = Path(cfg.measure_dir)
    out_dir = measure_dir / "spectrum_plots" / "png"
    out_dir.mkdir(parents=True, exist_ok=True)

    d_omega_slice = cfg.dataset.data.get("d_omega_slice", None)
    is_k2nif4 = bool(cfg.get("is_k2nif4", False))

    _mask_regions_cfg = OmegaConf.select(cfg, "mask.regions", default=None)
    mask_regions = (
        OmegaConf.to_container(_mask_regions_cfg, resolve=True)
        if _mask_regions_cfg is not None
        else []
    )

    # Build one rectangle per mask region for overlay drawing
    mask_rects: list = []
    ref_eloss, ref_ombounds = None, None

    # K2NiF4: load observed spectrum from dataset data_file (HDF5 with Ei/eloss/intensity)
    obs_np = None
    if is_k2nif4:
        data_file = cfg.dataset.data.get("data_file", None)
        if data_file is not None and Path(data_file).exists():
            obs_np, ref_eloss, _, ref_ombounds = _load_observed_k2nif4(Path(data_file))
            _plot_spectrum(
                obs_np, ref_eloss, ref_ombounds, out_dir / "obs_spectrum.png"
            )

    ref_h5_str = cfg.get("ref_data_path", None)
    if ref_h5_str is not None and Path(ref_h5_str).exists():
        ref_spec, ref_eloss, ref_omega, ref_ombounds = _load_spectrum(
            Path(ref_h5_str), d_omega_slice=d_omega_slice, transpose=is_k2nif4
        )
        for r in mask_regions:
            _mask = _build_mask(
                ref_eloss,
                ref_omega,
                r["eloss_lo"],
                r["eloss_hi"],
                r["omega_lo"],
                r["omega_hi"],
            )
            rect = _mask_to_rect(_mask, ref_eloss, ref_omega)
            mask_rects.append(rect)
            log.info(f"Mask region {r} → rect: {rect}")

        # Observed spectrum strips: 3 equal omega slices, no axis annotations.
        # Compute figure width from the FULL spectrum's display aspect so strips
        # tile correctly (the per-strip _spectrum_aspect clamp would give wrong widths).
        global_max = float(np.nanmax(ref_spec))
        n_omega_full = ref_spec.shape[1]
        n_eloss = ref_spec.shape[0]
        full_omega_range = float(ref_ombounds[1]) - float(ref_ombounds[0])
        eloss_range = float(ref_eloss.max()) - float(ref_eloss.min())
        _, full_display_wh = _spectrum_aspect(
            full_omega_range, eloss_range, n_omega_full, n_eloss
        )
        panel_height = 3.5
        strip_size = n_omega_full // 3
        for i in range(3):
            start = i * strip_size
            end = start + strip_size if i < 2 else n_omega_full
            n_cols = end - start
            strip_width = panel_height * full_display_wh * (n_cols / n_omega_full)
            _plot_spectrum_strip(
                ref_spec[:, start:end],
                save_path=out_dir / f"ref_spectrum_strip_{i}.png",
                figsize=(strip_width, panel_height),
                global_max=global_max,
            )

    if is_k2nif4:
        indiv_specs = [
            ("ref_data_path", "ref_spectrum", "Atomic"),
            ("table1_ref_sim_path", "bo_ref_spectrum", "Bayesian Opt."),
            ("map_sim_path", "map_spectrum", "Spectral mean"),
            ("map_simple_sim_path", "map_simple_spectrum", "Posterior mean"),
        ]
    else:
        indiv_specs = [
            ("ref_data_path", "ref_spectrum", "Observed"),
            ("table1_ref_sim_path", "table1_ref_spectrum", "Table I Ref."),
            ("map_sim_path", "map_spectrum", "MAP"),
            ("map_simple_sim_path", "map_simple_spectrum", "MAP (simple)"),
            ("sbi_refine_sim_path", "sbi_refine_spectrum", "SBI refine"),
        ]

    for cfg_key, stem, title in indiv_specs:
        h5_path_str = cfg.get(cfg_key, None)
        if h5_path_str is None:
            log.warning(f"No path provided for {cfg_key}, skipping.")
            continue
        h5_path = Path(h5_path_str)
        if not h5_path.exists():
            log.warning(f"{h5_path} does not exist, skipping.")
            continue

        spec, eloss, omega, ombounds = _load_spectrum(
            h5_path, d_omega_slice=d_omega_slice, transpose=is_k2nif4
        )
        _plot_spectrum(
            spec,
            eloss,
            ombounds,
            save_path=out_dir / f"{stem}.png",
            title=title,
            mask_rects=mask_rects,
        )

    # Per-mask spectrum plots (one per mask region)
    _map_masked_sim_paths_cfg = OmegaConf.select(
        cfg, "map_masked_sim_paths", default=None
    )
    _map_masked_tags_cfg = OmegaConf.select(cfg, "map_masked_tags", default=None)
    if _map_masked_sim_paths_cfg is not None and _map_masked_tags_cfg is not None:
        masked_sim_paths = OmegaConf.to_container(
            _map_masked_sim_paths_cfg, resolve=True
        )
        masked_tags = OmegaConf.to_container(_map_masked_tags_cfg, resolve=True)
        for sim_path_str, tag in zip(masked_sim_paths, masked_tags):
            h5_path = Path(sim_path_str)
            if not h5_path.exists():
                log.warning(f"Masked sim {h5_path} does not exist, skipping.")
                continue
            spec, eloss, omega, ombounds = _load_spectrum(
                h5_path, d_omega_slice=d_omega_slice, transpose=is_k2nif4
            )
            _plot_spectrum(
                spec,
                eloss,
                ombounds,
                save_path=out_dir / f"map_masked_spectrum_{tag}.png",
                title=f"MAP (masked {tag})",
                mask_rects=mask_rects,
            )

    # --- Panel row: obs | MAP (+ masked if available) ---
    # Use first masked sim path if available, else omit masked panel
    _first_masked_sim = None
    if _map_masked_sim_paths_cfg is not None:
        _paths = OmegaConf.to_container(_map_masked_sim_paths_cfg, resolve=True)
        if _paths:
            _first_masked_sim = _paths[0]
    if is_k2nif4:
        panel_path_sources = [
            (cfg.get("ref_data_path", None), "Atomic"),
            (cfg.get("table1_ref_sim_path", None), "Bayesian Opt."),
            (cfg.get("map_sim_path", None), "Spectral mean"),
            (cfg.get("map_simple_sim_path", None), "Posterior mean"),
        ]
    else:
        panel_path_sources = [
            (cfg.get("table1_ref_sim_path", None), "Table I Ref."),
            (cfg.get("ref_data_path", None), "Reference"),
            (cfg.get("map_sim_path", None), "Spectral mean"),
            (cfg.get("map_simple_sim_path", None), "Posterior mean"),
        ]
    if _first_masked_sim is not None:
        panel_path_sources.append((_first_masked_sim, "MAP (masked)"))
    # Drop unconfigured optional panels so the row isn't aborted when they're absent
    panel_path_sources = [(p, t) for p, t in panel_path_sources if p is not None]

    # For non-K2NiF4 workflows load the observed spectrum from a text data_file
    if not is_k2nif4:
        data_file = cfg.dataset.data.get("data_file", None)
        if data_file is not None and Path(data_file).exists() and ref_eloss is not None:
            raw = np.loadtxt(data_file).astype(np.float32)
            if d_omega_slice is not None:
                raw = raw[..., :d_omega_slice]
            obs_np = raw

    sim_panels = []
    for h5_path_str, title in panel_path_sources:
        if h5_path_str is None or not Path(h5_path_str).exists():
            log.warning(
                f"Panel row: {title} path not available ({h5_path_str}), skipping panel row."
            )
            sim_panels = []
            break
        spec, *_ = _load_spectrum(
            Path(h5_path_str), d_omega_slice=d_omega_slice, transpose=is_k2nif4
        )
        sim_panels.append((spec, title))

    if obs_np is not None and sim_panels:
        _plot_panel_row(
            obs_np=obs_np,
            panels=sim_panels,
            eloss=ref_eloss,
            ombounds=ref_ombounds,
            save_path=out_dir / "panel_row.png",
            mask_rects=mask_rects,
        )


if __name__ == "__main__":
    main()
