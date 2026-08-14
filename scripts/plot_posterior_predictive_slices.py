"""Plot 1-D posterior-predictive profiles along both spectrum axes.

Produces two single-row figures written to <measure_dir>/posterior_predictive/:

  predictive_slices_eloss.png
      Incident-energy profiles (fix ΔE window, integrate → 1-D vs ω).
      Each panel: data, reference, MAP, Posterior mean ± band.

  predictive_slices_omega.png
      Energy-loss profiles (fix δω window, integrate → 1-D vs ΔE).
      Same overlays.

Required inputs (passed via Hydra / CLI overrides):
  measure_dir         - path to round directory (contains posterior_peaks/, etc.)
  predictive_sim_path - path to posterior_predictive/simulations.h5
  dataset             - Hydra config group for data loading
  +ref_sim_path       - (optional) path to reference simulations.h5
"""

import logging
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import hydra
from omegaconf import DictConfig

from sbi_maq.data.base import SBIDataset
from sbi_maq.utils.plot_images import plot_rixs

log = logging.getLogger(__name__)

DEFAULT_ELOSS_WINDOWS = [[0.8, 1.1], [1.1, 1.4], [1.4, 1.7], [1.7, 2.0]]
DEFAULT_OMEGA_WINDOWS = [[0.0, 4.0], [4.0, 8.0], [8.0, 12.0]]

# Percentile band for posterior predictive uncertainty
LOW_PCT = 16
HIGH_PCT = 84


def _load_first_spectrum(h5_path: Path, data: "SBIDataset") -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        spec = f["spectra"][0]
    return data.normalize(spec)


def _load_all_spectra(h5_path: Path, data: "SBIDataset") -> np.ndarray:
    """Load and normalise all spectra from an HDF5 file. Returns [N, n_eloss, n_omega]."""
    with h5py.File(h5_path, "r") as f:
        specs = f["spectra"][:]
    return data.normalize(specs)


def _incident_profile(
    spectrum: np.ndarray, eloss: np.ndarray, lo: float, hi: float
) -> np.ndarray:
    mask = (eloss >= lo) & (eloss <= hi)
    if not mask.any():
        raise ValueError(f"No eloss values in window [{lo}, {hi}] eV")
    return spectrum[..., mask, :].sum(axis=-2)


def _eloss_profile(
    spectrum: np.ndarray, omega: np.ndarray, lo: float, hi: float
) -> np.ndarray:
    mask = (omega >= lo) & (omega <= hi)
    if not mask.any():
        raise ValueError(f"No omega values in window [{lo}, {hi}] eV")
    return spectrum[..., mask].sum(axis=-1)


def _predictive_band(profiles: np.ndarray):
    """Return (mean, lo_band, hi_band) along axis=0."""
    return (
        profiles.mean(axis=0),
        np.percentile(profiles, LOW_PCT, axis=0),
        np.percentile(profiles, HIGH_PCT, axis=0),
    )


def _plot_comparison(
    axes,
    x_axis: np.ndarray,
    windows,
    profile_fn,
    obs_spectrum: np.ndarray,
    pred_spectra: np.ndarray,
    ref_spectrum,
    x_label: str,
    window_label_fmt: str,
):
    """Fill a single row of axes with mean ± band intensity profiles."""
    for col_j, (lo, hi) in enumerate(windows):
        ax = axes[col_j]

        obs_profile = profile_fn(obs_spectrum, lo, hi)

        pred_profiles = np.stack(
            [profile_fn(pred_spectra[i], lo, hi) for i in range(len(pred_spectra))]
        )
        pred_mean, pred_lo, pred_hi = _predictive_band(pred_profiles)

        ax.plot(
            x_axis,
            obs_profile,
            color="black",
            lw=2.0,
            alpha=0.8,
            label="Data",
            zorder=2,
        )
        if ref_spectrum is not None:
            ref_profile = profile_fn(ref_spectrum, lo, hi)
            ax.plot(
                x_axis,
                ref_profile,
                color="tab:green",
                lw=2.0,
                alpha=0.8,
                ls="--",
                label="Bayesian Opt.",
                zorder=2,
            )
        ax.fill_between(
            x_axis,
            pred_lo,
            pred_hi,
            color="tab:blue",
            alpha=0.35,
            label="68% C.I.",
            zorder=3,
        )
        ax.plot(x_axis, pred_lo, color="tab:blue", lw=0.8, alpha=0.7, zorder=3)
        ax.plot(x_axis, pred_hi, color="tab:blue", lw=0.8, alpha=0.7, zorder=3)
        ax.plot(
            x_axis,
            pred_mean,
            color="tab:blue",
            lw=2.0,
            alpha=0.9,
            label="Posterior mean",
            zorder=3,
        )

        ax.set_xlabel(x_label, fontsize=12)
        ax.tick_params(labelsize=11)
        ax.legend(fontsize=10, frameon=False)
        if col_j == 0:
            ax.set_ylabel("Summed intensity", fontsize=12)
        else:
            ax.tick_params(labelleft=False)


def _plot_samples(
    axes,
    x_axis: np.ndarray,
    windows,
    profile_fn,
    obs_spectrum: np.ndarray,
    pred_spectra: np.ndarray,
    ref_spectrum,
    x_label: str,
    window_label_fmt: str,
    n_plot: int = 10,
    rng: np.random.Generator = None,
):
    """Fill a single row of axes showing individual posterior samples as thin lines."""
    if rng is None:
        rng = np.random.default_rng()
    idx = rng.choice(
        len(pred_spectra), size=min(n_plot, len(pred_spectra)), replace=False
    )
    plot_spectra = pred_spectra[idx]

    for col_j, (lo, hi) in enumerate(windows):
        ax = axes[col_j]

        obs_profile = profile_fn(obs_spectrum, lo, hi)

        ax.plot(
            x_axis,
            obs_profile,
            color="black",
            lw=2.0,
            alpha=0.8,
            label="Data",
            zorder=2,
        )
        if ref_spectrum is not None:
            ref_profile = profile_fn(ref_spectrum, lo, hi)
            ax.plot(
                x_axis,
                ref_profile,
                color="tab:green",
                lw=2.0,
                alpha=0.8,
                ls="--",
                label="Bayesian Opt.",
                zorder=2,
            )

        for i, spec in enumerate(plot_spectra):
            profile = profile_fn(spec, lo, hi)
            ax.plot(
                x_axis,
                profile,
                color="tab:blue",
                lw=0.6,
                alpha=0.5,
                label="Posterior samples" if i == 0 else None,
                zorder=3,
            )

        ax.set_xlabel(x_label, fontsize=12)
        ax.tick_params(labelsize=11)
        ax.legend(fontsize=10, frameon=False)
        if col_j == 0:
            ax.set_ylabel("Summed intensity", fontsize=12)
        else:
            ax.tick_params(labelleft=False)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    logging.basicConfig(level=logging.INFO)

    measure_dir = Path(cfg.measure_dir)
    out_subdir = cfg.get("out_subdir", "posterior_predictive")
    out_dir = measure_dir / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    eloss_windows = [list(w) for w in cfg.get("eloss_windows", DEFAULT_ELOSS_WINDOWS)]
    omega_windows = [list(w) for w in cfg.get("omega_windows", DEFAULT_OMEGA_WINDOWS)]
    n_plot_samples = int(cfg.get("n_plot_samples", 100))
    rng = np.random.default_rng(cfg.get("seed", 0))

    # --- Load observed spectrum ---
    is_k2nif4 = cfg.get("is_k2nif4", False)
    data: SBIDataset = hydra.utils.call(cfg.dataset.data)
    obs_spectrum = data.data_obs.squeeze(0).cpu().numpy()  # [n_eloss, n_omega]

    # --- Load posterior predictive spectra ---
    pred_sim_path = Path(cfg.predictive_sim_path)
    pred_spectra = _load_all_spectra(pred_sim_path, data)  # [N, n_eloss, n_omega]
    log.info(
        f"Loaded {len(pred_spectra)} posterior predictive spectra from {pred_sim_path}"
    )

    if is_k2nif4:
        with h5py.File(pred_sim_path, "r") as f:
            eloss = f["eloss"][:]
            omega_bounds = f["omega_bounds"][:]
        obs_spectrum = obs_spectrum.T
        pred_spectra = pred_spectra.transpose(0, 2, 1)
        omega = np.linspace(0, omega_bounds[1] - omega_bounds[0], obs_spectrum.shape[1])
        eloss_windows = [
            [eloss[0], eloss[len(eloss) // 3]],
            [eloss[len(eloss) // 3], eloss[2 * len(eloss) // 3]],
            [eloss[2 * len(eloss) // 3], eloss[-1]],
        ]
        omega_windows = [
            [omega[0], omega[len(omega) // 3]],
            [omega[len(omega) // 3], omega[2 * len(omega) // 3]],
            [omega[2 * len(omega) // 3], omega[-1]],
        ]
    else:
        spec_shape = obs_spectrum.shape
        eloss = np.linspace(0.5, 2.0, spec_shape[0])
        omega = np.linspace(0.0, 12.0, spec_shape[1])

    # --- Load optional reference spectrum ---
    ref_sim_path_str = cfg.get("ref_sim_path", None)
    ref_spectrum = None
    if ref_sim_path_str:
        ref_path = Path(ref_sim_path_str)
        if ref_path.exists():
            ref_spectrum = _load_first_spectrum(ref_path, data)
            if is_k2nif4:
                ref_spectrum = ref_spectrum.T
            log.info(f"Loaded reference spectrum from {ref_path}")
        else:
            log.warning(
                f"ref_sim_path '{ref_path}' not found; skipping reference line."
            )

    # -------------------------------------------------------------------------
    # Figure 1: eloss-window slices → incident-energy profiles
    # -------------------------------------------------------------------------
    n_windows = len(eloss_windows)
    fig1, axes1 = plt.subplots(
        1,
        n_windows,
        figsize=(4.0 * n_windows, 3.5),
        squeeze=False,
        sharey=True,
    )
    _plot_comparison(
        axes1[0],
        omega,
        eloss_windows,
        lambda spec, lo, hi: _incident_profile(spec, eloss, lo, hi),
        obs_spectrum,
        pred_spectra,
        ref_spectrum,
        x_label="Incident energy (rel. edge, eV)",
        window_label_fmt="ΔE ∈ [{lo}, {hi}] eV",
    )
    fig1.tight_layout()
    fig1.subplots_adjust(wspace=0)
    out1 = out_dir / "predictive_slices_eloss.pdf"
    fig1.savefig(out1, bbox_inches="tight")
    plt.close(fig1)
    log.info(f"Saved {out1}")

    # -------------------------------------------------------------------------
    # Figure 2: omega-window slices → energy-loss profiles
    # -------------------------------------------------------------------------
    n_owindows = len(omega_windows)
    fig2, axes2 = plt.subplots(
        1,
        n_owindows,
        figsize=(4.0 * n_owindows, 3.5),
        squeeze=False,
        sharey=True,
    )
    _plot_comparison(
        axes2[0],
        eloss,
        omega_windows,
        lambda spec, lo, hi: _eloss_profile(spec, omega, lo, hi),
        obs_spectrum,
        pred_spectra,
        ref_spectrum,
        x_label=r"$\hbar\Omega\:(\mathrm{eV})$",
        window_label_fmt=r"$\Delta\omega$ ∈ [{lo}, {hi}] eV",
    )
    fig2.tight_layout()
    fig2.subplots_adjust(wspace=0)
    out2 = out_dir / "predictive_slices_omega.pdf"
    fig2.savefig(out2, bbox_inches="tight")
    plt.close(fig2)
    log.info(f"Saved {out2}")

    # -------------------------------------------------------------------------
    # Figure 3: eloss-window slices — individual sample lines
    # -------------------------------------------------------------------------
    fig3, axes3 = plt.subplots(
        1,
        n_windows,
        figsize=(4.0 * n_windows, 3.5),
        squeeze=False,
        sharey=True,
    )
    _plot_samples(
        axes3[0],
        omega,
        eloss_windows,
        lambda spec, lo, hi: _incident_profile(spec, eloss, lo, hi),
        obs_spectrum,
        pred_spectra,
        ref_spectrum,
        x_label="Incident energy (rel. edge, eV)",
        window_label_fmt="ΔE ∈ [{lo}, {hi}] eV",
        n_plot=n_plot_samples,
        rng=rng,
    )
    fig3.tight_layout()
    fig3.subplots_adjust(wspace=0)
    out3 = out_dir / "predictive_slices_eloss_samples.pdf"
    fig3.savefig(out3, bbox_inches="tight")
    plt.close(fig3)
    log.info(f"Saved {out3}")

    # -------------------------------------------------------------------------
    # Figure 4: omega-window slices — individual sample lines
    # -------------------------------------------------------------------------
    fig4, axes4 = plt.subplots(
        1,
        n_owindows,
        figsize=(4.0 * n_owindows, 3.5),
        squeeze=False,
        sharey=True,
    )
    _plot_samples(
        axes4[0],
        eloss,
        omega_windows,
        lambda spec, lo, hi: _eloss_profile(spec, omega, lo, hi),
        obs_spectrum,
        pred_spectra,
        ref_spectrum,
        x_label=r"$\hbar\Omega\:(\mathrm{eV})$",
        window_label_fmt=r"$\Delta\omega$ ∈ [{lo}, {hi}] eV",
        n_plot=n_plot_samples,
        rng=rng,
    )
    fig4.tight_layout()
    fig4.subplots_adjust(wspace=0)
    out4 = out_dir / "predictive_slices_omega_samples.pdf"
    fig4.savefig(out4, bbox_inches="tight")
    plt.close(fig4)
    log.info(f"Saved {out4}")

    # -------------------------------------------------------------------------
    # Figure 5: Full ℏΩ integral → single 1-D profile vs δω
    # -------------------------------------------------------------------------
    obs_full = obs_spectrum.sum(axis=-2)
    pred_full = pred_spectra.sum(axis=-2)  # [N, n_omega]
    pred_full_mean, pred_full_lo, pred_full_hi = _predictive_band(pred_full)

    fig5, ax5 = plt.subplots(figsize=(5.0, 3.5))
    ax5.plot(omega, obs_full, color="black", lw=2.0, alpha=0.8, label="Data", zorder=2)
    if ref_spectrum is not None:
        ref_full = ref_spectrum.sum(axis=-2)
        ax5.plot(
            omega,
            ref_full,
            color="tab:green",
            lw=2.0,
            alpha=0.8,
            ls="--",
            label="Bayesian Opt.",
            zorder=2,
        )
    ax5.fill_between(
        omega,
        pred_full_lo,
        pred_full_hi,
        color="tab:blue",
        alpha=0.35,
        label="68% C.I.",
        zorder=3,
    )
    ax5.plot(omega, pred_full_lo, color="tab:blue", lw=0.8, alpha=0.7, zorder=3)
    ax5.plot(omega, pred_full_hi, color="tab:blue", lw=0.8, alpha=0.7, zorder=3)
    ax5.plot(
        omega,
        pred_full_mean,
        color="tab:blue",
        lw=2.0,
        alpha=0.9,
        label="Posterior mean",
        zorder=3,
    )
    ax5.set_xlabel(r"Incident energy (rel. edge, eV)", fontsize=12)
    ax5.set_ylabel(r"Total intensity (sum over $\hbar\Omega$)", fontsize=12)
    ax5.tick_params(labelsize=11)
    ax5.legend(fontsize=10, frameon=False)
    fig5.tight_layout()
    out5 = out_dir / "predictive_full_eloss_vs_omega.pdf"
    fig5.savefig(out5, bbox_inches="tight")
    plt.close(fig5)
    log.info(f"Saved {out5}")

    # -------------------------------------------------------------------------
    # Figure 5b: Full E_loss integral — individual sample lines
    # -------------------------------------------------------------------------
    fig5b, ax5b = plt.subplots(figsize=(5.0, 3.5))
    ax5b.plot(omega, obs_full, color="black", lw=2.0, alpha=0.8, label="Data", zorder=2)
    if ref_spectrum is not None:
        ax5b.plot(
            omega,
            ref_full,
            color="tab:green",
            lw=2.0,
            alpha=0.8,
            ls="--",
            label="Bayesian Opt.",
            zorder=2,
        )
    idx_full = rng.choice(
        len(pred_full), size=min(n_plot_samples, len(pred_full)), replace=False
    )
    for i, si in enumerate(idx_full):
        ax5b.plot(
            omega,
            pred_full[si],
            color="tab:blue",
            lw=0.6,
            alpha=0.5,
            label="Posterior samples" if i == 0 else None,
            zorder=3,
        )
    ax5b.set_xlabel(r"Incident energy (rel. edge, eV)", fontsize=12)
    ax5b.set_ylabel(r"Total intensity (sum over $\hbar\Omega$)", fontsize=12)
    ax5b.tick_params(labelsize=11)
    ax5b.legend(fontsize=10, frameon=False)
    fig5b.tight_layout()
    out5b = out_dir / "predictive_full_eloss_vs_omega_samples.pdf"
    fig5b.savefig(out5b, bbox_inches="tight")
    plt.close(fig5b)
    log.info(f"Saved {out5b}")

    # -------------------------------------------------------------------------
    # Figure 6: 2D posterior predictive mean
    # -------------------------------------------------------------------------
    pred_mean_2d = pred_spectra.mean(axis=0)  # [n_eloss, n_omega]
    ombounds = [omega[0], omega[-1]]
    fig6, _ = plot_rixs(pred_mean_2d, eloss=eloss, ombounds=ombounds)
    out6 = out_dir / "predictive_mean_2d.pdf"
    fig6.savefig(out6, bbox_inches="tight")
    plt.close(fig6)
    log.info(f"Saved {out6}")

    # -------------------------------------------------------------------------
    # Figure 7 variants: Combined 4-panel (3 Δω slices + full ℏΩ integral)
    # -------------------------------------------------------------------------

    def _make_combined_band(band_specs, suffix):
        """Create combined panel figure with one or more CI bands.

        band_specs: list of (lo_pct, hi_pct, alpha, label) tuples, outer first.
        First 3 panels share y-axis; 4th panel (full integral) is independent.
        """
        n_combined = n_owindows + 1
        fig = plt.figure(figsize=(4.0 * n_combined, 3.5))
        outer_gs = fig.add_gridspec(1, 2, width_ratios=[n_owindows, 1], wspace=0.15)
        inner_gs = outer_gs[0, 0].subgridspec(1, n_owindows, wspace=0.0)
        axes_shared = [fig.add_subplot(inner_gs[0, 0])]
        for col_j in range(1, n_owindows):
            axes_shared.append(
                fig.add_subplot(inner_gs[0, col_j], sharey=axes_shared[0])
            )
        ax_full = fig.add_subplot(outer_gs[0, 1])

        for col_j, (lo, hi) in enumerate(omega_windows):
            ax = axes_shared[col_j]
            obs_profile = _eloss_profile(obs_spectrum, omega, lo, hi)
            pred_profiles = np.stack(
                [
                    _eloss_profile(pred_spectra[i], omega, lo, hi)
                    for i in range(len(pred_spectra))
                ]
            )
            pred_mean = pred_profiles.mean(axis=0)

            ax.plot(
                eloss,
                obs_profile,
                color="black",
                lw=2.0,
                alpha=0.8,
                label="Data",
                zorder=2,
            )
            if ref_spectrum is not None:
                ref_profile = _eloss_profile(ref_spectrum, omega, lo, hi)
                ax.plot(
                    eloss,
                    ref_profile,
                    color="tab:green",
                    lw=2.0,
                    alpha=0.8,
                    ls="--",
                    label="Bayesian Opt.",
                    zorder=2,
                )
            for lo_pct, hi_pct, alpha, label in band_specs:
                band_lo = np.percentile(pred_profiles, lo_pct, axis=0)
                band_hi = np.percentile(pred_profiles, hi_pct, axis=0)
                ax.fill_between(
                    eloss,
                    band_lo,
                    band_hi,
                    color="tab:blue",
                    alpha=alpha,
                    label=label,
                    zorder=3,
                )
            ax.plot(
                eloss,
                pred_mean,
                color="tab:blue",
                lw=2.0,
                alpha=0.9,
                label="Posterior mean",
                zorder=3,
            )

            ax.set_xlabel(r"$\hbar\Omega\:(\mathrm{eV})$", fontsize=12)
            ax.tick_params(labelsize=11)
            ax.legend(fontsize=9, frameon=False)
            if col_j == 0:
                ax.set_ylabel("Summed intensity", fontsize=12)
            else:
                ax.tick_params(labelleft=False)

        ax_full.plot(
            omega, obs_full, color="black", lw=2.0, alpha=0.8, label="Data", zorder=2
        )
        if ref_spectrum is not None:
            ax_full.plot(
                omega,
                ref_full,
                color="tab:green",
                lw=2.0,
                alpha=0.8,
                ls="--",
                label="Bayesian Opt.",
                zorder=2,
            )
        for lo_pct, hi_pct, alpha, label in band_specs:
            band_lo = np.percentile(pred_full, lo_pct, axis=0)
            band_hi = np.percentile(pred_full, hi_pct, axis=0)
            ax_full.fill_between(
                omega,
                band_lo,
                band_hi,
                color="tab:blue",
                alpha=alpha,
                label=label,
                zorder=3,
            )
        ax_full.plot(
            omega,
            pred_full_mean,
            color="tab:blue",
            lw=2.0,
            alpha=0.9,
            label="Posterior mean",
            zorder=3,
        )
        ax_full.set_xlabel(r"$\Delta\omega_{\rm in}\:(\mathrm{eV})$", fontsize=12)
        ax_full.tick_params(labelsize=11)
        ax_full.set_ylabel("Summed intensity", fontsize=12)
        ax_full.legend(fontsize=9, frameon=False)

        fig.tight_layout()
        out_path = out_dir / f"predictive_omega_slices_combined{suffix}.pdf"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Saved {out_path}")

    # Version 1: 95% CI
    _make_combined_band([(2.5, 97.5, 0.35, "95% C.I.")], "")
    # Version 2: dual bands (68% + 95%)
    _make_combined_band(
        [(2.5, 97.5, 0.2, "95% C.I."), (16, 84, 0.4, "68% C.I.")],
        "_dual_band",
    )

    # Version 3: all samples
    n_combined = n_owindows + 1
    fig7s = plt.figure(figsize=(4.0 * n_combined, 3.5))
    outer_gs7s = fig7s.add_gridspec(1, 2, width_ratios=[n_owindows, 1], wspace=0.15)
    inner_gs7s = outer_gs7s[0, 0].subgridspec(1, n_owindows, wspace=0.0)
    axes7s_shared = [fig7s.add_subplot(inner_gs7s[0, 0])]
    for col_j in range(1, n_owindows):
        axes7s_shared.append(
            fig7s.add_subplot(inner_gs7s[0, col_j], sharey=axes7s_shared[0])
        )
    ax_full_s = fig7s.add_subplot(outer_gs7s[0, 1])

    for col_j, (lo, hi) in enumerate(omega_windows):
        ax = axes7s_shared[col_j]
        obs_profile = _eloss_profile(obs_spectrum, omega, lo, hi)
        pred_profiles = np.stack(
            [
                _eloss_profile(pred_spectra[i], omega, lo, hi)
                for i in range(len(pred_spectra))
            ]
        )
        for i in range(len(pred_profiles)):
            ax.plot(
                eloss, pred_profiles[i], color="tab:blue", lw=0.3, alpha=0.15, zorder=1
            )
        ax.plot(
            eloss, obs_profile, color="black", lw=2.0, alpha=0.8, label="Data", zorder=2
        )
        if ref_spectrum is not None:
            ref_profile = _eloss_profile(ref_spectrum, omega, lo, hi)
            ax.plot(
                eloss,
                ref_profile,
                color="tab:green",
                lw=2.0,
                alpha=0.8,
                ls="--",
                label="Bayesian Opt.",
                zorder=2,
            )
        ax.set_xlabel(r"$\hbar\Omega\:(\mathrm{eV})$", fontsize=12)
        ax.tick_params(labelsize=11)
        ax.legend(fontsize=9, frameon=False)
        if col_j == 0:
            ax.set_ylabel("Summed intensity", fontsize=12)
        else:
            ax.tick_params(labelleft=False)

    for i in range(len(pred_full)):
        ax_full_s.plot(
            omega, pred_full[i], color="tab:blue", lw=0.3, alpha=0.15, zorder=1
        )
    ax_full_s.plot(
        omega, obs_full, color="black", lw=2.0, alpha=0.8, label="Data", zorder=2
    )
    if ref_spectrum is not None:
        ax_full_s.plot(
            omega,
            ref_full,
            color="tab:green",
            lw=2.0,
            alpha=0.8,
            ls="--",
            label="Bayesian Opt.",
            zorder=2,
        )
    ax_full_s.set_xlabel(r"$\Delta\omega_{\rm in}\:(\mathrm{eV})$", fontsize=12)
    ax_full_s.tick_params(labelsize=11)
    ax_full_s.set_ylabel("Summed intensity", fontsize=12)
    ax_full_s.legend(fontsize=9, frameon=False)

    fig7s.tight_layout()
    out7s = out_dir / "predictive_omega_slices_combined_samples.pdf"
    fig7s.savefig(out7s, bbox_inches="tight")
    plt.close(fig7s)
    log.info(f"Saved {out7s}")


if __name__ == "__main__":
    main()
