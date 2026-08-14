from .smooth_box import SmoothBoxPrior


class AtomicScaledSmoothBoxPrior(SmoothBoxPrior):
    """
    Smooth-box prior with bounds derived from atomic reference values and
    physics-informed scaling factors.

    Parameter order (must match the edrixs dataset config):
        0  F2_dd    Slater integral (d-d, rank 2)
        1  F2_dp    Slater integral (d-p, rank 2)
        2  F4_dd    Slater integral (d-d, rank 4)  <- ratio-constrained with F2_dd
        3  G1_dp    Slater integral (d-p exchange, rank 1)
        4  G3_dp    Slater integral (d-p exchange, rank 3)
        5  Gam_c    Core broadening
        6  sigma    Spectral resolution
        7  soc_c    Core spin-orbit coupling
        8  soc_v_i  Valence SOC (initial state)
        9  soc_v_n  Valence SOC (final state)
        10 tenDq    Crystal field splitting (10Dq)
        11 xoffset  Energy offset

    Slater integrals (F2_dd, F2_dp, F4_dd, G1_dp, G3_dp) are bounded at
    ``[atomic * slater_scale[0], atomic * slater_scale[1]]``.

    SOC parameters (soc_c, soc_v_i, soc_v_n) are bounded at
    ``[atomic * soc_scale[0], atomic * soc_scale[1]]``.

    Gam_c is bounded symmetrically around ``gam_c_center`` with half-width
    ``gam_c_halfwidth``.

    sigma, tenDq, and xoffset use explicit bounds (they are not scaled from
    an atomic value).

    The F4_dd / F2_dd ratio constraint (Normal distribution) from
    :class:`SmoothBoxPrior` is always activated with ``f2_index=0,
    f4_index=2``. An additional hard constraint ``F4_dd < F2_dd`` is
    enforced (zero density otherwise).

    Args:
        F2_dd_atomic: Atomic reference value for F2_dd (eV).
        F2_dp_atomic: Atomic reference value for F2_dp (eV).
        F4_dd_atomic: Atomic reference value for F4_dd (eV).
        G1_dp_atomic: Atomic reference value for G1_dp (eV).
        G3_dp_atomic: Atomic reference value for G3_dp (eV).
        soc_v_i_atomic: Atomic reference value for valence SOC, initial state (eV).
        soc_v_n_atomic: Atomic reference value for valence SOC, final state (eV).
        soc_c_atomic: Atomic reference value for core SOC (eV).
        slater_scale: (lo, hi) scaling factors applied to Slater integrals.
            Default (0.6, 1.1).
        soc_scale: (lo, hi) scaling factors applied to SOC parameters.
            Default (0.0, 2.0).
        gam_c_center: Center of the Gam_c uniform region (eV). Default 0.57.
        gam_c_halfwidth: Half-width of the Gam_c uniform region (eV).
            Default 0.2.
        sigma_bounds: Explicit (lo, hi) for sigma. Default (0.03299, 0.03301).
        tenDq_bounds: Explicit (lo, hi) for tenDq. Default (0.1, 5.0).
        xoffset_bounds: Explicit (lo, hi) for xoffset. Default (-10.0, 10.0).
        taper_fraction: Fraction of each bound extent used for tapering on
            each side. Default 0.1.
        ratio_mean: Mean of the F4_dd / F2_dd ratio distribution. Default 0.625.
        ratio_std: Std of the F4_dd / F2_dd ratio distribution. Default 0.1.
    """

    def __init__(
        self,
        F2_dd_atomic,
        F2_dp_atomic,
        F4_dd_atomic,
        G1_dp_atomic,
        G3_dp_atomic,
        soc_v_i_atomic,
        soc_v_n_atomic,
        soc_c_atomic,
        slater_scale=(0.6, 1.1),
        soc_scale=(0.0, 2.0),
        gam_c_center=0.57,
        gam_c_halfwidth=0.2,
        sigma_bounds=(0.03299, 0.03301),
        tenDq_bounds=(0.1, 5.0),
        xoffset_bounds=(-10.0, 10.0),
        taper_fraction=0.1,
        ratio_mean=0.625,
        ratio_std=0.1,
    ):
        sl_lo, sl_hi = slater_scale
        soc_lo, soc_hi = soc_scale

        prior_bounds = [
            [F2_dd_atomic * sl_lo, F2_dd_atomic * sl_hi],  # 0: F2_dd
            [F2_dp_atomic * sl_lo, F2_dp_atomic * sl_hi],  # 1: F2_dp
            [
                F4_dd_atomic * sl_lo,
                F4_dd_atomic * sl_hi,
            ],  # 2: F4_dd (ratio-constrained)
            [G1_dp_atomic * sl_lo, G1_dp_atomic * sl_hi],  # 3: G1_dp
            [G3_dp_atomic * sl_lo, G3_dp_atomic * sl_hi],  # 4: G3_dp
            [
                gam_c_center - gam_c_halfwidth,
                gam_c_center + gam_c_halfwidth,
            ],  # 5: Gam_c
            list(sigma_bounds),  # 6: sigma
            [soc_c_atomic * soc_lo, soc_c_atomic * soc_hi],  # 7: soc_c
            [soc_v_i_atomic * soc_lo, soc_v_i_atomic * soc_hi],  # 8: soc_v_i
            [soc_v_n_atomic * soc_lo, soc_v_n_atomic * soc_hi],  # 9: soc_v_n
            list(tenDq_bounds),  # 10: tenDq
            list(xoffset_bounds),  # 11: xoffset
        ]

        super().__init__(
            prior_bounds=prior_bounds,
            taper_fraction=taper_fraction,
            f2_index=0,
            f4_index=2,
            ratio_mean=ratio_mean,
            ratio_std=ratio_std,
            enforce_f4_lt_f2=True,
        )

        # Store for introspection and logging.
        self.atomic_values = {
            "F2_dd": F2_dd_atomic,
            "F2_dp": F2_dp_atomic,
            "F4_dd": F4_dd_atomic,
            "G1_dp": G1_dp_atomic,
            "G3_dp": G3_dp_atomic,
            "soc_v_i": soc_v_i_atomic,
            "soc_v_n": soc_v_n_atomic,
            "soc_c": soc_c_atomic,
        }
        self.slater_scale = tuple(slater_scale)
        self.soc_scale = tuple(soc_scale)
