import torch
from torch.distributions import Normal

from .smooth_box import SmoothBoxPrior


class K2NiF4SmoothBoxPrior(SmoothBoxPrior):
    """Smooth-box prior for K2NiF4 with tied initial/intermediate state Slater integrals.

    Parameter order (alphabetical HDF5 key order):
        0  F2_dd     d-d Slater F2 (shared initial & intermediate)
        1  F2_dp     d-p Slater F2
        2  F4_dd     d-d Slater F4 (shared initial & intermediate, ratio-constrained)
        3  G1_dp     d-p exchange G1
        4  G3_dp     d-p exchange G3
        5  Gam_c     core-hole lifetime broadening
        6  eshift    incident energy offset
        7  sigma     instrumental resolution (nuisance)
        8  soc_c     core spin-orbit coupling
        9  soc_v_i   valence SOC, initial state
        10 soc_v_n   valence SOC, intermediate state
        11 tenDq     crystal field splitting

    F4_dd / F2_dd is drawn from a Normal ratio distribution (ratio_mean ± ratio_std).
    """

    _RATIO_PAIRS = [(0, 2)]  # (F2_dd, F4_dd)

    def __init__(
        self,
        F2_dd_atomic=12.234,
        F4_dd_atomic=7.598,
        F2_dp_atomic=7.721,
        G1_dp_atomic=5.787,
        G3_dp_atomic=3.291,
        soc_v_i_atomic=0.083,
        soc_v_n_atomic=0.102,
        soc_c_atomic=11.507,
        slater_scale=(0.3, 1.1),
        soc_scale=(0.8, 1.5),
        gam_c_bounds=(0.1, 0.8),
        sigma_bounds=(0.01, 0.05),
        tenDq_bounds=(0.1, 5.0),
        eshift_bounds=(-10.0, 10.0),
        taper_fraction=0.1,
        ratio_mean=0.625,
        ratio_std=0.1,
        enforce_f4_lt_f2=False,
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
            list(gam_c_bounds),  # 5: Gam_c
            list(eshift_bounds),  # 6: eshift
            list(sigma_bounds),  # 7: sigma (nuisance)
            [soc_c_atomic * soc_lo, soc_c_atomic * soc_hi],  # 8: soc_c
            [soc_v_i_atomic * soc_lo, soc_v_i_atomic * soc_hi],  # 9: soc_v_i
            [soc_v_n_atomic * soc_lo, soc_v_n_atomic * soc_hi],  # 10: soc_v_n
            list(tenDq_bounds),  # 11: tenDq
        ]

        super().__init__(prior_bounds=prior_bounds, taper_fraction=taper_fraction)

        self._ratio_dist = Normal(ratio_mean, ratio_std)
        self._enforce_f4_lt_f2 = enforce_f4_lt_f2
        self._constrained_f4_indices = {f4 for _, f4 in self._RATIO_PAIRS}

    def sample(self, sample_shape=torch.Size()):
        if isinstance(sample_shape, int):
            sample_shape = torch.Size([sample_shape])
        elif isinstance(sample_shape, tuple):
            sample_shape = torch.Size(sample_shape)

        n_samples = max(sample_shape.numel(), 1)
        collected = torch.empty(0, self.n_params)

        while collected.shape[0] < n_samples:
            n_propose = max(4 * (n_samples - collected.shape[0]), 256)

            proposal = self.bounds[:, 0] + (
                self.bounds[:, 1] - self.bounds[:, 0]
            ) * torch.rand(n_propose, self.n_params)

            for f2_idx, f4_idx in self._RATIO_PAIRS:
                ratios = self._ratio_dist.sample(torch.Size([n_propose]))
                proposal[:, f4_idx] = proposal[:, f2_idx] * ratios

            weights = self._taper_weight(proposal)
            accept_prob = weights.prod(dim=-1)
            accepted = proposal[torch.rand(n_propose) < accept_prob]
            collected = torch.cat([collected, accepted], dim=0)

        total_shape = sample_shape + self.event_shape
        return collected[:n_samples].reshape(total_shape)

    def log_prob(self, value):
        weights = self._taper_weight(value)
        log_p = torch.zeros(value.shape[:-1], device=value.device)

        for i in range(self.n_params):
            if i in self._constrained_f4_indices:
                continue
            w_i = weights[..., i]
            log_z_i = self.log_normalizations[i].to(value.device)
            param_lp = torch.where(
                w_i > 0,
                torch.log(w_i) - log_z_i,
                torch.tensor(float("-inf"), device=value.device),
            )
            log_p = log_p + param_lp

        for f2_idx, f4_idx in self._RATIO_PAIRS:
            f2 = value[..., f2_idx]
            f4 = value[..., f4_idx]
            ratio = f4 / (f2 + 1e-10)
            f4_lp = self._ratio_dist.log_prob(ratio) - torch.log(f2 + 1e-10)

            w_f4 = weights[..., f4_idx]
            taper_lp = torch.where(
                w_f4 > 0,
                torch.log(w_f4),
                torch.tensor(float("-inf"), device=value.device),
            )
            f4_lp = f4_lp + taper_lp

            if self._enforce_f4_lt_f2:
                f4_lp = torch.where(
                    f4 < f2,
                    f4_lp,
                    torch.tensor(float("-inf"), device=value.device),
                )

            log_p = torch.where(torch.isfinite(log_p), log_p + f4_lp, log_p)

        return log_p
