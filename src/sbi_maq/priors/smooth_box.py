import math

import torch
from torch.distributions import Normal
from torch.distributions.distribution import Distribution


class SmoothBoxPrior(Distribution):
    """
    Prior that is uniform in a central region and smoothly tapers to zero at
    the edges using a raised-cosine (Tukey window) taper.

    For each parameter i with bounds [a, b] and taper width w = taper_fraction * (b - a):
        - x in [a, a+w]:   weight = 0.5 * (1 - cos(pi * (x - a) / w))
        - x in [a+w, b-w]: weight = 1.0
        - x in [b-w, b]:   weight = 0.5 * (1 + cos(pi * (x - (b-w)) / w))
        - x outside [a, b]: weight = 0.0

    The normalization constant for parameter i is:
        Z_i = (b_i - a_i) * (1 - taper_fraction)

    Optionally supports a constrained ratio between two parameters (e.g.
    F4_dd / F2_dd), identical to ConstrainedRatioDistribution but with smooth
    tapering instead of hard bounds.

    Args:
        prior_bounds: List of [min, max] pairs for each parameter.
        taper_fraction: Fraction of each bound extent used for tapering on
            each side. Must be in [0, 0.5]. Default 0.1.
        f2_index: Index of the denominator parameter for ratio constraint.
        f4_index: Index of the numerator parameter for ratio constraint.
        ratio_mean: Target mean for the f4/f2 ratio.
        ratio_std: Standard deviation for the f4/f2 ratio.
        enforce_f4_lt_f2: If True, hard-constrain f4 < f2 (zero density
            whenever f4 >= f2). Requires the ratio constraint to be active.
            Default False.
    """

    def __init__(
        self,
        prior_bounds,
        taper_fraction=0.1,
        f2_index=None,
        f4_index=None,
        ratio_mean=None,
        ratio_std=None,
        enforce_f4_lt_f2=False,
    ):
        super().__init__(validate_args=False)

        if not 0.0 <= taper_fraction <= 0.5:
            raise ValueError(
                f"taper_fraction must be in [0, 0.5], got {taper_fraction}"
            )

        self.n_params = len(prior_bounds)
        self.taper_fraction = taper_fraction

        # Ratio-constraint parameters
        self.f2_index = f2_index
        self.f4_index = f4_index
        self.ratio_mean = ratio_mean
        self.ratio_std = ratio_std
        self.use_ratio_constraint = all(
            x is not None for x in [f2_index, f4_index, ratio_mean, ratio_std]
        )
        self.enforce_f4_lt_f2 = enforce_f4_lt_f2 and self.use_ratio_constraint

        # Use the property setter so taper_widths / log_normalizations are
        # kept consistent whenever bounds are updated externally.
        self.bounds = prior_bounds

    # ------------------------------------------------------------------
    # Bounds property — keeps derived tensors in sync on assignment
    # ------------------------------------------------------------------

    @property
    def bounds(self):
        return self._bounds

    @bounds.setter
    def bounds(self, value):
        self._bounds = torch.tensor(value, dtype=torch.float32)
        extents = self._bounds[:, 1] - self._bounds[:, 0]
        self.taper_widths = self.taper_fraction * extents
        # Z_i = (b_i - a_i) * (1 - taper_fraction)
        self.log_normalizations = torch.log(extents * (1.0 - self.taper_fraction))

    # ------------------------------------------------------------------
    # Distribution shape helpers
    # ------------------------------------------------------------------

    @property
    def batch_shape(self):
        return torch.Size()

    @property
    def event_shape(self):
        return torch.Size([self.n_params])

    # ------------------------------------------------------------------
    # Taper weight computation
    # ------------------------------------------------------------------

    def _taper_weight(self, value):
        """Compute the cosine-taper weight in [0, 1] for every parameter dimension.

        Args:
            value: Tensor of shape (..., n_params).

        Returns:
            Tensor of same shape with taper weights.
        """
        a = self.bounds[:, 0].to(value.device)
        b = self.bounds[:, 1].to(value.device)
        w = self.taper_widths.to(value.device)

        # Guard against division by zero when taper_fraction == 0.
        w_safe = torch.clamp(w, min=1e-12)

        # Start with weight = 1 everywhere.
        weight = torch.ones_like(value)

        # Left taper region: x in [a, a + w)
        left_mask = (value >= a) & (value < a + w)
        left_arg = math.pi * (value - a) / w_safe
        weight = torch.where(left_mask, 0.5 * (1.0 - torch.cos(left_arg)), weight)

        # Right taper region: x in (b - w, b]
        right_mask = (value > b - w) & (value <= b)
        right_arg = math.pi * (value - (b - w)) / w_safe
        weight = torch.where(right_mask, 0.5 * (1.0 + torch.cos(right_arg)), weight)

        # Outside bounds: weight = 0
        outside = (value < a) | (value > b)
        weight = torch.where(outside, torch.zeros_like(weight), weight)

        return weight

    # ------------------------------------------------------------------
    # Sampling (rejection sampling)
    # ------------------------------------------------------------------

    def sample(self, sample_shape=torch.Size()):
        """Sample from the smooth-box prior via rejection sampling.

        Proposals are drawn uniformly inside the bounding box (or from the
        ratio distribution for f4 when the ratio constraint is active) and
        accepted with probability equal to the product of per-parameter taper
        weights.
        """
        if isinstance(sample_shape, int):
            sample_shape = torch.Size([sample_shape])
        elif isinstance(sample_shape, tuple):
            sample_shape = torch.Size(sample_shape)

        n_samples = max(sample_shape.numel(), 1)
        collected = torch.empty(0, self.n_params)

        while collected.shape[0] < n_samples:
            # Over-propose to keep the number of iterations small.
            n_propose = max(4 * (n_samples - collected.shape[0]), 256)

            # Uniform proposals inside the bounding box.
            proposal = self.bounds[:, 0] + (
                self.bounds[:, 1] - self.bounds[:, 0]
            ) * torch.rand(n_propose, self.n_params)

            # If the ratio constraint is active, replace f4 with a
            # ratio-conditioned draw (rejection-sampled into bounds).
            if self.use_ratio_constraint:
                f2_vals = proposal[:, self.f2_index]
                ratio_dist = Normal(self.ratio_mean, self.ratio_std)
                ratios = ratio_dist.sample(torch.Size([n_propose]))
                proposal[:, self.f4_index] = f2_vals * ratios

            # Accept / reject based on the product of taper weights.
            weights = self._taper_weight(proposal)  # (n_propose, n_params)
            accept_prob = weights.prod(dim=-1)  # (n_propose,)
            accepted = proposal[torch.rand(n_propose) < accept_prob]
            collected = torch.cat([collected, accepted], dim=0)

        # Trim to the exact count requested and reshape.
        total_shape = sample_shape + self.event_shape
        return collected[:n_samples].reshape(total_shape)

    # ------------------------------------------------------------------
    # Log-probability
    # ------------------------------------------------------------------

    def log_prob(self, value):
        """Compute the log probability of *value* under this prior.

        For independent (non-ratio-constrained) parameters the density is
        ``taper_weight(x_i) / Z_i`` where ``Z_i = (b_i - a_i)(1 - alpha)``.

        When the ratio constraint is active, f4's density uses the Normal
        ratio model ``p(f4 | f2)`` (with the Jacobian correction) multiplied
        by the f4 taper weight, following the same convention as
        :class:`ConstrainedRatioDistribution`.
        """
        weights = self._taper_weight(value)  # (..., n_params)
        log_p = torch.zeros(value.shape[:-1], device=value.device)

        for i in range(self.n_params):
            # f4 under ratio constraint is handled separately below.
            if self.use_ratio_constraint and i == self.f4_index:
                continue

            w_i = weights[..., i]
            log_z_i = self.log_normalizations[i].to(value.device)

            param_lp = torch.where(
                w_i > 0,
                torch.log(w_i) - log_z_i,
                torch.tensor(float("-inf"), device=value.device),
            )
            log_p = log_p + param_lp

        # ------ ratio-constrained f4 term ------
        if self.use_ratio_constraint:
            f2 = value[..., self.f2_index]
            f4 = value[..., self.f4_index]

            ratio = f4 / (f2 + 1e-10)
            ratio_dist = Normal(self.ratio_mean, self.ratio_std)
            # p(f4|f2) = p_ratio(f4/f2) / f2   (change of variables)
            f4_lp = ratio_dist.log_prob(ratio) - torch.log(f2 + 1e-10)

            # Multiply by taper weight for f4.
            w_f4 = weights[..., self.f4_index]
            taper_lp = torch.where(
                w_f4 > 0,
                torch.log(w_f4),
                torch.tensor(float("-inf"), device=value.device),
            )
            f4_lp = f4_lp + taper_lp

            # Hard constraint f4 < f2.
            if self.enforce_f4_lt_f2:
                f4_lp = torch.where(
                    f4 < f2,
                    f4_lp,
                    torch.tensor(float("-inf"), device=value.device),
                )

            # Only add where the running log_p is still finite (i.e. all
            # other parameters were in bounds).
            log_p = torch.where(torch.isfinite(log_p), log_p + f4_lp, log_p)

        return log_p
