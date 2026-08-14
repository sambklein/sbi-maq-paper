import torch
from torch.distributions.distribution import Distribution
from torch.distributions import Normal, Uniform


class ConstrainedRatioDistribution(Distribution):
    """
    Uniform distribution over prior_bounds with a constrained ratio between two parameters.

    Samples f2 uniformly, then samples f4 from Normal(f2 * ratio_mean, ratio_std * f2).
    Other parameters are sampled uniformly.

    Args:
        prior_bounds: List of [min, max] pairs for each parameter
        f2_index: Index of the denominator parameter (default: 0)
        f4_index: Index of the numerator parameter (default: 2)
        ratio_mean: Target mean for f4/f2 ratio (default: 0.625)
        ratio_std: Standard deviation for f4/f2 ratio (default: 0.1)
    """

    def __init__(
        self, prior_bounds, f2_index=0, f4_index=2, ratio_mean=0.625, ratio_std=0.1
    ):
        super().__init__(validate_args=False)
        self.bounds = torch.tensor(prior_bounds, dtype=torch.float32)
        self.f2_index = f2_index
        self.f4_index = f4_index
        self.ratio_mean = ratio_mean
        self.ratio_std = ratio_std

        self.n_params = len(prior_bounds)

        # Create uniform distributions for each parameter (only for sampling)
        self.uniform_dists = [Uniform(bounds[0], bounds[1]) for bounds in self.bounds]

    @property
    def batch_shape(self):
        return torch.Size()

    @property
    def event_shape(self):
        return torch.Size([self.n_params])

    def sample(self, sample_shape=torch.Size()):
        """Sample from the distribution."""
        if not isinstance(sample_shape, torch.Size) and isinstance(sample_shape, int):
            sample_shape = torch.Size([sample_shape])

        # Initialize output tensor
        total_shape = sample_shape + self.event_shape
        samples = torch.zeros(total_shape)

        # Sample all parameters uniformly first
        for i in range(self.n_params):
            samples[..., i] = self.uniform_dists[i].sample(sample_shape)

        # Resample f4 conditional on f2
        f2_values = samples[..., self.f2_index]

        # Sample ratio from normal distribution
        ratio_dist = Normal(self.ratio_mean, self.ratio_std)
        ratios = ratio_dist.sample(sample_shape)

        # Compute f4 = f2 * ratio, rejection-sampling until f4 is in bounds
        f4_values = f2_values * ratios
        f4_lower = self.bounds[self.f4_index][0]
        f4_upper = self.bounds[self.f4_index][1]
        out_of_bounds = (f4_values < f4_lower) | (f4_values > f4_upper)
        while out_of_bounds.any():
            new_ratios = ratio_dist.sample(sample_shape)
            new_f4 = f2_values * new_ratios
            f4_values = torch.where(out_of_bounds, new_f4, f4_values)
            out_of_bounds = (f4_values < f4_lower) | (f4_values > f4_upper)

        samples[..., self.f4_index] = f4_values

        return samples

    def log_prob(self, value):
        """
        Compute log probability of samples.
        Points outside the uniform bounds are assigned -inf log probability.
        """
        # Initialize log prob
        log_prob = torch.zeros(value.shape[:-1], device=value.device)

        # Check bounds and compute log probs for uniformly sampled parameters (excluding f4)
        for i in range(self.n_params):
            if i == self.f4_index:
                continue  # Handle f4 separately

            param_values = value[..., i]
            lower_bound = self.bounds[i, 0].to(value.device)
            upper_bound = self.bounds[i, 1].to(value.device)

            # Check if values are within bounds
            in_bounds = (param_values >= lower_bound) & (param_values <= upper_bound)

            # Uniform log prob is -log(upper - lower) when in bounds, -inf otherwise
            uniform_log_prob = -torch.log(upper_bound - lower_bound)
            log_prob = torch.where(
                in_bounds,
                log_prob + uniform_log_prob,
                torch.tensor(float("-inf"), device=value.device),
            )

        # Log prob for f4 given f2
        f2_values = value[..., self.f2_index]
        f4_values = value[..., self.f4_index]

        # Check f4 bounds
        f4_lower = self.bounds[self.f4_index, 0].to(value.device)
        f4_upper = self.bounds[self.f4_index, 1].to(value.device)
        f4_in_bounds = (f4_values >= f4_lower) & (f4_values <= f4_upper)

        log_prob = torch.where(
            f4_in_bounds, log_prob, torch.tensor(float("-inf"), device=value.device)
        )

        # Compute ratio
        ratios = f4_values / (
            f2_values + 1e-10
        )  # Add epsilon to avoid division by zero

        # Log prob of ratio under normal distribution
        ratio_dist = Normal(self.ratio_mean, self.ratio_std)
        ratio_log_prob = ratio_dist.log_prob(ratios)

        # Adjust for change of variables (f4 = f2 * ratio)
        # p(f4 | f2) = p(ratio) * |d(ratio)/d(f4)| = p(ratio) / f2
        f4_log_prob = ratio_log_prob - torch.log(f2_values + 1e-10)

        # Only add f4 log prob where everything is in bounds
        log_prob = torch.where(
            torch.isfinite(log_prob), log_prob + f4_log_prob, log_prob
        )

        return log_prob


if __name__ == "__main__":
    from sbi_maq.utils.sbi_utils import pairplot
    import matplotlib.pyplot as plt

    # Testing the distribution
    prior_bounds = [
        [1.0, 12.0],
        [1.0, 10.0],
        [0.45, 7.0],
        [0.1, 10.0],
        [0.1, 4.0],
        [0.25, 1.0],
        [0.03299, 0.03301],
        [1.0, 20.0],
        [0.01, 1.0],
        [1e-8, 10.5],
        [0.1, 5.0],
        [-10.0, 10.0],
    ]
    prior = ConstrainedRatioDistribution(prior_bounds)
    samples = prior.sample((50_000,))
    fig, _ = pairplot(
        samples,
        prior_bounds=prior.bounds,
        kde_marginal=False,
        plot_contours=False,
        true_tag="Reference value",
    )
    fig.savefig("delete.pdf", bbox_inches="tight")
    plt.close(fig)
