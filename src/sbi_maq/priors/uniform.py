# Box uniform prior
from sbi.utils import BoxUniform
import torch


# TODO: this is subclassing a class that already does nothing!!
class Uniform(BoxUniform):
    """
    Uniform prior over a box defined by lower and upper bounds for each parameter.
    This is a simple wrapper around sbi's BoxUniform distribution.
    """

    def __init__(self, low: torch.Tensor, high: torch.Tensor):
        low = torch.as_tensor(low)
        high = torch.as_tensor(high)
        super().__init__(low=low, high=high)
        self.bounds = torch.stack((low, high), dim=1)  # Shape [n_params, 2]

    def sample(self, n_samples) -> torch.Tensor:
        if isinstance(n_samples, tuple):
            n_samples = n_samples[0]
        return super().sample((n_samples,))


class SlicedPrior:
    """Wraps a prior to operate on a subset of parameter indices.

    Delegates ``sample`` to the wrapped prior and slices the result to the
    specified indices. ``log_prob`` evaluates the marginal over those dimensions,
    which is exact for factored distributions (e.g. BoxUniform) and approximate
    otherwise.

    Args:
        prior:   The original prior with ``.sample``, ``.log_prob``, and ``.bounds``.
        indices: List of parameter indices to retain.
    """

    def __init__(self, prior, indices):
        self._prior = prior
        self._indices = indices
        self.bounds = (
            prior.bounds[indices]
            if hasattr(prior.bounds, "shape")
            else [prior.bounds[i] for i in indices]
        )

    def sample(self, n) -> torch.Tensor:
        if isinstance(n, tuple):
            n = n[0]
        return self._prior.sample(n)[:, self._indices]

    def log_prob(self, theta: torch.Tensor) -> torch.Tensor:
        """Marginal log_prob over the sliced dims (exact for factored priors)."""
        if hasattr(self.bounds, "shape"):
            low = self.bounds[:, 0].float().to(theta.device)
            high = self.bounds[:, 1].float().to(theta.device)
        else:
            low = torch.tensor([b[0] for b in self.bounds], device=theta.device).float()
            high = torch.tensor(
                [b[1] for b in self.bounds], device=theta.device
            ).float()
        in_range = ((theta >= low) & (theta <= high)).all(dim=-1)
        log_constant = -torch.log(high - low).sum()
        return torch.where(
            in_range,
            log_constant.expand(in_range.shape),
            torch.full(in_range.shape, float("-inf"), device=theta.device),
        )
