import torch

import numpy as np

from contextlib import contextmanager


@contextmanager
def no_grad(model):
    """
    Context manager that temporarily disables gradients for all model parameters.
    When exited, restores their original requires_grad states.
    """
    # Save the current requires_grad state for all parameters
    requires_grad_backup = {p: p.requires_grad for p in model.parameters()}

    # Disable gradients
    for p in model.parameters():
        p.requires_grad = False

    try:
        yield model
    finally:
        # Restore original requires_grad states
        for p, req_grad in requires_grad_backup.items():
            p.requires_grad = req_grad


def convert_bounds(bounds):
    """Convert bounds to numpy array."""
    if isinstance(bounds, (list, tuple)):
        return np.array(bounds)
    elif isinstance(bounds, torch.Tensor):
        return bounds.cpu().numpy()
    else:
        raise ValueError("Bounds must be a list, tuple, or torch.Tensor.")


def lhs(n_samples, n_dim, lb=0, ub=1):
    # Step 1: create N intervals (as lower bounds)
    cut_lower = np.linspace(0, 1, n_samples, endpoint=False)

    # Step 2: sample within each interval
    u = np.random.rand(n_samples, n_dim)
    points = cut_lower[:, None] + u / n_samples  # shape: (n_samples, n_dim)

    # Step 3: independently permute each column
    for j in range(n_dim):
        points[:, j] = points[np.random.permutation(n_samples), j]

    # Check if lb and ub are arrays
    lb = convert_bounds(lb)
    ub = convert_bounds(ub)

    # Step 4: scale to [lb, ub]
    points = lb + points * (ub - lb)

    # Step 5: return a shuffled array of shape (n_samples, n_dim)
    return torch.Tensor(points)[np.random.permutation(n_samples)]


def get_device():
    """
    Get the current device (GPU or CPU) for PyTorch tensors.
    Returns:
        torch.device: The current device.
    """
    # pick the fastest available device on macOS → MPS, then CUDA, else CPU
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    return torch.device(device)


def enable_mc_dropout(module: torch.nn.Module) -> int:
    """Put only the dropout layers of ``module`` into training mode.

    Calling ``module.train()`` to activate MC dropout also switches any
    normalisation layer that tracks running statistics (BatchNorm) over to batch
    statistics. At inference the batch is a single observation replicated
    ``n_samples`` times, so those batch statistics are computed from a degenerate
    batch and differ from both the running statistics used in eval mode and the
    statistics seen during training over diverse images. Encoders with
    ``use_batchnorm=True`` (e.g. ``cnn_bench``, ``cnn_col_vit_bench``) are
    affected; LayerNorm-based encoders are not.

    Args:
        module: encoder to enable stochastic dropout on, in place.
    Returns:
        Number of dropout layers switched to training mode.
    """
    module.eval()
    n = 0
    for m in module.modules():
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout1d, torch.nn.Dropout2d)):
            m.train()
            n += 1
    return n
