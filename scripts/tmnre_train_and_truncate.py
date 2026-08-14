"""Train NRE classifiers for all parameters, truncate prior, and plot marginals.

Uses a batched classifier that trains all parameters simultaneously via batched
matrix multiplies. Fresh negative permutations each epoch prevent memorization.

Truncation follows Miller et al. (2021) TMNRE: keep all θ where
    p(θ_d | x_o) / max_θ p(θ_d | x_o) > ε
with ε = 1e-6 by default (corresponds to ±5.26σ for Gaussian marginals).

Includes an empirical coverage test: draw samples from the (truncated) prior,
estimate marginals, check that t%-HPD intervals contain the true θ t% of the time.
"""

import argparse
import json
import sys
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.utils.restricted_prior_sample import restricted_prior_sample

# Parameters to exclude from truncation (keep at prior bounds)
FROZEN_PARAMS = {"sigma"}


class BatchedNREClassifier(torch.nn.Module):
    """N independent 2-layer MLP classifiers evaluated in one forward pass.

    Parameters are stored as (n_classifiers, ...) tensors and forward uses
    batched matmuls so all classifiers run simultaneously on the GPU.
    """

    def __init__(self, n_classifiers, input_dim, hidden_dim=64, dropout=0.0):
        super().__init__()
        self.n_classifiers = n_classifiers
        self.dropout_p = dropout

        # Layer 1: (n_classifiers, input_dim, hidden_dim)
        self.w1 = torch.nn.Parameter(torch.empty(n_classifiers, input_dim, hidden_dim))
        self.b1 = torch.nn.Parameter(torch.zeros(n_classifiers, 1, hidden_dim))
        # Layer 2: (n_classifiers, hidden_dim, hidden_dim)
        self.w2 = torch.nn.Parameter(torch.empty(n_classifiers, hidden_dim, hidden_dim))
        self.b2 = torch.nn.Parameter(torch.zeros(n_classifiers, 1, hidden_dim))
        # Output: (n_classifiers, hidden_dim, 1)
        self.w3 = torch.nn.Parameter(torch.empty(n_classifiers, hidden_dim, 1))
        self.b3 = torch.nn.Parameter(torch.zeros(n_classifiers, 1, 1))

        for w in [self.w1, self.w2, self.w3]:
            torch.nn.init.kaiming_uniform_(w, nonlinearity="relu")

    def forward(self, x):
        """Forward pass.

        Args:
            x: (n_classifiers, batch_size, input_dim)
        Returns:
            logits: (n_classifiers, batch_size)
        """
        h = torch.bmm(x, self.w1) + self.b1
        h = F.relu(h)
        if self.dropout_p > 0:
            h = F.dropout(h, p=self.dropout_p, training=self.training)
        h = torch.bmm(h, self.w2) + self.b2
        h = F.relu(h)
        if self.dropout_p > 0:
            h = F.dropout(h, p=self.dropout_p, training=self.training)
        logits = torch.bmm(h, self.w3) + self.b3
        return logits.squeeze(-1)


def train_all_nre(
    summaries,
    params,
    obs_summary,
    prior_bounds,
    device,
    n_epochs=500,
    hidden_dim=64,
    lr=1e-3,
    weight_decay=0.0,
    n_negative_perms=10,
    dropout=0.0,
    n_ensemble=5,
    stream_batches=False,
):
    """Train NRE classifiers for all parameters simultaneously with ensembling.

    Trains n_ensemble * n_params classifiers in one batched forward pass.
    Each ensemble member gets independent weights and independent negative
    permutations. Log-ratios are averaged across ensemble members.
    """
    n_samples, summary_dim = summaries.shape
    n_params = params.shape[1]
    n_classifiers = n_params * n_ensemble

    # Standardize summaries
    x_mean = summaries.mean(0)
    x_std = summaries.std(0) + 1e-8
    x_norm = (summaries - x_mean) / x_std
    obs_norm = (obs_summary - x_mean) / x_std

    # Standardize each parameter independently
    theta_mean = params.mean(0)
    theta_std = params.std(0) + 1e-8
    theta_norm = (params - theta_mean) / theta_std

    # Tensors — keep on CPU if streaming, else move to device
    data_device = "cpu" if stream_batches else device
    x_t = torch.tensor(x_norm, dtype=torch.float32, device=data_device)
    theta_t = torch.tensor(theta_norm, dtype=torch.float32, device=data_device)

    # Model: n_params * n_ensemble classifiers
    # Layout: classifiers [0..n_ensemble-1] are for param 0,
    #         [n_ensemble..2*n_ensemble-1] for param 1, etc.
    input_dim = 1 + summary_dim
    model = BatchedNREClassifier(n_classifiers, input_dim, hidden_dim, dropout).to(
        device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    batch_size = min(512, n_samples)
    losses_per_epoch = []

    # Theta for each classifier: repeat each param's theta n_ensemble times
    # theta_t.T is (n_params, n_samples), expand to (n_classifiers, n_samples)
    theta_expanded = theta_t.T.repeat_interleave(
        n_ensemble, dim=0
    )  # (n_classifiers, N)

    for epoch in range(n_epochs):
        model.train()

        # Joint inputs: (n_classifiers, N, 1+summary_dim)
        joint_theta = theta_expanded.unsqueeze(-1)
        joint_x = x_t.unsqueeze(0).expand(n_classifiers, -1, -1)
        joint_input = torch.cat([joint_theta, joint_x], dim=-1)

        # Marginal inputs: fresh independent permutations per classifier per epoch
        neg_inputs = []
        for _ in range(n_negative_perms):
            perms = torch.stack(
                [
                    torch.randperm(n_samples, device=data_device)
                    for _ in range(n_classifiers)
                ]
            )
            perm_theta = torch.gather(
                theta_expanded.unsqueeze(-1).expand(-1, -1, 1), 1, perms.unsqueeze(-1)
            )
            neg_input = torch.cat([perm_theta, joint_x], dim=-1)
            neg_inputs.append(neg_input)

        marginal_input = torch.cat(neg_inputs, dim=1)

        all_input = torch.cat([joint_input, marginal_input], dim=1)
        n_total = all_input.shape[1]
        labels = torch.cat(
            [
                torch.ones(n_classifiers, n_samples, device=data_device),
                torch.zeros(
                    n_classifiers, n_samples * n_negative_perms, device=data_device
                ),
            ],
            dim=1,
        )

        idx = torch.randperm(n_total, device=data_device)
        epoch_losses = torch.zeros(n_classifiers, device=device)
        n_batches = 0

        for i in range(0, n_total, batch_size):
            batch_idx = idx[i : i + batch_size]
            batch_input = all_input[:, batch_idx, :].to(device, non_blocking=True)
            batch_labels = labels[:, batch_idx].to(device, non_blocking=True)

            logits = model(batch_input)
            loss_per_cls = F.binary_cross_entropy_with_logits(
                logits, batch_labels, reduction="none"
            ).mean(dim=1)
            loss = loss_per_cls.sum()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_losses += loss_per_cls.detach()
            n_batches += 1

        # Average losses across ensemble members for reporting: (n_classifiers,) -> (n_params,)
        epoch_loss_np = (epoch_losses / n_batches).cpu().numpy()
        epoch_loss_per_param = epoch_loss_np.reshape(n_params, n_ensemble).mean(axis=1)
        losses_per_epoch.append(epoch_loss_per_param)

    # Evaluate log-ratios on adaptive grid for each parameter
    # Pass 1: coarse grid over full prior. Pass 2: refine around the peak.
    model.eval()
    n_coarse = 500
    n_fine = 2000
    all_theta_grids = []
    all_log_ratios = []

    def eval_grid(theta_grid, p, obs_t):
        """Evaluate ensemble-averaged log-ratios on a theta grid for param p."""
        n_pts = len(theta_grid)
        theta_grid_norm = (theta_grid - theta_mean[p]) / theta_std[p]
        grid_theta = torch.tensor(
            theta_grid_norm[:, None], dtype=torch.float32, device=device
        )
        grid_x = obs_t.unsqueeze(0).expand(n_pts, -1)
        grid_input = torch.cat([grid_theta, grid_x], dim=1).unsqueeze(0)
        full_input = grid_input.expand(n_classifiers, -1, -1)
        all_logits = model(full_input)
        ensemble_logits = all_logits[p * n_ensemble : (p + 1) * n_ensemble]
        return ensemble_logits.mean(dim=0).cpu().numpy()

    with torch.no_grad():
        obs_t = torch.tensor(obs_norm, dtype=torch.float32, device=device)

        for p in range(n_params):
            theta_min = prior_bounds[p][0]
            theta_max = prior_bounds[p][1]

            # Coarse pass
            coarse_grid = np.linspace(theta_min, theta_max, n_coarse)
            coarse_lr = eval_grid(coarse_grid, p, obs_t)

            # Find peak region: where log_ratio > max - 10 (well above ε threshold)
            peak_mask = coarse_lr > coarse_lr.max() - 10
            peak_lo = coarse_grid[peak_mask].min()
            peak_hi = coarse_grid[peak_mask].max()
            # Pad by 10% of peak width on each side
            pad = max(0.1 * (peak_hi - peak_lo), (theta_max - theta_min) / n_coarse)
            refine_lo = max(peak_lo - pad, theta_min)
            refine_hi = min(peak_hi + pad, theta_max)

            # Fine pass around peak
            fine_grid = np.linspace(refine_lo, refine_hi, n_fine)
            fine_lr = eval_grid(fine_grid, p, obs_t)

            # Merge coarse + fine, sort by theta
            merged_grid = np.concatenate([coarse_grid, fine_grid])
            merged_lr = np.concatenate([coarse_lr, fine_lr])
            sort_idx = np.argsort(merged_grid)
            merged_grid = merged_grid[sort_idx]
            merged_lr = merged_lr[sort_idx]

            all_theta_grids.append(merged_grid)
            all_log_ratios.append(merged_lr)

    losses_array = np.array(losses_per_epoch)
    return (
        all_theta_grids,
        all_log_ratios,
        losses_array,
        model,
        (x_mean, x_std, theta_mean, theta_std),
    )


def epsilon_truncation(theta_grid, log_ratios, epsilon):
    """TMNRE truncation: keep θ where p(θ|x)/max p(θ|x) > ε.

    In log-ratio space: keep where log_ratio > max(log_ratio) + log(ε).
    Returns conservative bounds: one grid point outside the passing region
    on each side, so we never accidentally clip the true support.
    """
    threshold = log_ratios.max() + np.log(epsilon)
    mask = log_ratios > threshold
    if not mask.any():
        return theta_grid.min(), theta_grid.max()
    passing_indices = np.where(mask)[0]
    lo_idx = max(passing_indices.min() - 1, 0)
    hi_idx = min(passing_indices.max() + 1, len(theta_grid) - 1)
    return theta_grid[lo_idx], theta_grid[hi_idx]


def run_coverage_test(
    model,
    summaries,
    params,
    normalisation,
    device,
    n_ensemble=5,
    n_test=200,
    levels=None,
):
    """Empirical coverage test: check that t%-HPD intervals contain true θ t% of the time.

    Draws n_test samples from the training set (simulating draws from the truncated prior),
    estimates marginal log-ratios for each (averaged across ensemble), computes HPD intervals
    at various levels, and checks containment.

    Returns:
        nominal_levels: array of credible levels tested
        empirical_coverage: (n_params, n_levels) — fraction of test samples contained
    """
    if levels is None:
        levels = np.linspace(0.1, 0.99, 20)

    x_mean, x_std, theta_mean, theta_std = normalisation
    n_samples, summary_dim = summaries.shape
    n_params = params.shape[1]
    n_classifiers = n_params * n_ensemble

    # Use a held-out subset
    rng = np.random.default_rng(123)
    test_idx = rng.choice(n_samples, size=min(n_test, n_samples), replace=False)

    model.eval()
    n_grid = 1000
    empirical_coverage = np.zeros((n_params, len(levels)))

    with torch.no_grad():
        for ti, idx in enumerate(test_idx):
            true_theta = params[idx]
            x_obs = summaries[idx]

            x_obs_norm = (x_obs - x_mean) / x_std
            obs_t = torch.tensor(x_obs_norm, dtype=torch.float32, device=device)

            for p in range(n_params):
                theta_min = params[:, p].min()
                theta_max = params[:, p].max()
                theta_grid = np.linspace(theta_min, theta_max, n_grid)
                theta_grid_norm = (theta_grid - theta_mean[p]) / theta_std[p]

                grid_theta = torch.tensor(
                    theta_grid_norm[:, None], dtype=torch.float32, device=device
                )
                grid_x = obs_t.unsqueeze(0).expand(n_grid, -1)
                grid_input = torch.cat([grid_theta, grid_x], dim=1).unsqueeze(0)
                full_input = grid_input.expand(n_classifiers, -1, -1)
                all_logits = model(full_input)

                # Average across ensemble members for this param
                ensemble_logits = all_logits[p * n_ensemble : (p + 1) * n_ensemble]
                log_ratios = ensemble_logits.mean(dim=0).cpu().numpy()

                lr_shifted = log_ratios - log_ratios.max()
                probs = np.exp(lr_shifted)
                probs /= probs.sum()

                sorted_idx_arr = np.argsort(-probs)
                cumulative = np.cumsum(probs[sorted_idx_arr])

                for li, level in enumerate(levels):
                    in_hpd = np.zeros(n_grid, dtype=bool)
                    in_hpd[sorted_idx_arr[cumulative <= level]] = True
                    in_hpd[sorted_idx_arr[0]] = True
                    hpd_lo = theta_grid[in_hpd].min()
                    hpd_hi = theta_grid[in_hpd].max()

                    if hpd_lo <= true_theta[p] <= hpd_hi:
                        empirical_coverage[p, li] += 1

    empirical_coverage /= len(test_idx)
    return levels, empirical_coverage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summaries", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--prior_bounds_file", required=True)
    parser.add_argument(
        "--epsilon",
        type=float,
        default=1e-6,
        help="TMNRE truncation threshold (default 1e-6 = ±5.26σ for Gaussian)",
    )
    parser.add_argument("--n_propose", type=int, default=2000)
    parser.add_argument("--n_epochs", type=int, default=500)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--n_negative_perms", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument(
        "--n_coverage_test",
        type=int,
        default=200,
        help="Number of samples for empirical coverage test",
    )
    parser.add_argument(
        "--n_ensemble",
        type=int,
        default=5,
        help="Number of independently trained models to ensemble",
    )
    parser.add_argument(
        "--stream_batches",
        action="store_true",
        help="Keep data on CPU and stream batches to GPU (for large datasets)",
    )
    parser.add_argument(
        "--dataset_config",
        type=str,
        required=True,
        help="Dataset config name (e.g. edrixs_atomic_nuisance, k2nif4). "
        "Used to instantiate the original prior for rejection sampling.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load summaries
    data = np.load(args.summaries, allow_pickle=True)
    train_summaries = data["train_summaries"]
    obs_summary = data["obs_summary"]
    params = data["params"]
    param_names = list(data["param_names"])
    n_params = len(param_names)

    # Load current prior bounds
    with open(args.prior_bounds_file) as f:
        prior_bounds = json.load(f)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build prior bounds as list of [lo, hi] in param_names order
    prior_bounds_list = [prior_bounds[pname] for pname in param_names]

    print(f"Training {n_params} NRE classifiers simultaneously...")
    print(f"  Samples: {len(train_summaries)}, Summary dim: {train_summaries.shape[1]}")
    print(f"  Epochs: {args.n_epochs}, Hidden: {args.hidden_dim}")
    print(f"  Negative perms/epoch: {args.n_negative_perms}")
    print(f"  Dropout: {args.dropout}, Weight decay: {args.weight_decay}")
    print(f"  Truncation ε: {args.epsilon}")
    print(f"  Ensemble size: {args.n_ensemble}")

    theta_grids, log_ratios_list, losses_array, model, normalisation = train_all_nre(
        train_summaries,
        params,
        obs_summary,
        prior_bounds_list,
        device,
        n_epochs=args.n_epochs,
        hidden_dim=args.hidden_dim,
        n_negative_perms=args.n_negative_perms,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        n_ensemble=args.n_ensemble,
        stream_batches=args.stream_batches,
    )

    # --- Save model and diagnostics for reloading ---
    x_mean, x_std, theta_mean, theta_std = normalisation
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "n_params": n_params,
            "n_ensemble": args.n_ensemble,
            "input_dim": 1 + train_summaries.shape[1],
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "x_mean": x_mean,
            "x_std": x_std,
            "theta_mean": theta_mean,
            "theta_std": theta_std,
            "param_names": param_names,
            "prior_bounds_list": prior_bounds_list,
        },
        output_dir / "nre_model.pt",
    )

    # Save raw grids and log-ratios for debugging
    np.savez(
        output_dir / "nre_diagnostics.npz",
        **{
            f"theta_grid_{pname}": theta_grids[i] for i, pname in enumerate(param_names)
        },
        **{
            f"log_ratios_{pname}": log_ratios_list[i]
            for i, pname in enumerate(param_names)
        },
        param_names=param_names,
    )
    print(f"  Saved model checkpoint: {output_dir / 'nre_model.pt'}")
    print(f"  Saved diagnostics: {output_dir / 'nre_diagnostics.npz'}")

    # --- Empirical coverage test ---
    print(f"\nRunning empirical coverage test ({args.n_coverage_test} samples)...")
    nominal_levels, empirical_coverage = run_coverage_test(
        model,
        train_summaries,
        params,
        normalisation,
        device,
        n_ensemble=args.n_ensemble,
        n_test=args.n_coverage_test,
    )

    # --- Truncation ---
    truncated_bounds = {}
    marginal_results = {}

    print(f"\nTruncation (ε = {args.epsilon}):")
    for i, pname in enumerate(param_names):
        lo, hi = epsilon_truncation(theta_grids[i], log_ratios_list[i], args.epsilon)

        prior_lo, prior_hi = prior_bounds[pname]
        if pname in FROZEN_PARAMS:
            new_lo, new_hi = prior_lo, prior_hi
        else:
            new_lo = max(lo, prior_lo)
            new_hi = min(hi, prior_hi)
            if new_hi <= new_lo:
                new_lo, new_hi = prior_lo, prior_hi

        truncated_bounds[pname] = [float(new_lo), float(new_hi)]
        marginal_results[pname] = {
            "theta_grid": theta_grids[i],
            "log_ratios": log_ratios_list[i],
        }
        shrink = (new_hi - new_lo) / (prior_hi - prior_lo)
        print(
            f"  {pname}: [{prior_lo:.4f}, {prior_hi:.4f}] → [{new_lo:.4f}, {new_hi:.4f}] ({shrink:.1%})"
        )

    # Save truncated bounds
    with open(output_dir / "truncated_bounds.json", "w") as f:
        json.dump(truncated_bounds, f, indent=2)

    # Sample proposal from truncated prior via rejection from original prior
    if args.n_propose > 0:
        with hydra.initialize(version_base=None, config_path="../configs"):
            cfg = hydra.compose(
                config_name="config",
                overrides=[f"dataset={args.dataset_config}"],
            )
        prior = hydra.utils.call(cfg.dataset.prior)
        proposal, proposal_lps = restricted_prior_sample(
            prior, truncated_bounds, args.n_propose, seed=0
        )
        print(f"Sampled {args.n_propose} proposals via rejection from original prior")

        np.save(output_dir / "proposal_thetas.npy", proposal)
        np.save(output_dir / "proposal_log_probs.npy", proposal_lps)

    # --- Plot 1: Loss curves ---
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    axes = axes.flatten()
    for i, pname in enumerate(param_names):
        ax = axes[i]
        ax.plot(losses_array[:, i], "k-", lw=0.5)
        ax.axhline(np.log(2), color="r", ls="--", lw=0.5, label="chance")
        ax.set_title(pname, fontsize=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("BCE Loss")
        ax.set_ylim(bottom=0)
        if i == 0:
            ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- Plot 2: Marginals ---
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    axes = axes.flatten()

    for i, pname in enumerate(param_names):
        ax = axes[i]
        res = marginal_results[pname]
        prior_lo, prior_hi = prior_bounds[pname]
        trunc_lo, trunc_hi = truncated_bounds[pname]

        lr = res["log_ratios"]
        lr_shifted = lr - lr.max()
        probs = np.exp(lr_shifted)
        probs /= probs.max()

        ax.axvspan(prior_lo, prior_hi, alpha=0.1, color="gray", label="Prior")
        ax.axvspan(trunc_lo, trunc_hi, alpha=0.25, color="C0", label="Truncated")
        # Show the ε threshold line
        ax.axhline(
            args.epsilon, color="r", ls=":", lw=0.5, label=f"ε={args.epsilon:.0e}"
        )
        ax.plot(res["theta_grid"], probs, "k-", lw=1.5)
        ax.set_title(pname, fontsize=10)
        ax.set_xlim(prior_lo, prior_hi)
        ax.set_ylim(0, 1.1)

        if pname in FROZEN_PARAMS:
            ax.set_title(f"{pname} (frozen)", fontsize=10, color="gray")
        if i == 0:
            ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(output_dir / "marginals.png", dpi=150, bbox_inches="tight")
    plt.savefig(output_dir / "marginals.pdf", bbox_inches="tight")
    plt.close()

    # --- Plot 3: Coverage test (PP-plot) ---
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    axes = axes.flatten()

    for i, pname in enumerate(param_names):
        ax = axes[i]
        ax.plot([0, 1], [0, 1], "k--", lw=0.5, label="ideal")
        ax.plot(nominal_levels, empirical_coverage[i], "C0-", lw=1.5)
        ax.set_title(pname, fontsize=10)
        ax.set_xlabel("Nominal level")
        ax.set_ylabel("Empirical coverage")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        if i == 0:
            ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(output_dir / "coverage_test.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nDone. Outputs in {output_dir}:")
    print(f"  proposal_thetas.npy ({args.n_propose} samples)")
    print("  truncated_bounds.json")
    print("  marginals.png / .pdf")
    print("  loss_curves.png")
    print("  coverage_test.png")


if __name__ == "__main__":
    main()
