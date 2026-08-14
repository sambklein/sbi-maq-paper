"""Plot TMNRE bound convergence across rounds."""

import argparse
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--n_rounds", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)

    # Load initial prior bounds
    with open(results_dir / "round_0" / "prior_bounds.json") as f:
        initial_bounds = json.load(f)

    param_names = sorted(initial_bounds.keys())
    initial_widths = {
        k: initial_bounds[k][1] - initial_bounds[k][0] for k in param_names
    }

    # Collect normalized widths per round
    rounds = list(range(args.n_rounds))
    relative_widths = {k: [] for k in param_names}

    for r in rounds:
        bounds_file = results_dir / f"round_{r}" / "truncated_bounds.json"
        if bounds_file.exists():
            with open(bounds_file) as f:
                bounds = json.load(f)
            for k in param_names:
                width = bounds[k][1] - bounds[k][0]
                relative_widths[k].append(width / initial_widths[k])
        else:
            for k in param_names:
                relative_widths[k].append(1.0)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    for k in param_names:
        ax.plot(rounds, relative_widths[k], "o-", label=k, markersize=4)

    ax.set_xlabel("TMNRE Round")
    ax.set_ylabel("Relative bound width (fraction of prior)")
    ax.set_title("TMNRE Prior Truncation Convergence")
    ax.set_ylim(0, 1.05)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    plt.savefig(args.output.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close()
    print(f"Saved convergence plot: {args.output}")


if __name__ == "__main__":
    main()
