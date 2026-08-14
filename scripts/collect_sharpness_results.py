"""Aggregate posterior sharpness results into a comparison plot and CSV."""

import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--encoders", nargs="+", required=True)
    parser.add_argument("--modes", nargs="+", required=True)
    parser.add_argument("--output_plot", required=True)
    parser.add_argument("--output_table", required=True)
    args = parser.parse_args()

    rows = []
    for encoder in args.encoders:
        for mode in args.modes:
            path = f"{args.results_dir}/{encoder}/{mode}/sharpness.json"
            with open(path) as f:
                data = json.load(f)
            rows.append(
                {
                    "encoder": encoder,
                    "mode": mode,
                    "mean_contraction": data["mean_contraction"],
                    "geomean_contraction": data["geomean_contraction"],
                }
            )

    rows.sort(key=lambda r: r["mean_contraction"])

    with open(args.output_table, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "encoder",
                "mode",
                "mean_contraction",
                "geomean_contraction",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(12, 5))
    labels = [f"{r['encoder']}\n({r['mode']})" for r in rows]
    means = [r["mean_contraction"] for r in rows]
    geomeans = [r["geomean_contraction"] for r in rows]
    x = range(len(labels))
    ax.bar(x, means, alpha=0.7, label="Mean contraction")
    ax.scatter(x, geomeans, color="red", zorder=5, s=30, label="Geometric mean")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("90% CI width / prior range (lower = sharper)")
    ax.set_title("Posterior sharpness — encoder comparison (lower is better)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_plot, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
