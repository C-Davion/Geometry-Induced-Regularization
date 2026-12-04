import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse


def plot_comparison(df_float64, df_float32):
    fig, ax = plt.subplots(figsize=(7, 5))

    # Group by hidden_dim
    g64 = df_float64.groupby("hidden_dim")["rank_full"]
    g32 = df_float32.groupby("hidden_dim")["rank_full_float32"]

    # Float64
    n64 = g64.median().index.values
    med64 = g64.median().values
    lo64 = g64.quantile(0.25).values
    hi64 = g64.quantile(0.75).values

    ax.plot(n64, med64, "o-", color="tab:blue", label="float64")
    ax.fill_between(n64, lo64, hi64, color="tab:blue", alpha=0.2)

    # Float32
    n32 = g32.median().index.values
    med32 = g32.median().values
    lo32 = g32.quantile(0.25).values
    hi32 = g32.quantile(0.75).values

    ax.plot(n32, med32, "o-", color="red", label="float32")
    ax.fill_between(n32, lo32, hi32, color="red", alpha=0.2)

    ax.set_xlabel(r"$n_1$")
    ax.set_ylabel("rank")
    ax.set_title(r"$\mathrm{rank}(\mathbf{D}f(\theta,X))$")
    ax.grid(alpha=0.3)
    ax.legend(title="Precision")

    fig.tight_layout()
    return fig, ax


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--file64", type=str, required=True,
                        help="CSV file containing float64 results")
    parser.add_argument("--file32", type=str, required=True,
                        help="CSV file containing float32 results")
    parser.add_argument("--output", type=str, default=None,
                        help="Optional output filename")

    args = parser.parse_args()

    df64 = pd.read_csv(args.file64)
    df32 = pd.read_csv(args.file32)

    fig, ax = plot_comparison(df64, df32)

    if args.output:
        fig.savefig(args.output, bbox_inches="tight", dpi=300)
    else:
        plt.show()