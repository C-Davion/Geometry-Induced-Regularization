
import argparse
import json
from pathlib import Path

from helper import (
    load_dataset,
    compute_upper,
    compute_lower,
)
from buildnetwork import build_network, load_run_config,DEFAULT_DATASET_PATH
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

QUANTITIES = {
    "rk_full_pattern": ("rank_full","num_distinct_pat", r"$t_{{|\mathcal{A}|}}$"),
    "rk_full_rkD": ("rank_rho","p_rank",r"$t_{{rank}}$"),
    "rk_rest": ("rank_rest", "num_distinct_pat_rest",r"$t_{{par_|\mathcal{{A}}|}}$"),
    "rk_rho": ("rank_rho", "rho",r"$t_{{\theta^f}}$")
} #relevant quantity, quantity used in the bounds


def compute_normalized_quantity(base_dir, run_folder, X_train,num_distinct_pat,pattern_rank,mode):
    """
    Compute lower and upper bounds for the give mode.
    """

    run_path = Path(base_dir) / run_folder

    # Load configuration
    config = load_run_config(run_path)

    output_dim = config["output_dim"]
    seq_length = config["seq_len"]
    embed_dim = config["embed_dim"]
    rho_formula = config['rho_formula']

    # Build network and count parameters involving rho
    net = build_network(
        run_path / "model_weights.pt",rho_type=rho_formula, device='cpu')

    nf = sum( p.numel() for name, p in net.named_parameters() if "rho" in name)
    

    # Compute upper and lower bounds
    upper = compute_upper(output_dim=output_dim,seq_len=seq_length,embed_dim=embed_dim,
                    pattern_count=num_distinct_pat,pattern_rank=pattern_rank,nf=nf,X_train=X_train,mode=mode)
    lower = compute_lower(
        net, nf, X_train=X_train,mode=mode
    )
    # The observed rank is read from the corresponding CSV row
    return lower, upper


def process_csv(csv_paths, dataset_path, base_dir, quantity):
    """
    Load and concatenate CSV files, then compute normalized
    quantities for every row.
    """

    # Stack CSV files
    df = pd.concat(
        [pd.read_csv(path) for path in csv_paths],
        ignore_index=True,
    )

    # Load dataset once
    (X_train,_,_,_),_ = load_dataset(dataset_path)

    normalized_values = []

    for idx, row in df.iterrows():
        run_folder = row["run"]
        row_base_dir = row.get("base_dir", base_dir)

        lower, upper = compute_normalized_quantity(
            row_base_dir,
            run_folder,
            X_train,
            row['num_distinct_pat'],
            row['pattern_rank'],
            QUANTITIES[quantity][1]
        )

        observed = row[QUANTITIES[quantity][0]]

        if upper == lower:
            t = np.nan
        else:
            t = (observed - lower) / (upper - lower)

        normalized_values.append(t)

    df["normalized_quantity"] = normalized_values

    return df


def plot_histogram(df, quantity, output=None, bins=30):
    """Plot the histogram of normalized quantities."""

    values = df["normalized_quantity"].dropna()

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(values, bins=bins, edgecolor="black", alpha=0.75)


    ax.set_xlabel(
        QUANTITIES[quantity][2]
    )
    ax.set_ylabel("Count")
    #ax.set_title(f"Normalized distribution: {quantity}")

    ax.grid(alpha=0.2)

    if output is not None:
        fig.savefig(output, dpi=300, bbox_inches="tight")

    plt.show()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--csv",nargs="+",required=True,help="One or several CSV files to concatenate.")

    parser.add_argument("--dataset",default=DEFAULT_DATASET_PATH,help="Path to the dataset.")

    parser.add_argument("--base-dir",default=None,help="Default base directory if not specified in the CSV.")

    parser.add_argument("--quantity",choices=QUANTITIES.keys(),required=True,help="Quantity to normalize.",)

    parser.add_argument("--output",default=None,help="Optional path to save the histogram.")

    parser.add_argument("--bins",type=int,default=30,help="Number of histogram bins.")

    args = parser.parse_args()

    df = process_csv(
        csv_paths=args.csv,
        dataset_path=args.dataset,
        base_dir=args.base_dir,
        quantity=args.quantity,
    )

    print(df["normalized_quantity"].describe())

    plot_histogram(
        df,
        args.quantity,
        output=args.output,
        bins=args.bins,
    )


if __name__ == "__main__":
    main()
