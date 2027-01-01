'''
cluster_loss.py

Pipeline, one small function per step so that each can be replaced:

    1. load_runs(csv_paths)            concatenate one or more CSVs (columns base_dir, run, ...)
    2. compute_losses(df, ...)         rebuild every network from base_dir/run/model_weights.pt (build_network)
                                       and add its training MSE loss as a column "loss" (+ "loss_error")
    3. apply_clustering(df, clusterer) [hook, NO algorithm yet] add a label column from any clustering function
    4. scatter_losses(df, group_cols)  scatter the losses, one colour per group of the given columns

    python cluster_loss.py runs1.csv runs2.csv --dataset-path path/to/dataset.pt --group-by scheme scale

Clustering hook
---------------
A clusterer is any function mapping a float array (n, d) (the features of the runs, by default the loss as a single
column) to an integer array (n,) of labels. Plug one in with apply_clustering(df, my_function), or register it under a
name with @register_clusterer("name") and call apply_clustering(df, "name"). The resulting "cluster" column is an
ordinary column of the DataFrame, so scatter_losses(df, group_cols=["cluster"]) colours the points by cluster.

Adjust the two imports below to where build_network and load_dataset live in your project.
'''
import torch
from buildnetwork import build_network, load_run_config, DEFAULT_DATASET_PATH
from helper import load_dataset
import argparse
from pathlib import Path
from typing import Callable, Dict
import os

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

RHO_FORMULA_TEMP="x->z=[x,x,x,x,...]>H_i=z_iE_i+b_i->single head self Attention"



# ============================================================
# 1. Runs
# ============================================================

def load_runs(csv_paths):
    """
    Concatenate the CSVs (index reset). A column "source_csv" (file name) is added, so that the origin of every run
    can be used as a group column.
    """
    frames = []
    for p in csv_paths:
        df = pd.read_csv(p)
        df["source_csv"] = Path(p).name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)



# ============================================================
# 2. Losses
# ============================================================

def mse_loss(pred, target):
    """Mean squared error over all entries (torch.nn.MSELoss with the default 'mean' reduction)."""
    return ((pred - target) ** 2).mean()


def _train_data(dataset_path, cache):
    """(X_train, Y_train) tensors from load_dataset(dataset_path), cached by path."""
    key = str(dataset_path)
    if key not in cache:
        (X_train,Y_train,_,_),_=load_dataset(dataset_path)
        cache[key] = (torch.as_tensor(X_train), torch.as_tensor(Y_train))
    return cache[key]

def build_net(row):
    "Rebuild the network from the row and get the config"
    config=load_run_config(Path(row['base_dir'])/ row['run'])
    net=build_network(row['weight_path'],rho_type=config.get("rho_formula"),input_dim=config.get("input_dim"),device='cpu')
    return net



def compute_run_loss(net, X, Y, loss_fn=mse_loss):
    """Rebuild the network stored at `path` (model_weights.pt) and return loss_fn(net(X), Y) as a float."""
    p = next(net.parameters())
    Xd, Yd = X.to(device=p.device, dtype=p.dtype), Y.to(device=p.device, dtype=p.dtype)
    with torch.no_grad():
        pred = net(Xd)
        return float(loss_fn(pred, Yd.reshape(pred.shape)))


def compute_losses(df, dataset_path=None, dataset_col=None, dataset_dir=None, loss_fn=mse_loss,
                   loss_col="loss", verbose=True):
    """
    Add the loss of every run to a copy of df: column loss_col, plus "loss_error" (None if the row went fine,
    else the error message; a failing row gets NaN and the loop goes on).

    The data come from load_dataset(path): one path for all runs (dataset_path), or one per run read from the
    column dataset_col (prefixed with dataset_dir if given). Datasets are loaded once.
    loss_fn(pred, target) -> scalar can be replaced (default: MSE).
    """
    if dataset_path is None and dataset_col is None:
        raise ValueError("Pass dataset_path or dataset_col.")

    losses, errors, cache = [], [], {}
    for k, (_, row) in enumerate(df.iterrows(), start=1):
        try:
            if dataset_col is None:
                path = dataset_path
            else:
                path = Path(dataset_dir) / row[dataset_col] if dataset_dir else Path(row[dataset_col])
            X, Y = _train_data(path, cache)
            net=build_net(row)
            losses.append(compute_run_loss(net, X, Y, loss_fn))
            errors.append(None)
        except Exception as e:                                           # keep going on a bad row
            losses.append(np.nan)
            errors.append(f"{type(e).__name__}: {e}")
            if verbose:
                print(f"[{k}/{len(df)}] {row['run']}: FAILED ({errors[-1]})")
        if verbose and k % 50 == 0:
            print(f"[{k}/{len(df)}] losses computed")

    out = df.copy()
    out[loss_col] = pd.Series(losses, index=out.index, dtype="float64")
    out["loss_error"] = pd.Series(errors, index=out.index, dtype="object")
    return out

# ============================================================
# 3. Clustering
# ============================================================

def cluster_losses_kmeans(loss_values, n_clusters, random_state=0):
    """K-Means on one-dimensional losses; labels are ordered by increasing centre."""
    values = np.asarray(loss_values, dtype=float).reshape(-1, 1)
    distinct = np.unique(values).size
    if not 1 <= n_clusters <= min(len(values), distinct):
        raise ValueError(f"n_clusters must be between 1 and {min(len(values), distinct)}.")

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    raw_labels = model.fit_predict(values)
    order = np.argsort(model.cluster_centers_.ravel())
    remap = np.empty(n_clusters, dtype=int)
    remap[order] = np.arange(n_clusters)
    return remap[raw_labels]


def _group_description(group_cols, key):
    if not group_cols:
        return "all runs"
    if not isinstance(key, tuple):
        key = (key,)
    return ", ".join(f"{col}={value}" for col, value in zip(group_cols, key))


def apply_clustering_by_group(df, group_cols=(), loss_col="loss",
                              label_col="cluster", random_state=0):
    """Prompt for a K-Means cluster count separately for every group."""
    out = df.copy()
    out[label_col] = -1
    group_cols = list(group_cols)
    grouped = out.groupby(group_cols, dropna=False, sort=True) if group_cols else [((), out)]

    for key, group in grouped:
        finite = np.isfinite(pd.to_numeric(group[loss_col], errors="coerce"))
        valid_index = group.index[finite]
        if len(valid_index) == 0:
            print(f"No finite losses for group {_group_description(group_cols, key)}; skipped.")
            continue

        losses = out.loc[valid_index, loss_col].to_numpy(dtype=float)
        max_clusters = min(len(losses), np.unique(losses).size)
        description = _group_description(group_cols, key)

        while True:
            answer = input(
                f"Number of clusters expected for group {description} (1-{max_clusters}): "
            ).strip()
            try:
                n_clusters = int(answer)
            except ValueError:
                print("Please enter an integer.")
                continue
            if 1 <= n_clusters <= max_clusters:
                break
            print(f"Please enter a number between 1 and {max_clusters}.")

        out.loc[valid_index, label_col] = cluster_losses_kmeans(
            losses, n_clusters, random_state=random_state
        )

    return out


def print_cluster_summary(df, group_cols, y_col, label_col="cluster"):
    """Print min/max y_col and the base_dir/run folder for every cluster."""
    group_cols = list(group_cols)
    valid = df[df[label_col] >= 0]
    if valid.empty:
        print("No runs were assigned to a cluster.")
        return

    grouping = group_cols + [label_col]
    grouped = valid.groupby(grouping, dropna=False, sort=True)
    print(f"\nCluster summary ({y_col}):")
    for key, sub in grouped:
        values = key if isinstance(key, tuple) else (key,)
        description = _group_description(group_cols, values[:-1])
        cluster_id = values[-1]
        y_values = pd.to_numeric(sub[y_col], errors="coerce").dropna()
        if y_values.empty:
            bounds = "min=NaN, max=NaN"
        else:
            bounds = f"min={y_values.min():.6g}, max={y_values.max():.6g}"
        print(f"  Group {description} | cluster {cluster_id} (n={len(sub)}): {bounds}")

        if not y_values.empty:
            # Run with minimum y_col
            idx_min = y_values.idxmin()

            # Run with maximum y_col
            idx_max = y_values.idxmax()

            for name, idx in [("MIN", idx_min), ("MAX", idx_max)]:
                row = sub.loc[idx]
                print(
                    f"    {name} y_col={row[y_col]:.6g}: "
                    f"{Path(str(row['base_dir'])) / str(row['run'])}"
                )


def _normalise_run_path(base_dir, run):
    return os.path.normcase(os.path.normpath(os.path.join(str(base_dir), str(run))))


def _read_highlight_runs(filename):
    """Read 'base_dir | run' entries; blank lines and # comments are ignored."""
    highlighted = set()
    if filename is None:
        return highlighted

    with open(filename, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("|", 1)
            if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
                raise ValueError(
                    f"Invalid highlight-file line {line_number}: {line!r}; "
                    "expected 'base_dir | run'."
                )
            highlighted.add(_normalise_run_path(parts[0].strip(), parts[1].strip()))
    return highlighted


# ============================================================
# 4. Plot
# ============================================================

def _group_colors(n):
    if n <= 10:
        return [plt.get_cmap("tab10")(i) for i in range(n)]
    if n <= 20:
        return [plt.get_cmap("tab20")(i) for i in range(n)]
    return [plt.get_cmap("hsv")(i / n) for i in range(n)]



def scatter_losses(df, group_cols=(), loss_col="loss", y_col="rank_full",
                   rank_method="float64", log=True, ax=None, title=None,
                   highlight_file=None):
    """Scatter losses by group; highlighted runs are crosses in their group's colour."""
    suffix = "" if rank_method == "float64" else f"_{rank_method}"
    y_col = y_col + suffix
    group_cols = list(group_cols)
    data = df.dropna(subset=[loss_col, y_col]).copy().reset_index(drop=True)
    if data.empty:
        raise ValueError("No valid data to plot.")

    highlighted = _read_highlight_runs(highlight_file)
    data["_highlight"] = [
        _normalise_run_path(row["base_dir"], row["run"]) in highlighted
        for _, row in data.iterrows()
    ]

    if group_cols:
        groups = [
            (key if isinstance(key, tuple) else (key,), sub)
            for key, sub in data.groupby(group_cols, dropna=False, sort=True)
        ]
    else:
        groups = [((), data)]

    colors = _group_colors(len(groups))
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5.5))
    else:
        fig = ax.figure

    for (key, sub), color in zip(groups, colors):
        label = (
            ", ".join(f"{col}={value}" for col, value in zip(group_cols, key))
            if group_cols else "all runs"
        )
        ordinary = sub[~sub["_highlight"]]
        crosses = sub[sub["_highlight"]]
        group_label = f"{label} (n={len(sub)})"

        if not ordinary.empty:
            ax.scatter(ordinary[loss_col], ordinary[y_col], s=20, color=color,
                       alpha=0.85, label=group_label)
        if not crosses.empty:
            marker_list = ["x", "+", "*", "D", "s", "^", "v","P", "X", "p", "h", "8"]
            marker_idx = 0

            for cluster_id in sorted(crosses["cluster"].unique()):
                cluster_crosses = crosses[crosses["cluster"] == cluster_id]

                for _, row in cluster_crosses.iterrows():
                    if marker_idx >= len(marker_list):
                        raise ValueError("Not enough markers for highlighted runs.")

                    marker = marker_list[marker_idx]
                    marker_idx += 1

                    ax.scatter(row[loss_col],row[y_col],s=65,marker=marker,linewidths=2,color=color,alpha=1,zorder=4,label="_nolegend_")


    if log:
        if (data[loss_col] > 0).all():
            ax.set_xscale("log")
        else:
            print("Warning: some losses are <= 0, keeping a linear x axis.")

    title_labels = {
        "rank_full" + suffix: r"$\mathrm{rank}(\mathbf{D}f(\theta,X))$",
        "pattern_rank" + suffix: r"$\mathrm{rank}(D)$",
        "num_distinct_pat" + suffix: r"$|\mathcal{A}(\theta,X)|$",
        "rank_rho" + suffix: r"$\mathrm{rank}(J_{\theta^f})$",
        "rank_rest" + suffix: r"$\mathrm{rank}(J_{rest})$",
    }
    ylabel = title_labels.get(y_col, y_col)
    ax.set_xlabel(loss_col)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs {loss_col} ({len(data)} runs)"+f" ({title}) " )
    ax.legend(title=("group by: " + ", ".join(group_cols)) if group_cols else None,
              fontsize=8)
    fig.tight_layout()
    return fig, ax


# ============================================================
# Command line
# ============================================================

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Training loss of many runs, scatter coloured by group. Assure that all csv are generated with the same rank_method")
    p.add_argument("csv", nargs="+", help="one or more CSVs with the columns base_dir and run")
    p.add_argument("--dataset-path", default=DEFAULT_DATASET_PATH, help="dataset used for every run (load_dataset(path))")
    p.add_argument("--rank_method",default=None,help="rank method used to compute the files, if none infered from the first one file. ")
    p.add_argument("--group-by", nargs="*", default=[], help="CSV columns defining the groups (one colour each)")
    p.add_argument("--y-col",default="rank_full",help="CSV columns to put on the why axis")
    p.add_argument("--linear", action="store_true", help="linear x axis (default: log)")
    p.add_argument("--title",default=None,help="title of the plot")
    p.add_argument("--output", default=None, help="save the figure to this path")
    p.add_argument("--save-csv", default=None, help="save the concatenated DataFrame with the loss column")
    p.add_argument("--highlight-file", default=None, help="text file with one highlighted run per line: base_dir | run")
    p.add_argument("--no-show", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    df = load_runs(args.csv)
    rank_method = (args.csv[0].split("__")[-1]).split(".")[0] if args.rank_method is None else args.rank_method
    y_col = args.y_col + ("" if rank_method == "float64" else f"_{rank_method}")
    required = {"base_dir", "run", y_col} | set(args.group_by)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}; available: {list(df.columns)}")
    print(f"{len(df)} runs from {len(args.csv)} CSV file(s).")

    df = compute_losses(df, dataset_path=args.dataset_path)
    ok = df["loss"].notna()
    print(f"{int(ok.sum())}/{len(df)} losses computed;  "
          f"min {df['loss'].min():.4g}, median {df['loss'].median():.4g}, max {df['loss'].max():.4g}")

    df = apply_clustering_by_group(df, group_cols=args.group_by, loss_col="loss")
    print_cluster_summary(df, args.group_by, y_col)

    if args.save_csv:
        df.to_csv(args.save_csv, index=False)
        print(f"Saved the DataFrame to {args.save_csv}")

    fig, _ = scatter_losses(
        df, group_cols=args.group_by, y_col=args.y_col,
        rank_method=rank_method, log=not args.linear, title=args.title,
        highlight_file=args.highlight_file
    )
    if args.output:
        fig.savefig(args.output, dpi=150)
        print(f"Saved the figure to {args.output}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()