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

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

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
    #when new csv is generate: will have a column name rho formula 
    #net=build_network(row['weight_path'],row["rho_formula"],row["input_dim"],device='cpu')
    net=build_network(row['weight_path'],rho_type=RHO_FORMULA_TEMP,input_dim=1,device='cpu')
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
# 3. Clustering hook (no algorithm yet)
# ============================================================

Clusterer = Callable[[np.ndarray], np.ndarray]          # (n, d) float features -> (n,) integer labels
CLUSTERERS: Dict[str, Clusterer] = {}


def register_clusterer(name):
    """Decorator: make a clustering function available by name in apply_clustering."""
    def decorator(fn):
        CLUSTERERS[name] = fn
        return fn
    return decorator


def apply_clustering(df, clusterer, feature_cols=("loss",), label_col="cluster"):
    """
    Add a label column to a copy of df, using `clusterer` (a function, or the name of a registered one) on the
    features df[feature_cols] (shape (n, d)). Rows with a non-finite feature are not clustered: label -1.
    """
    if isinstance(clusterer, str):
        if clusterer not in CLUSTERERS:
            raise KeyError(f"No clustering algorithm named {clusterer!r} is registered "
                           f"(registered: {sorted(CLUSTERERS)}).")
        clusterer = CLUSTERERS[clusterer]

    feats = df[list(feature_cols)].to_numpy(dtype=float)
    ok = np.isfinite(feats).all(axis=1)
    labels = np.full(len(df), -1, dtype=int)
    if ok.any():
        labels[ok] = np.asarray(clusterer(feats[ok])).astype(int)

    out = df.copy()
    out[label_col] = labels
    return out

# ============================================================
# 4. Plot
# ============================================================

def _group_colors(n):
    if n <= 10:
        return [plt.get_cmap("tab10")(i) for i in range(n)]
    if n <= 20:
        return [plt.get_cmap("tab20")(i) for i in range(n)]
    return [plt.get_cmap("hsv")(i / n) for i in range(n)]


def scatter_losses(df, group_cols=(), loss_col="loss", sort=False, log=True, ax=None, title=None):
    """
    Scatter of the losses (rows without a loss are dropped): x = position of the run (CSV order, or rank
    by increasing loss with sort=True), y = loss (log scale if log=True and all losses are > 0).

    One colour per distinct combination of values of group_cols; the legend lists "column=value" pairs and the
    number of runs of each group, its title lists the columns. Without group_cols, a single group.

    Returns (fig, ax).
    """
    group_cols = list(group_cols)
    data = df.dropna(subset=[loss_col])
    if sort:
        data = data.sort_values(loss_col)
    data = data.reset_index(drop=True)                               # data.index = x position
    if data.empty:
        raise ValueError("No finite loss to plot.")

    if group_cols:
        groups = [(key if isinstance(key, tuple) else (key,), sub)
                  for key, sub in data.groupby(group_cols, dropna=False, sort=True)]
    else:
        groups = [((), data)]
    colors = _group_colors(len(groups))

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5.5))
    else:
        fig = ax.figure

    for (key, sub), color in zip(groups, colors):
        label = ", ".join(f"{c}={v}" for c, v in zip(group_cols, key)) if group_cols else "all runs"
        ax.scatter(sub.index, sub[loss_col], s=20, color=color, alpha=0.85, label=f"{label}  (n={len(sub)})")

    if log:
        if (data[loss_col] > 0).all():
            ax.set_yscale("log")
        else:
            print("Warning: some losses are <= 0, keeping a linear y axis.")
    ax.set_xlabel("rank by increasing loss" if sort else "run (order of the CSV rows)")
    ax.set_ylabel("MSE loss on the training set")
    ax.set_title(title or f"Loss of {len(data)} runs")
    ax.legend(title=("group by: " + ", ".join(group_cols)) if group_cols else None, fontsize=8)
    fig.tight_layout()
    return fig, ax

# ============================================================
# Command line
# ============================================================

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Training loss of many runs, scatter coloured by group.")
    p.add_argument("csv", nargs="+", help="one or more CSVs with the columns base_dir and run")
    p.add_argument("--dataset-path", default=DEFAULT_DATASET_PATH, help="dataset used for every run (load_dataset(path))")
    p.add_argument("--dataset-col", default=None, help="CSV column holding the dataset path of each run (instead of --dataset-path)")
    p.add_argument("--dataset-dir", default=None, help="prefix for the values of --dataset-col")
    p.add_argument("--group-by", nargs="*", default=[], help="CSV columns defining the groups (one colour each)")
    p.add_argument("--sort", action="store_true", help="x axis = rank by increasing loss")
    p.add_argument("--linear", action="store_true", help="linear y axis (default: log)")
    p.add_argument("--output", default=None, help="save the figure to this path")
    p.add_argument("--save-csv", default=None, help="save the concatenated DataFrame with the loss column")
    p.add_argument("--no-show", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.dataset_path is None and args.dataset_col is None:
        raise SystemExit("Pass --dataset-path or --dataset-col.")

    df = load_runs(args.csv)
    required = {"base_dir", "run"} | set(args.group_by) | ({args.dataset_col} if args.dataset_col else set())
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}; available: {list(df.columns)}")
    print(f"{len(df)} runs from {len(args.csv)} CSV file(s).")

    df = compute_losses(df, dataset_path=args.dataset_path, dataset_col=args.dataset_col,
                        dataset_dir=args.dataset_dir)
    ok = df["loss"].notna()
    print(f"{int(ok.sum())}/{len(df)} losses computed;  "
          f"min {df['loss'].min():.4g}, median {df['loss'].median():.4g}, max {df['loss'].max():.4g}")

    if args.save_csv:
        df.to_csv(args.save_csv, index=False)
        print(f"Saved the DataFrame to {args.save_csv}")

    fig, _ = scatter_losses(df, group_cols=args.group_by, sort=args.sort, log=not args.linear)
    if args.output:
        fig.savefig(args.output, dpi=150)
        print(f"Saved the figure to {args.output}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()