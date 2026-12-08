'''
cusp_rho.py

Standalone script. From a model_weights.pt checkpoint it rebuilds the feature map rho
(the parameters whose name starts with "rho.": E, B and the attention weights, i.e. theta^f)
and studies the map

        theta^f  ->  rho_theta(X)  in R^(N * seq_len * embed_dim)        (X: the N training inputs, R -> R case)

1. rho_jacobian_rank(weights_path, dataset_path)
       numerical rank of the Jacobian of that map (float64 by default), with the rank of each
       parameter's block, the singular values around the cutoff, and a check of the known zero block
       (the attention scores are invariant to a shift of K, so the K bias has a zero Jacobian).

2. cusp_rho(weights_path, dataset_path, seed=..., sigma=...)
       what cusp.py does for the network output, but for rho: for a given seed, a Gaussian projection
       matrix P (entries N(0, sigma^2)) and n unit directions d_i in theta^f space, plot the curves
            t  ->  P^T rho_{theta + t d_i}(X)  in R^m        (m = proj_dim)
       as planar curves coloured by t (m >= 2; with m = 1 the coordinate is plotted against t).
       rho has no ReLU: the map is smooth, so there are no activation-pattern changes to mark;
       a cusp can only appear where the projected velocity P^T J d vanishes.

    python cusp_rho.py path/to/model_weights.pt path/to/dataset.pt --mode both --seed 0 -n 4

Adjust the two imports below to where your feature-map class and load_dataset live.
'''

import argparse
import copy
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.func import functional_call, jacrev

from relu_network import LinearFeatureAttention      # adjust: the R -> R feature map
from helper import load_dataset                      # adjust: wherever your load_dataset lives

RHO_PREFIX = "rho."


@contextmanager
def _default_dtype(dtype):
    """
    Temporarily change torch's default dtype: the feature-attention forward builds
    torch.ones(seq_len) in the default dtype, which would clash with float64 inputs.
    (Harmless if that forward already uses dtype=x.dtype.)
    """
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)

# ============================================================
# Data and rho
# ============================================================

def load_X(dataset_path):
    (X_train,__,_,_),_=load_dataset(dataset_path)
    X = torch.as_tensor(X_train)
    return X.reshape(len(X), -1)


def build_rho_from_checkpoint(weights_path, dtype=torch.float64, device="cpu"):
    """
    Rebuild rho from the "rho.*" entries of a model_weights.pt state dict.

    Same job as _build_target_rho, whose input is a dict from a config
    ({"Embed", "Bias", "attention"}), but here the source is a state dict, so the weights are
    loaded with load_state_dict (prefix "rho." stripped) instead of being copied one by one.
    seq_len / embed_dim come from rho.E's shape.

    The module is then converted with .to(dtype): copying float64 values into the float32
    parameters of a freshly built module (as _build_target_rho does) would leave it in float32.
    """
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    rho_sd = {k[len(RHO_PREFIX):]: v for k, v in state_dict.items() if k.startswith(RHO_PREFIX)}
    if "E" not in rho_sd:
        raise ValueError(f"No '{RHO_PREFIX}E' in {weights_path}; keys found: {sorted(state_dict)}")
    E_shape = tuple(rho_sd["E"].shape)
    if len(E_shape) != 2:
        raise ValueError(f"rho.E has shape {E_shape}; this script handles the R -> R map, E of shape (seq_len, embed_dim).")
    seq_len, embed_dim = E_shape

    rho = LinearFeatureAttention(seq_len=seq_len, embed_dim=embed_dim)
    rho.load_state_dict(rho_sd)
    return rho.to(device=device, dtype=dtype).eval()

# ============================================================
# 1. Rank of the Jacobian of theta -> rho_theta(X)
# ============================================================

def rho_jacobian(rho, X, dtype=torch.float64, device="cpu", chunk_size=512):
    """
    Jacobian of theta^f -> rho_theta(X).flatten() (all parameters of rho), on a deep copy of rho.

    Returns (blocks, shapes): blocks[name] is a numpy array (N * seq_len * embed_dim, numel(name)),
    in the order of rho.named_parameters(); shapes[name] is the parameter's shape.
    chunk_size is passed to jacrev (the Jacobian has N*seq_len*embed_dim rows: chunking keeps the
    memory bounded; None = no chunking).
    """
    with _default_dtype(dtype):
        model = copy.deepcopy(rho).to(device=device, dtype=dtype)
        Xc = X.to(device=device, dtype=dtype)
        params = dict(model.named_parameters())

        def f(p: dict) -> torch.Tensor:
            return functional_call(model, p, Xc).flatten()               # (N * seq_len * embed_dim,)

        jac = jacrev(f, chunk_size=chunk_size)(params)

    names = list(params)
    blocks = {n: jac[n].flatten(start_dim=1).detach().cpu().numpy() for n in names}
    shapes = {n: tuple(params[n].shape) for n in names}
    return blocks, shapes


def summarize_rank(J, rtol=None):
    """
    Numerical rank of J: number of singular values s > rtol * s_max, default rtol = max(m, n) * eps(dtype)
    (same as torch / numpy). Returns a dict (rank, singular_values, rtol, tol, stable_rank).
    """
    s = np.linalg.svd(J, compute_uv=False)
    if s.size == 0 or s[0] == 0:
        return {"rank": 0, "singular_values": s, "rtol": rtol, "tol": 0.0, "stable_rank": 0.0}
    rel = max(J.shape) * np.finfo(s.dtype).eps if rtol is None else rtol
    tol = rel * s[0]
    return {"rank": int((s > tol).sum()), "singular_values": s, "rtol": rel, "tol": tol,
            "stable_rank": float((s ** 2).sum() / s[0] ** 2)}


def _print_rank_report(res, shape):
    s, r = res["singular_values"], res["rank"]
    print(f"\nRank: {r}   (matrix {shape[0]} x {shape[1]}, maximum possible {min(shape)})")
    if s.size == 0 or s[0] == 0:
        print("  the Jacobian is identically zero")
        return
    print(f"  tolerance: {res['rtol']:.3e} x sigma_max = {res['tol']:.3e}   "
          f"(singular values <= tolerance count as zero)")
    print(f"  stable rank ||J||_F^2 / ||J||_2^2 = {res['stable_rank']:.3f}")

    def show(label, lo, hi):
        lo, hi = max(lo, 0), min(hi, len(s))
        if lo < hi:
            print(f"  {label:<20}" + "  ".join(f"s{i + 1}={s[i]:.3e}" for i in range(lo, hi)))

    show("largest:", 0, 3)
    if 0 < r < len(s):
        show("around the cutoff:", r - 2, r + 2)
        print(f"  gap s{r}/s{r + 1} = {s[r - 1] / s[r]:.3e}   (a gap of several orders of magnitude means a well-defined rank)")
    show("smallest:", len(s) - 3, len(s))


def rho_jacobian_rank(weights_path, dataset_path=None, X=None, dtype=torch.float64, device="cpu",
                      rtol=None, max_points=None, chunk_size=512, verbose=True):
    """
    Rank of the Jacobian of theta^f -> rho_theta(X) for the rho stored in `weights_path`
    (full path to model_weights.pt).

    rho_theta(x) depends on the input, so the inputs are needed: X (tensor, (N, 1)) or dataset_path
    (training inputs, as in cusp.py). max_points keeps N evenly spaced points only (cheaper).

    Returns a dict: names, shapes, J (numpy, rows ordered (point, token, dim)), blocks, rank, block_ranks,
    singular_values, rtol, tol, stable_rank.
    """
    if X is None:
        if dataset_path is None:
            raise ValueError("Pass dataset_path or X.")
        X = load_X(dataset_path)
    if max_points is not None and max_points < len(X):
        idx = torch.as_tensor(np.linspace(0, len(X) - 1, max_points).astype(int))
        X = X[idx]

    rho = build_rho_from_checkpoint(weights_path, dtype=dtype, device=device)
    blocks, shapes = rho_jacobian(rho, X, dtype=dtype, device=device, chunk_size=chunk_size)
    names = list(blocks)
    J = np.concatenate([blocks[n] for n in names], axis=1)

    total = summarize_rank(J, rtol=rtol)
    block_ranks = {n: summarize_rank(blocks[n], rtol=rtol)["rank"] for n in names}

    if verbose:
        print(f"\nJacobian of theta^f -> rho_theta(X) for {weights_path}")
        print(f"  {len(X)} points x {rho.output_dim} features = {J.shape[0]} rows;  "
              f"{J.shape[1]} parameters;  {str(dtype).replace('torch.', '')}")
        for n in names:
            print(f"  {n:<34}shape {str(shapes[n]):<14}{blocks[n].shape[1]:>6} columns   block rank {block_ranks[n]}")
        _print_rank_report(total, J.shape)
        b = blocks.get("attention.in_proj_bias")
        if b is not None:
            d = rho.embed_dim
            k_part, rest = np.abs(b[:, d:2 * d]).max(), np.abs(b).max()
            print(f"\nK-bias columns (in_proj_bias[{d}:{2 * d}]): max |J| = {k_part:.2e} "
                  f"(largest entry of the in_proj_bias block: {rest:.2e}); "
                  "the attention scores are invariant to a shift of K, so this block should be ~0.")

    return {"names": names, "shapes": shapes, "J": J, "blocks": blocks, "rank": total["rank"],
            "block_ranks": block_ranks, "singular_values": total["singular_values"],
            "rtol": total["rtol"], "tol": total["tol"], "stable_rank": total["stable_rank"]}

# ============================================================
# 2. Cusp-style curves for theta -> rho_theta(X)
# ============================================================

def make_rho_eval_fn(rho, X, dtype=torch.float64, device="cpu"):
    """
    rho as a function of theta^f (all its parameters, flattened in the order of named_parameters()).
    Works on a deep copy of rho. Returns (eval_fn, theta0) with eval_fn(theta) -> rho_theta(X) as a flat numpy vector.
    """
    model = copy.deepcopy(rho).to(device=device, dtype=dtype)
    Xc = X.to(device=device, dtype=dtype)
    params = list(model.named_parameters())
    theta0 = np.concatenate([p.detach().cpu().numpy().ravel() for _, p in params]).astype(np.float64)

    def eval_fn(theta):
        i = 0
        with torch.no_grad(), _default_dtype(dtype):
            for _, p in params:
                k = p.numel()
                p.copy_(torch.as_tensor(theta[i:i + k].reshape(tuple(p.shape)), dtype=dtype, device=device))
                i += k
            return model(Xc).reshape(-1).cpu().numpy()

    return eval_fn, theta0


def sample_projection_and_directions(n_out, n_params, proj_dim, n_dirs, sigma, seed):
    """For a given seed: P (n_out, proj_dim) with entries N(0, sigma^2), then n_dirs unit vectors in R^n_params."""
    rng = np.random.default_rng(seed)
    P = rng.normal(0.0, sigma, size=(n_out, proj_dim))
    dirs = rng.normal(size=(n_dirs, n_params))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return P, dirs


def curves_along_directions(eval_fn, theta0, dirs, P, ts):
    """
    For every direction d and t in ts: P^T rho_{theta0 + t d}(X).
    Returns (coords, proj0): coords (n_dirs, len(ts), m), proj0 (m,) = P^T rho_{theta0}(X).
    """
    proj0 = P.T @ eval_fn(theta0)
    coords = np.empty((len(dirs), len(ts), P.shape[1]))
    for i, d in enumerate(dirs):
        for k, t in enumerate(ts):
            coords[i, k] = P.T @ eval_fn(theta0 + t * d)
    return coords, proj0


def plot_curves(ts, coords, proj0, title=""):
    """
    One panel per direction: the planar curve t -> (proj 1, proj 2), coloured by t, star at t = 0.
    With a single projected coordinate (m = 1) the coordinate is plotted against t instead.
    """
    n_dirs, _, m = coords.shape
    n_cols = min(n_dirs, 3)
    n_rows = int(np.ceil(n_dirs / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 5 * n_rows), squeeze=False)
    axes_flat = axes.ravel()

    for i in range(n_dirs):
        ax, c = axes_flat[i], coords[i]
        if m >= 2:
            ax.plot(c[:, 0], c[:, 1], color="lightgray", lw=0.8, zorder=1)
            sc = ax.scatter(c[:, 0], c[:, 1], c=ts, s=6, cmap="coolwarm", zorder=2)
            ax.plot(proj0[0], proj0[1], marker="*", color="k", ms=12, ls="none", zorder=3, label="t = 0")
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xlabel("proj 1")
            ax.set_ylabel("proj 2")
            fig.colorbar(sc, ax=ax, label="t")
        else:
            ax.plot(ts, c[:, 0], lw=1.2, zorder=1)
            ax.plot(0.0, proj0[0], marker="*", color="k", ms=12, ls="none", zorder=3, label="t = 0")
            ax.set_xlabel("t")
            ax.set_ylabel(r"$P^\top \rho_{\theta+t\,d}(X)$")
        ax.set_title(f"direction {i}")
        ax.legend(fontsize=8)

    for ax in axes_flat[n_dirs:]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def cusp_rho(weights_path, dataset_path=None, X=None, seed=0, sigma=1.0, n_dirs=4, proj_dim=2,
             t_range=(-1.0, 1.0), n_t=801, dtype=torch.float64, device="cpu", max_points=None,
             save=None, show=True):
    """
    The cusp.py analysis for theta^f -> rho_theta(X): curves t -> P^T rho_{theta + t d}(X) for n_dirs
    random unit directions d (see the module docstring). Returns (fig, coords, proj0, ts).
    """
    if X is None:
        if dataset_path is None:
            raise ValueError("Pass dataset_path or X.")
        X = load_X(dataset_path)
    if max_points is not None and max_points < len(X):
        X = X[torch.as_tensor(np.linspace(0, len(X) - 1, max_points).astype(int))]

    rho = build_rho_from_checkpoint(weights_path, dtype=dtype, device=device)
    eval_fn, theta0 = make_rho_eval_fn(rho, X, dtype=dtype, device=device)
    n_out = eval_fn(theta0).size

    P, dirs = sample_projection_and_directions(n_out, theta0.size, proj_dim, n_dirs, sigma, seed)
    ts = np.linspace(t_range[0], t_range[1], n_t)

    print(f"weights: {weights_path}")
    print(f"N = {len(X)} points, rho(X) lives in R^{n_out},  |theta^f| = {theta0.size} parameters, "
          f"||theta^f|| = {np.linalg.norm(theta0):.3f}")
    print(f"seed={seed}  sigma={sigma}  directions={n_dirs}  proj_dim={proj_dim}  t in [{ts[0]}, {ts[-1]}] ({n_t} points)")

    coords, proj0 = curves_along_directions(eval_fn, theta0, dirs, P, ts)
    fig = plot_curves(ts, coords, proj0,
                      title=f"rho(theta + t d, X) projected   seed={seed}  sigma={sigma}")
    if save:
        fig.savefig(save, dpi=150)
        print(f"Saved to {save}")
    if show:
        plt.show()
    return fig, coords, proj0, ts

# ============================================================
# Command line
# ============================================================

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Jacobian rank and cusp-style curves of theta -> rho_theta(X).")
    p.add_argument("weights_path", help="full path to model_weights.pt")
    p.add_argument("dataset_path")
    p.add_argument("--mode", choices=["rank", "cusp", "both"], default="both")
    p.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-points", type=int, default=None, help="use only this many (evenly spaced) training points")
    p.add_argument("--rtol", type=float, default=None, help="relative tolerance for the rank (default max(m, n) * eps)")
    p.add_argument("--chunk-size", type=int, default=512, help="jacrev chunk size (0 = no chunking)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sigma", type=float, default=1.0, help="std of the Gaussian projection matrix")
    p.add_argument("-n", "--n-dirs", type=int, default=4)
    p.add_argument("--proj-dim", type=int, default=2)
    p.add_argument("--t-range", type=float, nargs=2, default=(-1.0, 1.0), metavar=("LOW", "HIGH"))
    p.add_argument("--n-t", type=int, default=801)
    p.add_argument("--save", default=None, help="save the cusp figure to this path")
    p.add_argument("--no-show", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    X = load_X(args.dataset_path)

    if args.mode in ("rank", "both"):
        rho_jacobian_rank(args.weights_path, X=X, dtype=dtype, device=args.device, rtol=args.rtol,
                          max_points=args.max_points, chunk_size=args.chunk_size or None)
    if args.mode in ("cusp", "both"):
        cusp_rho(args.weights_path, X=X, seed=args.seed, sigma=args.sigma, n_dirs=args.n_dirs,
                 proj_dim=args.proj_dim, t_range=tuple(args.t_range), n_t=args.n_t, dtype=dtype,
                 device=args.device, max_points=args.max_points, save=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()