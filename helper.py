'''
Some function used to diagnosis the training or to compute the local dimension with the method : float64,float32... passed as argument,  
put them here to not clog the train file.
'''
import json
import copy
from pathlib import Path
#import glob
from typing import Callable, Optional, Tuple
#from datetime import datetime
import torch
import torch.nn as nn
from torch.func import functional_call, jacrev
import matplotlib.pyplot as plt
#import time
from relu_network import OneHiddenLayerReLUNet, LinearFeatureAttention
import numpy as np
import math
from contextlib import contextmanager
#torch.set_default_dtype(torch.float64)
def _jsonify_param(value):
    """Turn a target-function parameter into a JSON-serializable value."""
    if torch.is_tensor(value):
        return value.tolist()
    return value

# ── Iterages over the target functions generates by ploteacher, used in train2.py whe rhox(x)=(x,x**2) ────────────────────────────

def iter_target_functions(jsonl_path):
    """
    Iterate over a JSONL file whose lines have the form

    {
        "score": ...,
        "A": [...],
        "A1": [...],
        "B": [...],
        "B1": [...]
    }
    """
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue

            obj = json.loads(line)

            target_params = {
                "A": torch.tensor(obj["A"], dtype=torch.float32).reshape(-1, 1),
                "A1": torch.tensor(obj["A1"], dtype=torch.float32).reshape(-1, 1),
                "B": torch.tensor(obj["B"], dtype=torch.float32).reshape(-1, 1),
                "B1": torch.tensor(obj["B1"], dtype=torch.float32).reshape(-1, 1),
            }

            yield obj["score"], target_params
            break #do just one


# ── Structural-quantity helpers (batch versions) ────────────────────────────
@contextmanager
def _float64_copy(net, X):
    """
    Yield (net64, X64): a float64 deep copy of `net` (the original is left
    untouched, so training can continue in float32) and X in float64.

    torch's default dtype is switched to float64.
    """
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield deepcopy(net).double(), X.to(torch.float64)
    finally:
        torch.set_default_dtype(old)


def stacked_jacobian_rank(net: OneHiddenLayerReLUNet, X: torch.Tensor) -> int:
    """
    Rank of the Jacobian of θ -> [f(θ,x1); ...; f(θ,xN)] w.r.t. all
    parameters θ, evaluated at the current weights, over the full batch X.
    """
    params = dict(net.named_parameters())

    def f_batch(p: dict) -> torch.Tensor:
        out = functional_call(net, p, X)   # (N, output_dim)
        return out.flatten()               # (N*output_dim,)

    jac_dict = jacrev(f_batch)(params)
    J = torch.cat([j.flatten(start_dim=1) for j in jac_dict.values()], dim=1)
    return int(torch.linalg.matrix_rank(J))

def stacked_jacobian_rank_float64(net: OneHiddenLayerReLUNet, X: torch.Tensor) -> int:
    """
    Rank of the Jacobian of θ -> [f(θ,x1); ...; f(θ,xN)] w.r.t. all
    parameters θ, evaluated at the current weights, over the full batch X.
    Computed in float64 (float32 underestimates the rank).
    """
    with _float64_copy(net, X) as (net64, X64):
        params = dict(net64.named_parameters())

        def f_batch(p: dict) -> torch.Tensor:
            out = functional_call(net64, p, X64)   # (N, output_dim)
            return out.flatten()                   # (N*output_dim,)

        jac_dict = jacrev(f_batch)(params)
        J = torch.cat([j.flatten(start_dim=1) for j in jac_dict.values()], dim=1)
        return int(torch.linalg.matrix_rank(J))


def pattern_stats(net: OneHiddenLayerReLUNet, X: torch.Tensor) -> Tuple[int, int]:
    """Return (rank of pattern matrix, number of distinct pattern rows)."""
    with torch.no_grad():
        pat = net.activation_pattern(X)          # (N, hidden_dim)
    rank = int(torch.linalg.matrix_rank(pat.float()))
    n_distinct = len(set(tuple(row.tolist()) for row in pat))
    return rank, n_distinct

def pattern_stats_float64(net: OneHiddenLayerReLUNet, X: torch.Tensor) -> Tuple[int, int]:
    """Return (rank of pattern matrix, number of distinct pattern rows)."""
    with _float64_copy(net, X) as (net64, X64):
        with torch.no_grad():
            pat = net64.activation_pattern(X64)      # (N, hidden_dim)
    rank = int(torch.linalg.matrix_rank(pat.float()))
    n_distinct = len(set(tuple(row.tolist()) for row in pat))
    return rank, n_distinct


# ── Used for debugging convergence,most of it was used when rho(x)=(x,x**2) ────────────────────────────

def adam_step_norm(optimizer):
    """
    Norm of the update Adam would actually apply on its NEXT .step() call,
    using its current momentum (m) and variance (v) estimates — as opposed
    to the raw instantaneous gradient norm.
    """
    total_sq = 0.0
    for group in optimizer.param_groups:
        lr, eps = group['lr'], group['eps']
        beta1, beta2 = group['betas']
        for p in group['params']:
            state = optimizer.state.get(p)
            if not state or 'exp_avg' not in state:
                continue
            t = state['step']
            t = t.item() if torch.is_tensor(t) else t
            if t == 0:
                continue
            m_hat = state['exp_avg'] / (1 - beta1 ** t)
            v_hat = state['exp_avg_sq'] / (1 - beta2 ** t)
            update = lr * m_hat / (v_hat.sqrt() + eps)
            total_sq += update.pow(2).sum().item()
    return total_sq ** 0.5

def hidden_unit_roots(net, x_range):
    """
    For each hidden unit i, with z_i(x) = a_i*x^2 + b_i*x + c_i
    (a_i = W1[i,1], b_i = W1[i,0], c_i = b1[i]),
    return real root(s) in x where z_i(x) = 0 — the neuron's ReLU boundary.
    Only roots inside x_range are kept, since only those affect training data.
    """
    low, high = x_range
    with torch.no_grad():
        a = net.W1[:, 1].detach().cpu()
        b = net.W1[:, 0].detach().cpu()
        c = net.b1.detach().cpu()

    roots_per_unit = []
    for i in range(net.hidden_dim):
        ai, bi, ci = a[i].item(), b[i].item(), c[i].item()
        roots = []
        if abs(ai) < 1e-10:
            if abs(bi) > 1e-10:
                roots = [-ci / bi]
        else:
            disc = bi**2 - 4 * ai * ci
            if disc >= 0:
                s = disc ** 0.5
                roots = sorted([(-bi + s) / (2 * ai), (-bi - s) / (2 * ai)])
        roots_per_unit.append([r for r in roots if low <= r <= high])
    return roots_per_unit
def find_kinks(target_fn, x_range=(-3.0, 3.0), n_points=20000, rel_thresh=0.05):
    """
    Numerically detect kink locations of a scalar target_fn(x) over x_range,
    by looking for jumps in the discrete first derivative (slope). Works for
    any callable target_fn: (N,1) -> (N,1), regardless of how it's built
    internally (min/max composition, splines, etc.) — no access to its
    internal parameters is needed.
    """
    x = torch.linspace(x_range[0], x_range[1], n_points, dtype=torch.float32).reshape(-1, 1)
    with torch.no_grad():
        y = target_fn(x).squeeze(-1).double()

    dx = (x[1, 0] - x[0, 0]).item()
    slopes = (y[1:] - y[:-1]) / dx                      # discrete first derivative
    slope_jumps = (slopes[1:] - slopes[:-1]).abs()       # change in slope, point to point

    # a true kink is one grid point with a much bigger slope-jump than its
    # neighbours (which just reflect smooth within-piece curvature)
    thresh = rel_thresh * slope_jumps.max().item()
    idx = torch.nonzero(slope_jumps > thresh).flatten()

    # merge adjacent grid indices that belong to the same kink
    kink_locations = []
    if len(idx) > 0:
        groups = [[idx[0].item()]]
        for i in idx[1:].tolist():
            (groups[-1].append(i) if i - groups[-1][-1] <= 2 else groups.append([i]))
        for g in groups:
            center = int(sum(g) / len(g)) + 1
            kink_locations.append(round(x[center, 0].item(), 4))

    return kink_locations


# ── Muon optimizer and related functions (not used in the end) ────────────────────────────


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Orthogonalize a 2D matrix's update via a quintic Newton-Schulz iteration."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.double()
    X = X / (X.norm() + eps)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, momentum = group['lr'], group['momentum']
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                if group['weight_decay'] != 0:
                    g = g.add(p, alpha=group['weight_decay'])

                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(g)
                buf = state['momentum_buffer']
                buf.mul_(momentum).add_(g)
                g = g.add(buf, alpha=momentum) if group['nesterov'] else buf

                assert g.ndim == 2, "Muon is only defined for 2D matrix parameters"
                g = zeropower_via_newtonschulz5(g, steps=group['ns_steps'])
                g = g * max(g.size(0), g.size(1)) ** 0.5   # scale to match typical update size

                p.add_(g, alpha=-lr)
def maybe_warm_restart(opt_muon, scheduler_weight, opt_bias, scheduler_bias,
                        total_epochs, epoch_reached, last_restart_epoch,
                        patience_for_restart=5000, restart_factor=0.1):
    epochs_since_improvement = total_epochs - epoch_reached
    epochs_since_restart = total_epochs - last_restart_epoch

    if epochs_since_improvement > patience_for_restart and epochs_since_restart > patience_for_restart:
        for g in opt_muon.param_groups:
            g['lr'] = opt_muon.defaults['lr'] * restart_factor
        for g in opt_bias.param_groups:
            g['lr'] = opt_bias.defaults['lr'] * restart_factor   # reset from its OWN base, not multiply current

        scheduler_weight.cooldown_counter = 0
        scheduler_weight.num_bad_epochs = 0
        scheduler_bias.cooldown_counter = 0
        scheduler_bias.num_bad_epochs = 0
        return True, total_epochs
    return False, last_restart_epoch


#For the initialisation file (train_attention_init)
def init_weight_(W, scheme):
    """In-place init of a 2-D weight (out, in)."""
    fan_out, fan_in = W.shape
    with torch.no_grad():
        if   scheme == 'he_uniform':     nn.init.kaiming_uniform_(W, nonlinearity='relu')
        elif scheme == 'he_normal':      nn.init.kaiming_normal_(W, nonlinearity='relu')
        elif scheme == 'torch_default':  nn.init.kaiming_uniform_(W, a=math.sqrt(5))
        elif scheme == 'xavier_uniform': nn.init.xavier_uniform_(W)
        elif scheme == 'xavier_normal':  nn.init.xavier_normal_(W)
        elif scheme == 'lecun_normal':   nn.init.normal_(W, 0.0, 1 / math.sqrt(fan_in))
        elif scheme == 'lecun_uniform':  nn.init.uniform_(W, -math.sqrt(3 / fan_in), math.sqrt(3 / fan_in))
        elif scheme == 'orthogonal':     nn.init.orthogonal_(W, gain=math.sqrt(2))
        elif scheme == 'trunc_0.02':     nn.init.trunc_normal_(W, 0.0, 0.02, -0.04, 0.04)
        else: raise ValueError(f"Unknown weight init: {scheme}")
    return W

def init_bias(n, fan_in, scheme, device):
    if   scheme == 'zeros':         return torch.zeros(n, device=device)
    elif scheme == 'uniform':       return torch.rand(n, device=device) * 2 - 1          # U(-1, 1), your current one
    elif scheme == 'torch_default': return (torch.rand(n, device=device) * 2 - 1) / math.sqrt(fan_in)
    elif scheme == 'normal':        return torch.randn(n, device=device)
    else: raise ValueError(f"Unknown bias init: {scheme}")

def init_rho_(rho, attn_scheme, E_dist, B_dist, scale):
    """Init the feature-attention module (E, B, and the attention projections)."""
    with torch.no_grad():
        # Token embeddings E: acts like a frequency scale on the scalar input
        if   E_dist == 'normal':  rho.E.normal_(0.0, scale)
        elif E_dist == 'uniform': rho.E.uniform_(-math.sqrt(3) * scale, math.sqrt(3) * scale)  # same std as normal
        else: raise ValueError(f"Unknown E_dist: {E_dist}")

        if   B_dist == 'normal':  rho.B.normal_(0.0, scale)
        elif B_dist == 'uniform': rho.B.uniform_(-math.sqrt(3) * scale, math.sqrt(3) * scale)  # same std as normal
        elif B_dist == 'zeros' : rho.B.zeros_
        else: raise ValueError(f"Unknown B_dist: {B_dist}")
        

        # Attention: q, k, v are stacked in in_proj_weight (3*d, d); init each block separately
        mha = rho.attention
        for blk in mha.in_proj_weight.chunk(3, dim=0):   # chunks are views -> in-place works
            init_weight_(blk, attn_scheme)
        init_weight_(mha.out_proj.weight, attn_scheme)
        mha.in_proj_bias.zero_()
        mha.out_proj.bias.zero_()
#### For parallel script, resovling folder name race (train attention_SGD_para)


def make_run_dir(out_root, prefix, run_id):
    """Atomic, race-free: run_id makes names unique across parallel tasks;
    the _vN suffix only kicks in if you re-run the same run_id on the same day."""
    base = Path(out_root) / f"{prefix}{run_id}"
    out_dir, n = base, 0
    while True:
        try:
            out_dir.mkdir(parents=True, exist_ok=False)
            return out_dir
        except FileExistsError:
            n += 1
            out_dir = base.with_name(f"{base.name}_v{n}")



def load_dataset(dataset_path):
    """
    Load a saved .pt dataset.

    Returns:
        X_train, Y_train, X_val, Y_val
    """
    data = torch.load(
        dataset_path,
        map_location="cpu",
        weights_only=True
    )

    X_train = data["X_train"]
    Y_train = data["Y_train"]
    X_val = data["X_val"]
    Y_val = data["Y_val"]
    

    return (X_train, Y_train, X_val, Y_val),data


def _lower_from_pattern(pattern, W2, w2_tol=0.0):
    """
    Pure-numpy core of lower.

    pattern: (n_samples, hidden_dim) 0/1 activation matrix
    W2:      (output_dim, hidden_dim) output weights

    1. Remove duplicate rows of `pattern`            -> D
    2. A = hidden units with a non-zero output weight (|W2| > w2_tol for
       at least one output)
    3. lower = rank of D restricted to the columns in A

    Returns (lower, n_distinct_patterns) where n_distinct_patterns = D.shape[0].
    """
    P = np.asarray(pattern).astype(np.int64)
    D = np.unique(P, axis=0)
    lower=0
    W2 = np.atleast_2d(np.asarray(W2))
    for k in range(W2.shape[0]):
        A = np.flatnonzero(np.abs(W2[k, :]) > w2_tol)

        if len(A) > 0:
            lower += int(np.linalg.matrix_rank(D[:, A].astype(np.float64))) #(160 x n_1) matrix, so is stable.
        else:
            lower+=0
    return lower, D.shape[0]


def compute_lower(model,nf, X_train,mode, device='cpu', w2_tol=0.0,):
    """
    lower for one trained network: activation patterns of `model` on the
    training inputs X (see _lower_from_pattern for the definition).

    Returns (lower, n_distinct_patterns).
    """
    with torch.no_grad():
        pattern = model.activation_pattern(X_train.to(device))
    pattern = (pattern > 0).cpu().numpy()
    W2 = model.W2.detach().cpu().numpy()
    lower, Card_A =_lower_from_pattern(pattern, W2, w2_tol=w2_tol)

    if mode=="p_rank":
        return lower
    if mode =="num_distinct_pat" or mode=="num_distinct_pat_rest":
        return W2.shape[0]*np.ceil(np.log2(Card_A))
    if mode=="rho":
        return min(X_train.shape[0],nf)
    raise ValueError(f"Unknow mode {mode}")


def compute_upper(output_dim, seq_len, embed_dim, pattern_count,pattern_rank, nf,X_train,mode):
    """
    upper = output_dim * (seq_len * embed_dim + 1) * pattern_count + min(# parameters in rho, number of training samples)

    i.e. n_2 * (n_0 + 1) * pattern_count + min (n_f,n), with pattern_count being
    2*p_rank (rank of the pattern matrix) or n_distinct (number of distinct
    patterns, |A(theta, X)|) — see compute_rank_ratio_table's upper_mode.

    keep_feature=True: add the constant n_f, if False, drop it
    """
    if mode=="p_rank":
        return output_dim * (2*(seq_len * embed_dim + 1) * pattern_rank+1) + min(nf,X_train.shape[0])
    if mode =="num_distinct_pat":
        return output_dim * (seq_len * embed_dim + 1) * pattern_count + min(nf,X_train.shape[0])
    if mode=="num_distinct_pat_rest":
        return output_dim * (seq_len * embed_dim + 1) * pattern_count 
    if mode=="rho":
        return 0
    raise ValueError(f"Unknow mode {mode}")
# ── Use to plot the singualr values of the jacobian and partial jacobian in log_scale ────────────────────────────


def rank_spectra(J, layout, rho_prefix="rho.", window=8, same_rtol=1e-10, keep=None,
                 save=None, show=True,title=None):
    if J is None:
        raise ValueError("J is None: call jacobian(...) without return_jacobian=False.")
    M = J.detach().cpu().numpy() if isinstance(J, torch.Tensor) else np.asarray(J)
    if M.ndim != 2:
        raise ValueError(f"J must be a 2-D matrix (rows x parameters), got shape {M.shape}.")
 
    rho_idx = np.concatenate([np.arange(a, b) for k, (a, b) in layout.items() if k.startswith(rho_prefix)]
                             or [np.empty(0, dtype=int)])
    rest_idx = np.setdiff1d(np.arange(M.shape[1]), rho_idx)
    subs = {"full": M}
    if rho_idx.size:
        subs["rho"] = M[:, rho_idx]
    if rest_idx.size:
        subs["rest"] = M[:, rest_idx]
 
    # ---- SVD (with singular vectors only if the truncation test is requested) -------------
    sv, svd_uv = {}, {}
    for k, A in subs.items():
        if keep is None:
            sv[k] = np.linalg.svd(A, compute_uv=False)
        else:
            U, s, Vt = np.linalg.svd(A, full_matrices=False)
            sv[k], svd_uv[k] = s, (U, Vt)
    eps = np.finfo(M.dtype).eps
    cutoff_common = max(M.shape) * eps * sv["full"][0]                         # absolute value
    cutoff_own = {k: max(A.shape) * eps * sv[k][0] for k, A in subs.items()}   # absolute values
 
    rank_own = {k: int((sv[k] > cutoff_own[k]).sum()) for k in subs}
    rank_common = {k: int((sv[k] > cutoff_common).sum()) for k in subs}
    ranks_of = {k: [rank_own[k], rank_common[k]] for k in subs}   # all ranks of k (for the print windows)
 
    # ---- table of ranks -----------------------------------------------------------------
    if same_rtol:
        cutoff_same_rtol_common = sv["full"][0] * same_rtol
        cutoff_same_rtol = {k: sv[k][0] * same_rtol for k in subs}
        rank_same_rtol = {k: int((sv[k] > cutoff_same_rtol[k]).sum()) for k in subs}
        rank_same_rtol_common = {k: int((sv[k] > cutoff_same_rtol_common).sum()) for k in subs}
        for k in subs:
            ranks_of[k] += [rank_same_rtol[k], rank_same_rtol_common[k]]
        print(f"{'':5s} {'own':>6s} {'common':>7s} {'same-rtol':>10s} {'same-rtol-common':>17s} "
              f"{'sigma_max':>11s} {'own cutoff':>11s} {'same-rtol cutoff':>17s}")
        for k in subs:
            print(f"{k:5s} {rank_own[k]:6d} {rank_common[k]:7d} {rank_same_rtol[k]:10d} "
                  f"{rank_same_rtol_common[k]:17d} {sv[k][0]:11.2e} {cutoff_own[k]:11.2e} "
                  f"{cutoff_same_rtol[k]:17.2e}")
    else:
        print(f"{'':5s} {'own':>6s} {'common':>7s} {'sigma_max':>11s} {'own cutoff':>11s}")
        for k in subs:
            print(f"{k:5s} {rank_own[k]:6d} {rank_common[k]:7d} {sv[k][0]:11.2e} {cutoff_own[k]:11.2e}")
    print(f"common cutoff = {cutoff_common:.2e}")
    if same_rtol:
        print(f"common cutoff, same rtol = {cutoff_same_rtol_common:.2e}")
 
    # ---- truncation, rebuild, re-SVD ----------------------------------------------------------
    sv_keep, sv_rebuilt, keep_err, rebuild_stats = {}, {}, {}, {}
    if keep is not None:
        keep = int(keep)
        for k, A in subs.items():
            U, Vt = svd_uv.pop(k)
            s = sv[k]
            sk = s.copy()
            sk[keep:] = 0.0                                              # truncated spectrum
            sv_keep[k] = sk
            keep_err[k] = {
                "spectral": float(s[keep] / s[0]) if keep < len(s) and s[0] > 0 else 0.0,
                "frobenius": float(np.sqrt((s[keep:] ** 2).sum() / (s ** 2).sum())),
            }
            A_keep = (U[:, :keep] * s[:keep]) @ Vt[:keep]                # M_keep = U diag(s_keep) V^T
            A_full = (U * s) @ Vt                                        # untruncated reconstruction
            s2 = np.linalg.svd(A_keep, compute_uv=False)                 # re-decompose the rebuilt matrix
            sv_rebuilt[k] = s2
            tail = s2[keep:]
            rebuild_stats[k] = {
                "recon_err": float(np.linalg.norm(A - A_full) / np.linalg.norm(A)),   # ||M - U S V^T||_F / ||M||_F
                "topk_dev": float(np.abs(s2[:keep] - s[:keep]).max() / s[0]) if keep > 0 else 0.0,
                "tail_max": float(tail.max()) if tail.size else 0.0,
                "tail_median": float(np.median(tail)) if tail.size else 0.0,
                "tail_max_rel": float(tail.max() / s[0]) if tail.size else 0.0,
            }
            del U, Vt, A_keep, A_full
 
        print(f"\ntruncation to the {keep} largest singular values (others set to 0):")
        print(f"{'':5s} {'spectral err':>13s} {'Frobenius err':>14s}")
        for k in subs:
            print(f"{k:5s} {keep_err[k]['spectral']:13.2e} {keep_err[k]['frobenius']:14.2e}")
        print(f"\nstability test: rebuild M_keep = U diag(s_keep) V^T, then SVD again:")
        print(f"{'':5s} {'recon err':>10s} {'top-k dev/smax':>15s} {'tail max':>10s} {'tail median':>12s} {'tail max/smax':>14s}")
        for k in subs:
            st = rebuild_stats[k]
            print(f"{k:5s} {st['recon_err']:10.2e} {st['topk_dev']:15.2e} {st['tail_max']:10.2e} "
                  f"{st['tail_median']:12.2e} {st['tail_max_rel']:14.2e}")
        print("   (recon err: full U S V^T vs M; top-k dev: max |s'_i - s_i| over the kept values;"
              " tail: s'[keep:], exactly 0 in exact arithmetic = numerical noise floor)")
 
        pos = np.concatenate([s[s > 0] for s in sv.values()] + [s[s > 0] for s in sv_rebuilt.values()]
                             or [np.array([1e-300])])
        floor = 0.1 * pos.min()   # exact zeros cannot be drawn on a log axis: drawn at this floor
 
    # ---- zoom window derived from the ranks (not hard-coded) ------------------------------
    r_all = [r for rs in ranks_of.values() for r in rs] + ([keep] if keep is not None else [])
    lo = max(0, min(r_all) - window)
    hi = min(max(len(s) for s in sv.values()), max(r_all) + window)  # shorter spectra are cut by slicing
    for k in subs:  # printed windows: around each of this matrix's ranks (overlapping windows merged)
        intervals = []
        for r in sorted(set(ranks_of[k] + ([keep] if keep is not None else []))):
            a, b = max(0, r - window), r + window
            if intervals and a <= intervals[-1][1]:
                intervals[-1][1] = max(intervals[-1][1], b)
            else:
                intervals.append([a, b])
        for a, b in intervals:
            print(f"{k:5s} s[{a}:{b}] =", np.array2string(sv[k][a:b], precision=2))
 
    # ---- plot ---------------------------------------------------------------------------
    colors = {"full": "tab:blue", "rho": "tab:orange", "rest": "tab:green"}
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    labels={'full': rf"$J$",
                            'rho': rf"$J_{{\theta^f}}$",
                            'rest': rf"$J_{{rest}}$"} 
    for _, _ in zip([1], (False,)):
        zoom=False
        for k, s in sv.items():
            idx = np.arange(len(s))
            sl = slice(lo, hi) if zoom else slice(None)
            ax.semilogy(idx[sl], s[sl], ".-" if zoom else "-", color=colors[k], lw=1,)
                        #label=f"Singular values of {labels[k]} (own-cutoff rank {rank_own[k]})")
            if keep is not None:
                sk = np.where(sv_keep[k] > 0, sv_keep[k], floor)
                #ax.semilogy(idx[sl], sk[sl], ":", color=colors[k], lw=2.5, alpha=0.9,
                #            label=f"{k} truncated, keep={keep} (zeros drawn at floor)")
                ax.semilogy(idx[sl], sv_rebuilt[k][sl], "--", color=colors[k], lw=1.4,
                            marker="x", ms=3.5,
                            label=f"{k} rebuilt from truncated SVD, re-decomposed")
            #ax.axhline(cutoff_own[k], color=colors[k], ls="-.", lw=0.8, alpha=0.5)
            if same_rtol:
                ax.axhline(cutoff_same_rtol[k], color=colors[k], ls=(0, (3, 1, 1, 1, 1, 1)), lw=0.8, alpha=0.5,label="same rtol cutoff")
        ax.axhline(cutoff_own['full'], color=colors['full'], ls="-.", lw=0.8, alpha=0.5,) #label="chosen cutoff")
        if keep is not None:
            ax.axvline(keep - 0.5, color="k", ls=":", lw=1, label=f"keep = {keep}")
        ax.set_xlabel("index k"); ax.set_ylabel(r"$\sigma_k$")
        ax.set_title("zoom around the ranks" if zoom else "full spectrum")
        ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6.5, loc="upper right")
    line1 = "solid: original"
    if keep is not None:
        line1 += "; dotted thick: truncated (exact zeros); dashed with x: rebuilt matrix, SVD recomputed"
    line2 = "thin dash-dot: own cutoff" + ("; thin dash-dot-dot: same-rtol cutoff" if same_rtol else "")
    #fig.suptitle(f"Singular values ({title}\n{line1})\n{line2}", fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
    if show:
        plt.show()
 
    out = {"rank_own": rank_own, "rank_common": rank_common,
           "cutoff_own": cutoff_own, "cutoff_common": cutoff_common}
    if same_rtol:
        out.update(rank_same_rtol=rank_same_rtol, rank_same_rtol_common=rank_same_rtol_common,
                   cutoff_same_rtol=cutoff_same_rtol, cutoff_same_rtol_common=cutoff_same_rtol_common)
    if keep is not None:
        out.update(keep_err=keep_err, rebuild_stats=rebuild_stats, sv=sv, sv_rebuilt=sv_rebuilt)
    return out


# ============================================================
# 1. Rank of the Jacobian of theta -> rho_theta(X)
# ============================================================

def build_rho_from_checkpoint(weights_path, seq_len=8,embed_dim=16, dtype=torch.float64, device="cpu"):
    """
    Rebuild rho from the "rho.*" entries of a model_weights.pt state dict.

    Same job as _build_target_rho, whose input is a dict from a config
    ({"Embed", "Bias", "attention"}), but here the source is a state dict, so the weights are
    loaded with load_state_dict (prefix "rho." stripped) instead of being copied one by one.
    seq_len / embed_dim come from rho.E's shape.

    The module is then converted with .to(dtype): copying float64 values into the float32
    parameters of a freshly built module (as _build_target_rho does) would leave it in float32.
    """
    weights_path=Path(weights_path)
    RHO_PREFIX='rho'
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    rho_sd = {k[len(RHO_PREFIX)+1:]: v for k, v in state_dict.items() if k.startswith(RHO_PREFIX)} #+1 because of the .
    rho = LinearFeatureAttention(seq_len=seq_len, embed_dim=embed_dim)
    rho.load_state_dict(rho_sd)
    return rho.to(device=device, dtype=dtype).eval()



def rho_jacobian(rho, X, dtype=torch.float64, device="cpu", chunk_size=512):
    """
    Jacobian of theta^f -> rho_theta(X).flatten() (all parameters of rho), on a deep copy of rho.

    Returns (blocks, shapes): blocks[name] is a numpy array (N * seq_len * embed_dim, numel(name)),
    in the order of rho.named_parameters(); shapes[name] is the parameter's shape.
    chunk_size is passed to jacrev (the Jacobian has N*seq_len*embed_dim rows: chunking keeps the
    memory bounded; None = no chunking).
    """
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


def rho_jacobian_rank(weights_path, dataset_path=None, X=None, seq_len=8,embed_dim=16, dtype=torch.float64, device="cpu",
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
    rho = build_rho_from_checkpoint(weights_path,seq_len=seq_len,embed_dim=embed_dim, dtype=dtype, device=device)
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
