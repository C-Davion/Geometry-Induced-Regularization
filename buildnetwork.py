'''
Has functions that 

-reads a model_weight.pt files and builds the network

-Rebuilds the target function from the config

-plot the network with the activation pattern and the training dataset
'''
import json
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from relu_network import OneHiddenLayerReLUNet, LinearFeatureAttention,PolynomialFeatureMap10
from target_fn_attention import make_target_fn_attention
from data_generation import load_dataset
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D

DEFAULT_DATASET_PATH=Path('generated_datasets')/'datasets'/'score_47.77.pt'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

# ============================================================
# Helper class to draw in the plot legend
# ============================================================
class MulticolorLine:
    def __init__(self, colors, label="network output"):
        self.colors = colors
        self.label = label

    def get_label(self):
        return self.label



class MulticolorLineHandler(HandlerBase):
    def create_artists(
        self, legend, orig_handle,
        xdescent, ydescent, width, height,
        fontsize, trans
    ):
        colors = orig_handle.colors

        artists = []
        n = len(colors)

        for i, color in enumerate(colors):
            x0 = xdescent + width * i / n
            x1 = xdescent + width * (i + 1) / n

            line = Line2D(
                [x0, x1],
                [ydescent + height / 2, ydescent + height / 2],
                color=color,
                linewidth=2.2,
                solid_capstyle="butt",
                transform=trans,
            )
            artists.append(line)

        return artists
# ============================================================
# Build the trained network from model_weights.pt
# ============================================================

def build_network(weights_path, rho_type,input_dim=1, device=DEVICE,):
    """
    Load model_weights.pt and reconstruct the OneHiddenLayerReLUNet that was
    trained, with rho = relu_network.LinearFeatureAttention.

    hidden_dim / feature_dim come from W1's shape. seq_len / embed_dim (the
    attention rho's own shape) are read straight off the saved rho.E
    tensor, so no extra config is needed to know the network's
    architecture — just the checkpoint itself.
    """
    state_dict = torch.load(
        weights_path,
        map_location=device,
        weights_only=True,
    )

    W1 = state_dict["W1"]
    b1 = state_dict["b1"]
    W2 = state_dict["W2"]
    b2 = state_dict["b2"]
   

    feature_dim = W1.shape[1]
    if rho_type == "x->z=[x,x,x,x,...]>H_i=z_iE_i+b_i->single head self Attention":

        if "rho.E" not in state_dict:
            raise KeyError("Missing 'rho.E' in state_dict")

        seq_len, embed_dim = state_dict["rho.E"].shape

        if seq_len * embed_dim != feature_dim:
            raise ValueError(
                f"rho.E shape ({seq_len}, {embed_dim}) doesn't match "
                f"W1's feature_dim ({feature_dim})"
            )

        rho = LinearFeatureAttention(
            seq_len=seq_len,
            embed_dim=embed_dim
        )

    elif rho_type == "x->[x,...,x**10]":

        rho = PolynomialFeatureMap10(input_dim=input_dim)

    else:
        raise ValueError(f"Unknown rho_type: {rho_type}")

    rho = rho.to(device=device, dtype=DTYPE)

    model = OneHiddenLayerReLUNet(
        W1, b1, W2, b2, rho=rho
    ).to(device=device, dtype=DTYPE)
    

    # W1/b1/W2/b2 are already set from the constructor call above; this
    # load_state_dict also fills in rho's own weights (E, B, attention.*).
    model.load_state_dict(state_dict)

    model.eval()

    return model

# ============================================================
# Rebuild the true target function from config.json
# ============================================================

def load_run_config(run_dir):
    with open(Path(run_dir) / "config.json", "r") as f:
        return json.load(f)


def _build_target_rho(tp, dtype=DTYPE):
    """
    Build a relu_network.LinearFeatureAttention (the same class used inside
    the trained network) from a flat dict shaped like
    LinearFeatureAttention.get_parameters(), but with rho's own weights
    renamed to avoid colliding with the branch coefficients A/A1/B/B1:
        {"Embed": [...], "Bias": [...], "attention": {...}}
    (i.e. "Embed" == rho.E, "Bias" == rho.B). seq_len / embed_dim come
    from Embed's own shape.
    """
    E = np.array(tp["Embed"])
    seq_len, embed_dim = E.shape

    rho = LinearFeatureAttention(seq_len=seq_len, embed_dim=embed_dim)

    att = tp["attention"]
    with torch.no_grad():
        rho.E.copy_(torch.tensor(E, dtype=dtype))
        rho.B.copy_(torch.tensor(np.array(tp["Bias"]), dtype=dtype))
        rho.attention.in_proj_weight.copy_(
            torch.tensor(att["in_proj_weight"], dtype=dtype)
        )
        rho.attention.in_proj_bias.copy_(
            torch.tensor(att["in_proj_bias"], dtype=dtype)
        )
        rho.attention.out_proj.weight.copy_(
            torch.tensor(att["out_proj_weight"], dtype=dtype)
        )
        rho.attention.out_proj.bias.copy_(
            torch.tensor(att["out_proj_bias"], dtype=dtype)
        )

    rho.eval()
    return rho


def reconstruct_target_fn_attention(config, dtype=DTYPE):
    """
    Rebuild the teacher/target function from config["target_params"].

    target_params holds the branch coefficients A, A1, B, B1 (each
    (output_dim, 1)) AND rho's own weights, flat, at the same dict level
    — not nested under a "rho" key. rho's own weights are stored under
    "Embed"/"Bias" (renamed from E/B) specifically so they don't collide
    with the branch coefficients A/A1/B/B1.
    """
    tp = config["target_params"]

    rho = _build_target_rho(tp, dtype=dtype)

    A = torch.tensor(tp["A"], dtype=dtype).reshape(-1, 1)
    A1 = torch.tensor(tp["A1"], dtype=dtype).reshape(-1, 1)
    B = torch.tensor(tp["B"], dtype=dtype).reshape(-1, 1)
    B1 = torch.tensor(tp["B1"], dtype=dtype).reshape(-1, 1)

    return make_target_fn_attention(A=A, A1=A1, B=B, B1=B1, rho=rho)


# ============================================================
# Plot: true function (band) + training data + network output (by pattern)
# ============================================================
def mse_loss(pred, target):
    """Mean squared error over all entries (torch.nn.MSELoss with the default 'mean' reduction)."""
    return ((pred - target) ** 2).mean()


def plot_run(run_dir,dataset_path=DEFAULT_DATASET_PATH, out_dir=None,
             n_plot_points=400, band_width_frac=0.01, device=DEVICE,
             jac_rank=None, ax=None,scatter_training=True):
    """
    One figure for one run:
      - light-grey band for the true target function
      - scatter of the training data (X, Y)
      - network output, colored segment by segment according to which
        hidden-layer activation pattern is active over that segment.
 
    Pass an existing `ax` to draw into it instead of creating a new
    figure — used by plot_cluster_representatives to put every
    representative on one shared window. When ax is given, out_dir is
    ignored (saving the whole composite figure is the caller's job).
    """
    if isinstance(run_dir,str):
        run_dir=Path(run_dir)
    if isinstance(dataset_path,str):
        dataset_path=Path(dataset_path)
    run_name=run_dir.name
    
 
    config = load_run_config(run_dir)
    target_fn = reconstruct_target_fn_attention(config)
 
    x_range = tuple(config["x_range"])
    (X_train,Y_train,_,_),_=load_dataset(dataset_path=dataset_path)
 
    model = build_network(run_dir / "model_weights.pt", rho_type=config.get("rho_formula"),input_dim=config.get("input_dim"), device=device)
 
    x_plot = torch.linspace(x_range[0], x_range[1], n_plot_points,
                             device=device, dtype=DTYPE).reshape(-1, 1)
    with torch.no_grad():
        y_true = target_fn(x_plot.cpu()).cpu().squeeze(-1).numpy()
        y_pred = model(x_plot).cpu().squeeze(-1).numpy()
        loss=float(mse_loss(model(X_train.to(device)).cpu(),Y_train.cpu()))
        pattern = model.activation_pattern(x_plot).cpu()
        train_set_pattern=model.activation_pattern(X_train.to(device=device,dtype=DTYPE)).cpu()
 
    x_np = x_plot.cpu().squeeze(-1).numpy()
  
    # Assign an integer id to each distinct activation pattern, in order
    # of first appearance.
    pattern_tuples = [tuple(r.tolist()) for r in pattern]
    unique_train_pattern=len(set(tuple(row.tolist()) for row in train_set_pattern))
    unique_patterns, pattern_ids = [], []
    for pt in pattern_tuples:
        if pt not in unique_patterns:
            unique_patterns.append(pt)
        pattern_ids.append(unique_patterns.index(pt))
    pattern_ids = np.array(pattern_ids)
    n_patterns = len(unique_patterns)
    try:
        cmap = plt.colormaps["tab10" if n_patterns <= 10 else "tab20"]
    except AttributeError:
        cmap = cm.get_cmap("tab10" if n_patterns <= 10 else "tab20")
 
    fig = ax.figure if ax is not None else None
    owns_fig = ax is None
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
 
    # True function as a light grey band.
    band = band_width_frac * (y_true.max() - y_true.min() + 1e-8)
    ax.fill_between(x_np, y_true - band, y_true + band,
                     color="lightgray", alpha=0.8, zorder=1,
                     label="target function")
 
    # Training samples used for this run.
    if scatter_training:
        ax.scatter(X_train.squeeze(-1).numpy(), Y_train.squeeze(-1).numpy(),
               s=12, color="black", alpha=0.5, zorder=2,
               label="training samples")
 
    # Network output, one color per contiguous activation-pattern segment.
    change_points = np.where(np.diff(pattern_ids) != 0)[0] + 1
    bounds = [0] + change_points.tolist() + [len(x_np)]
    segment_color=[]
    for i in range(len(bounds) - 1):
        s, e = bounds[i], min(bounds[i + 1] + 1, len(x_np))  # +1 overlap so segments connect
        pid = pattern_ids[s]
        color=cmap(pid % cmap.N)
        segment_color.append(color)
        ax.plot(x_np[s:e], y_pred[s:e], color=color,
                linewidth=2.2, zorder=3)
    multicolor_handle=MulticolorLine(segment_color)
    legend_title = (
    f"{'# patterns perceived by the plotting set'} : {n_patterns}\n"
    f"{' '*33} by training the set : {unique_train_pattern}\n" 
    f"{' '* 17}MSE loss={loss:.6f}")
    if jac_rank is not None:
        legend_title += rf" | $\mathrm{{rank}}(\mathbf{{D}}f(\theta,X))$: {jac_rank}"
    handles = [Line2D([], [], color="lightgray", linewidth=6,label="target function"),multicolor_handle,]

    if scatter_training:
        handles.insert(1,Line2D([], [], color="black", marker="o", linestyle="None", markersize=4, label="training samples"))

    ax.legend(
        handles=handles,
        handler_map={MulticolorLine: MulticolorLineHandler()},
        title=legend_title,
        fontsize=8,
        loc="lower center"
    )
    ax.set_xlabel("x")
    ax.set_ylabel(r"$f({{\theta}},x)$")
    ax.set_title(rf"Network output for $n_1$={config['hidden_dim']}")
 
    if owns_fig:
        fig.tight_layout()
 
        if out_dir is not None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{run_name}.png"
            fig.savefig(out_path, dpi=150)
            print(f"Saved: {out_path}")
 
    return fig, ax

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Plot the network prediction for base_dir/run_folder with num_plot points. The number of pattern displayed is the perceived one")

    parser.add_argument('--base_dir',type=str,required=True,help="base dir to find run folder")

    parser.add_argument('--run_folder',type=str,required=True,help="run folder name")

    parser.add_argument('--num_plot',type=int,default=500,help="number of point to plot the prediction")

    args=parser.parse_args()
    #TODO add functionality that gets the jac_rank from the csv?
    run_dir=Path(args.base_dir)/ args.run_folder  #Warning, percevied pattern is the pattern perceived from x_plot, therefore may be 
    fig,ax=plot_run(run_dir,dataset_path=DEFAULT_DATASET_PATH,n_plot_points=args.num_plot)  #slighly different the percevied pattern from X_train
    plt.show()
