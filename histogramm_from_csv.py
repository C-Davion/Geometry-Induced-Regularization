
from compute_ranks import _read_df

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# Order of values in each filtering tuple
FILTER_COLUMNS = (
    "is_random_sampling",
    "hidden_dim",
    "scheme",
    "scale",
)

_SHORT_NAMES = {
    "is_random_sampling": "random",
    "hidden_dim": "h",
    "scheme": "scheme",
    "scale": "scale",
}


def _match(series, value):
    """Boolean mask: series == value (np.isclose for floats); None = no condition."""
    if value is None:
        return pd.Series(True, index=series.index)

    is_number = (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
    )

    if is_number and pd.api.types.is_float_dtype(series):
        return pd.Series(
            np.isclose(series.to_numpy(dtype=float), float(value)),
            index=series.index,
        )

    return series == value


def select_runs(df, filt):
    """
    Select rows matching filt.

    filt = (is_random_sampling, hidden_dim, scheme, scale)
    None means any value for the corresponding column.
    """
    if len(filt) != len(FILTER_COLUMNS):
        raise ValueError(
            f"Each filter must be a tuple of {len(FILTER_COLUMNS)} values "
            f"{FILTER_COLUMNS}, got {filt!r}"
        )

    mask = pd.Series(True, index=df.index)

    for column, value in zip(FILTER_COLUMNS, filt):
        if column not in df.columns:
            raise ValueError(f"Missing filtering column: {column}")

        mask &= _match(df[column], value)

    return mask


def _group_label(filt):
    """Build a readable label for a filtering tuple."""
    return ", ".join(
        f"{_SHORT_NAMES.get(column, column)}={value}"
        for column, value in zip(FILTER_COLUMNS, filt)
    )


def plot_rank_histograms(
    df,
    quantity="rank_full",
    filters=None,
    bins=30,
    x_label=None,
    output=None,
    rank_method='float64',
    label="hidden_dim"
):
    """
    Plot critical-point and initialisation histograms.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe.

    quantity : str
        Quantity to plot at the critical point.
        The corresponding initialisation column must be named
        'init_' + quantity.

    filters : list of tuples
        Each tuple defines one group of runs:
        (is_random_sampling, hidden_dim, scheme, scale).

        None means no filtering on that particular column.

        Each tuple gets its own colour.

    bins : int
        Number of histogram bins.

    x_label : str
        Label of the x-axis.

    output : str or None
        If provided, saves the figure instead of displaying it.

    Returns
    -------
    fig, ax, groups
        Matplotlib figure, axes and list of (filter, selected dataframe).
    """

    if filters is None:
        filters = [(None, None, None, None)]
    suffix="" if rank_method=="float64" else f"_{rank_method}"
    quantity+=suffix
    init_quantity = "init_" + quantity

    # Check required columns
    required = set(FILTER_COLUMNS) | {quantity, init_quantity}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Select one dataframe per filtering tuple
    groups = []

    for filt in filters:
        mask = select_runs(df, filt)
        sub = df.loc[mask]

        if sub.empty:
            raise ValueError(
                f"No runs match filter {_group_label(filt)}"
            )

        groups.append((filt, sub))

    # Extract quantities
    crit = [
        sub[quantity].dropna().to_numpy(dtype=float)
        for _, sub in groups
    ]

    init = [
        sub[init_quantity].dropna().to_numpy(dtype=float)
        for _, sub in groups
    ]

    # Common bin edges for all groups and both quantities
    non_empty = [a for a in crit + init if len(a)]

    if not non_empty:
        raise ValueError(
            f"No values of '{quantity}' or '{init_quantity}' to plot."
        )

    edges = np.histogram_bin_edges(
        np.concatenate(non_empty),
        bins=bins,
    )

    # One colour per filtering tuple
    try:
        cmap = plt.colormaps["tab10" if len(groups) <= 10 else "tab20"]
    except AttributeError:
        cmap = plt.get_cmap("tab10" if len(groups) <= 10 else "tab20")

    colors = [
        cmap(i % cmap.N)
        for i in range(len(groups))
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    handles = []
    labels={'hidden_dim':(r"$n_1=$",1),
            'scale':(r"scale=",3)}
    bottom_crit = np.zeros(len(edges) - 1)
    bottom_init = np.zeros(len(edges) - 1)

    for (filt, sub), color, a_crit, a_init in zip(
        groups, colors, crit, init
    ):
        string,index=labels[label]
        # Critical point: filled histogram
        if len(a_crit):
            a_crit=a_crit[:50] 
            crit_counts, _ = np.histogram(a_crit, bins=edges)
            ax.hist(
                a_crit,
                bins=edges,
                color=color,
                alpha=0.5,
                bottom=bottom_crit,
            )
            bottom_crit+=crit_counts
        # plt.show(block=False)
        # plt.pause(1)   
        # Initialisation: dashed outline
        if len(a_init):
            a_init = a_init[:50]

            init_counts, _ = np.histogram(a_init, bins=edges)
            upper = bottom_init + init_counts

            # Upper horizontal segments
            for i, count in enumerate(init_counts):
                if count > 0:
                    ax.plot(
                        [edges[i], edges[i+1]],
                        [upper[i], upper[i]],
                        color=color,
                        linestyle="--",
                        linewidth=1.8,
                    )

            # Internal vertical transitions
            for i in range(len(init_counts) - 1):
                if init_counts[i] > 0 or init_counts[i+1] > 0:
                    if upper[i] != upper[i+1]:
                        ax.plot(
                            [edges[i+1], edges[i+1]],
                            [upper[i], upper[i+1]],
                            color=color,
                            linestyle="--",
                            linewidth=1.8,
                        )

            # Leftmost vertical boundary
            if init_counts[0] > 0:
                ax.plot(
                    [edges[0], edges[0]],
                    [bottom_init[0], upper[0]],
                    color=color,
                    linestyle="--",
                    linewidth=1.8,
                )

            # Rightmost vertical boundary
            if init_counts[-1] > 0:
                ax.plot(
                    [edges[-1], edges[-1]],
                    [bottom_init[-1], upper[-1]],
                    color=color,
                    linestyle="--",
                    linewidth=1.8,
                )

            # Update cumulative stack
            bottom_init += init_counts

      
        # plt.show(block=False)
        # plt.pause(1)
        
        handles.append(
            Patch(
                facecolor=color,
                alpha=0.6,
                label=string+f"{filt[index]}"+rf"$\,$,{len(a_crit)} samples",
            )
        )

    # Legend: groups + histogram styles
    handles += [
        Patch(
            facecolor="gray",
            alpha=0.5,
            label="Critical point (filled)",
        ),
        Line2D(
            [],
            [],
            color="gray",
            linestyle="--",
            linewidth=1.8,
            label="Initialisation (dashed outline)",
        ),
    ]

    ax.legend(handles=handles, fontsize=8)

    if x_label is None:
        x_label = quantity

    ax.set_xlabel(x_label)
    ax.set_ylabel("Count")

    title_labels={'rank_full'+suffix: rf"$\mathrm{{rank}}(\mathbf{{D}}f(\theta,X))$",
            'pattern_rank'+suffix:rf"$\mathrm{{rank}}(D)$",
            'num_distinct_pat'+suffix:rf"$|\mathcal{{A}}(\theta,X)|$",
            'rank_rho'+suffix: rf"$\mathrm{{rank}}(J_{{\theta^f}})$",
            'rank_rest'+suffix: rf"$\mathrm{{rank}}(J_{{rest}})$" }

    title = f"Histogram of {title_labels[quantity]}"

    if "hidden_dim" in df.columns:
        dims = sorted(df["hidden_dim"].dropna().unique().tolist())
        #title += f" for $n_1$={dims}"

    ax.set_title(title)

    plt.tight_layout()

    if output is not None:
        plt.savefig(output, dpi=300, bbox_inches="tight")
        plt.show()
    else:
        plt.show()

    return fig, ax, groups


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------


import argparse

def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot rank histograms from a CSV file."
    )

    parser.add_argument("--input",type=str,nargs="+",default=["histo_common_tol__float64.csv"],help="One or several input CSV files.")

    parser.add_argument("--rank_method",type=str,default=None,help="rank_method, if non infered from the input file name")

    parser.add_argument("--rank",type=str,default="rank_rho",choices=["rank_rho", "rank_rest","rank_full","num_distinct_pat","pattern_rank"],help="Rank column to plot.")

    parser.add_argument("--filters",nargs="+",
    default=["False,10,uniform_bias,1.0","False,140,uniform_bias,1.0",],help="Filters in the format: bool,n1,bias_type,bias_value.")

    parser.add_argument("--label",type=str,default="hidden_dim",choices=["hidden_dim","scale"],help="which label to put in the histograms")

    parser.add_argument("--output",type=str,default=None,help="path to save fig")

    return parser.parse_args()


def main():
    args = parse_args()
    rank_method=(args.input.split[0]('__')[-1]).split('.')[0] if args.rank_method is None else args.rank_method
    filters = []
    for f in args.filters:
        random_sampling, n1, init_scheme, init_scale = f.split(",")
        filters.append((
            random_sampling.lower() == "true",
            int(n1),
            init_scheme,
            float(init_scale),
        ))

    df = pd.concat([_read_df(file) for file in args.input],ignore_index=True)

    fig, ax, groups = plot_rank_histograms(
        df,
        args.rank,
        filters=filters,
        rank_method=rank_method,
        output=args.output,
        label=args.label
    )

def main2():
    input=["histo_common_tol__float64.csv"]
    filterssss=["False,10,uniform_bias,1.0","False,140,uniform_bias,1.0",]
    filters=[]
    for f in filterssss:
        random_sampling, n1, init_scheme, init_scale = f.split(",")
        filters.append((
            random_sampling.lower() == "true",
            int(n1),
            init_scheme,
            float(init_scale),
        ))

    df = pd.concat([_read_df(file) for file in input],ignore_index=True)

    fig, ax, groups = plot_rank_histograms(
        df,
        'rank_full',
        filters=filters,
        rank_method='float64',
        output=None,
        label='hidden_dim'
    )

if __name__ == "__main__":
    main2()
