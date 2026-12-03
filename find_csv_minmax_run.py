
import argparse
import pandas as pd
from pathlib import Path

def _read_df(path):
    return pd.read_csv(path)


def main():
    parser = argparse.ArgumentParser(
        description="Find the runs corresponding to the minimum and maximum of a metric."
    )

    parser.add_argument("--input",type=str,nargs="+",required=True,help="One or several input CSV files.")

    parser.add_argument("--groupby",type=str,default=None,help="Optional column to group by. If omitted, analyze the entire dataframe.")

    parser.add_argument("--metric",type=str,default="num_distinct_pat",help="Column used to compute min and max.")

    parser.add_argument("--output_column",type=str,nargs="+",default=["run"],help="One or several columns identifying the run.")

    parser.add_argument("--range",type=float,default=0.0,help="Display all runs within this range of the minimum and maximum.")

    args = parser.parse_args()

    # Read and concatenate CSV files
    unique_files = list(dict.fromkeys(str(Path(f).resolve()) for f in args.input))

    if len(unique_files) < len(args.input):
        print("Warning: Duplicate input paths detected. Removing duplicates.")

    # Read and concatenate CSV files
    df = pd.concat(
        [_read_df(file) for file in unique_files],ignore_index=True)



    # Check requested columns
    required_columns = [args.metric] + args.output_column

    if args.groupby is not None:
        required_columns.append(args.groupby)

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns in dataframe: {missing}")

    # Remove rows with missing metric values
    df = df.dropna(subset=[args.metric])

    # Grouping (or global analysis)
    if args.groupby is None:
        groups = [("All runs", df)]
    else:
        groups = df.groupby(args.groupby)

    # Compute and display results
    for group_name, group in groups:

        max_val = group[args.metric].max()
        min_val = group[args.metric].min()

        # Runs close to the maximum and minimum
        max_rows = group[
            group[args.metric] >= max_val - args.range
        ]

        min_rows = group[
            group[args.metric] <= min_val + args.range
        ]

        print(f"\n{'=' * 50}")
        print(f"Group: {group_name}")
        print(f"{'=' * 50}")

        print(f"\nMaximum {args.metric}: {max_val}")
        print(f"Runs in [{max_val - args.range}, {max_val}]:")
        print(max_rows[args.output_column + [args.metric]].to_string(index=False))

        print(f"\nMinimum {args.metric}: {min_val}")
        print(f"Runs in [{min_val}, {min_val + args.range}]:")
        print(min_rows[args.output_column + [args.metric]].to_string(index=False))


if __name__ == "__main__":
    main()
