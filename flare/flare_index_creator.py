import argparse
import os
import re
from datetime import timedelta

import numpy as np
import pandas as pd

GOES_CLASS_RE = re.compile(r"^([ABCMX])(\d+(?:\.\d+)?)$")

CLASS_MULTIPLIERS_CMX = {"C": 1.0, "M": 10.0, "X": 100.0}
CLASS_MULTIPLIERS_ALL = {"A": 0.01, "B": 0.1, "C": 1.0, "M": 10.0, "X": 100.0}


def _goes_threshold_value(thres_max: str) -> float:
    """Convert a GOES class threshold string (e.g., 'M1.0') to a numeric rank."""
    match = GOES_CLASS_RE.match(thres_max.strip().upper())
    if not match:
        raise ValueError(f"Invalid GOES class threshold: {thres_max!r}")
    cls_letter, magnitude = match.groups()
    return CLASS_MULTIPLIERS_ALL[cls_letter] * float(magnitude)


def sub_class_num(df: pd.DataFrame, include_ab: bool = False) -> np.ndarray:
    """
    Convert GOES flare class strings (e.g., C3.2, M5.1)
    into numeric values based on magnitude.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the 'fl_goescls' column with flare class strings.
    include_ab : bool, optional
        If False (default), A/B-class flares map to 0.0 so they are excluded
        from the cumulative index (C=x, M=10x, X=100x).
        If True, A=0.01x and B=0.1x (used for numeric max-class ranking).

    Returns
    -------
    np.ndarray
        Float array of numeric flare magnitudes.
    """
    goes_cls = df["fl_goescls"].astype("string").str.strip().str.upper()

    if not goes_cls.str.match(r"^[ABCMX]\d+(\.\d+)?$").fillna(False).all():
        bad_vals = goes_cls[
            ~goes_cls.str.match(r"^[ABCMX]\d+(\.\d+)?$").fillna(False)
        ].unique()
        raise ValueError(f"fl_goescls contains unexpected values: {list(bad_vals[:10])}")

    # Extract numeric part after class letter (A/B/C/M/X)
    numeric_part = goes_cls.str[1:].astype(float).to_numpy()
    cls_letter = goes_cls.str[0]

    multipliers = CLASS_MULTIPLIERS_ALL if include_ab else CLASS_MULTIPLIERS_CMX
    conditions = [cls_letter.eq(letter).to_numpy() for letter in multipliers]
    choices = [mult * numeric_part for mult in multipliers.values()]

    return np.select(conditions, choices, default=0.0).astype(np.float64)


def rolling_window(
    df_fl: pd.DataFrame,
    valid_input_df: bool,
    save_path: str,
    start: str,
    stop: str,
    cadence: dict,
    windowsize: dict,
    thres_max: str = "M1.0",
    thres_cum: float = 10,
    input_index_path: str = "./index_all.csv",
) -> pd.DataFrame:
    """
    Generate a rolling window dataset from flare catalog data
    with binary labels based on max class and cumulative flare intensity.

    Parameters
    ----------
    df_fl : pd.DataFrame
        DataFrame containing GOES flare data ('event_starttime', 'fl_goescls').
    valid_input_df : bool
        Whether to filter timestamps against an external input index CSV.
    save_path : str
        Directory path to save the output split CSV files.
    start : str
        Start date/time string (e.g., "2010-05-12").
    stop : str
        Stop date/time string (e.g., "2024-12-31 23:59:59").
    cadence : dict
        Keyword arguments for timedelta defining window stride (e.g., {'hours': 1}).
    windowsize : dict
        Keyword arguments for timedelta defining window length (e.g., {'hours': 23, 'minutes': 59, 'seconds': 59}).
    thres_max : str
        Threshold GOES class string for max label (e.g., "M1.0").
    thres_cum : float
        Threshold for cumulative flare intensity (C/M/X sum; A/B excluded).
    input_index_path : str
        Path to external index CSV used when valid_input_df=True.

    Returns
    -------
    pd.DataFrame
        Time-indexed dataset with binary labels.
    """
    df_fl = df_fl.copy()

    # Parse event start times and drop rows missing required fields
    df_fl["event_starttime"] = pd.to_datetime(
        df_fl["event_starttime"], errors="coerce", format="mixed"
    )
    df_fl["fl_goescls"] = df_fl["fl_goescls"].astype("string").str.strip().str.upper()

    missing_mask = df_fl["event_starttime"].isna() | df_fl["fl_goescls"].isna() | df_fl["fl_goescls"].eq("")
    n_missing = int(missing_mask.sum())
    if n_missing > 0:
        print(f"Warning: dropping {n_missing} row(s) with missing event_starttime or fl_goescls.")
        df_fl = df_fl.loc[~missing_mask].copy()

    # Numeric columns:
    # - sub_cls excludes A/B (0.0) for cumulative flare intensity
    # - goes_rank includes A/B so max-class ranking & threshold comparison are strictly numeric
    df_fl["sub_cls"] = sub_class_num(df_fl, include_ab=False)
    df_fl["goes_rank"] = sub_class_num(df_fl, include_ab=True)
    df_fl = df_fl.sort_values("event_starttime").reset_index(drop=True)

    event_times = df_fl["event_starttime"].to_numpy(dtype="datetime64[ns]")
    sub_cls_arr = df_fl["sub_cls"].to_numpy(dtype=np.float64)
    goes_rank_arr = df_fl["goes_rank"].to_numpy(dtype=np.float64)
    goes_cls_arr = df_fl["fl_goescls"].to_numpy(dtype=object)

    thres_max_val = _goes_threshold_value(thres_max)

    window_start = pd.Timestamp(start)
    stop_ts = pd.Timestamp(stop)
    cadence_td = timedelta(**cadence)
    window_td = timedelta(**windowsize)

    # Build all window start/end timestamps as datetime64[ns] for fast searchsorted slicing
    window_starts = pd.date_range(start=window_start, end=stop_ts, freq=cadence_td)
    if len(window_starts) > 0 and window_starts[-1] == stop_ts:
        window_starts = window_starts[:-1]

    ws_ns = window_starts.to_numpy(dtype="datetime64[ns]")
    we_ns = (window_starts + window_td).to_numpy(dtype="datetime64[ns]")

    left_idxs = np.searchsorted(event_times, ws_ns, side="right")
    right_idxs = np.searchsorted(event_times, we_ns, side="right")

    print(
        f"Processing {len(window_starts)} windows "
        f"({window_start} to {stop_ts}, cadence={cadence_td}, window={window_td})..."
    )

    result = []
    for ts, left, right in zip(window_starts, left_idxs, right_idxs):
        if left == right:
            ins = "FQ"
            cumulative_index = 0.0
            target = 0
        else:
            rank_slice = goes_rank_arr[left:right]
            max_rel = int(np.argmax(rank_slice))
            max_rank = rank_slice[max_rel]
            ins = str(goes_cls_arr[left + max_rel])
            cumulative_index = float(sub_cls_arr[left:right].sum())
            target = 1 if max_rank >= thres_max_val else 0

        target_cumulative = 1 if cumulative_index >= thres_cum else 0
        result.append([ts, ins, cumulative_index, target, target_cumulative])

    cols = ["timestep", "max_goes_class", "cumulative_index", "label_max", "label_cum"]
    df = pd.DataFrame(result, columns=cols)
    df["timestep"] = df["timestep"].dt.strftime("%Y-%m-%d %H:%M:%S")

    # Optionally filter against an external input index file
    if valid_input_df:
        df_input = pd.read_csv(input_index_path)
        df_input = df_input.loc[df_input["present"] == 1, :]
        input_time_col = "timestep" if "timestep" in df_input.columns else "timestamp"
        df = df.merge(
            df_input[[input_time_col]],
            how="inner",
            left_on="timestep",
            right_on=input_time_col,
        )
        df = df[cols]

    print(f"Total {len(df)} instances!")

    # Split dataset into training, validation, leaky_validation, and test CSVs
    split_dataset(df, savepath=save_path)

    return df


def assign_split(t):
    """
    Assign a split label (train/val/test/leaky_val) based on timestep.

    Data Split Strategy:
        Training Set:
            - All days in 2010
            - All days from 2011 to 2019, excluding the dates used in the validation and leaky validation sets
        Validation Set: January 15-31 for each year from 2011 to 2019
        Leaky Validation Set: January 1-14 or February 1-14 for each year from 2011 to 2019
        Test Set: All days from January 1, 2020 onward

    Parameters
    ----------
    t : pd.Timestamp
        Timestep to assign split label.

    Returns
    -------
    str
        Split label ('training', 'validation', 'test', 'leaky_validation').
    """
    if t >= pd.Timestamp("2020-01-01"):
        return "test"
    if t.year <= 2010:
        return "training"
    if 2011 <= t.year <= 2019:
        m, d = t.month, t.day
        if (m == 1 and 1 <= d <= 14) or (m == 2 and 1 <= d <= 14):
            return "leaky_validation"
        if m == 1 and 15 <= d <= 31:
            return "validation"
        return "training"
    return "training"


def split_dataset(df: pd.DataFrame, savepath: str = "./flare/"):
    """
    Split the dataset into train/val/test/leaky_val sets based on timesteps
    and export split CSV files to ``savepath``.
    """
    print("\n" + "=" * 60)
    print("Splitting dataset into train/val/test/leaky_val...")
    print("=" * 60)

    df = df.copy()
    # Ensure timestep column is datetime type
    df["timestep"] = pd.to_datetime(df["timestep"], errors="coerce")
    df = df.dropna(subset=["timestep"])

    print(f"Loaded {len(df)} rows")
    print(f"Date range: {df['timestep'].min()} to {df['timestep'].max()}")

    # Apply split assignment
    print("\nApplying split logic...")
    df["split"] = df["timestep"].apply(assign_split)

    # Count splits
    split_counts = df["split"].value_counts()
    print("\nSplit distribution:")
    for split_name in ["training", "validation", "test", "leaky_validation"]:
        count = split_counts.get(split_name, 0)
        percentage = (count / len(df)) * 100 if len(df) > 0 else 0
        print(f"  {split_name:20s}: {count:6d} samples ({percentage:5.2f}%)")

    # Columns to save (exclude 'split' column)
    to_save = [c for c in df.columns if c != "split"]

    os.makedirs(savepath, exist_ok=True)
    print(f"\nExporting split files to {savepath}...")

    split_file_map = [
        ("training", "train.csv"),
        ("validation", "validation.csv"),
        ("leaky_validation", "leaky_validation.csv"),
        ("test", "test.csv"),
    ]
    for split_name, filename in split_file_map:
        out_path = os.path.join(savepath, filename)
        split_df = df[df["split"] == split_name][to_save]
        split_df.to_csv(out_path, index=False)
        print(f"  {filename}: {len(split_df)} rows")

    print(f"\nAll split files saved to: {savepath}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate rolling-window flare forecasting index CSVs from a flare catalog."
    )
    parser.add_argument(
        "--file_path",
        type=str,
        default="./flare/",
        help="Directory containing the flare catalog CSV.",
    )
    parser.add_argument(
        "--catalog_file",
        type=str,
        default="flare_catalog.csv",
        help="Filename of the flare catalog CSV inside --file_path.",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="./flare/",
        help="Directory to save train/validation/leaky_validation/test CSV files.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="2010-05-12",
        help="Start date/time of the dataset.",
    )
    parser.add_argument(
        "--stop",
        type=str,
        default="2024-12-31 23:59:59",
        help="End date/time of the dataset.",
    )
    parser.add_argument(
        "--cadence_hours",
        type=float,
        default=1.0,
        help="Rolling window stride in hours (default: 1).",
    )
    parser.add_argument(
        "--window_seconds",
        type=int,
        default=23 * 3600 + 59 * 60 + 59,
        help="Rolling window length in seconds (default: 86399 = 23h59m59s).",
    )
    parser.add_argument(
        "--thres_max",
        type=str,
        default="M1.0",
        help="Threshold GOES class for label_max (default: M1.0).",
    )
    parser.add_argument(
        "--thres_cum",
        type=float,
        default=10.0,
        help="Threshold cumulative flare intensity for label_cum (default: 10).",
    )
    parser.add_argument(
        "--valid_input_df",
        action="store_true",
        help="Filter generated timesteps using --input_index_path where present == 1.",
    )
    parser.add_argument(
        "--input_index_path",
        type=str,
        default="./index_all.csv",
        help="Path to external input index CSV (used with --valid_input_df).",
    )
    args = parser.parse_args()

    catalog_path = os.path.join(args.file_path, args.catalog_file)
    df = pd.read_csv(
        catalog_path,
        usecols=["event_starttime", "fl_goescls"],
    )

    df_res = rolling_window(
        df_fl=df,
        valid_input_df=args.valid_input_df,
        save_path=args.save_path,
        start=args.start,
        stop=args.stop,
        cadence={"hours": args.cadence_hours},
        windowsize={"seconds": args.window_seconds},
        thres_max=args.thres_max,
        thres_cum=args.thres_cum,
        input_index_path=args.input_index_path,
    )
