
from pathlib import Path

import numpy as np
import pandas as pd

RAW_FEATURES = [
    "GR", "RHOB", "NPHI", "RDEP", "DTC"
]

BASE_FEATURES = [
    "GR", "RHOB", "NPHI", "RDEP_LOG", "DTC"
]

WINDOWS = [5, 11, 21, 31, 51, 101]

GAP_FACTOR = 1.5

FEATURE_NAMES = BASE_FEATURES.copy()

for feature in BASE_FEATURES:

    FEATURE_NAMES.extend([

        f"{feature}_MEAN_5",

        f"{feature}_STD_5",

        f"{feature}_MEAN_11",

        f"{feature}_STD_11",

        f"{feature}_GRADIENT"

    ])

for windows in [(21, 31), (51, 101)]:

    for feature in BASE_FEATURES:

        for window in windows:

            FEATURE_NAMES.extend([

                f"{feature}_MEAN_{window}",

                f"{feature}_STD_{window}"

            ])

assert len(FEATURE_NAMES) == 70


def prepare_raw(data):

    raw_df = data.copy()

    raw_df.columns = [
        str(c).strip().upper()
        for c in raw_df.columns
    ]

    if raw_df.columns.duplicated().any():

        raise ValueError("Duplicate column names.")

    if "WELL" not in raw_df.columns:

        raw_df["WELL"] = "UPLOADED_WELL"

    required = [
        "WELL", "DEPTH", *RAW_FEATURES
    ]

    missing = [
        c for c in required
        if c not in raw_df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    raw_df = raw_df[required].copy()

    numeric_columns = [
        "DEPTH", *RAW_FEATURES
    ]

    for col in numeric_columns:

        raw_df[col] = pd.to_numeric(
            raw_df[col],
            errors="coerce"
        )

    raw_df[numeric_columns] = (
        raw_df[numeric_columns].replace(
            [
                -999.25,
                -999,
                -9999,
                np.inf,
                -np.inf
            ],
            np.nan
        )
    )

    # ========================================================
    # REFERENCE DEPTH STEP
    # BEFORE REMOVING INCOMPLETE INPUT LOGS
    # ========================================================

    reference_steps = {}

    for well, group in raw_df.groupby(
        "WELL", sort=False
    ):

        depths = np.sort(

            group["DEPTH"]
            .dropna()
            .unique()

        )

        steps = np.diff(depths)

        steps = steps[
            np.isfinite(steps)
            & (steps > 0)
        ]

        if len(steps) > 0:

            reference_steps[well] = float(
                np.median(steps)
            )

    # ========================================================
    # HISTORICAL RAW CLEANING
    # ========================================================

    cleaning_records = []

    def record(step, before, after):

        cleaning_records.append({

            "STEP": step,

            "BEFORE": int(before),

            "AFTER": int(after),

            "REMOVED": int(before - after)

        })

    before = len(raw_df)

    raw_df = raw_df.dropna(
        subset=required
    ).copy()

    record(
        "Complete input logs",
        before,
        len(raw_df)
    )

    before = len(raw_df)

    valid_physical = (

        (raw_df["GR"] >= 0)

        & (raw_df["RHOB"] > 0)

        & (raw_df["RDEP"] > 0)

        & (raw_df["DTC"] > 0)

    )

    raw_df = raw_df.loc[
        valid_physical
    ].copy()

    record(
        "Physical validity",
        before,
        len(raw_df)
    )

    # Negative NPHI is retained.

    before = len(raw_df)

    raw_df = raw_df.drop_duplicates(

        subset=["WELL", "DEPTH"],

        keep="first"

    ).copy()

    record(
        "Remove duplicate depth",
        before,
        len(raw_df)
    )

    if raw_df.empty:

        raise ValueError(
            "No valid raw input samples."
        )

    raw_df["RDEP_LOG"] = np.log10(

        raw_df["RDEP"].to_numpy(
            dtype=np.float64
        )

    )

    raw_df = raw_df.sort_values(

        ["WELL", "DEPTH"],

        kind="stable"

    ).reset_index(drop=True)

    return (
        raw_df,
        reference_steps,
        pd.DataFrame(cleaning_records)
    )


def build_well_features(group, reference_step):

    group = group.copy()

    well = group["WELL"].iloc[0]

    depth = group["DEPTH"].to_numpy(
        dtype=np.float64
    )

    differences = np.diff(depth)

    assert np.all(differences > 0)

    threshold = GAP_FACTOR * reference_step

    segment_number = np.cumsum(

        np.r_[
            True,
            differences > threshold
        ]

    )

    group["SEGMENT_ID"] = [

        f"{well}__SEG_{n:04d}"

        for n in segment_number

    ]

    feature_parts = []

    segment_records = []

    for segment_id, segment in group.groupby(

        "SEGMENT_ID",

        sort=False

    ):

        depth = segment["DEPTH"].to_numpy(
            dtype=np.float64
        )

        feature_dict = {

            "WELL": segment["WELL"].to_numpy(),

            "DEPTH": depth,

            "SEGMENT_ID": segment[
                "SEGMENT_ID"
            ].to_numpy()

        }

        for feature in BASE_FEATURES:

            values = segment[
                feature
            ].to_numpy(dtype=np.float64)

            feature_dict[feature] = values

            series = pd.Series(values)

            for window in WINDOWS:

                rolling = series.rolling(

                    window=window,

                    center=True,

                    min_periods=1

                )

                feature_dict[
                    f"{feature}_MEAN_{window}"
                ] = rolling.mean().to_numpy()

                feature_dict[
                    f"{feature}_STD_{window}"
                ] = rolling.std(
                    ddof=0
                ).to_numpy()

            if len(values) >= 2:

                gradient = np.gradient(
                    values, depth
                )

            else:

                gradient = np.zeros(

                    len(values),

                    dtype=np.float64

                )

            feature_dict[
                f"{feature}_GRADIENT"
            ] = gradient

        feature_parts.append(
            pd.DataFrame(feature_dict)
        )

        segment_records.append({

            "WELL": well,

            "SEGMENT_ID": segment_id,

            "TOTAL_SAMPLES": len(segment),

            "DEPTH_MIN": float(depth.min()),

            "DEPTH_MAX": float(depth.max()),

            "REFERENCE_STEP": reference_step,

            "GAP_THRESHOLD": threshold

        })

    result = pd.concat(

        feature_parts,

        ignore_index=True

    )

    return result, pd.DataFrame(segment_records)


def load_scaler(scaler_path):

    with np.load(

        scaler_path,

        allow_pickle=False

    ) as z:

        names = z["features"].tolist()

        mean = z["mean"]

        std = z["std"]

    assert names == FEATURE_NAMES

    assert mean.shape == (70,)

    assert std.shape == (70,)

    assert np.isfinite(mean).all()

    assert np.isfinite(std).all()

    assert (std > 0).all()

    return names, mean, std


def scale_features(feature_df, scaler_path):

    names, mean, std = load_scaler(
        scaler_path
    )

    X = feature_df[names].to_numpy(
        dtype=np.float64
    )

    X = ((X - mean) / std).astype(
        np.float32
    )

    if not np.isfinite(X).all():

        raise ValueError(
            "Non-finite scaled features."
        )

    return X


def raw_to_fe3_exact(data, scaler_path=None):

    if scaler_path is None:

        scaler_path = (

            Path(__file__).resolve().parent

            / "standard_scaler.npz"

        )

    raw, steps, cleaning = prepare_raw(data)

    results = []

    segments = []

    for well, group in raw.groupby(

        "WELL",

        sort=False

    ):

        if well not in steps:

            raise ValueError(
                f"Reference step unavailable: {well}"
            )

        fe, report = build_well_features(

            group,

            steps[well]

        )

        X = scale_features(
            fe, scaler_path
        )

        result = group[

            ["WELL", "DEPTH", *RAW_FEATURES]

        ].reset_index(drop=True)

        result["SEGMENT_ID"] = fe[
            "SEGMENT_ID"
        ].to_numpy()

        result = pd.concat(

            [

                result,

                pd.DataFrame(

                    X,

                    columns=[
                        f"F{i:02d}"
                        for i in range(70)
                    ]

                )

            ],

            axis=1

        )

        results.append(result)

        segments.append(report)

    return (

        pd.concat(results, ignore_index=True),

        cleaning,

        pd.concat(segments, ignore_index=True)

    )
