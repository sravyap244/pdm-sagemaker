import pandas as pd
import numpy as np
import argparse

# Part 1: load data + column names
COLS = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

def load_data(path):
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLS)
    return df

# Part 2: create label (fail within 30 cycles)
FAIL_WINDOW = 30

def add_labels(df):
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    df["label"] = (df["RUL"] <= FAIL_WINDOW).astype(int)
    return df
# Part 3: rolling window features
WINDOW = 5
SENSORS = [f"sensor_{i}" for i in range(1, 22)]

def add_rolling_features(df):
    df = df.sort_values(["unit", "cycle"])
    g = df.groupby("unit")
    for s in SENSORS:
        df[f"{s}_rmean"] = g[s].transform(
            lambda x: x.rolling(WINDOW, min_periods=1).mean()
        )
        df[f"{s}_rstd"] = g[s].transform(
            lambda x: x.rolling(WINDOW, min_periods=1).std().fillna(0)
        )
        df[f"{s}_delta"] = g[s].transform(lambda x: x.diff(WINDOW).fillna(0))
    return df
# Part 4: split + save
from sklearn.model_selection import train_test_split

def split_by_engine(df, test_size=0.2, seed=42):
    units = df["unit"].unique()
    train_units, val_units = train_test_split(
        units, test_size=test_size, random_state=seed
    )
    train_df = df[df["unit"].isin(train_units)]
    val_df = df[df["unit"].isin(val_units)]
    return train_df, val_df

FEATURES = None  # set below

def save_outputs(train_df, val_df, out_dir="data/processed"):
    import os
    os.makedirs(out_dir, exist_ok=True)
    drop_cols = ["unit", "cycle", "RUL"]
    train_df.drop(columns=drop_cols).to_csv(f"{out_dir}/train.csv", index=False)
    val_df.drop(columns=drop_cols).to_csv(f"{out_dir}/val.csv", index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="data")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()

    train = load_data(f"{args.input_dir}/train_FD001.txt")
    train = add_labels(train)
    train = add_rolling_features(train)
    train_df, val_df = split_by_engine(train)
    save_outputs(train_df, val_df, out_dir=args.output_dir)
    print("train:", train_df.shape, "val:", val_df.shape)