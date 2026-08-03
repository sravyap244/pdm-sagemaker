import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "scikit-learn", "--no-deps", "-q"])
subprocess.run([sys.executable, "-m", "pip", "install", "joblib", "threadpoolctl", "-q"])
import json
import os
import tarfile
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score, f1_score
SEQ_LEN = 30
SENSORS = [f"sensor_{i}" for i in range(1, 22)]

MODEL_DIR = "/opt/ml/processing/model"
DATA_DIR = "/opt/ml/processing/data"
OUT_DIR = "/opt/ml/processing/evaluation"

def main():
    # model arrives as model.tar.gz -> extract
    with tarfile.open(os.path.join(MODEL_DIR, "model.tar.gz")) as t:
        t.extractall(MODEL_DIR)
    keras_path = None
    for root, _, files in os.walk(MODEL_DIR):
        for f in files:
            if f.endswith(".keras"):
                keras_path = os.path.join(root, f)
    model = tf.keras.models.load_model(keras_path)

    cols = (["unit", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + SENSORS)
    df = pd.read_csv(os.path.join(DATA_DIR, "train_FD001.txt"),
                     sep=r"\s+", header=None, names=cols)
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["label"] = ((max_cycle - df["cycle"]) <= 30).astype(int)
    mean, std = df[SENSORS].mean(), df[SENSORS].std().replace(0, 1)
    df[SENSORS] = (df[SENSORS] - mean) / std

    units = df["unit"].unique()
    rng = np.random.RandomState(42)
    rng.shuffle(units)
    val_units = units[int(len(units) * 0.8):]

    X, y = [], []
    for u in val_units:
        eng = df[df["unit"] == u].sort_values("cycle")
        vals, labels = eng[SENSORS].values, eng["label"].values
        for i in range(SEQ_LEN, len(eng) + 1):
            X.append(vals[i - SEQ_LEN:i])
            y.append(labels[i - 1])
    X, y = np.array(X), np.array(y)

    proba = model.predict(X).ravel()
    preds = (proba >= 0.5).astype(int)
    report = {
        "metrics": {
            "auc": {"value": float(roc_auc_score(y, proba))},
            "f1": {"value": float(f1_score(y, preds))},
        }
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "evaluation.json"), "w") as f:
        json.dump(report, f)
    print("evaluation:", report)

if __name__ == "__main__":
    main()