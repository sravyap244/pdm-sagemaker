import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "tensorflow-cpu", "scikit-learn", "-q"])

import json
import os
import tarfile
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score, f1_score

SEQ_LEN = 30
SENSORS = [f"sensor_{i}" for i in range(1, 22)]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--models-dir", default="model")
    p.add_argument("--output-dir", default="evaluation")
    return p.parse_args()

def metrics(y_true, proba, thr=0.5):
    preds = (proba >= thr).astype(int)
    return {
        "auc": round(roc_auc_score(y_true, proba), 5),
        "f1": round(f1_score(y_true, preds), 5),
        "precision": round(precision_score(y_true, preds), 5),
        "recall": round(recall_score(y_true, preds), 5),
    }

def eval_tabular(processed_dir, models_dir):
    val = pd.read_csv(os.path.join(processed_dir, "val.csv"))
    y_val, X_val = val["label"], val.drop(columns=["label"])
    results = {}

    xgb_model = joblib.load(os.path.join(models_dir, "model.joblib"))
    results["xgboost"] = metrics(y_val, xgb_model.predict(xgb.DMatrix(X_val)))

    for name in ["logreg", "rf"]:
        path = os.path.join(models_dir, f"{name}.joblib")
        if os.path.exists(path):
            m = joblib.load(path)
            results[name] = metrics(y_val, m.predict_proba(X_val)[:, 1])
    return results

def eval_lstm(data_dir, models_dir):
    cols = (["unit", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + SENSORS)
    df = pd.read_csv(os.path.join(data_dir, "train_FD001.txt"),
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

    model = tf.keras.models.load_model(os.path.join(models_dir, "lstm_model.keras"))
    return metrics(y, model.predict(X).ravel())

def main():
    args = parse_args()
    results = eval_tabular(args.processed_dir, args.models_dir)
    results["lstm"] = eval_lstm(args.data_dir, args.models_dir)

    champion = max(results, key=lambda k: results[k]["f1"])
    report = {"models": results, "champion": champion,
              "champion_f1": results[champion]["f1"]}

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "evaluation.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nCHAMPION: {champion} (F1={results[champion]['f1']})")

if __name__ == "__main__":
    main()