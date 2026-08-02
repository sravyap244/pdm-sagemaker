import argparse
import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

SENSORS = [f"sensor_{i}" for i in range(1, 22)]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "data"))
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "model"))
    return p.parse_args()

def load_raw(path):
    cols = (["unit", "cycle"]
            + [f"setting_{i}" for i in range(1, 4)]
            + SENSORS)
    df = pd.read_csv(path, sep=r"\s+", header=None, names=cols)
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    return df

def main():
    args = parse_args()
    df = load_raw(os.path.join(args.train_dir, "train_FD001.txt"))

    # HEALTHY ONLY: far from failure (RUL > 60)
    healthy = df[df["RUL"] > 60].copy()
    unhealthy = df[df["RUL"] <= 30].copy()  # for validation check only

    mean, std = healthy[SENSORS].mean(), healthy[SENSORS].std().replace(0, 1)
    X_healthy = ((healthy[SENSORS] - mean) / std).values
    X_unhealthy = ((unhealthy[SENSORS] - mean) / std).values

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(len(SENSORS),)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),   # bottleneck
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(len(SENSORS)),
    ])
    model.compile(optimizer="adam", loss="mse")

    model.fit(
        X_healthy, X_healthy,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
        verbose=2,
    )

    # reconstruction errors
    err_healthy = np.mean((model.predict(X_healthy) - X_healthy) ** 2, axis=1)
    err_unhealthy = np.mean((model.predict(X_unhealthy) - X_unhealthy) ** 2, axis=1)

    threshold = float(np.percentile(err_healthy, 95))
    detection_rate = float((err_unhealthy > threshold).mean())
    false_alarm_rate = float((err_healthy > threshold).mean())

    print(f"threshold(95pct healthy): {threshold:.5f}")
    print(f"anomaly detection rate on near-failure rows: {detection_rate:.2%}")
    print(f"false alarm rate on healthy rows: {false_alarm_rate:.2%}")

    os.makedirs(args.model_dir, exist_ok=True)
    model.save(os.path.join(args.model_dir, "autoencoder.keras"))
    with open(os.path.join(args.model_dir, "ae_config.json"), "w") as f:
        json.dump({
            "threshold": threshold,
            "mean": mean.to_dict(),
            "std": std.to_dict(),
        }, f)
    print("model saved")

if __name__ == "__main__":
    main()