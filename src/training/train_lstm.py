import argparse
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score, f1_score
import json

SEQ_LEN = 30
SENSORS = [f"sensor_{i}" for i in range(1, 22)]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lstm-units", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--model_dir", dest="sm_model_dir_ignore", default="")
    p.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "data"))
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "model"))
    args, _ = p.parse_known_args()
    return args

def load_raw(path):
    cols = (["unit", "cycle"]
            + [f"setting_{i}" for i in range(1, 4)]
            + SENSORS)
    df = pd.read_csv(path, sep=r"\s+", header=None, names=cols)
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["label"] = ((max_cycle - df["cycle"]) <= 30).astype(int)
    return df

def make_sequences(df, units):
    X, y = [], []
    for u in units:
        eng = df[df["unit"] == u].sort_values("cycle")
        vals = eng[SENSORS].values
        labels = eng["label"].values
        for i in range(SEQ_LEN, len(eng) + 1):
            X.append(vals[i - SEQ_LEN:i])
            y.append(labels[i - 1])
    return np.array(X), np.array(y)

def main():
    args = parse_args()
    df = load_raw(os.path.join(args.train_dir, "train_FD001.txt"))

    # normalize sensors (fit on all training engines)
    mean, std = df[SENSORS].mean(), df[SENSORS].std().replace(0, 1)
    df[SENSORS] = (df[SENSORS] - mean) / std

    units = df["unit"].unique()
    rng = np.random.RandomState(42)
    rng.shuffle(units)
    split = int(len(units) * 0.8)
    train_units, val_units = units[:split], units[split:]

    X_train, y_train = make_sequences(df, train_units)
    X_val, y_val = make_sequences(df, val_units)
    print("train:", X_train.shape, "val:", X_val.shape)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(SEQ_LEN, len(SENSORS))),
        tf.keras.layers.LSTM(args.lstm_units),
        tf.keras.layers.Dropout(args.dropout),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc")],
    )

    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    class_weight = {0: 1.0, 1: n_neg / n_pos}

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=3, restore_best_weights=True
        )],
        verbose=2,
    )

    proba = model.predict(X_val).ravel()
    preds = (proba >= 0.5).astype(int)
    print(f"lstm validation-auc:{roc_auc_score(y_val, proba):.5f}")
    print(f"lstm validation-f1:{f1_score(y_val, preds):.5f}")

    eval_report = {"metrics": {
        "auc": {"value": float(roc_auc_score(y_val, proba))},
        "f1": {"value": float(f1_score(y_val, preds))},
    }}
    with open(os.path.join(args.model_dir, "evaluation.json"), "w") as f:
        json.dump(eval_report, f)
    os.makedirs(args.model_dir, exist_ok=True)
    model.save(os.path.join(args.model_dir, "lstm_model.keras"))
    print("model saved")

if __name__ == "__main__":
    main()