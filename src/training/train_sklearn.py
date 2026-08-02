import argparse
import os
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, f1_score

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-type", choices=["logreg", "rf"], required=True)
    p.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "data/processed"))
    p.add_argument("--val-dir", default=os.environ.get("SM_CHANNEL_VAL", "data/processed"))
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "model"))
    return p.parse_args()

def main():
    args = parse_args()

    train = pd.read_csv(os.path.join(args.train_dir, "train.csv"))
    val = pd.read_csv(os.path.join(args.val_dir, "val.csv"))
    y_train, X_train = train["label"], train.drop(columns=["label"])
    y_val, X_val = val["label"], val.drop(columns=["label"])

    if args.model_type == "logreg":
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ])
    else:
        model = RandomForestClassifier(
            n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42
        )

    model.fit(X_train, y_train)

    proba = model.predict_proba(X_val)[:, 1]
    preds = (proba >= 0.5).astype(int)
    print(f"{args.model_type} validation-auc:{roc_auc_score(y_val, proba):.5f}")
    print(f"{args.model_type} validation-f1:{f1_score(y_val, preds):.5f}")

    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(args.model_dir, f"{args.model_type}.joblib"))
    print("model saved")

if __name__ == "__main__":
    main()