import argparse
import os
import pandas as pd
import xgboost as xgb
import joblib
from sklearn.metrics import f1_score

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--max-depth", type=int, default=6)
    p.add_argument("--eta", type=float, default=0.3)
    p.add_argument("--scale-pos-weight", type=float, default=5.7)
    p.add_argument("--num-round", type=int, default=100)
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

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "max_depth": args.max_depth,
        "eta": args.eta,
        "scale_pos_weight": args.scale_pos_weight,
    }

    model = xgb.train(
        params, dtrain,
        num_boost_round=args.num_round,
        evals=[(dval, "validation")],
        early_stopping_rounds=10,
    )

    proba = model.predict(dval)
    preds = (proba >= 0.5).astype(int)
    print(f"xgb validation-f1:{f1_score(y_val, preds):.5f}")

    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(args.model_dir, "model.joblib"))
    print("model saved")

if __name__ == "__main__":
    main()