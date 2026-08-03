import tarfile
import os
import shutil

MODEL_DIR = "/opt/ml/processing/model"
OUT_DIR = "/opt/ml/processing/evaluation"

def main():
    tar_path = os.path.join(MODEL_DIR, "model.tar.gz")
    with tarfile.open(tar_path) as t:
        t.extractall(MODEL_DIR)

    eval_path = None
    for root, _, files in os.walk(MODEL_DIR):
        if "evaluation.json" in files:
            eval_path = os.path.join(root, "evaluation.json")

    os.makedirs(OUT_DIR, exist_ok=True)
    shutil.copy(eval_path, os.path.join(OUT_DIR, "evaluation.json"))
    with open(eval_path) as f:
        print("evaluation:", f.read())

if __name__ == "__main__":
    main()