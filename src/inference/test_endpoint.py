import json
import boto3
import numpy as np
import pandas as pd

SEQ_LEN = 30
SENSORS = [f"sensor_{i}" for i in range(1, 22)]

cols = (["unit", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + SENSORS)
df = pd.read_csv("data/train_FD001.txt", sep=r"\s+", header=None, names=cols)

# same normalization as training
mean, std = df[SENSORS].mean(), df[SENSORS].std().replace(0, 1)
df[SENSORS] = (df[SENSORS] - mean) / std

runtime = boto3.client("sagemaker-runtime")

def score(unit, last_cycle=None):
    eng = df[df     eng = eng[eng["cycle"] <= last_cycle]
    window = eng[SENSORS].values[-SEQ_LEN:]          # last 30 cycles
    payload = json.dumps({"instances": [window.tolist()]})
    resp = runtime.invoke_endpoint(
        EndpointName="pdm-lstm-endpoint",
        ContentType="application/json",
        Body=payload,
    )
    prob = json.loads(resp["Body"].read())["predictions"][0][0]
    return prob

# engine 1: healthy mid-life vs final cycles (it dies at its max cycle)
print(f"engine 1 @ cycle 100 (healthy): {score(1, 100):.4f}")
print(f"engine 1 @ final cycles (dying): {score(1):.4f}")
print(f"engine 42 @ cycle 80 (healthy):  {score(42, 80):.4f}")
print(f"engine 42 @ final cycles (dying): {score(42):.4f}")["unit"] == unit].sort_values("cycle")
    if last_cycle:
   