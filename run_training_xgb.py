import sagemaker
from sagemaker.xgboost.estimator import XGBoost
from sagemaker.inputs import TrainingInput

ROLE = "arn:aws:iam::759775734379:role/pdm-sagemaker-role"
BUCKET = "pdm-sagemaker-sravya"

estimator = XGBoost(
    entry_point="src/training/train_xgb.py",
    framework_version="1.7-1",
    instance_type="ml.m5.large",
    instance_count=1,
    role=ROLE,
    base_job_name="pdm-xgb",
    output_path=f"s3://{BUCKET}/models/",
    hyperparameters={
        "max-depth": 6,
        "eta": 0.3,
        "scale-pos-weight": 5.7,
        "num-round": 200,
    },
)

estimator.fit({
    "train": TrainingInput(f"s3://{BUCKET}/processed/train.csv", content_type="text/csv"),
    "val": TrainingInput(f"s3://{BUCKET}/processed/val.csv", content_type="text/csv"),
})