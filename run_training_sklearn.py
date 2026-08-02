from sagemaker.sklearn.estimator import SKLearn
from sagemaker.inputs import TrainingInput
import sys

ROLE = "arn:aws:iam::759775734379:role/pdm-sagemaker-role"
BUCKET = "pdm-sagemaker-sravya"

model_type = sys.argv[1]  # "logreg" or "rf"

estimator = SKLearn(
    entry_point="src/training/train_sklearn.py",
    framework_version="1.2-1",
    instance_type="ml.m5.large",
    role=ROLE,
    base_job_name=f"pdm-{model_type}",
    output_path=f"s3://{BUCKET}/models/",
    hyperparameters={"model-type": model_type},
)

estimator.fit({
    "train": TrainingInput(f"s3://{BUCKET}/processed/train.csv", content_type="text/csv"),
    "val": TrainingInput(f"s3://{BUCKET}/processed/val.csv", content_type="text/csv"),
})