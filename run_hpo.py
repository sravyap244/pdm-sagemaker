from sagemaker.tensorflow import TensorFlow
from sagemaker.tuner import HyperparameterTuner, IntegerParameter, ContinuousParameter
from sagemaker.inputs import TrainingInput

ROLE = "arn:aws:iam::759775734379:role/pdm-sagemaker-role"
BUCKET = "pdm-sagemaker-sravya"

estimator = TensorFlow(
    entry_point="src/training/train_lstm.py",
    framework_version="2.16",
    py_version="py310",
    instance_type="ml.m5.xlarge",
    instance_count=1,
    role=ROLE,
    base_job_name="pdm-lstm-hpo",
    output_path=f"s3://{BUCKET}/models/",
    hyperparameters={"epochs": 15},
)

tuner = HyperparameterTuner(
    estimator,
    objective_metric_name="val_f1",
    objective_type="Maximize",
    metric_definitions=[
        {"Name": "val_f1", "Regex": "lstm validation-f1:([0-9\\.]+)"}
    ],
    hyperparameter_ranges={
        "lstm-units": IntegerParameter(32, 128),
        "dropout": ContinuousParameter(0.1, 0.5),
        "learning-rate": ContinuousParameter(0.0001, 0.01, scaling_type="Logarithmic"),
    },
    max_jobs=12,
    max_parallel_jobs=3,
    strategy="Bayesian",
)

tuner.fit({"train": TrainingInput(f"s3://{BUCKET}/raw/", content_type=None)})