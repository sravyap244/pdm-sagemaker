import sagemaker
from sagemaker.tensorflow import TensorFlowModel

ROLE = "arn:aws:iam::759775734379:role/pdm-sagemaker-role"
ARTIFACT = "s3://pdm-sagemaker-sravya/models/lstm-serving/model.tar.gz"

model = TensorFlowModel(
    model_data=ARTIFACT,
    role=ROLE,
    framework_version="2.16",
)

predictor = model.deploy(
    initial_instance_count=1,
    instance_type="ml.m5.large",
    endpoint_name="pdm-lstm-endpoint",
)
print("endpoint deployed:", predictor.endpoint_name)