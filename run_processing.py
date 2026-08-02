import sagemaker
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.processing import ProcessingInput, ProcessingOutput

ROLE = "arn:aws:iam::759775734379:role/pdm-sagemaker-role"
BUCKET = "pdm-sagemaker-sravya"

session = sagemaker.Session()

processor = SKLearnProcessor(
    framework_version="1.2-1",
    role=ROLE,
    instance_type="ml.t3.medium",
    instance_count=1,
    base_job_name="pdm-preprocess",
)

processor.run(
    code="src/processing/preprocess.py",
    inputs=[
        ProcessingInput(
            source=f"s3://{BUCKET}/raw/",
            destination="/opt/ml/processing/input",
        )
    ],
    outputs=[
        ProcessingOutput(
            source="/opt/ml/processing/output",
            destination=f"s3://{BUCKET}/processed/",
        )
    ],
    arguments=[
        "--input-dir", "/opt/ml/processing/input",
        "--output-dir", "/opt/ml/processing/output",
    ],
)