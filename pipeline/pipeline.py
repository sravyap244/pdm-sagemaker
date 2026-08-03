import sagemaker
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import TrainingStep, ProcessingStep
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.parameters import ParameterFloat
from sagemaker.tensorflow import TensorFlow
from sagemaker.processing import FrameworkProcessor, ProcessingInput, ProcessingOutput
from sagemaker.inputs import TrainingInput
from sagemaker.tensorflow.processing import TensorFlowProcessor
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.processing import ScriptProcessor
from sagemaker import image_uris
from sagemaker.processing import ScriptProcessor
from sagemaker import image_uris


ROLE = "arn:aws:iam::759775734379:role/pdm-sagemaker-role"
BUCKET = "pdm-sagemaker-sravya"
GROUP = "pdm-lstm-models"

sess = sagemaker.Session()
f1_threshold = ParameterFloat(name="F1Threshold", default_value=0.90)

# ---- Step 1: Train tuned LSTM ----
estimator = TensorFlow(
    entry_point="train_lstm.py",
    source_dir="src/training",
    framework_version="2.16",
    py_version="py310",
    instance_type="ml.m5.xlarge",
    instance_count=1,
    role=ROLE,
    output_path=f"s3://{BUCKET}/models/",
    hyperparameters={
        "epochs": 15,
        "lstm-units": 108,
        "dropout": 0.449,
        "learning-rate": 0.000998,
    },
)
step_train = TrainingStep(
    name="TrainChampionLSTM",
    estimator=estimator,
    inputs={"train": TrainingInput(f"s3://{BUCKET}/raw/")},
)

# ---- Step 2: Evaluate ----


tf_image = image_uris.retrieve(
    framework="tensorflow",
    region="ap-south-1",
    version="2.16",
    py_version="py310",
    image_scope="training",
    instance_type="ml.m5.xlarge",
)

from sagemaker.sklearn.processing import SKLearnProcessor

eval_processor = SKLearnProcessor(
    framework_version="1.2-1",
    role=ROLE,
    instance_type="ml.m5.xlarge",
    instance_count=1,
    base_job_name="pdm-eval",
)

eval_report = PropertyFile(
    name="EvalReport", output_name="evaluation", path="evaluation.json"
)
step_eval = ProcessingStep(
    name="EvaluateLSTM",
    processor=eval_processor,
    code="src/evaluation/extract_eval.py",
    inputs=[
        ProcessingInput(
            source=step_train.properties.ModelArtifacts.S3ModelArtifacts,
            destination="/opt/ml/processing/model",
        ),
    ],
    outputs=[
        ProcessingOutput(
            output_name="evaluation",
            source="/opt/ml/processing/evaluation",
            destination=f"s3://{BUCKET}/evaluation/",
        )
    ],
    property_files=[eval_report],
)

# ---- Step 3: Register (only if gate passes) ----
step_register = RegisterModel(
    name="RegisterChampion",
    estimator=estimator,
    model_data=step_train.properties.ModelArtifacts.S3ModelArtifacts,
    content_types=["application/json"],
    response_types=["application/json"],
    inference_instances=["ml.m5.large"],
    transform_instances=["ml.m5.large"],
    model_package_group_name=GROUP,
    approval_status="PendingManualApproval",
)

# ---- Step 4: Quality gate ----
cond = ConditionGreaterThanOrEqualTo(
    left=JsonGet(step_name=step_eval.name, property_file=eval_report,
                 json_path="metrics.f1.value"),
    right=f1_threshold,
)
step_gate = ConditionStep(
    name="F1QualityGate",
    conditions=[cond],
    if_steps=[step_register],
    else_steps=[],
)

pipeline = Pipeline(
    name="pdm-champion-pipeline",
    parameters=[f1_threshold],
    steps=[step_train, step_eval, step_gate],
)

if __name__ == "__main__":
    pipeline.upsert(role_arn=ROLE)
    execution = pipeline.start()
    print("pipeline started:", execution.arn)