import boto3
import sagemaker

ROLE = "arn:aws:iam::759775734379:role/pdm-sagemaker-role"
BUCKET = "pdm-sagemaker-sravya"
BEST_JOB = "tensorflow-training-260802-2237-003-0b46ada1"
GROUP = "pdm-lstm-models"

sm = boto3.client("sagemaker")
sess = sagemaker.Session()

# 1. create model package group (once)
try:
    sm.create_model_package_group(
        ModelPackageGroupName=GROUP,
        ModelPackageGroupDescription="PdM champion LSTM models",
    )
    print("group created")
except sm.exceptions.ClientError as e:
    print("group exists, continuing")

# 2. find best job's model artifact
job = sm.describe_training_job(TrainingJobName=BEST_JOB)
artifact = job["ModelArtifacts"]["S3ModelArtifacts"]
image = job["AlgorithmSpecification"]["TrainingImage"]
print("artifact:", artifact)

# 3. register version
resp = sm.create_model_package(
    ModelPackageGroupName=GROUP,
    ModelPackageDescription="Tuned LSTM: F1 0.9212 (units=108, dropout=0.449, lr=0.000998)",
    InferenceSpecification={
        "Containers": [{"Image": image, "ModelDataUrl": artifact}],
        "SupportedContentTypes": ["application/json"],
        "SupportedResponseMIMETypes": ["application/json"],
    },
    ModelApprovalStatus="PendingManualApproval",
)
print("registered:", resp["ModelPackageArn"])