import os
import tarfile
import tensorflow as tf
import boto3

BUCKET = "pdm-sagemaker-sravya"
ARTIFACT_KEY = "models/tensorflow-training-260802-2237-003-0b46ada1/output/model.tar.gz"

s3 = boto3.client("s3")

# 1. download + extract the tuned artifact
os.makedirs("tmp_model", exist_ok=True)
s3.download_file(BUCKET, ARTIFACT_KEY, "tmp_model/model.tar.gz")
with tarfile.open("tmp_model/model.tar.gz") as t:
    t.extractall("tmp_model/extracted")

# 2. load the .keras model
keras_path = None
for root, _, files in os.walk("tmp_model/extracted"):
    for f in files:
        if f.endswith(".keras"):
            keras_path = os.path.join(root, f)
print("found:", keras_path)
model = tf.keras.models.load_model(keras_path)

# 3. export as SavedModel under the TF Serving layout: <version>/
export_dir = "tmp_model/serving/1"
model.export(export_dir)

# 4. tar it up (SavedModel dir at archive root)
out_tar = "tmp_model/model_serving.tar.gz"
with tarfile.open(out_tar, "w:gz") as t:
    t.add("tmp_model/serving/1", arcname="1")

# 5. upload
serving_key = "models/lstm-serving/model.tar.gz"
s3.upload_file(out_tar, BUCKET, serving_key)
print(f"uploaded: s3://{BUCKET}/{serving_key}")