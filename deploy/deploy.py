"""
Vertex AI deployment pipeline for OutfitTransformer.

Steps (run all by default, or select with --steps):
    upload-model  — Download from HuggingFace, upload artifacts to GCS
    build-image   — Build & push Docker image to Artifact Registry
    register      — Register model in Vertex AI Model Registry
    deploy        — Create endpoint and deploy model
    monitor       — Create Cloud Monitoring alert policies

Usage:
    python deploy/deploy.py --project-id=my-project --region=us-central1 --bucket=my-model-bucket
    python deploy/deploy.py --project-id=my-project --steps upload-model build-image

Notes:
- Ensure gcloud CLI is installed and authenticated.
Future updates:
Weights only (e.g. retrained the model) — re-run:
  1. upload-model — uploads new weights to GCS
  2. register — creates a new model version pointing to the new weights
  3. deploy — deploys the new version to the endpoint

Model definition (code in serving/) — re-run:
  1. build-image — rebuilds the Docker container with your updated serving code
  2. register — creates a new model version with the new image
  3. deploy — deploys it

Both — re-run all four steps.

"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

ALL_STEPS = ["upload-model", "build-image", "register", "deploy", "monitor"]

REPO_NAME = "outfit-serving"
IMAGE_NAME = "outfit-serving"
IMAGE_TAG = "latest"
MODEL_DISPLAY_NAME = "outfit-transformer"
ENDPOINT_DISPLAY_NAME = "outfit-transformer-endpoint"
HUGGINGFACE_REPO = "mohowu/outfit-recommendation"
GCS_MODEL_PREFIX = "models/outfit-transformer"
MACHINE_TYPE = "n1-standard-4"


def upload_model(project_id: str, region: str, bucket: str) -> str:
    """Download model from HuggingFace and upload artifacts to GCS."""
    from google.cloud import storage
    from transformers import AutoModel

    logger.info("Downloading model from HuggingFace...")
    model = AutoModel.from_pretrained(HUGGINGFACE_REPO, trust_remote_code=True)

    # Save locally with code
    local_dir = Path("/tmp/outfit_model_upload")
    local_dir.mkdir(parents=True, exist_ok=True)

    # Resolve path to outfit_transformer.py
    # The module is loaded by AutoModel under a namespaced key in sys.modules
    import sys

    outfit_mod = None
    for name, mod in sys.modules.items():
        if name.endswith("outfit_transformer") and hasattr(mod, "__file__"):
            outfit_mod = mod
            break
    if outfit_mod is None or outfit_mod.__file__ is None:
        raise ImportError(
            "outfit_transformer module not found in sys.modules after loading model"
        )

    code_path = Path(outfit_mod.__file__).resolve()
    model.save_with_code(str(local_dir), code_path=str(code_path))
    logger.info(f"Model saved to {local_dir}")

    # Upload to GCS
    client = storage.Client(project=project_id)
    gcs_bucket = client.bucket(bucket)
    artifact_uri = f"gs://{bucket}/{GCS_MODEL_PREFIX}"

    for local_file in local_dir.iterdir():
        if local_file.is_file():
            blob_name = f"{GCS_MODEL_PREFIX}/{local_file.name}"
            blob = gcs_bucket.blob(blob_name)
            blob.upload_from_filename(str(local_file))
            logger.info(f"Uploaded {local_file.name} -> {blob_name}")

    logger.info(f"Model artifacts uploaded to {artifact_uri}")
    return artifact_uri


def build_image(project_id: str, region: str) -> str:
    """Build and push Docker image to Artifact Registry."""
    repo_path = f"{region}-docker.pkg.dev/{project_id}/{REPO_NAME}"
    image_uri = f"{repo_path}/{IMAGE_NAME}:{IMAGE_TAG}"

    # Create Artifact Registry repository (idempotent)
    logger.info("Ensuring Artifact Registry repository exists...")
    subprocess.run(
        [
            "gcloud",
            "artifacts",
            "repositories",
            "create",
            REPO_NAME,
            f"--project={project_id}",
            f"--location={region}",
            "--repository-format=docker",
            "--quiet",
        ],
        check=False,  # Ignore error if already exists
    )

    # Configure docker auth
    subprocess.run(
        [
            "gcloud",
            "auth",
            "configure-docker",
            f"{region}-docker.pkg.dev",
            "--quiet",
        ],
        check=True,
    )

    # Build image
    serving_dir = Path(__file__).resolve().parent.parent / "serving"
    logger.info(f"Building Docker image from {serving_dir}...")
    subprocess.run(
        [
            "docker",
            "build",
            "--platform",
            "linux/amd64",
            "-t",
            image_uri,
            str(serving_dir),
        ],
        check=True,
    )

    # Push image
    logger.info(f"Pushing image to {image_uri}...")
    subprocess.run(["docker", "push", image_uri], check=True)

    logger.info(f"Image pushed: {image_uri}")
    return image_uri


def register(
    project_id: str,
    region: str,
    bucket: str,
    artifact_uri: str,
    image_uri: str,
    description: str = "latest",
):
    """Register model in Vertex AI Model Registry."""
    from google.cloud import aiplatform

    aiplatform.init(project=project_id, location=region)

    logger.info("Uploading model to Vertex AI Model Registry...")
    vertex_model = aiplatform.Model.upload(
        display_name=MODEL_DISPLAY_NAME,
        description=description,
        artifact_uri=artifact_uri,
        serving_container_image_uri=image_uri,
        serving_container_predict_route="/predict",
        serving_container_health_route="/health",
        serving_container_ports=[8080],
    )

    logger.info(f"Model registered: {vertex_model.resource_name}")  # type: ignore
    return vertex_model


def deploy(project_id: str, region: str, vertex_model=None):
    """Create endpoint and deploy model."""
    from google.cloud import aiplatform

    aiplatform.init(project=project_id, location=region)

    if vertex_model is None:
        # Find the most recently uploaded model
        models = aiplatform.Model.list(
            filter=f'display_name="{MODEL_DISPLAY_NAME}"',
            order_by="create_time desc",
        )
        if not models:
            logger.error("No registered model found. Run 'register' step first.")
            sys.exit(1)
        vertex_model = models[0]
        logger.info(f"Using model: {vertex_model.resource_name}")

    logger.info("Creating endpoint...")
    endpoint = aiplatform.Endpoint.create(display_name=ENDPOINT_DISPLAY_NAME)

    logger.info(f"Deploying model to endpoint (machine_type={MACHINE_TYPE})...")
    vertex_model.deploy(
        endpoint=endpoint,
        machine_type=MACHINE_TYPE,
        min_replica_count=1,
        max_replica_count=3,
    )

    logger.info(f"Model deployed to endpoint: {endpoint.resource_name}")
    return endpoint


def monitor(project_id: str):
    """Create Cloud Monitoring alert policies for the endpoint."""
    from google.cloud import monitoring_v3
    from google.protobuf import duration_pb2

    client = monitoring_v3.AlertPolicyServiceClient()
    project_name = f"projects/{project_id}"

    # Alert 1: p95 latency > 5s
    latency_policy = monitoring_v3.AlertPolicy(
        display_name="OutfitTransformer - High Prediction Latency (p95 > 5s)",
        conditions=[
            monitoring_v3.AlertPolicy.Condition(
                display_name="p95 latency > 5s",
                condition_threshold=monitoring_v3.AlertPolicy.Condition.MetricThreshold(
                    filter=(
                        'resource.type = "aiplatform.googleapis.com/Endpoint" '
                        'AND metric.type = "aiplatform.googleapis.com/prediction/online/prediction_latencies"'
                    ),
                    aggregations=[
                        monitoring_v3.Aggregation(
                            alignment_period=duration_pb2.Duration(seconds=300),
                            per_series_aligner=monitoring_v3.Aggregation.Aligner.ALIGN_PERCENTILE_95,
                        )
                    ],
                    comparison=monitoring_v3.ComparisonType.COMPARISON_GT,
                    threshold_value=5000,  # 5s in ms
                    duration=duration_pb2.Duration(seconds=300),
                ),
            )
        ],
        combiner=monitoring_v3.AlertPolicy.ConditionCombinerType.AND,
    )

    # Alert 2: error rate > 5%
    error_policy = monitoring_v3.AlertPolicy(
        display_name="OutfitTransformer - High Error Rate (> 5%)",
        conditions=[
            monitoring_v3.AlertPolicy.Condition(
                display_name="Error rate > 5%",
                condition_threshold=monitoring_v3.AlertPolicy.Condition.MetricThreshold(
                    filter=(
                        'resource.type = "aiplatform.googleapis.com/Endpoint" '
                        'AND metric.type = "aiplatform.googleapis.com/prediction/online/error_count"'
                    ),
                    aggregations=[
                        monitoring_v3.Aggregation(
                            alignment_period=duration_pb2.Duration(seconds=300),
                            per_series_aligner=monitoring_v3.Aggregation.Aligner.ALIGN_RATE,
                        )
                    ],
                    comparison=monitoring_v3.ComparisonType.COMPARISON_GT,
                    threshold_value=0.05,
                    duration=duration_pb2.Duration(seconds=300),
                ),
            )
        ],
        combiner=monitoring_v3.AlertPolicy.ConditionCombinerType.AND,
    )

    for policy in [latency_policy, error_policy]:
        created = client.create_alert_policy(name=project_name, alert_policy=policy)
        logger.info(f"Alert policy created: {created.display_name}")


def main():
    parser = argparse.ArgumentParser(
        description="Deploy OutfitTransformer to Vertex AI"
    )
    parser.add_argument(
        "--project-id", default="gen-lang-client-0552444717", help="GCP project ID"
    )
    parser.add_argument("--region", default="europe-west2", help="GCP region")
    parser.add_argument(
        "--bucket", default="gs-wardrobe", help="GCS bucket for model artifacts"
    )
    parser.add_argument(
        "--description",
        default="latest",
        help="Description for the registered model (default: 'latest')",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=ALL_STEPS + ["all"],
        default=["all"],
        help="Steps to run (default: all)",
    )
    args = parser.parse_args()

    steps = set(ALL_STEPS) if "all" in args.steps else set(args.steps)

    # Validate bucket is provided when needed
    if steps & {"upload-model", "register"} and not args.bucket:
        parser.error("--bucket is required for upload-model and register steps")

    artifact_uri = f"gs://{args.bucket}/{GCS_MODEL_PREFIX}" if args.bucket else None
    image_uri = (
        f"{args.region}-docker.pkg.dev/{args.project_id}/{REPO_NAME}"
        f"/{IMAGE_NAME}:{IMAGE_TAG}"
    )
    vertex_model = None

    if "upload-model" in steps:
        artifact_uri = upload_model(args.project_id, args.region, args.bucket)

    if "build-image" in steps:
        image_uri = build_image(args.project_id, args.region)

    if "register" in steps:
        vertex_model = register(
            args.project_id,
            args.region,
            args.bucket,
            artifact_uri,  # type: ignore
            image_uri,
            args.description,
        )

    if "deploy" in steps:
        deploy(args.project_id, args.region, vertex_model)

    if "monitor" in steps:
        monitor(args.project_id)

    logger.info("Done!")


if __name__ == "__main__":
    main()
