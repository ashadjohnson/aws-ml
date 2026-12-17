"""Optional AWS step (billable): deploy the fraud model to a real-time endpoint with data capture and auto scaling,
smoke-test it, confirm data capture landed in S3, then tear it down (pass --keep to leave it running).

Training happens in the SageMaker scikit-learn 1.2 container with P2's best hyperparameters ("train where you
serve"): a model pickled by your local scikit-learn cannot be loaded by that container.
Needs: uv sync --extra sagemaker, MLA_SAGEMAKER_ROLE_ARN, MLA_BUCKET (an S3 bucket you own).
"""
import argparse
import json
import os
import sys
import time

from common import FEATURES, P2, config, test_rows

from aws_ml_course.labkit import aws_guard, out, read_json, require_aws_confirmation, resource_prefix, tags_list, \
    train_sklearn_in_container, write_json

MAX_INSTANCES = 2          # hard cap for the course, whatever autoscaling.json suggests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="leave the endpoint running (about $0.115/hour per instance)")
    ap.add_argument("--allow-pending", action="store_true", help="deploy a model version that is not Approved")
    args = ap.parse_args()
    role = os.environ.get("MLA_SAGEMAKER_ROLE_ARN") or sys.exit("Set MLA_SAGEMAKER_ROLE_ARN first.")
    bucket = os.environ.get("MLA_BUCKET") or sys.exit("Set MLA_BUCKET to an S3 bucket you own.")
    version = json.loads((P2 / "output/registry.json").read_text())["versions"][-1]
    if version["status"] != "Approved" and not args.allow_pending:
        sys.exit(f"Model version {version['version']} is {version['status']}. Approve it (P2 registry) or pass --allow-pending.")
    try:
        import boto3
        from sagemaker.deserializers import JSONDeserializer
        from sagemaker.model_monitor import DataCaptureConfig
        from sagemaker.serializers import CSVSerializer
        from sagemaker.session import Session
    except ImportError:
        sys.exit("Install the SageMaker SDK: uv sync --extra sagemaker")

    name = f"{resource_prefix()}-p3-fraud"
    lifetime = "left running until you run destroy_aws.py" if args.keep else "deleted automatically after the smoke test"
    require_aws_confirmation(
        f"P3: 1 training job (~$0.01) and a real-time endpoint on ml.m5.large (~$0.115/hour, {lifetime})",
        [f"training job {name}-*", f"model, endpoint config and endpoint {name}",
         f"auto scaling target (1..{MAX_INSTANCES} instances)", f"s3://{bucket}/p3/ (training data, model, captured requests)"])
    session = Session(default_bucket=bucket)
    sm, aas, s3 = boto3.client("sagemaker"), boto3.client("application-autoscaling"), boto3.client("s3")
    write_json(out("aws_resources.json"), {"endpoint": name, "bucket": bucket, "prefix": "p3/", "region": session.boto_region_name})

    params = read_json(P2 / "output/best_params.json")["params"]
    est = train_sklearn_in_container(role, bucket, "p3", P2 / "output/data/train.csv",
                                     {"target": "0", "numeric": ",".join(FEATURES), "model": "hgb", "params": json.dumps(params)},
                                     name, session)
    model = est.create_model(entry_point="inference.py", source_dir="src", name=name,
                             env={"FRAUD_THRESHOLD": str(config()["threshold"]), "MODEL_VERSION": str(version["version"]),
                                  "SAGEMAKER_MODEL_SERVER_WORKERS": "2"})
    capture_uri = f"s3://{bucket}/p3/capture"
    predictor = model.deploy(initial_instance_count=1, instance_type="ml.m5.large", endpoint_name=name,
                             serializer=CSVSerializer(), deserializer=JSONDeserializer(), tags=tags_list({"Project-Id": "P3"}),
                             data_capture_config=DataCaptureConfig(enable_capture=True, sampling_percentage=100,
                                                                   destination_s3_uri=capture_uri))
    try:
        scaling = read_json(out("autoscaling.json")) if out("autoscaling.json").exists() else None
        if scaling:
            target = scaling["scalable_target"] | {"ResourceId": f"endpoint/{name}/variant/AllTraffic",
                                                   "MaxCapacity": min(scaling["scalable_target"]["MaxCapacity"], MAX_INSTANCES)}
            aas.register_scalable_target(**target)
            policy = scaling["target_tracking_policy"]
            aas.put_scaling_policy(ServiceNamespace="sagemaker", ResourceId=target["ResourceId"],
                                   ScalableDimension=target["ScalableDimension"], **policy)
            print(f"auto scaling: {target['MinCapacity']}..{target['MaxCapacity']} instances, target "
                  f"{policy['TargetTrackingScalingPolicyConfiguration']['TargetValue']} invocations/instance/minute "
                  "(scheduled actions are left out of the course deployment)")
        rows = test_rows(20)
        result = predictor.predict(rows[FEATURES].to_csv(header=False, index=False),
                                   initial_args={"ContentType": "text/csv", "Accept": "application/json"})
        flagged = sum(p["is_fraud"] for p in result["predictions"])
        print(f"endpoint answered {len(result['predictions'])} rows; {flagged} flagged; labels say {int(rows['is_fraud'].sum())} fraud")
        print("waiting up to 3 minutes for data capture files ...")
        found = []
        for _ in range(18):
            found = s3.list_objects_v2(Bucket=bucket, Prefix="p3/capture/").get("KeyCount", 0)
            if found:
                break
            time.sleep(10)
        print(f"data capture objects in {capture_uri}: {found} (Model Monitor in P5 reads these)")
        write_json(out("aws_smoke_test.json"), {"predictions": result["predictions"], "capture_objects": found})
    finally:
        if not args.keep:
            from destroy_aws import teardown

            teardown(name, sm, aas, delete_data=False)
            print("Endpoint deleted. Training data, model artefact and captured requests remain under "
                  f"s3://{bucket}/p3/ - run destroy_aws.py to remove them.")
        else:
            print(f"Endpoint {name} is running and billing. Remove it with: python src/destroy_aws.py")


if __name__ == "__main__":
    sys.exit(aws_guard(main))
