"""Optional AWS step: online-only feature group -> PutRecord x50 -> GetRecord -> DeleteFeatureGroup."""
import argparse
import sys
import time

import pandas as pd

from aws_ml_course.labkit import aws_client, aws_guard, read_json, resource_prefix, tags_list


def wait_status(sm, name, target):
    while True:
        try:
            status = sm.describe_feature_group(FeatureGroupName=name)["FeatureGroupStatus"]
        except sm.exceptions.ResourceNotFound:
            return "Deleted"
        if status in target:
            return status
        print(f"  {name}: {status}...")
        time.sleep(10)


def delete(sm, name):
    try:
        sm.delete_feature_group(FeatureGroupName=name)
    except sm.exceptions.ResourceNotFound:
        print(f"{name} does not exist")
        return
    print(f"deleting {name}: {wait_status(sm, name, {'Deleted'})}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete-only", action="store_true")
    a = ap.parse_args()
    name = f"{resource_prefix()}-d1l06-customers"
    if a.delete_only:
        delete(aws_client("sagemaker", f"Delete feature group {name}", [name], destructive=True), name)
        return
    spec = read_json("output/feature_definitions.json")
    sm = aws_client("sagemaker", "Create an online feature group", [name])
    sm.create_feature_group(FeatureGroupName=name, RecordIdentifierFeatureName=spec["RecordIdentifierFeatureName"],
                            EventTimeFeatureName=spec["EventTimeFeatureName"],
                            FeatureDefinitions=spec["FeatureDefinitions"], OnlineStoreConfig={"EnableOnlineStore": True},
                            Tags=tags_list({"Lab": "D1-L06-LAB"}))
    print("status:", wait_status(sm, name, {"Created", "CreateFailed"}))
    runtime = aws_client("sagemaker-featurestore-runtime", "Put/Get records", [name])
    sample = pd.read_csv("output/feature_sample.csv")
    for rec in sample.to_dict("records"):
        runtime.put_record(FeatureGroupName=name, Record=[{"FeatureName": k, "ValueAsString": str(v)}
                                                           for k, v in rec.items() if pd.notna(v)])
    got = runtime.get_record(FeatureGroupName=name, RecordIdentifierValueAsString=str(sample.customer_id.iloc[0]))
    print("GetRecord:", {f["FeatureName"]: f["ValueAsString"] for f in got["Record"]})
    delete(sm, name)


if __name__ == "__main__":
    sys.exit(aws_guard(main))
