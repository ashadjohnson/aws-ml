"""Step 5 - a SageMaker automatic model tuning (CreateHyperParameterTuningJob) config for the same space."""
import json

from aws_ml_course.labkit import heading, out, read_json, write_json

best = max(read_json("output/search_compare.json"), key=lambda r: r["best_auc"])
config = {
    "HyperParameterTuningJobName": "mla-churn-hpo",
    "HyperParameterTuningJobConfig": {
        "Strategy": "Bayesian",
        "HyperParameterTuningJobObjective": {"Type": "Maximize", "MetricName": "validation:auc"},
        "ResourceLimits": {"MaxNumberOfTrainingJobs": 30, "MaxParallelTrainingJobs": 3},
        "ParameterRanges": {
            "ContinuousParameterRanges": [{"Name": "learning-rate", "MinValue": "0.005", "MaxValue": "0.5",
                                           "ScalingType": "Logarithmic"}],
            "IntegerParameterRanges": [{"Name": "max-depth", "MinValue": "2", "MaxValue": "8", "ScalingType": "Linear"},
                                       {"Name": "max-iter", "MinValue": "100", "MaxValue": "500", "ScalingType": "Auto"}],
            "CategoricalParameterRanges": []},
        "TrainingJobEarlyStoppingType": "Auto",
    },
    "TrainingJobDefinition": {
        "AlgorithmSpecification": {"TrainingImage": "<sklearn-image-uri>", "TrainingInputMode": "File",
                                   "MetricDefinitions": [{"Name": "validation:auc", "Regex": "validation:auc=([0-9.]+)"}]},
        "StaticHyperParameters": {"sagemaker_program": "train.py", "sagemaker_submit_directory": "s3://<bucket>/code/sourcedir.tar.gz"},
        "RoleArn": "arn:aws:iam::<account>:role/<sagemaker-execution-role>",
        "InputDataConfig": [{"ChannelName": c, "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix",
                             "S3Uri": f"s3://<bucket>/data/{c}/"}}} for c in ("train", "validation")],
        "OutputDataConfig": {"S3OutputPath": "s3://<bucket>/hpo/"},
        "ResourceConfig": {"InstanceType": "ml.m5.large", "InstanceCount": 1, "VolumeSizeInGB": 10},
        "StoppingCondition": {"MaxRuntimeInSeconds": 900, "MaxWaitTimeInSeconds": 1800},
        "EnableManagedSpotTraining": True,
    },
    "WarmStartConfig_note": "Add WarmStartConfig (IDENTICAL_DATA_AND_ALGORITHM or TRANSFER_LEARNING) to reuse earlier tuning jobs",
    "local_best_for_reference": best,
}
write_json(out("tuning_config.json"), config)
heading("AMT configuration (output/tuning_config.json)")
print(json.dumps(config["HyperParameterTuningJobConfig"], indent=2))
print("\nThe objective metric name must match a MetricDefinitions regex emitted by the training script (D2-L04-LAB).")
