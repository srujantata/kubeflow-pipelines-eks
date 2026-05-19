import os
import argparse
from time import sleep
from kfp import Client
from kfp_tekton import TektonClient
from kfp_v2 import Compiler

# Define default values for environment variables if not provided
DEFAULT_KFP_ENDPOINT = "http://localhost:3000"
DEFAULT_EXPERIMENT_NAME = "iris-training"

def compile_pipeline(pipeline_file, output_yaml):
    """Compiles the pipeline Python script to a YAML file."""
    Compiler().compile(pipeline_file, output_yaml)

def get_experiment(kfp_client, experiment_name=DEFAULT_EXPERIMENT_NAME):
    """Retrieves an existing experiment or creates a new one."""
    experiments = kfp_client.list_experiments()
    for exp in experiments:
        if exp.name == experiment_name:
            return exp
    return kfp_client.create_experiment(experiment_name)

def submit_pipeline_run(kfp_client, experiment, pipeline_yaml, run_name=None):
    """Submits a pipeline run with the given parameters."""
    if not run_name:
        run_name = os.getenv("RUN_NAME", "iris-training-run")
    
    params = {
        "param1": os.getenv("PARAM1", "default_param1"),
        "param2": os.getenv("PARAM2", "default_param2"),
    }
    
    run = kfp_client.create_run_from_pipeline_package(
        pipeline_file=pipeline_yaml,
        experiment_id=experiment.id,
        job_name=run_name,
        arguments=params
    )
    return run

def poll_run_status(kfp_client, run):
    """Polls the status of a pipeline run every 30 seconds."""
    while True:
        run_details = kfp_client.get_run(run.run_id)
        print(f"Run ID: {run_details.run_id}, Status: {run_details.status}")
        if run_details.status in ['SUCCEEDED', 'FAILED']:
            break
        sleep(30)

def main():
    parser = argparse.ArgumentParser(description="Submit a Kubeflow Pipelines run.")
    parser.add_argument("--endpoint", default=DEFAULT_KFP_ENDPOINT, help="Kubeflow Pipelines API endpoint")
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT_NAME, help="Experiment name")
    parser.add_argument("--run-name", help="Run name")

    args = parser.parse_args()

    pipeline_file = "iris_pipeline.py"
    output_yaml = "iris_pipeline.yaml"

    # Compile the pipeline
    compile_pipeline(pipeline_file, output_yaml)

    # Initialize the KFP client
    kfp_client = Client(host=args.endpoint)

    # Get or create the experiment
    experiment = get_experiment(kfp_client, args.experiment)

    # Submit the pipeline run
    run = submit_pipeline_run(kfp_client, experiment, output_yaml, args.run_name)

    # Poll for run status
    poll_run_status(kfp_client, run)

if __name__ == "__main__":
    main()
