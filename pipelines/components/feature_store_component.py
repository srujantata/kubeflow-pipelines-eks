"""
KFP v2 component that fetches features from an S3/MinIO feature store.

Changes from original:
- Import Output/Dataset from kfp.dsl, not from typing or kubeflow.pipelines.api
- Use @dsl.component decorator (kfp v2 style) instead of bare @component
- packages listed in packages_to_install, not as packages= kwarg
- Removed kubernetes and kubeflow.pipelines.api imports (not needed / v2 incompatible)
"""

from kfp import dsl
from kfp.dsl import Output, Dataset


@dsl.component(
    base_image="python:3.9",
    packages_to_install=["boto3", "pandas"],
)
def fetch_features(
    s3_bucket: str,
    s3_key: str,
    feature_group: str,
    output_features: Output[Dataset],
    aws_access_key: str = "",
    aws_secret_key: str = "",
    endpoint_url: str = "",
) -> None:
    """Download a CSV from S3/MinIO and filter to the requested feature group."""
    import boto3
    import pandas as pd

    session_kwargs: dict = {}
    if aws_access_key:
        session_kwargs["aws_access_key_id"] = aws_access_key
    if aws_secret_key:
        session_kwargs["aws_secret_access_key"] = aws_secret_key

    session = boto3.Session(**session_kwargs)

    client_kwargs: dict = {}
    if endpoint_url:
        client_kwargs["endpoint_url"] = endpoint_url

    s3_client = session.client("s3", **client_kwargs)

    # Download CSV from S3
    response = s3_client.get_object(Bucket=s3_bucket, Key=s3_key)
    df = pd.read_csv(response["Body"])

    # Filter to requested feature_group columns
    if feature_group in df.columns:
        df_filtered = df[[feature_group]]
    else:
        raise ValueError(
            f"Feature group '{feature_group}' not found in the dataset. "
            f"Available columns: {list(df.columns)}"
        )

    # Save to output_features path
    df_filtered.to_csv(output_features.path, index=False)
