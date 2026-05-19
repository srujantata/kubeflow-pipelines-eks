"""
Kubeflow Pipelines v2 pipeline for training and evaluating an Iris classifier.

Components:
  load_data, preprocess, train_model, evaluate_model, deploy_model

The pipeline conditionally deploys the model when accuracy exceeds a threshold.
"""

from typing import NamedTuple

from kfp import dsl, compiler
from kfp.dsl import Output, Input, Dataset, Model, Metrics, ClassificationMetrics


# ---------------------------------------------------------------------------
# Component: load_data
# ---------------------------------------------------------------------------
@dsl.component(
    base_image="python:3.9",
    packages_to_install=["scikit-learn", "pandas", "numpy"],
)
def load_data(output_dataset: Output[Dataset]) -> None:
    """Load the Iris dataset and write it to a CSV artifact."""
    import pandas as pd
    from sklearn.datasets import load_iris

    iris = load_iris(as_frame=True)
    df = iris.frame
    df.to_csv(output_dataset.path, index=False)


# ---------------------------------------------------------------------------
# Component: preprocess
# ---------------------------------------------------------------------------
@dsl.component(
    base_image="python:3.9",
    packages_to_install=["scikit-learn", "pandas", "numpy", "joblib"],
)
def preprocess(
    input_dataset: Input[Dataset],
    train_dataset: Output[Dataset],
    test_dataset: Output[Dataset],
    scaler_artifact: Output[Model],
) -> None:
    """Scale features and split into train/test sets."""
    import pandas as pd
    import numpy as np
    import joblib
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(input_dataset.path)
    target_col = "target"
    X = df.drop(columns=[target_col]).values
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, scaler_artifact.path)

    pd.DataFrame(
        np.column_stack([X_train_scaled, y_train]),
        columns=[f"f{i}" for i in range(X_train_scaled.shape[1])] + ["target"],
    ).to_csv(train_dataset.path, index=False)

    pd.DataFrame(
        np.column_stack([X_test_scaled, y_test]),
        columns=[f"f{i}" for i in range(X_test_scaled.shape[1])] + ["target"],
    ).to_csv(test_dataset.path, index=False)


# ---------------------------------------------------------------------------
# Component: train_model
# ---------------------------------------------------------------------------
@dsl.component(
    base_image="python:3.9",
    packages_to_install=["scikit-learn", "pandas", "numpy", "joblib"],
)
def train_model(
    train_dataset: Input[Dataset],
    trained_model: Output[Model],
) -> None:
    """Train a LogisticRegression classifier and persist it."""
    import pandas as pd
    import joblib
    from sklearn.linear_model import LogisticRegression

    df = pd.read_csv(train_dataset.path)
    X = df.drop(columns=["target"]).values
    y = df["target"].values.astype(int)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)

    joblib.dump(clf, trained_model.path)


# ---------------------------------------------------------------------------
# Component: evaluate_model
# ---------------------------------------------------------------------------
@dsl.component(
    base_image="python:3.9",
    packages_to_install=["scikit-learn", "pandas", "numpy", "joblib"],
)
def evaluate_model(
    test_dataset: Input[Dataset],
    trained_model: Input[Model],
    metrics: Output[ClassificationMetrics],
) -> NamedTuple("EvalOutputs", [("accuracy", float)]):
    """Evaluate the trained model and return accuracy as a named primitive output."""
    import pandas as pd
    import joblib
    from sklearn.metrics import accuracy_score
    from collections import namedtuple

    df = pd.read_csv(test_dataset.path)
    X = df.drop(columns=["target"]).values
    y = df["target"].values.astype(int)

    clf = joblib.load(trained_model.path)
    preds = clf.predict(X)

    acc_val = float(accuracy_score(y, preds))
    metrics.log_metric("accuracy", acc_val)

    EvalOutputs = namedtuple("EvalOutputs", ["accuracy"])
    return EvalOutputs(accuracy=acc_val)


# ---------------------------------------------------------------------------
# Component: deploy_model
# ---------------------------------------------------------------------------
@dsl.component(
    base_image="python:3.9",
    packages_to_install=["joblib"],
)
def deploy_model(
    trained_model: Input[Model],
    deploy_uri: Output[Model],
) -> None:
    """Simulate model deployment by writing a URI artifact."""
    import os, shutil

    dest = deploy_model.path if hasattr(deploy_uri, "path") else "/tmp/deployed_model"
    shutil.copy(trained_model.path, deploy_uri.path)
    print(f"Model deployed to: {deploy_uri.path}")


# ---------------------------------------------------------------------------
# Pipeline definition
# ---------------------------------------------------------------------------
@dsl.pipeline(name="iris-training-pipeline")
def iris_training_pipeline(accuracy_threshold: float = 0.85) -> None:
    """End-to-end Iris training pipeline with conditional deployment."""

    load_task = load_data()

    preprocess_task = preprocess(input_dataset=load_task.outputs["output_dataset"])

    train_task = train_model(train_dataset=preprocess_task.outputs["train_dataset"])

    evaluate_task = evaluate_model(
        test_dataset=preprocess_task.outputs["test_dataset"],
        trained_model=train_task.outputs["trained_model"],
    )

    with dsl.If(evaluate_task.outputs["accuracy"] > accuracy_threshold, name="deploy-condition"):
        deploy_model(trained_model=train_task.outputs["trained_model"])


# ---------------------------------------------------------------------------
# Compile when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    compiler.Compiler().compile(iris_training_pipeline, "iris_pipeline.yaml")
    print("Pipeline compiled to iris_pipeline.yaml")
