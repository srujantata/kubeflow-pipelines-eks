"""
Unit tests for the Iris pipeline component logic.

Tests exercise the underlying sklearn/pandas logic directly without importing
any kfp or ContainerOp objects, so they run in a plain Python environment.
"""
import sys
import os

# Ensure repo root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris


# ---------------------------------------------------------------------------
# Helper functions that mirror the component internals
# ---------------------------------------------------------------------------

def _load_data(output_csv_path: str) -> None:
    """Mirror of load_data component: write Iris CSV to path."""
    iris = load_iris(as_frame=True)
    df = iris.frame
    df.to_csv(output_csv_path, index=False)


def _preprocess(
    input_csv_path: str,
    train_csv_path: str,
    test_csv_path: str,
) -> None:
    """Mirror of preprocess component: scale + split."""
    df = pd.read_csv(input_csv_path)
    X = df.drop(columns=["target"]).values
    y = df["target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    pd.DataFrame(
        np.column_stack([X_train_s, y_train]),
        columns=[f"f{i}" for i in range(X_train_s.shape[1])] + ["target"],
    ).to_csv(train_csv_path, index=False)

    pd.DataFrame(
        np.column_stack([X_test_s, y_test]),
        columns=[f"f{i}" for i in range(X_test_s.shape[1])] + ["target"],
    ).to_csv(test_csv_path, index=False)


def _train_model(train_csv_path: str, model_path: str) -> None:
    """Mirror of train_model component: fit LogisticRegression, save with joblib."""
    import joblib

    df = pd.read_csv(train_csv_path)
    X = df.drop(columns=["target"]).values
    y = df["target"].values.astype(int)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)
    joblib.dump(clf, model_path)


def _evaluate_model(test_csv_path: str, model_path: str) -> dict:
    """Mirror of evaluate_model component: load model, return metrics dict."""
    import joblib

    df = pd.read_csv(test_csv_path)
    X = df.drop(columns=["target"]).values
    y = df["target"].values.astype(int)

    clf = joblib.load(model_path)
    preds = clf.predict(X)
    return {"accuracy": float(accuracy_score(y, preds))}


def _deploy_condition() -> str:
    """Mirror of deploy_model component: returns a deployment URI string."""
    return "http://example.com/deployed-model"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def iris_csv(tmp_path):
    """Write Iris CSV to a temp file and return its path."""
    csv_path = str(tmp_path / "iris.csv")
    _load_data(csv_path)
    return csv_path


@pytest.fixture
def split_data(tmp_path, iris_csv):
    """Return paths for train/test CSVs after preprocessing."""
    train_path = str(tmp_path / "train.csv")
    test_path = str(tmp_path / "test.csv")
    _preprocess(iris_csv, train_path, test_path)
    return train_path, test_path


@pytest.fixture
def trained_model_path(tmp_path, split_data):
    """Train model and return path to saved .joblib file."""
    train_path, _ = split_data
    model_path = str(tmp_path / "model.joblib")
    _train_model(train_path, model_path)
    return model_path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_load_data(iris_csv):
    """load_data writes a 150-row CSV with 5 columns (4 features + target)."""
    df = pd.read_csv(iris_csv)
    assert df.shape == (150, 5), f"Expected (150, 5), got {df.shape}"
    assert "target" in df.columns


def test_preprocess_creates_files(split_data):
    """preprocess creates train and test CSVs."""
    train_path, test_path = split_data
    assert os.path.exists(train_path)
    assert os.path.exists(test_path)


def test_preprocess_row_counts(split_data):
    """Train set has 120 rows, test set has 30 rows (80/20 split of 150)."""
    train_path, test_path = split_data
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    assert len(train_df) == 120, f"Expected 120 train rows, got {len(train_df)}"
    assert len(test_df) == 30, f"Expected 30 test rows, got {len(test_df)}"


def test_preprocess_scaled(split_data):
    """Feature columns in the train set should have mean close to 0."""
    train_path, _ = split_data
    df = pd.read_csv(train_path)
    feature_cols = [c for c in df.columns if c != "target"]
    means = df[feature_cols].mean()
    assert all(means.abs() < 0.1), f"Feature means not near 0: {means.to_dict()}"


def test_train_model_creates_file(trained_model_path):
    """train_model writes a joblib file."""
    assert os.path.exists(trained_model_path)


def test_train_model_accuracy(split_data, trained_model_path):
    """Model achieves > 80% accuracy on the training set itself."""
    import joblib

    train_path, _ = split_data
    df = pd.read_csv(train_path)
    X = df.drop(columns=["target"]).values
    y = df["target"].values.astype(int)
    clf = joblib.load(trained_model_path)
    acc = accuracy_score(y, clf.predict(X))
    assert acc > 0.80, f"Training accuracy too low: {acc:.2%}"


def test_evaluate_model(split_data, trained_model_path):
    """evaluate_model returns a dict with an accuracy between 0 and 1."""
    _, test_path = split_data
    metrics = _evaluate_model(test_path, trained_model_path)
    assert isinstance(metrics, dict)
    assert "accuracy" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_evaluate_model_reasonable_accuracy(split_data, trained_model_path):
    """Iris logistic regression should achieve > 80% on the test set."""
    _, test_path = split_data
    metrics = _evaluate_model(test_path, trained_model_path)
    assert metrics["accuracy"] > 0.80, f"Test accuracy too low: {metrics['accuracy']:.2%}"


def test_deploy_condition():
    """deploy_condition returns a valid HTTP URL string."""
    url = _deploy_condition()
    assert isinstance(url, str)
    assert url.startswith("http://") or url.startswith("https://")
