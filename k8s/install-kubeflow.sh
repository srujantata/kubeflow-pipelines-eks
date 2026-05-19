#!/bin/bash

# Set error handling options
set -euo pipefail

# Define the pipeline version
PIPELINE_VERSION="2.2.0"

# Step 1: Apply cluster-scoped resources
echo "Applying cluster-scoped resources..."
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$PIPELINE_VERSION"

# Step 2: Wait for the CRD 'applications.app.k8s.io' to be established
echo "Waiting for CRD applications.app.k8s.io to be established..."
kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io

# Step 3: Apply environment-specific resources (dev)
echo "Applying dev environment resources..."
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/dev?ref=$PIPELINE_VERSION"

# Step 4: Wait for the Kubeflow Pipelines pods to be ready
echo "Waiting for Kubeflow Pipelines pods to be ready..."
kubectl wait pods -l application-crd-id=kubeflow-pipelines -n kubeflow --for=condition=Ready --timeout=300s

# Step 5: Instructions to port-forward the UI
echo "Port-forwarding Kubeflow Pipelines UI on port 3000:"
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 3000:80
