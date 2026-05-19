# Kubeflow Pipelines v2 on AWS EKS

**Kubeflow Pipelines v2 on AWS EKS** is a comprehensive solution for building and deploying machine learning pipelines at scale using Kubernetes and Amazon Elastic Kubernetes Service (EKS). This project demonstrates how to define, compile, and submit ML pipelines as Python code using the Kubeflow Pipelines SDK v2.

## Overview

Kubeflow Pipelines v2 is an open-source platform that simplifies the process of building, deploying, and managing machine learning workflows. It provides a user-friendly interface for creating and visualizing pipeline components, as well as robust features for monitoring and debugging pipelines.

Key benefits of using Kubeflow Pipelines over plain Apache Airflow include:

- **Unified Development Experience:** Combine data ingestion, preprocessing, model training, evaluation, and deployment into a single platform.
- **Kubernetes Native:** Leverage Kubernetes orchestration to manage pipeline components and ensure high availability and scalability.
- **Seamless Integration:** Easily integrate with various machine learning frameworks and storage systems.
- **Advanced Features:** Built-in support for distributed training, monitoring, and automated pipeline management.

## Architecture

![Kubeflow Pipelines v2 on AWS EKS Architecture](architecture_diagram.png)

The architecture consists of the following components:

1. **EKS Cluster:** The core infrastructure where Kubernetes is deployed.
2. **Kubernetes Nodes:** Compute resources that run the Kubeflow Pipelines and pipeline components.
3. **Kubeflow Pipelines Service:** Manages the execution of pipelines and provides a web-based UI for monitoring and managing them.
4. **Pipeline Components:** Individual steps in the pipeline, such as data ingestion, preprocessing, model training, evaluation, and deployment.

## Pipeline Component Structure

The pipeline is composed of the following components:

1. **Data Ingestion:** Fetches raw data from various sources.
2. **Preprocessing:** Cleans, transforms, and prepares the data for training.
3. **Model Training:** Trains machine learning models using TensorFlow or PyTorch.
4. **Evaluation:** Evaluates the model's performance on a validation dataset.
5. **Conditional Deployment:** Deploys the model to production based on evaluation results.

## How to Compile + Submit

To compile and submit the pipeline, follow these steps:

1. **Install Dependencies:** Ensure you have the necessary Python packages installed.
    ```bash
    pip install kfp==2.x awscli eksctl
    ```
2. **Initialize Kubeflow Pipelines:** Set up the environment.
    ```python
    from kfp import compiler

    compiler.Compiler().compile(my_pipeline, 'my_pipeline.yaml')
    ```
3. **Submit the Pipeline to EKS:** Use the KFP SDK to submit the pipeline.
    ```python
    from kfp.client import Client

    client = Client(host='https://your-kubeflow-pipelines-host:port/pipeline')
    experiment = client.create_experiment(name='my-experiment')
    run_id = client.run_pipeline(experiment.id, 'my-pipeline.yaml', parameters={})
    ```

## EKS Deployment Steps

1. **Create an EKS Cluster:** Use `eksctl` to create a new cluster.
    ```bash
    eksctl create cluster --name my-eks-cluster --region us-west-2 --nodegroup-name ng-1 --nodes 3 --node-type t2.medium
    ```
2. **Install Kubeflow Pipelines:** Deploy Kubeflow Pipelines to the EKS cluster.
    ```bash
    kubectl apply -k "github.com/kubeflow/manifests/base?ref=v1.6.0"
    ```

## How to Access the Kubeflow UI

To access the Kubeflow UI, follow these steps:

1. **Expose the Kubeflow Service:** Use `kubectl` to expose the Kubeflow service.
    ```bash
    kubectl port-forward svc/istio-ingressgateway 8080:80 -n istio-system
    ```
2. **Open the Browser:** Navigate to `http://localhost:8080` in your web browser.

## Skills Demonstrated

This project demonstrates the following skills:

- Kubernetes and EKS deployment.
- Kubeflow Pipelines v2 architecture and components.
- Python code for defining ML pipelines using the KFP SDK v2.
- Conditional logic in pipelines for automated model deployment.

By following this guide, you'll be able to build and deploy a comprehensive machine learning pipeline on AWS EKS using Kubeflow Pipelines v2.
