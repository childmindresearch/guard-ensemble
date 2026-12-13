# Hosting Platform: Comparing AWS & Azure Databricks

This doc explores the current Guard Ensemble AWS infrastructure and explores the
possibility of porting the deployment to Azure Databricks AI Runtime (formerly
Serverless GPU compute).

## 1. System Overview

Below is a short overview of the services running today.

### Risk Detection Pipeline

Every six hours an EventBridge Scheduler submits an AWS Batch job. Batch
essentially provisions a `g6e.xlarge` EC2 instance (equipped with a 48GB
Nvidia L40S GPU), which is configured to:

1. Pull a Docker image from ECR comprising the risk detection project and its
   dependencies
2. Execute the `guard_ensemble` command inside a container attached that image
3. Shut down once the command exits

Inside the container, the `guard_ensemble` process:

1. **Lists** the objects inside the Mirror research data S3 bucket
1. **Reads** a timestamp from DynamoDB marking the most recent object the last
   pipeline run processed
1. **Diffs** the object list and only fetches objects created or updated since
   the last run, plus any entries previous runs failed to process.
1. **Runs** five open-weight models sequentially on a single GPU through vLLM
   (four guard models, one domain model):

- The weights are streamed from S3 directly to the GPU via Tensorizer in
    order to bypass disk speed limits
- The weights are quantized to FP8, which halves the model's memory footprint
- vLLM runs batch inference and maximizes the memory and processing capacity
    of the GPU

1. **Joins** the per-model outputs into a Polars DataFrame, derives an
   immutable record per row, and writes `Source`, `Assessment`, and `Run`
   records to a single DynamoDB table.

Entry text only exists in the job's memory for the duration of the run.
DynamoDB stores identifiers, timestamps, and model output.

Measured on the L40S in December 2026, a run of ~4,200 records takes about
16 minutes in `RUNNING`: roughly 6 minutes loading and unloading models and
10 minutes of inference.

### API

A FastAPI application is hosted as a Lambda behind a Function URL with `AWS_IAM`
authorization. It exposes three read-only endpoints: risk assessments since a
given timestamp, assessments by participant, and recent pipeline runs.

### Security

- A single DynamoDB table is encrypted with a KMS key managed by the MSM account
- Three IAM roles are scoped to isolate permissions:
  - `pipeline` reads the data bucket and model cache, reads and writes the table
  - `api` reads the table
  - `dashboard` invokes the API Lambda

## 2. Workload Requirements

| Requirement | Note |
| --- | --- |
| GPU with native FP8 | Model weights are quantized to FP8. Without hardware support, quantization is emulated, resulting in significantly slower processing |
| Full control of the CUDA, PyTorch, and vLLM versions | The project is tested with `vllm>=0.34`, Python 3.14, CUDA 13, Tensorizer streaming, and versioned compile caches. Variations in the program's runtime can quickly cause issues |
| Strict process isolation between models | vLLM engines do not reliably release GPU memory when torn down in-process |
| Scale-to-zero compute and storage | The system is idle more than 90% of the time |
| Low-latency key-value reads | The pipeline caches Mirror entry tags in DynamoDB |

## 3. Platform Candidates

**AWS Batch (current).** A scheduler submits a container job to a managed EC2
compute environment that provisions a GPU instance on demand and terminates
it when the job exits. The container is ours end to end. Output lands in
DynamoDB in the same account, served by Lambda.

**Azure Databricks AI Runtime.** A Databricks job runs on serverless GPU
compute. Startup time is predictable and compute scales to zero. The
environment supports either a Databricks-managed base image plus pip packages,
or a custom Docker image in the Databricks Artifact Registry.

## 4. Platform Comparison

Candidates:

- AWS Batch
- Azure Databricks AI Runtime

### 4.1 Scheduled Compute & Startup

Both platforms can schedule runs and start compute on demand, but they vary when
it comes to launch speed and billed time:

| Platform | Launch Speed | Billed For |
| -------- | ------------ | ------ |
| Batch | Varies depending on capacity, jobs wait in the queue for median ~6min (not billed) | Instance boot, run, and shutdown time |
| AI Runtime | May vary on capacity, but likely faster (warm instances, no start time) | Process run time |

### 4.2 GPU Hardware

The `g6e.xlarge` EC2 instances Batch provisions run on Nvidia L40S GPUs, which
are well suited for this pipeline. They support native FP8 quantization,
allowing for larger models to run on almost half of the memory they would
normally require. Combined with their 48GB supply of RAM, these cards fit well
for loading the 8B and 9B guard models with a generous amount of space left
for caching.

Unfortunately, Azure Databricks does not offer a serverless compute environment
that utilizes this GPU class. Databricks only supports two instance types:

- **Nvidia A10, 24GB:** These cards do not support native FP8. Load and inference
  times are orders of magnitude slower: with half of the memory of the L40S,
  caching suffers and instances processing demand, which itself is hindered
  by an emulation layer.
- **Nvidia H100, 80GB:** While these cards do support native FP8– and offer more
  memory than the L40S– their capacity exceeds the needs of the risk detection
  pipeline. 8B/9B models would leave a large portion of the available memory
  unused, and considering the higher compute price, it may not prove to be
  cost-effective.

### 4.3 Multiprocessing

In order to run an assortment of models in sequence, the GPU's memory *must* be
entirely free before loading a new model. However, tearing down vLLM within a
Python process is unreliable. vLLM's engine spawns its own core processes, loads
CUDA graphs and compiled kernels, and preallocates a fixed segment of GPU
memory. Programmatically deleting the object in Python at runtime does not fully
clear GPU resources, and every subsequent model is loaded with less memory to
spare than the last.

The pipeline avoids this issue with process isolation:

- Each model runs in its own worker subprocess in a new session.
- Unloading terminates the entire process group, releasing all resources before
  the next model loads,
- A PID file lets a new run kill a stale worker from a crashed run.
- A reply timeout kills a hung model and marks it failed instead of blocking.
- The container and EC2 host are fresh each run, so nothing leaks across runs.

The feasibility of a Databricks deployment hinges on whether its managed
compute environment reliably handles process groups, signals, PID files, and
session leadership. This is a critical feature that requires serious
consideration before proceeding.

### 4.4 Weights and Compile Cache

Pipeline performance is largely determined by factors related to model loading.
On AWS, load performance is optimized by storing two groups of artifacts in a
dedicated S3 bucket: serialized model weights and pre-compiled GPU kernels.

- **Weights:** The five models combined require the pipeline to load about 71GB
  of weights through the span of each run.
- **Kernels:** Compiled kernels are specific to the GPU, dependency versions,
  and model input parameters.

### 4.5 Cost

**TBD**

## 6. Conclusion

**TBD**
