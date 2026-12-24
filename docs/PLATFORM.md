# Hosting Platform: Comparing AWS & Azure Databricks

This document outlines the Guard Ensemble risk detection pipeline infrastructure
hosted on AWS, and explores the possibility of porting the deployment to Azure
Databricks with AI Runtime (formerly Serverless GPU compute).

## 1. Current AWS Deployment

Below is a short overview of the production services running today.

### 1.1 Pipeline

The pipeline is facilitated by AWS Batch, which provides compute on demand via
job queues. Every six hours, an EventBridge Scheduler submits a new job, and
Batch provisions a fresh `g6e.xlarge` EC2 instance (equipped with a 48GB Nvidia
L40S GPU). The submitted job references a *definition* instructing instances to:

1. **Pull** a versioned Docker image from ECR comprising the risk detection
   project and its dependencies
1. **Launch** a Docker container that executes the image's `guard_ensemble` program
1. **Terminate** when the container exits

During execution, the `guard_ensemble` program does the following:

1. **Scans** S3 data buckets (Mirror journal entries, raw chat logs) for
   compatible objects
1. **Derives** per-bucket checkpoints via timestamp markers stored in DynamoDB
1. **Plans** a list of journal entries and chat log prompts for processing: only
   objects created or modified since the last checkpoint, along with any records
   previous runs failed to process.
1. **Runs** five open-weight models sequentially on a single GPU through vLLM
   (four guard models, one domain model):
    - The weights are streamed from S3 directly to the GPU via Tensorizer in
        order to bypass disk speed limits
    - The weights are quantized to FP8, which halves the model's memory footprint
    - vLLM runs batch inference and maximizes the memory and processing capacity
        of the GPU
1. **Records** object data, model outputs, and run stats to DynamoDB.

### 1.2 API

A FastAPI application is hosted as a Lambda behind a Function URL with `AWS_IAM`
authorization. It exposes three read-only endpoints: risk assessments since a
given timestamp, assessments by participant, and recent pipeline runs.

### 1.3 Security

- The sole DynamoDB table is encrypted with a KMS key managed by the MSM account
- Three IAM roles are scoped to isolate permissions:
  - `pipeline` reads the data bucket and model cache, reads and writes the table
  - `api` reads the table
  - `dashboard` invokes the API Lambda

## 2. Pipeline Requirements

The pipeline relies on several features to function properly:

| Requirement | Note |
| --- | --- |
| GPU containing FP8-compatible tensor cores | Model weights are quantized to FP8. Without hardware support, quantization is emulated, resulting in significantly slower processing |
| Full control of the CUDA, PyTorch, and vLLM versions | The project is tested with `vllm>=0.34`, Python 3.14, CUDA 13, Tensorizer streaming, and versioned compile caches. Variations in the program's runtime can quickly cause issues |
| Strict process isolation between models | Switching models in-process is unreliable. Support for process creation and management is mandatory |
| Scale-to-zero compute | The system spends more than 90% of the day sitting idle |
| Document/record storage | The pipeline persists risk assessment entities for downstream consumption |
| Low-latency key-value storage | An in-memory cache prevents processing duplicate entries |

## 3. Platform Comparison

There are two candidates in consideration for hosting the risk detection
pipeline:

- AWS Batch
- Azure Databricks AI Runtime

### 3.1 Scheduled Compute & Startup

Both platforms can schedule runs and start compute on demand, but they vary when
it comes to launch speed and billed time:

| Platform | Launch Speed | Billed For |
| -------- | ------------ | ------ |
| Batch | Varies depending on capacity, jobs wait in the queue for median ~6min (not billed) | Instance boot, run, and shutdown time |
| AI Runtime | May vary on capacity, but likely faster (warm instances, no start time) | Process run time |

### 3.2 Hardware

The choice of compute environment has a significant affect on overall
performance, most notably during batch inference on large groups of texts.

#### AWS

The `g6e.xlarge` EC2 instances Batch provisions run on Nvidia L40S GPUs, which
are well suited for this pipeline. They support native FP8 quantization,
allowing for larger models to run on almost half of the memory they would
normally require. Combined with their 48GB supply of RAM, these cards fit well
for loading the 8B and 9B guard models with a generous amount of space left
for caching.

#### Azure Databricks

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

### 3.3 Multiprocessing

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

#### AWS

Process isolation is fully supported.

#### Azure Databricks

The feasibility of a Databricks deployment hinges on whether its managed
compute environment reliably handles process groups, signals, PID files, and
session leadership. This is a critical feature that requires serious
consideration before proceeding.

### 3.4 Loading Weights

Pipeline performance is largely determined by factors related to model loading.
The five models combined require each job to load about 71GB of weights
throughout its lifespan.

#### AWS

Oftentimes, weights are either embedded in an application's Docker image or
synced to disk from S3. Both of these methods are bound by disk read and write
speeds: weights must first be pulled onto disk before they're read from disk
into memory; in practice this inflates run times by over 10 minutes.

In order to circumvent this issue, model weights are serialized *once* with
[Tensorizer](https://github.com/coreweave/tensorizer) and stored in S3.
Tensorizer achieves high speed model loading by pulling weights from storage at
*network speed* and deserializing them directly into memory.

These optimizations reduced model transfer times to ~2 minutes. Another major
benefit of this approach is that the data transfer from S3 to EC2 instances
(~8.5TB/mo) is **zero-cost**. AWS does not bill traffic between S3 and other
platform services.

#### Azure Databricks

To support fast loading in Databricks, the weights would have to be re-staged in
Azure storage. Tensorizer reads from S3-compatible endpoints, so the loader
would require a compatible layer in front of Azure Blob. The performance
outcome isn't clear, nor is the cost: data transfer fees apply in AI Runtime
according to the FAQ on
[this page](https://www.databricks.com/product/pricing/ai-runtime). Read the
excerpt below:

> Customers may incur data transfer costs when they move data between different
> regions or availability zones within the same cloud, move data out of a cloud,
> or require public or private connectivity from their VPCs.

### 3.5 Caching Kernels

When a vLLM engine loads a model, it calibrates for higher throughput by
compiling kernels specific to the GPU, dependency versions at runtime, and model
configuration.

#### AWS

As of now, cache builds are executed manually on a `g6e.xlarge` EC2 instance
provisioned specifically for testing and deployment. Having the means to debug,
profile, develop, and deploy the pipeline in an environment that matches
production is a significant advantage.

These optimizations reduce run times by about 5 minutes, which adds up to about
10 hours of compute per month.

#### Azure Databricks

The kernel cache would have to be rebuilt on A10 or H100 compute and pulled
from Azure storage onto ephemeral disk. It's important to note that by relying
on Databricks to manage the compute environment, any changes or inconsistencies
between runs invalidates the cache.

### 3.6 Storing Data

The pipeline requires a database to:

- Perform cache lookups that determine whether entries have already been
  processed
- Store output results and runtime metadata

#### AWS

A single DynamoDB table holds every record the pipeline produces:

- `Source` records mark which S3 objects have been processed
- `Assessment` records store the model output
- `Run` records contain runtime metadata
- `LastModified` markers keep track of new or modified S3 objects

The table is configured with secondary indexes to ensure performant queries.

#### Azure Databricks

The pipeline would rely on a Delta table in Unity Catalog, where reads and
writes are performed through a Spark client.

Alternatively, Databricks offers managed Postgres that may be a better fit, but
as a provisioned database it does not scale to zero the way DynamoDB on demand
does.

Either choice calls for rebuilding the data access layer shared by the pipeline
and API, as well as migrating existing records.

### 3.7 Providing an API

The Controller depends on an API endpoint to query risk assessments and runtime
metadata.

#### AWS

A FastAPI application is deployed as a Lambda function behind a Function URL
with `AWS_IAM` authorization. It exposes read-only endpoints and shares the data
schema and access code with the pipeline.

#### Azure Databricks

The same API application would be hosted as a Databricks App, and the Controller
would need a Databricks service principal or OAuth client to allow access.

### 3.8 Cost

#### AWS

Compute is billed at the on-demand EC2 rate for a single `g6e.xlarge` instance
from boot to shutdown:

- **`g6e.xlarge`, $1.861/hr:** Fast runs process entries reliably in a
  predictable environment.

DynamoDB and Lambda are billed per request and cost very little at this volume.

#### Azure Databricks

Compute is billed for process run time per GPU. Given the unknowns surrounding
hardware and performance optimizations, it will likely cost more:

- **Nvidia A10, $4.90/hr:** Slow inference, exacerbated by memory constraints and
  non-native quantization, increases billable hours.
- **Nvidia H100, $7.00/hr:** Fastest inference, but underutilizes the GPU, and
  is unlikely to outperform L40S at a rate that sees cost savings.

Weights and kernels would be stored in Azure, and it's unclear what cost is
associated with transferring large amounts of data each run. API hosting also
requires a persistent service billed per hour instead of per request.

## 4. Conclusion

It's recommended to continue hosting risk detection on AWS.

The pipeline functionality and performance relies on granular control over the
system's components, notably the GPU, runtime stack, process lifecycle, and
cache storage. AWS grants this level on control through Batch– and minimizes
friction by housing the input data, data store, and API on the same platform.

Azure Databricks AI Runtime likely starts faster, but it does not offer
the GPU class the pipeline was tuned for, and whether its serverless sandbox
supports the process isolation vLLM requires is unverified. Caching weights and
kernels may not be straightforward, and migration would require writing a new
interface to store output data, as well as an API to expose that data to the
Controller.
