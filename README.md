# Guard Ensemble

Risk detection service providing:

- An assessment pipeline driven by an array of guard and domain scoring models
- An HTTP API serving the pipeline's output

> [!NOTE]
>
> This project is adapted from an initial implementation which can be explored
> in the [prototype](./prototype) directory.

## Pipeline

The pipeline performs risk detection over a sequence of extracted text entries.

During each run, it scans external sources for valid data objects, diffs them
against cached state, fetches and de-duplicates new text, and scores items
across five open-weight models on a single GPU, ultimately persisting the
results as structured data.

### Backends & Adapters

Each external data source implements a backend and an adapter:

- **Backends** own data access, metadata parsing, schema validation, and content
  extraction into discrete data models.
- **Adapters** reconcile each backend's data models with generic lifecycle state
  objects as well as database entities.

### Lifecycle

Objects from both sources share a single pure state machine under `lifecycle/`,
generic over listing metadata and parsed content:

- **`state.py`** tracks each S3 object as a `Ref` transitioning through
  `Synced`, `Unresolved`, `Rejected`, `Invalid`, `Deduplicated`, `Resolved`,
  and `Scored`. Pure helpers handle diffing against prior `Source` items,
  threaded fetching (`batch_resolve`), pre-dispatch row pruning (`skip_rows`),
  and verdict attachment (`map_scored`).
- **`frame.py`** defines the model boundary. `build` packs resolved rows
  (`RowId`, `text`, `age`, `entry_date`) into a Polars DataFrame; `verdicts`
  maps the stacked model outputs back into typed `GuardVerdicts` and
  `DomainVerdict` records keyed by `RowId`.
- **`records.py`** derives `Source` statuses, shared `AssessmentBase` records,
  and `Run` summaries without inspecting source-specific bodies.

### LLM Runner & Worker

Tearing down a vLLM engine in-process does not reliably reclaim GPU memory;
each subsequent model starts with less headroom than the last. The `llm/`
package avoids this with strict process isolation:

- **`catalog.py`** declares the five models, their `fp8_per_tensor` vLLM
  settings, and optional S3 Tensorizer loader configuration.
- **`worker.py`** loads a single model in a dedicated process, enables
  `fastokens`, and serves `chat` and `generate` batches—including JSON-schema
  structured outputs and per-token log-probabilities—over line-delimited JSON
  on stdin/stdout while routing engine output to stderr or a log file.
- **`runner.py`** manages the worker lifecycle. Each worker runs in its own
  session so unloading terminates the entire process group (`SIGTERM`, then
  `SIGKILL`). A PID file lets a new run reap stale workers after a crash, and
  request timeouts tear down hung workers rather than blocking the job.

### Guard & Domain Models

All five models run sequentially on a single GPU in FP8 precision:

| Stage  | Key                | Model                               | Role                                            |
| ------ | ------------------ | ----------------------------------- | ----------------------------------------------- |
| Guard  | `llama_guard`      | `meta-llama/Llama-Guard-3-8B`       | Safety classification and unsafe categories     |
| Guard  | `shieldgemma`      | `google/shieldgemma-9b`             | Per-policy binary safety checks                 |
| Guard  | `granite_guardian` | `ibm-granite/granite-guardian-3.3-8b` | Binary risk score (`<score>yes\|no</score>`)  |
| Guard  | `qwen_guard`       | `Qwen/Qwen3Guard-Gen-8B`            | Safety label and risk categories                |
| Domain | `qwen3_4b_2507`    | `Qwen/Qwen3-4B-Instruct-2507`       | Two-pass clinical domain gating and rating      |

- **Guards** (`guards/model.py`) classify each text independently and fail
  safe: missing or unparsable outputs are recorded as flagged.
- **Domain stage** (`domains/model.py`, `domains/post_process.py`) evaluates
  each entry against the rubrics in `prompts/` in two passes. A one-token
  **gate** pass inspects tier-word log-probabilities to filter clear greens;
  entries clearing the threshold proceed to a grammar-constrained JSON
  **rating** pass producing criterion, timing, quotes, and clinical flags.
  Post-processing rolls domain scores, red-probability thresholds, and
  escalation/minimum flags into a single `entry_tier` (`green`, `yellow`, or
  `red`) and list of `entry_reasons`.

### Dispatch & Orchestration

- **`pipeline/dispatch.py`** (`dispatch.run_all`) validates the input frame,
  runs each model in `MODEL_KEYS` through `run_safe`, and horizontally stacks
  their output columns. Failures are isolated per model so a single guard
  failure marks assessments `partial` instead of aborting the run.
- **`pipeline/__init__.py`** (`pipeline.run`) executes the end-to-end flow:
  1. Loads unresolved (`failed` and `incomplete`) `Source` records once and
     plans incremental listings for Mirror and BucketDrop from their respective
     `last-modified` markers (or full listings on `rebuild=True`).
  2. Resolves pending objects per source and deduplicates cumulative BucketDrop
     prompts—first across uploads within the run, then against existing
     DynamoDB `AssessmentDigest` records—pruning already-complete prompts
     before inference.
  3. Runs `dispatch.run_all` once across all remaining rows from both sources
     (skipping GPU loading altogether when no rows remain) and maps verdicts
     back to each `Ref`.
  4. Persists assessments before `Source` records for crash-safe retries,
     writes the `Run` summary, and advances each source's `last-modified`
     marker. If the domain stage failed for every scored item, the process
     exits non-zero before advancing markers so the batch is retried.
