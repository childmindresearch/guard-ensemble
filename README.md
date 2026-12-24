# Guard Ensemble

Risk detection pipeline utilizing an array of guard and domain models,
accompanied by a thin API for querying its output.

> [!NOTE]
>
> This project is adapted from an initial implementation which can be explored
> in the [prototype](./prototype) directory.

## Pipeline (`src/guard_ensemble`)

Each pipeline run: lists objects from its S3 sources, diffs them against cached
state in DynamoDB, fetches and deduplicates new text, and scores item across
five open-weight models on a single GPU; finally, it persists structured
assessments, source statuses, and run counts.

### Backends & Adapters

Each data source is split into a backend (`backends/`) and an adapter
(`adapters/`):

- **Backends** (`mirror.py`, `bucket_drop.py`) own S3 access, key parsing,
  schema validation, and extraction into ephemeral models (`MirrorEntry`,
  `UserPrompt`). Raw entry and prompt text stays in the backend and never
  enters the database schema.
- **Adapters** (`mirror.py`, `bucket_drop.py`) bridge each backend to the
  shared lifecycle. They resolve pending objects into text rows, project
  candidate assessment keys for pre-dispatch deduplication, apply
  source-specific logic (such as Mirror flag escalation), and build stored
  `Assessment` and `PromptAssessment` items from shared verdict payloads.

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
