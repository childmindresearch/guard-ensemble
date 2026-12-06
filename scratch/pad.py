import polars as pl  # noqa: F401
from guard_ensemble_core import runtime
from guard_ensemble_core.db import client as db_client
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.db import queries as db_queries

import guard_ensemble.domains.model as domains
import guard_ensemble.domains.post_process as pproc
import guard_ensemble.guards.model as guards
from guard_ensemble import db, dispatch, logger, pipeline, util
from guard_ensemble.llm import cache, catalog, runner, worker
from guard_ensemble.sources import mirror

logger.configure_logging()


def reload_modules():
    import importlib

    importlib.reload(S)
    importlib.reload(db_queries)
    importlib.reload(runtime)
    importlib.reload(db_client)
    importlib.reload(catalog)
    importlib.reload(db)
    importlib.reload(domains)
    importlib.reload(pproc)
    importlib.reload(guards)
    importlib.reload(util)
    importlib.reload(runner)
    importlib.reload(worker)
    importlib.reload(mirror)
    importlib.reload(dispatch)
    importlib.reload(pipeline)


runner.stop()

reload_modules()

## Benchmark Data --------------------------------------------------------------

run_ctx = db.create_run_ctx()

labelled_df, _ = util.load_input_csv("data/labelled_clinician_inputs.csv")
combined_df = dispatch.run_all(labelled_df, run_ctx, util.PACKAGE_DIR / "out")

res = guards.run_llama_guard(labelled_df.head(100), validate=False)

## Mirror ----------------------------------------------------------------------

table = db_client.get_table(runtime.require_env("GUARD_ENSEMBLE_TABLE"))

db_queries.get_last_modified_marker(table)

MODEL_CACHE_BUCKET = runtime.require_env("MODEL_CACHE_BUCKET")

cache.sync_models(MODEL_CACHE_BUCKET)
cache.pull(MODEL_CACHE_BUCKET)

p_out = pipeline.run(rebuild=True)
