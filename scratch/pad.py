import logging

import polars as pl  # noqa: F401

import guard_ensemble.domains.model as domains
import guard_ensemble.domains.post_process as pproc
import guard_ensemble.guards.model as guards
from guard_ensemble import db, dispatch, pipeline, util
from guard_ensemble.llm import catalog, runner, worker
from guard_ensemble.sources import mirror


def reload_modules():
    import importlib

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


logging.basicConfig(
    filename=util.PACKAGE_DIR / "logs" / "out.log",
    encoding="utf-8",
    level=logging.INFO,
)


runner.stop()

reload_modules()

## Benchmark Data --------------------------------------------------------------

run_ctx = db.create_run_ctx()

labelled_df, _ = util.load_input_csv("data/labelled_clinician_inputs.csv")
labelled_res = dispatch.run_all(
    labelled_df, run_ctx, util.PACKAGE_DIR / "out" / "dispatch"
)

guards.run_llama_guard(labelled_df.head(100), validate=False)

## Mirror ----------------------------------------------------------------------

p_out = pipeline.run(rebuild=True)

print(p_out.model_dump_json(indent=2))

risk_as = db.risk_assessments()

[r.model_dump_json() for r in risk_as]
