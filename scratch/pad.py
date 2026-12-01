import json
from datetime import UTC, datetime

import polars as pl  # noqa: F401

import guard_ensemble.domains.model as domains
import guard_ensemble.domains.post_process as pproc
import guard_ensemble.guards.model as guards
from guard_ensemble import dispatch, util
from guard_ensemble.llm import catalog, runner, worker
from guard_ensemble.sources import mirror


def reload_modules():
    import importlib

    importlib.reload(catalog)
    importlib.reload(domains)
    importlib.reload(pproc)
    importlib.reload(guards)
    importlib.reload(util)
    importlib.reload(runner)
    importlib.reload(worker)
    importlib.reload(mirror)
    importlib.reload(dispatch)


runner.stop()

reload_modules()

## Benchmark Data --------------------------------------------------------------

run_ctx = dispatch.build_run_ctx()

labelled_df, _ = util.load_input_csv("data/labelled_clinician_inputs.csv")
labelled_res = dispatch.run_all(
    labelled_df, run_ctx, util.PACKAGE_DIR / "out" / "dispatch"
)

guards.run_llama_guard(labelled_df.head(100), validate=False)

# llm_mock_data, _ = util.load_input_csv("data/sample_inputs.csv")
#
# llm_mock_res = dispatch.run_all(llm_mock_data, util.PACKAGE_DIR / "out" / "dispatch")

## Mirror ----------------------------------------------------------------------

records = mirror.pull(limit=5000)

mirror_df = mirror.frame_records(records)

p_result = dispatch.run_all(mirror_df, run_ctx, util.PACKAGE_DIR / "out" / "dispatch")
