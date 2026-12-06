from fastapi import FastAPI
from guard_ensemble_core import runtime
from guard_ensemble_core.db import client as db_client
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.db import queries as db_queries
from mangum import Mangum

TABLE_NAME = runtime.require_env("GUARD_ENSEMBLE_TABLE")

table = db_client.get_table(TABLE_NAME)

app = FastAPI()


@app.get("/risk")
def fetch_risk() -> list[S.Assessment]:
    return db_queries.risk_assessments(table)


handler = Mangum(app)
