from fastapi import FastAPI
from guard_ensemble_core import runtime
from guard_ensemble_core.db import client, queries
from guard_ensemble_core.db import entities as S
from mangum import Mangum

TABLE_NAME = runtime.require_env("GUARD_ENSEMBLE_TABLE")

table = client.get_table(TABLE_NAME)

app = FastAPI()


@app.get("/risk")
def fetch_risk() -> list[S.Assessment]:
    return queries.risk_assessments(table)


handler = Mangum(app)
