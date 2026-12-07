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


@app.get("/assessments/{participant_code}")
def fetch_assessments(participant_code: str):
    return db_queries.assessments(table, participant_code)


@app.get("/runs")
def fetch_jobs(limit: int):
    return db_queries.runs(table, limit=limit)


handler = Mangum(app)
