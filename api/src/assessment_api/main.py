import time
from datetime import datetime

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
def fetch_risk(since: datetime | None = None) -> list[S.Assessment]:
    start = time.monotonic()
    data = db_queries.risk_assessments(table, since=since)
    print(f"query took {time.monotonic() - start}s")
    return [r for r in data if r.source_name == "mirror"]


@app.get("/risk/mirror")
def fetch_mirror_risk(since: datetime | None = None) -> list[S.Assessment]:
    return fetch_risk(since)


@app.get("/risk/chats")
def fetch_chats_risk(since: datetime | None = None) -> list[S.PromptAssessment]:
    start = time.monotonic()
    data = db_queries.risk_assessments(table, since=since)
    print(f"query took {time.monotonic() - start}s")
    return [r for r in data if r.source_name == "bucket-drop"]


@app.get("/risk/all")
def fetch_all_risk(since: datetime | None = None) -> list[S.AnyAssessment]:
    start = time.monotonic()
    data = db_queries.risk_assessments(table, since=since)
    print(f"query took {time.monotonic() - start}s")
    return data


@app.get("/assessments/{participant_code}")
def fetch_assessments(participant_code: str) -> list[S.AnyAssessment]:
    return db_queries.assessments_by_participant_code(table, participant_code)


@app.get("/runs")
def fetch_jobs(limit: int) -> list[S.Run]:
    return db_queries.runs(table, limit=limit)


handler = Mangum(app)
