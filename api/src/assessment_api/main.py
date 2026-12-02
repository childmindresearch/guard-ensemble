from fastapi import FastAPI
from guard_ensemble_core.db import entities as S
from guard_ensemble_core.db import queries
from mangum import Mangum

app = FastAPI()


@app.get("/risk")
def fetch_risk() -> list[S.Assessment]:
    return queries.risk_assessments()


handler = Mangum(app)
