from fastapi import FastAPI
from mangum import Mangum

from assessment_api import db

app = FastAPI()


@app.get("/risk")
def fetch_risk() -> list[db.Assessment]:
    return db.risk_assessments()


handler = Mangum(app)
