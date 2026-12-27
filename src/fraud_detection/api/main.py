import os
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, HTTPException

from fraud_detection.api.schema import Prediction, Transaction
from fraud_detection.api.service import Scorer
from fraud_detection.config import CostConfig, load_config
from fraud_detection.models.bundle import FraudModel


def create_app(model: FraudModel | None = None, costs: CostConfig | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # A joblib file can run code when loaded: only use one you trained yourself
        loaded = model or joblib.load(os.getenv("MODEL_PATH", "models/lightgbm-costed.joblib"))
        app.state.scorer = Scorer(loaded, costs or load_config().costs)
        yield

    app = FastAPI(title="Fraud detection", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict", response_model=Prediction)
    def predict(transaction: Transaction):
        try:
            return app.state.scorer.score(transaction)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    return app


app = create_app()
