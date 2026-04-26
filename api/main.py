from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from fastapi import FastAPI
except ImportError as exc:
    raise ImportError("缺少 FastAPI。请先运行: pip install fastapi uvicorn") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.predict import predict_dataframe

app = FastAPI(title="SLG+RPG Churn Warning API")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: dict[str, Any]) -> dict[str, Any]:
    users_payload = payload.get("users", payload.get("user"))
    if users_payload is None:
        return {"error": "payload must include 'user' or 'users'"}
    users = pd.DataFrame(users_payload if isinstance(users_payload, list) else [users_payload])
    events_payload = payload.get("events")
    events = pd.DataFrame(events_payload) if events_payload else None
    result = predict_dataframe(users, events)
    return {"predictions": result.to_dict(orient="records")}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=False)
