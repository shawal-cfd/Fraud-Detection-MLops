"""Time /predict in process (no network) using real validation rows.

Also saves one fraudulent row to data/example_request.json so you can try it in /docs.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from fraud_detection.api.main import create_app
from fraud_detection.api.service import DERIVED
from fraud_detection.config import load_config

CORE = ["TransactionDT", "TransactionAmt", "card1", "addr1", "D1", "ProductCD"]
SKIP = {"TransactionID", "isFraud", *DERIVED}


def payload(row: pd.Series) -> dict:
    clean = {
        k: (v.item() if isinstance(v, np.generic) else v)
        for k, v in row.items()
        if k not in SKIP and pd.notna(v)
    }
    body = {k: clean.pop(k) for k in CORE if k in clean}
    return body | {"features": clean}


def main(requests: int = 500) -> None:
    data = load_config().data.processed_dir.parent
    val = pd.read_parquet(data / "features" / "val.parquet")
    fraud = val[val["isFraud"] == 1].iloc[0]
    (data / "example_request.json").write_text(json.dumps(payload(fraud), indent=2))

    bodies = [payload(row) for _, row in val.head(requests).iterrows()]
    times = []
    with TestClient(create_app()) as client:
        client.post("/predict", json=bodies[0]).raise_for_status()  # warm-up, not timed
        for body in bodies:
            start = time.perf_counter()
            response = client.post("/predict", json=body)
            times.append((time.perf_counter() - start) * 1000)
            response.raise_for_status()

    p50, p95 = np.percentile(times, [50, 95])
    line = f"requests={len(times)} p50={p50:.1f}ms p95={p95:.1f}ms target: p95 < 50ms"
    print(line)
    note = "In process, no network, on the machine that ran `make benchmark`."
    Path("docs/latency.md").write_text(f"# Latency\n\n{note}\n\n{line}\n")


if __name__ == "__main__":
    main()
