import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
import pandas as pd

from demo import drift_messages, messages
import service

ROOT = Path(__file__).resolve().parent


def verify():
    predictions = pd.read_csv(ROOT / "results/predictions.csv").set_index("window")
    expected = json.loads((ROOT / "results/drift_summary.json").read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="verify-", dir=ROOT) as folder:
        service.DB = Path(folder) / "journal.db"
        with TestClient(service.app) as client:
            example = list(messages(ROOT / "data/raw.csv", ["test-0005"], "example"))
            first = client.post("/events", json=example[0])
            assert first.status_code == 200 and not first.json()["complete"]
            assert client.post("/events", json=example[0]).json() == first.json()
            assert client.post("/events", json=dict(example[0], second=299)).status_code == 409
            assert client.post("/events", json=dict(example[0], index=99)).status_code == 422
            for event in reversed(example[1:]):
                response = client.post("/events", json=event)
                response.raise_for_status()
            decision = response.json()
            assert decision["alert"] and not decision["rule"]
            assert decision["features"]["denied"] == 3 and decision["features"]["setpoint"] == 6
            assert client.post("/events", json=example[0]).json() == decision
            assert len(client.get("/windows/example-test-0005").json()["events"]) == 15

            matched = 0
            for event in messages(ROOT / "data/raw.csv", predictions.index, "batch"):
                decision = service.accept(service.Event(**event))
                if decision["complete"]:
                    row = predictions.loc[event["window"].removeprefix("batch-")]
                    assert abs(decision["score"] - row.score) < 1e-12
                    assert decision["alert"] == bool(row.alert) and decision["rule"] == bool(row.rule)
                    matched += 1
            assert matched == 400
            for event in drift_messages("check", ("control", "changed")):
                service.accept(service.Event(**event))
            status = client.get("/status").json()
            assert status["windows"] == 721 and status["pending"] == 0
            for comparison in status["drift"]:
                name = comparison["series"].removeprefix("check-")
                assert abs(comparison["distance"] - expected[name]) < 1e-12
                assert comparison["alert"] == (name == "changed")
            assert len(status["drift"]) == 2
            assert "journal_windows_total 721" in client.get("/metrics").text
            print(json.dumps({"сверено_тестовых_окон": matched, "окно_пример": example[0]["window"],
                              "завершено_окон": status["windows"], "дрейф": status["drift"]},
                             ensure_ascii=False, indent=2))


if __name__ == "__main__":
    verify()
