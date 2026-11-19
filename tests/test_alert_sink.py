"""The Alertmanager webhook receiver: payload parsing and the HTTP round trip."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from src.alert_sink import make_handler, records

PAYLOAD = {  # an Alertmanager webhook (version 4), as sent in the compose stack
    "version": "4", "status": "firing", "receiver": "local", "groupKey": "{}:{alertname=\"DroneModelDrift\"}",
    "alerts": [{"status": "firing", "labels": {"alertname": "DroneModelDrift", "severity": "warning"},
                "annotations": {"summary": "Prediction error above the calibrated threshold"},
                "startsAt": "2026-11-19T22:07:46.503Z", "endsAt": "0001-01-01T00:00:00Z"},
               {"status": "resolved", "labels": {"alertname": "DroneApiDown", "severity": "critical"},
                "annotations": {"summary": "The /predict API is not answering scrapes"},
                "startsAt": "2026-11-19T22:08:41Z", "endsAt": "2026-11-19T22:09:46Z"}],
}


def test_records_one_per_alert():
    recs = records(PAYLOAD, received="t")
    assert [(r["status"], r["alertname"], r["severity"]) for r in recs] == [
        ("firing", "DroneModelDrift", "warning"), ("resolved", "DroneApiDown", "critical")]
    assert recs[0]["summary"].startswith("Prediction error") and recs[1]["endsAt"].startswith("2026")
    assert records({"alerts": []}) == []


@pytest.fixture
def sink(tmp_path):
    log = tmp_path / "alerts.jsonl"
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(str(log)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", log
    server.shutdown()
    server.server_close()


def post(url, body):
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=5).status
    except urllib.error.HTTPError as e:
        return e.code


def test_sink_logs_alerts(sink):
    url, log = sink
    assert urllib.request.urlopen(url + "/", timeout=5).status == 200  # health check
    assert post(url + "/alert", json.dumps(PAYLOAD).encode()) == 200
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["alertname"] for r in lines] == ["DroneModelDrift", "DroneApiDown"]


def test_sink_rejects_bad_requests(sink):
    url, log = sink
    assert post(url + "/alert", b"not json") == 400
    assert post(url + "/elsewhere", b"{}") == 404
    assert post(url + "/alert", b"[1, 2]") == 400  # JSON, but not a payload
    assert not log.exists()
