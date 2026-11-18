"""The Grafana dashboard and the Prometheus alert rules only use metrics the API exposes."""
import json
import re
from pathlib import Path

from src.monitor import LiveMonitor

ROOT = Path(__file__).resolve().parents[1]
METRIC = re.compile(r"\bdrone_[a-z_]+")


def exposed():
    mon = LiveMonitor(block=10, ref_blocks=2)
    mon.set_model("m", [1.0] * 6)
    names = set()
    for line in mon.prometheus().splitlines():
        if line.startswith("# TYPE "):
            name, kind = line.split()[2:4]
            names.add(name)
            if kind == "histogram":
                names |= {name + s for s in ("_bucket", "_sum", "_count")}
    return names


def used_in(text):
    return set(METRIC.findall(text))


def test_dashboard_uses_only_exposed_metrics():
    dash = json.loads((ROOT / "monitoring/grafana/dashboards/drone.json").read_text())
    exprs = [t["expr"] for p in dash["panels"] for t in p["targets"]]
    exprs += [a["expr"] for a in dash["annotations"]["list"]]
    used = used_in("\n".join(exprs))
    assert used and used <= exposed(), used - exposed()
    assert all(p["datasource"]["uid"] == "prometheus" for p in dash["panels"])


def test_alert_rules_use_only_exposed_metrics():
    used = used_in((ROOT / "monitoring/alerts.yml").read_text())
    assert len(used) >= 4 and used <= exposed(), used - exposed()


def test_prometheus_scrapes_the_api_service():
    cfg = (ROOT / "monitoring/prometheus.yml").read_text()
    compose = (ROOT / "docker-compose.yml").read_text()
    assert '"api:8000"' in cfg and "\n  api:\n" in compose
