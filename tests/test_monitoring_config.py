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


def test_alerts_are_routed_to_the_sink():
    """Prometheus sends to Alertmanager, Alertmanager to the alert-sink service, and the
    inhibit rule names only alerts that exist."""
    import yaml
    prom = yaml.safe_load((ROOT / "monitoring/prometheus.yml").read_text())
    am = yaml.safe_load((ROOT / "monitoring/alertmanager.yml").read_text())
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    rules = yaml.safe_load((ROOT / "monitoring/alerts.yml").read_text())
    names = {r["alert"] for g in rules["groups"] for r in g["rules"]}

    assert prom["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"] == ["alertmanager:9093"]
    assert "alertmanager" in compose and "alert-sink" in compose
    local = next(r for r in am["receivers"] if r["name"] == am["route"]["receiver"])
    hook = local["webhook_configs"][0]
    assert hook["url"] == "http://alert-sink:9095/alert" and hook["send_resolved"]
    assert "9095" in compose["alert-sink"]["command"]

    for rule in am["inhibit_rules"]:
        for m in rule["source_matchers"] + rule["target_matchers"]:
            pattern = re.fullmatch(r'\s*alertname\s*=~?\s*"?([^"]*)"?\s*', m).group(1)
            assert set(pattern.split("|")) <= names, pattern
