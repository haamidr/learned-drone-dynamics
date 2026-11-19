"""A local receiver for Alertmanager's webhook: every alert it sends, as one line of JSON.

    python -m src.alert_sink --port 9095 --log data/alerts.jsonl

In the compose stack Alertmanager routes every alert here (monitoring/alertmanager.yml), so a
notification can be seen and checked without a Slack workspace or a mail server; the README
shows how to add those. Standard library only, so it runs in the API image.

Each line: received (UTC), status (firing or resolved), alertname, severity, summary,
startsAt, endsAt.
"""
import argparse
import json
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MAX_BODY = 1 << 20  # Alertmanager batches are small; refuse anything larger


def records(payload, received=None):
    """Alertmanager webhook payload (version 4) -> one flat record per alert."""
    received = received or datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = []
    for a in payload.get("alerts", []):
        labels, notes = a.get("labels", {}), a.get("annotations", {})
        out.append({"received": received, "status": a.get("status", payload.get("status")),
                    "alertname": labels.get("alertname"), "severity": labels.get("severity"),
                    "summary": notes.get("summary"), "startsAt": a.get("startsAt"),
                    "endsAt": a.get("endsAt")})
    return out


def make_handler(log_path):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # health check
            self._reply(200, b"ok\n")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if self.path != "/alert" or not 0 < n <= MAX_BODY:
                return self._reply(404 if self.path != "/alert" else 413, b"")
            try:
                recs = records(json.loads(self.rfile.read(n)))
            except (ValueError, AttributeError):
                return self._reply(400, b"not an Alertmanager webhook payload\n")
            with lock:
                if log_path:
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.writelines(json.dumps(r) + "\n" for r in recs)
                for r in recs:
                    print(f"{r['received']}  {r['status'].upper():8} {r['alertname']} "
                          f"({r['severity']}): {r['summary']}", flush=True)
            self._reply(200, b"ok\n")

        def _reply(self, code, body):
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # one line per alert is printed above; no access log
            pass

    return Handler


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=9095)
    p.add_argument("--log", default="data/alerts.jsonl", help="append alerts here ('' to only print)")
    args = p.parse_args(argv)
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.log))
    print(f"alert sink on :{args.port}, logging to {args.log or 'stdout only'}", file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
