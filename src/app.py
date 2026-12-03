"""Desktop-style app: a local web page to triage tickets, run the whole queue, and see the scorecard.

    python src/app.py            # opens http://127.0.0.1:8770 in your browser
    python src/app.py --no-browser --port 9000

This is also the entry point of the portable builds (Windows .exe, Linux AppImage).
Standard library plus `requests`; it only listens on 127.0.0.1, so nothing leaves this computer.
"""
import argparse
import json
import threading
import time
import traceback
import webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import config
import discover
import kb as kb_mod
from evaluate import load_jsonl, score
from llm import LLMError
from run_batch import run
from triage import triage_ticket


def short_path(p):
    """Show a folder with the home directory as ~, so screenshots don't reveal the username."""
    p = Path(p)
    try:
        return str(Path("~") / p.relative_to(Path.home()))
    except ValueError:
        return str(p)


UI_FILE = config.RESOURCE_DIR / "src" / "ui.html"


class Job:
    """The one run (single ticket or batch) that can be in progress at a time."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset("idle")
        self.running = False

    def reset(self, kind):
        self.kind, self.step, self.log, self.results = kind, "", [], []
        self.single, self.metrics, self.error = None, None, None
        self.total, self.stop, self.started = 0, False, time.time()

    def write(self, line):
        with self.lock:
            self.log.append(line)
            del self.log[:-300]

    def snapshot(self, since=0):
        with self.lock:
            return {"running": self.running, "kind": self.kind, "step": self.step, "log": self.log[-60:],
                    "results": self.results[since:], "count": len(self.results), "total": self.total,
                    "single": self.single, "metrics": self.metrics, "error": self.error,
                    "elapsed": round(time.time() - self.started, 1)}


JOB = Job()


def _guard(fn):
    try:
        fn()
    except InterruptedError as e:
        JOB.error = str(e)
    except (LLMError, SystemExit) as e:
        JOB.error = str(e)
    except Exception as e:  # show anything unexpected in the UI instead of dying silently
        JOB.error = f"{type(e).__name__}: {e}"
        JOB.write(traceback.format_exc())
    finally:
        JOB.running = False
        JOB.step = "done"


def start_single(ticket):
    JOB.reset("single")
    JOB.running = True

    def work():
        if not config.CHAT_MODEL:
            raise SystemExit("No chat model selected. Open Settings, scan for LM Studio and pick a model.")
        JOB.step = "index"
        kb = kb_mod.build(log=JOB.write)

        def on_step(name):
            JOB.step = name
        JOB.single = triage_ticket(ticket, kb, on_step=on_step)
    threading.Thread(target=_guard, args=(work,), daemon=True).start()


def start_batch(limit):
    JOB.reset("batch")
    JOB.running = True
    tickets = load_jsonl(config.SAMPLE_TICKETS)
    if limit:
        tickets = tickets[:limit]
    JOB.total = len(tickets)

    def work():
        def on_result(r):
            with JOB.lock:
                JOB.results.append(r)
        _, JOB.metrics = run(tickets, log=JOB.write, on_result=on_result, should_stop=lambda: JOB.stop)
    threading.Thread(target=_guard, args=(work,), daemon=True).start()


def last_run():
    """Results and metrics from the most recent batch run on disk (so the scorecard survives restarts)."""
    path = config.RESULTS_DIR / "triage_results.jsonl"
    if not path.exists():
        return [], None
    results = load_jsonl(path)
    return results, score(load_jsonl(config.SAMPLE_TICKETS), results)


def state(scan_url=None):
    url, chat_models, embed_models = discover.find_server(scan_url or config.BASE_URL)
    specs = discover.device_report()
    pick = discover.recommend(chat_models, embed_models, specs) if chat_models else {}
    return {
        "specs": specs, "server": url, "chat_models": chat_models, "embed_models": embed_models,
        "suggested": pick,
        "config": {"base_url": config.BASE_URL, "chat": config.CHAT_MODEL, "embed": config.EMBED_MODEL,
                   "timeout": config.TIMEOUT, "min_confidence": config.MIN_CONFIDENCE,
                   "min_retrieval_score": config.MIN_RETRIEVAL_SCORE,
                   "min_keyword_score": config.MIN_KEYWORD_SCORE},
        "articles": [{"id": a["id"], "title": a["title"]} for a in kb_mod.load_articles()],
        "tickets": load_jsonl(config.SAMPLE_TICKETS),
        "categories": config.CATEGORIES, "slas": config.URGENCIES,
        "report": (config.RESULTS_DIR / "report.html").exists(),
        "data_dir": short_path(config.DATA_DIR),
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            return self._send(200, UI_FILE.read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/state":
            return self._send(200, state())
        if u.path == "/api/job":
            since = int((dict(p.split("=") for p in u.query.split("&") if "=" in p)).get("since", 0))
            return self._send(200, JOB.snapshot(since))
        if u.path == "/api/last":
            results, metrics = last_run()
            return self._send(200, {"results": results, "metrics": metrics})
        if u.path == "/report.html":
            p = config.RESULTS_DIR / "report.html"
            if p.exists():
                return self._send(200, p.read_bytes(), "text/html; charset=utf-8")
        self._send(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self._body()
        except ValueError:
            return self._send(400, {"error": "bad JSON"})
        if path == "/api/scan":
            return self._send(200, state(body.get("url") or None))
        if path == "/api/settings":
            if not (body.get("base_url") and body.get("chat")):
                return self._send(400, {"error": "Choose a server and a chat model."})
            try:
                config.save({"LLM_BASE_URL": body["base_url"], "CHAT_MODEL": body["chat"],
                             "EMBED_MODEL": body.get("embed") or "",
                             "LLM_TIMEOUT": int(body.get("timeout") or 600),
                             "MIN_CONFIDENCE": float(body.get("min_confidence", config.MIN_CONFIDENCE)),
                             "MIN_RETRIEVAL_SCORE": float(body.get("min_retrieval_score", config.MIN_RETRIEVAL_SCORE)),
                             "MIN_KEYWORD_SCORE": float(body.get("min_keyword_score", config.MIN_KEYWORD_SCORE))})
            except (TypeError, ValueError):
                return self._send(400, {"error": "Timeout and thresholds must be numbers."})
            return self._send(200, {"ok": True})
        if path in ("/api/triage", "/api/batch"):
            if JOB.running:
                return self._send(409, {"error": "A run is already in progress."})
            if not config.CHAT_MODEL:
                return self._send(400, {"error": "Pick and save a chat model in Settings first."})
            if path == "/api/triage":
                if not (body.get("subject") or body.get("body")):
                    return self._send(400, {"error": "Type a subject or message first."})
                start_single({"id": body.get("id") or "NEW", "subject": body.get("subject", ""),
                              "body": body.get("body", "")})
            else:
                start_batch(int(body.get("limit") or 0))
            return self._send(200, {"ok": True})
        if path == "/api/stop":
            JOB.stop = True
            return self._send(200, {"ok": True})
        if path == "/api/quit":
            JOB.stop = True
            self._send(200, {"ok": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        self._send(404, {"error": "not found"})


def main():
    ap = argparse.ArgumentParser(description="Ticket Triage Agent app")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    server = None
    for port in range(args.port, args.port + 20):  # skip ports that are already taken
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if server is None:
        raise SystemExit("No free port found.")
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Ticket Triage Agent is running at {url}")
    print(f"Settings and results are saved in {config.DATA_DIR}")
    print("Close this window (or press Ctrl+C) to quit.")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
