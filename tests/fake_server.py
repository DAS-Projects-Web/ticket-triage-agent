"""A fake OpenAI-compatible server for offline tests (and UI checks).

It mimics LM Studio: /v1/models, /api/v0/models with model types, rejects response_format=json_object,
and answers the triage prompts with simple keyword rules. Its answers are NOT a real model's.
"""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS = [("qwen/qwen3-8b", "llm"), ("llama-3.2-3b-instruct", "llm"),
          ("text-embedding-nomic-embed-text-v1.5", "embeddings")]


def classify(prompt):
    t = prompt.split("TICKET SUBJECT:")[1].lower()
    rules = [("fraud_security", "P1", ("didn't make", "never been", "lock my account", "code i just")),
             ("account_access", "P2", ("log in", "login", "2fa", "password", "iniciar")),
             ("feature_request", "P4", ("would love", "any plans", "api")),
             ("billing", "P3", ("refund", "charge", "plan", "invoice", "card", "team"))]
    cat, urg = "technical", "P3"
    for c, u, words in rules:
        if any(w in t for w in words):
            cat, urg = c, u
            break
    lang = "es" if "hola" in t else "en"
    human = any(w in t for w in ("real person", "manager", "chargeback"))
    return json.dumps({"category": cat, "urgency": urg, "sentiment": "angry" if "!" in t else "neutral",
                       "wants_human": human, "language": lang, "confidence": 0.9, "summary": "Fake summary."})


def draft(prompt):
    ids = re.findall(r"^\[(KB-\d{3})\]", prompt, flags=re.M)
    first = ids[0] if ids else "KB-000"
    text = f"Hi there,\n\nThanks for reaching out. Here's what to do [{first}].\n\n1. Follow the steps in the article [{first}].\n\nBest,\nNimbus Support"
    if "HANDOFF: [KB-xxx]" in prompt and ("$3,400" in prompt or "September" in prompt):
        text += "\nHANDOFF: [KB-001]"
    else:  # like a small real model: tacks on a made-up handoff reason that must be ignored
        text += "\nHANDOFF: customer seems to need help"
    return text


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        out = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def do_GET(self):
        if self.path.endswith("/v1/models"):
            return self._json(200, {"data": [{"id": m} for m, _ in MODELS]})
        if self.path.endswith("/api/v0/models"):
            return self._json(200, {"data": [{"id": m, "type": t} for m, t in MODELS]})
        self._json(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/embeddings"):
            vecs = []
            for i, text in enumerate(body["input"]):
                words = re.findall(r"[a-z]+", text.lower())
                v = [0.0] * 64
                for w in words:
                    v[hash(w) % 64] += 1.0
                vecs.append({"index": i, "embedding": v})
            return self._json(200, {"data": vecs})
        if body.get("response_format", {}).get("type") == "json_object":
            return self._json(400, {"error": "response_format.type must be json_schema or text"})
        prompt = body["messages"][-1]["content"]
        if "TICKET SUBJECT:" in prompt:
            text = "<think>hmm</think>```json\n" + classify(prompt) + "\n```"
        elif "HELP ARTICLES:" in prompt:
            text = draft(prompt)
        else:
            text = ("Issue: see ticket\nCustomer state: not mentioned\nWhy escalated: rules fired\n"
                    "Suggested next step: review the account")
        self._json(200, {"choices": [{"message": {"role": "assistant", "content": text}}]})


def start(port=0):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1"


if __name__ == "__main__":
    import sys
    import time
    s, url = start(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    print(url, flush=True)
    while True:
        time.sleep(3600)
