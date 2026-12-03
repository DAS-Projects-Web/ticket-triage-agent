import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import fake_server  # noqa: E402
from pii import redact  # noqa: E402
from retrieval import KeywordIndex, hybrid_search, stem  # noqa: E402

TICKETS = [json.loads(l) for l in (ROOT / "data/tickets/sample_tickets.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
CATS = {"billing", "technical", "account_access", "fraud_security", "feature_request", "other"}


def test_ticket_file_is_well_formed():
    assert len(TICKETS) >= 40
    assert len({t["id"] for t in TICKETS}) == len(TICKETS)
    kb_ids = {p.name[:6] for p in (ROOT / "data/kb").glob("KB-*.md")}
    for t in TICKETS:
        assert t["gold_category"] in CATS and t["gold_urgency"] in {"P1", "P2", "P3", "P4"}
        assert isinstance(t["gold_escalate"], bool) and t["subject"] and t["body"]
        assert t["gold_article"] is None or t["gold_article"] in kb_ids
    assert sum(t["gold_escalate"] for t in TICKETS) >= 10  # enough must-escalate cases to measure recall


def test_kb_articles_have_headers():
    files = sorted((ROOT / "data/kb").glob("*.md"))
    assert len(files) >= 20
    for f in files:
        lines = f.read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("id: KB-") and lines[1].startswith("title: ")


def test_pii_redaction():
    text, found = redact("Mail j.doe@x.example or call 555-201-7788. Card 4111 1111 1111 1111, card ending 4417.")
    assert "[EMAIL]" in text and "[PHONE]" in text and "[CARD]" in text and "4417" in text
    assert found == {"EMAIL": 1, "PHONE": 1, "CARD": 1}


def test_stemmer_and_keyword_search():
    assert stem("syncing") == stem("synced") == stem("syncs") == "sync"
    assert stem("notes") == "note"
    chunks = [{"article_id": "A", "title": "Refunds", "text": "refund within 14 days"},
              {"article_id": "B", "title": "Sync", "text": "notes not syncing, update the app"}]
    idx = KeywordIndex([c["title"] + " " + c["text"] for c in chunks])
    hits = hybrid_search("my notes stopped syncing", chunks, idx, k=2)
    assert hits[0]["article_id"] == "B" and 0 < hits[0]["score"] < 1


@pytest.fixture
def env(tmp_path, monkeypatch):
    srv, url = fake_server.start()
    monkeypatch.setenv("LLM_BASE_URL", url)
    monkeypatch.setenv("CHAT_MODEL", "qwen/qwen3-8b")
    monkeypatch.setenv("TTA_DATA_DIR", str(tmp_path))
    yield url, tmp_path
    srv.shutdown()


def _run(args, cwd=ROOT):
    return subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True, env=os.environ.copy(), timeout=120)


def test_discovery_splits_chat_and_embedding_models(env):
    import discover
    url, chat, embed = discover.find_server(env[0])
    assert url == env[0] and "qwen/qwen3-8b" in chat and embed == ["text-embedding-nomic-embed-text-v1.5"]
    pick = discover.recommend(chat, embed, {"ram_gb": 16, "vram_gb": 8})
    assert pick["chat"] == "qwen/qwen3-8b" and "nomic" in pick["embed"]
    cpu = discover.recommend(["big-70b", "small-3b"], [], {"ram_gb": 8, "vram_gb": 0})
    assert cpu["chat"] == "small-3b" and cpu["embed"] == "" and cpu["timeout"] == 900


@pytest.mark.parametrize("embed", ["", "text-embedding-nomic-embed-text-v1.5"])
def test_batch_run_end_to_end(env, monkeypatch, embed):
    monkeypatch.setenv("EMBED_MODEL", embed)
    p = _run(["src/run_batch.py", "--limit", "12"])
    assert p.returncode == 0, p.stderr + p.stdout
    out = env[1] / "results"
    rows = [json.loads(l) for l in (out / "triage_results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 12
    by_id = {r["ticket_id"]: r for r in rows}
    assert by_id["T-003"]["escalate"] and by_id["T-003"]["category"] == "fraud_security"
    assert any("risk keywords" in x for x in by_id["T-009"]["escalation_reasons"])
    assert by_id["T-011"]["citations"] and not by_id["T-011"]["invalid_citations"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n"] == 12 and summary["escalation_recall"] is not None
    assert (out / "report.html").read_text(encoding="utf-8").startswith("<!doctype html>")
    if embed:
        assert (env[1] / "data" / "index.json").exists()
    p = _run(["src/evaluate.py"])
    assert p.returncode == 0 and "Escalation recall" in p.stdout


def test_handoff_line_and_language_rule(env):
    import importlib
    import config
    importlib.reload(config)
    import kb as kb_mod
    import triage
    importlib.reload(kb_mod)
    importlib.reload(triage)
    kb = kb_mod.build(embed_model="")
    t = next(x for x in TICKETS if x["id"] == "T-013")
    r = triage.triage_ticket(t, kb)
    assert "HANDOFF" not in r["draft_reply"]
    assert any("requires a person: KB-001" in x for x in r["escalation_reasons"])
    r = triage.triage_ticket(next(x for x in TICKETS if x["id"] == "T-001"), kb)
    assert "HANDOFF" not in r["draft_reply"]
    assert not any("requires a person" in x for x in r["escalation_reasons"])
    r = triage.triage_ticket(next(x for x in TICKETS if x["id"] == "T-026"), kb)
    assert any("'es'" in x for x in r["escalation_reasons"])


def test_app_serves_ui_and_runs_a_ticket(env):
    port = 8899
    proc = subprocess.Popen([sys.executable, "src/app.py", "--no-browser", "--port", str(port)], cwd=ROOT,
                            env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base = f"http://127.0.0.1:{port}"

    def call(path, body=None):
        req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.read()
    try:
        for _ in range(50):
            try:
                html = call("/").decode()
                break
            except OSError:
                time.sleep(0.2)
        assert "Ticket Triage Agent" in html
        state = json.loads(call("/api/state"))
        assert state["server"] and len(state["tickets"]) >= 40 and len(state["articles"]) >= 20
        call("/api/triage", {"id": "T-003", "subject": "SOMEONE IS IN MY ACCOUNT",
                             "body": "a $60 charge I didn't make, lock my account"})
        for _ in range(100):
            job = json.loads(call("/api/job"))
            if not job["running"]:
                break
            time.sleep(0.1)
        assert job["error"] is None and job["single"]["escalate"]
    finally:
        try:
            call("/api/quit", {})
        except OSError:
            pass
        proc.wait(timeout=10)


def test_article_handoff_rules_match_the_labeled_cases():
    import re
    import kb as kb_mod
    rules = [(a["id"], a["handoff_if"]) for a in kb_mod.load_articles() if a["handoff_if"]]
    assert {r[0] for r in rules} == {"KB-001", "KB-005", "KB-006", "KB-014"}
    hits = {aid: [t["id"] for t in TICKETS if re.search(rx, (t["subject"] + " " + t["body"]).lower())]
            for aid, rx in rules}
    assert hits["KB-001"] == ["T-013", "T-039"]          # refunds over $100 or after 14 days
    assert "T-001" not in hits["KB-001"] and "T-011" not in hits["KB-001"]  # within 14 days: AI can answer
    assert hits["KB-014"] == ["T-021"] and "T-020" not in hits["KB-014"]   # lost access vs. a normal change
    for ids in hits.values():
        assert all(next(t for t in TICKETS if t["id"] == i)["gold_escalate"] for i in ids)


def test_invented_menu_steps_are_caught():
    import kb as kb_mod
    from triage import unsupported_steps
    arts = {a["id"]: a for a in kb_mod.load_articles()}
    hits = [{"text": arts[i]["body"]} for i in ("KB-001", "KB-022", "KB-008")]
    # From a real run on T-007: the cancel article was not retrieved and the model made up a path.
    made_up = "1. Log in to your Admin Console. 2. Go to Members > Cancel Subscription. [KB-001]"
    assert unsupported_steps(made_up, hits) == ["Members > Cancel"]
    real = [{"text": arts["KB-002"]["body"]}]
    assert unsupported_steps("Open Settings > Billing, then select Cancel plan. [KB-002]", real) == []
    assert unsupported_steps("Open Settings > Billing > Cancel plan. [KB-002]", real) == []
