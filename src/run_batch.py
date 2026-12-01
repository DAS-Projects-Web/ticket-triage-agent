"""Triage a file of tickets and score it against gold labels.

Usage: python src/run_batch.py [data/tickets/sample_tickets.jsonl] [--limit N]
Writes results/triage_results.jsonl, results/summary.json and results/report.html.
"""
import argparse
import json

import config
import kb as kb_mod
from evaluate import load_jsonl, score
from report import write_report
from triage import triage_ticket


def run(tickets, log=print, on_result=None, should_stop=lambda: False):
    if not config.CHAT_MODEL:
        raise SystemExit("No chat model configured or found. Start LM Studio's server and load a model.")
    kb = kb_mod.build(log=log)
    log(f"Search mode: {kb.mode}. Chat model: {config.CHAT_MODEL}")
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    out = config.RESULTS_DIR / "triage_results.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for i, t in enumerate(tickets, 1):
            if should_stop():
                raise InterruptedError("Stopped.")
            r = triage_ticket(t, kb)
            results.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            flag = "ESCALATE" if r["escalate"] else "auto-draft"
            log(f"[{i}/{len(tickets)}] {r['ticket_id']}: {r['category']:<16} {r['urgency']}  {flag:<10} ({r['latency_s']}s)")
            if on_result:
                on_result(r)
    metrics = score(tickets, results)
    (config.RESULTS_DIR / "summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_report(tickets, results, metrics, config.RESULTS_DIR / "report.html")
    log(f"Wrote {out}, summary.json and report.html")
    return results, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tickets", nargs="?", default=str(config.SAMPLE_TICKETS))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    tickets = load_jsonl(args.tickets)
    if args.limit:
        tickets = tickets[: args.limit]
    _, m = run(tickets)
    if m.get("n"):
        print(f"\nCategory {m['category_accuracy']}% | urgency {m['urgency_accuracy']}% | "
              f"escalation recall {m['escalation_recall']}% | precision {m['escalation_precision']}% | "
              f"auto-handled {m['auto_handled_rate']}%")


if __name__ == "__main__":
    main()
