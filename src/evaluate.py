"""Score triage results against the gold labels in the ticket file.

Usage: python src/evaluate.py [tickets.jsonl] [results/triage_results.jsonl]
"""
import json
import sys
from collections import Counter
from pathlib import Path

import config


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def score(tickets, results):
    """Return a dict of metrics. Only tickets that have gold labels and a result are scored."""
    gold = {t["id"]: t for t in tickets if "gold_category" in t}
    pred = {r["ticket_id"]: r for r in results}
    ids = [i for i in gold if i in pred]
    n = len(ids)
    if not n:
        return {"n": 0}
    pct = lambda a, b: round(100 * a / b) if b else None  # noqa: E731
    order = list(config.URGENCIES)
    cat_ok = sum(pred[i]["category"] == gold[i]["gold_category"] for i in ids)
    urg_ok = sum(pred[i]["urgency"] == gold[i]["gold_urgency"] for i in ids)
    urg_close = sum(abs(order.index(pred[i]["urgency"]) - order.index(gold[i]["gold_urgency"])) <= 1 for i in ids)
    tp = [i for i in ids if pred[i]["escalate"] and gold[i]["gold_escalate"]]
    fp = [i for i in ids if pred[i]["escalate"] and not gold[i]["gold_escalate"]]
    fn = [i for i in ids if not pred[i]["escalate"] and gold[i]["gold_escalate"]]
    cited = sum(bool(pred[i]["citations"]) and not pred[i].get("invalid_citations") for i in ids)
    auto = [i for i in ids if not pred[i]["escalate"]]
    with_art = [i for i in ids if gold[i].get("gold_article")]
    hit3 = sum(gold[i]["gold_article"] in [h["article_id"] for h in pred[i]["retrieved"]] for i in with_art)
    hit1 = sum(pred[i]["retrieved"][:1] and pred[i]["retrieved"][0]["article_id"] == gold[i]["gold_article"]
               for i in with_art)
    confusion = Counter((gold[i]["gold_category"], pred[i]["category"]) for i in ids)
    lat = [pred[i].get("latency_s", 0) for i in ids]
    return {
        "n": n,
        "category_accuracy": pct(cat_ok, n), "category_ok": cat_ok,
        "urgency_accuracy": pct(urg_ok, n), "urgency_ok": urg_ok, "urgency_within_one": pct(urg_close, n),
        "escalation_recall": pct(len(tp), len(tp) + len(fn)), "escalation_caught": len(tp),
        "escalation_needed": len(tp) + len(fn),
        "escalation_precision": pct(len(tp), len(tp) + len(fp)), "escalated": len(tp) + len(fp),
        "missed_escalations": fn, "unneeded_escalations": fp,
        "citation_rate": pct(cited, n), "cited": cited,
        "auto_handled_rate": pct(len(auto), n), "auto_handled": len(auto),
        "retrieval_hit1": pct(hit1, len(with_art)), "retrieval_hit3": pct(hit3, len(with_art)),
        "retrieval_n": len(with_art),
        "avg_latency_s": round(sum(lat) / len(lat), 1) if lat else None,
        "confusion": [{"gold": g, "pred": p, "count": c} for (g, p), c in sorted(confusion.items())],
        "category_mistakes": [{"id": i, "gold": gold[i]["gold_category"], "pred": pred[i]["category"]}
                              for i in ids if gold[i]["gold_category"] != pred[i]["category"]],
        "model": next((pred[i].get("model") for i in ids), ""),
        "search_mode": next((pred[i].get("search_mode") for i in ids), ""),
    }


def main():
    tickets = load_jsonl(sys.argv[1] if len(sys.argv) > 1 else config.SAMPLE_TICKETS)
    results = load_jsonl(sys.argv[2] if len(sys.argv) > 2 else config.RESULTS_DIR / "triage_results.jsonl")
    m = score(tickets, results)
    if not m["n"]:
        raise SystemExit("No scored tickets: do the ticket ids match the results?")
    print(f"Tickets scored:          {m['n']}  (model: {m['model']}, search: {m['search_mode']})")
    print(f"Category accuracy:       {m['category_ok']}/{m['n']} = {m['category_accuracy']}%")
    print(f"Urgency accuracy:        {m['urgency_ok']}/{m['n']} = {m['urgency_accuracy']}%  "
          f"(within one level: {m['urgency_within_one']}%)")
    print(f"Escalation recall:       {m['escalation_caught']}/{m['escalation_needed']} must-escalate tickets caught"
          + ("  <-- MISSED: " + ", ".join(m["missed_escalations"]) if m["missed_escalations"] else ""))
    print(f"Escalation precision:    {m['escalation_caught']}/{m['escalated']} escalations were needed")
    print(f"Drafts with citations:   {m['cited']}/{m['n']}")
    print(f"Auto-handled (no human): {m['auto_handled']}/{m['n']} = {m['auto_handled_rate']}%")
    print(f"Retrieval hit@1 / @3:    {m['retrieval_hit1']}% / {m['retrieval_hit3']}% of {m['retrieval_n']} tickets")
    if m["category_mistakes"]:
        print("\nCategory mistakes (gold -> predicted):")
        for x in m["category_mistakes"]:
            print(f"  {x['id']}: {x['gold']} -> {x['pred']}")


if __name__ == "__main__":
    main()
