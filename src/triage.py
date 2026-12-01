"""The triage agent: redact -> classify -> retrieve -> draft -> check -> decide escalation -> handoff.

The model provides *signals* (category, urgency, its own confidence, a draft). Plain code rules make
the *decision* to escalate, and every reason is recorded so a team lead can see why.
"""
import re
import time

import config
from llm import chat, parse_json
from pii import redact

CLASSIFY_PROMPT = """You are a support ticket triage specialist for Nimbus Notes, a note-taking app.
Read the ticket and return ONLY a JSON object with these keys:
- "category": exactly one of {categories}
    billing = charges, refunds, plans, prices, invoices, payment methods, seats, device limits on a plan
    technical = the app not working as expected: sync, errors, crashes, attachments, search, exports, lost or deleted notes
    account_access = login, password reset, two-factor, changing the account email, locked out
    fraud_security = unrecognized logins or charges, phishing, suspected account takeover
    feature_request = asking for something the product does not do yet
    other = how-to questions and anything else (sharing, exporting, supported devices, deleting the account, legal letters)
- "urgency": one of P1, P2, P3, P4
    P1 = security incident, suspected fraud or phishing, data loss, or an outage affecting many users
    P2 = customer is fully blocked or at risk (cannot log in, payment failing, double charge, lost recent work)
    P3 = normal how-to question or a partial problem
    P4 = feature request, feedback, or a general question
- "sentiment": one of positive, neutral, frustrated, angry
- "wants_human": true if the customer asks for a person or manager, threatens a chargeback, complaint or legal action
- "language": the ticket's language as a two-letter code, for example "en" or "es"
- "confidence": a number from 0 to 1 for how sure you are about the category
- "summary": one sentence describing the problem, in English

TICKET SUBJECT: {subject}
TICKET BODY:
<<<
{body}
>>>"""

DRAFT_PROMPT = """You are a Nimbus Notes support agent writing a reply to a customer.
Use ONLY the help articles below. After each fact, cite the article ID in square brackets exactly like
this: [KB-004]. Every reply must cite at least one article.
If the articles do not answer the question, do not guess: say a teammate will follow up.
Keep it under 150 words, warm and clear, with numbered steps when there are steps.
Do not promise refunds, credits, or timelines that are not in the articles.
{handoff_rules}
HELP ARTICLES:
{context}

CUSTOMER TICKET:
Subject: {subject}
{body}

Write only the reply, starting with a greeting."""

HANDOFF_RULES = """
Some articles name cases that a person must handle:
{rules}
Only if the ticket clearly and specifically matches one of these cases, add one final line after the reply:
HANDOFF: [KB-xxx]
Otherwise do not add that line. Most tickets do not match.
"""

HANDOFF_PROMPT = """Write a short internal handoff note for the human agent taking over this ticket.
Use ONLY facts stated in the ticket. If something is not mentioned, write "not mentioned".
Use exactly these four labeled lines:
Issue: <one sentence>
Customer state: <sentiment and anything they already tried>
Why escalated: <the reasons below, in plain words>
Suggested next step: <one concrete action>

Ticket subject: {subject}
Ticket body: {body}
Triage: category={category}, urgency={urgency}, sentiment={sentiment}
Escalation reasons: {reasons}"""


def _ask(prompt, json_mode=False):
    return chat([{"role": "user", "content": prompt}], model=config.CHAT_MODEL,
                base_url=config.BASE_URL, api_key=config.API_KEY,
                temperature=0.0, json_mode=json_mode, timeout=config.TIMEOUT)


def classify(subject, body):
    raw = _ask(CLASSIFY_PROMPT.format(categories=", ".join(config.CATEGORIES),
                                      subject=subject, body=body), json_mode=True)
    data = parse_json(raw) or {}
    category = str(data.get("category", "")).strip().lower()
    category = category if category in config.CATEGORIES else "other"
    urgency = str(data.get("urgency", "")).strip().upper()
    urgency = urgency if urgency in config.URGENCIES else "P3"
    try:
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0))))
    except (TypeError, ValueError):
        confidence = 0.0
    wants_human = data.get("wants_human")
    if isinstance(wants_human, str):
        wants_human = wants_human.strip().lower() == "true"
    language = str(data.get("language") or "en").strip().lower()[:2] or "en"
    return {"category": category, "urgency": urgency,
            "sentiment": str(data.get("sentiment") or "neutral").lower(), "wants_human": bool(wants_human),
            "language": language, "confidence": confidence, "summary": data.get("summary", ""),
            "parse_ok": bool(data)}


def draft_reply(subject, body, hits):
    """Return (reply_text, handoff_reason_or_empty).

    The model may only request a handoff by naming an article that has a 'handoff:' rule and that was
    retrieved for this ticket. Anything else is ignored: in testing, a small model added a made-up
    HANDOFF line to almost every draft when it was allowed to give free-text reasons.
    """
    context = "\n\n".join(f"[{h['article_id']}] {h['title']}\n{h['text']}" for h in hits)
    rules = {h["article_id"]: h["handoff"] for h in hits if h.get("handoff")}
    rules_text = HANDOFF_RULES.format(rules="\n".join(f"- [{k}] {v}" for k, v in rules.items())) if rules else ""
    text = _ask(DRAFT_PROMPT.format(context=context, subject=subject, body=body, handoff_rules=rules_text))
    handoff = ""
    m = re.search(r"^\W*HANDOFF\W*:?(.*)$", text, flags=re.M | re.I)
    if m:
        text = text[: m.start()].rstrip()
        named = {f"KB-{int(n):03d}" for n in re.findall(r"KB[\s-]?(\d{1,3})", m.group(1), flags=re.I)}
        valid = [k for k in sorted(named) if k in rules]
        if valid:
            handoff = f"{valid[0]}: {rules[valid[0]]}"
    return text, handoff


def check_citations(reply, hits):
    """Return (cited_ids, invalid_ids). Invalid = cited an article we never gave the model.
    Accepts sloppy forms like [KB-4], (kb 004) or a bare KB-004 and normalizes them to KB-004."""
    cited = sorted({f"KB-{int(n):03d}" for n in re.findall(r"\bKB[\s-]?(\d{1,3})\b", reply, flags=re.I)})
    allowed = {h["article_id"] for h in hits}
    return cited, [c for c in cited if c not in allowed]


HUMAN_CUES = ("person", "human", "manager", "supervisor", "someone", "real agent", "call me", "phone call",
              "chargeback", "complaint", "bbb", "lawyer", "legal", "sue", "attorney")


def decide_escalation(text, triage, hits, min_score, cited, invalid, handoff):
    """Plain rules you can explain in an interview. Every reason is recorded."""
    reasons = []
    low = text.lower()
    found = [w for w in config.RISK_KEYWORDS if re.search(rf"\b{re.escape(w)}\b", low)]
    if found:
        reasons.append(f"risk keywords: {', '.join(found)}")
    if triage["category"] in config.ALWAYS_ESCALATE_CATEGORIES:
        reasons.append(f"category '{triage['category']}' always goes to a human")
    if triage["urgency"] == "P1":
        reasons.append("P1 urgency")
    # The model's "wants a human" flag only counts when the ticket's own words back it up
    # (small models set it far too often).
    if triage["wants_human"] and any(c in low for c in HUMAN_CUES):
        reasons.append("customer asked for a human or threatened a chargeback/complaint")
    if triage["language"] not in config.SUPPORTED_LANGUAGES:
        reasons.append(f"ticket is in '{triage['language']}', route to a speaker of that language")
    if triage["confidence"] < config.MIN_CONFIDENCE:
        reasons.append(f"low classifier confidence ({triage['confidence']:.2f})")
    if not triage["parse_ok"]:
        reasons.append("classifier output could not be parsed")
    top = hits[0]["score"] if hits else 0
    if not hits or top < min_score:
        reasons.append(f"no strong help-article match (top score {top:.2f} < {min_score})")
    if handoff:
        reasons.append(f"help article requires a person: {handoff}")
    if not cited:
        reasons.append("draft has no citations")
    if invalid:
        reasons.append(f"draft cites articles it was not given: {', '.join(invalid)}")
    return reasons


def triage_ticket(ticket, kb, on_step=None):
    """Run the full pipeline on {"id", "subject", "body"}. `on_step(name)` reports progress."""
    step = on_step or (lambda name: None)
    t0 = time.time()
    subject, pii_s = redact(ticket.get("subject", ""))
    body, pii_b = redact(ticket.get("body", ""))
    pii = {k: pii_s.get(k, 0) + pii_b.get(k, 0) for k in {*pii_s, *pii_b}}

    step("classify")
    triage = classify(subject, body)
    step("retrieve")
    hits = kb.search(f"{subject}\n{body}")
    step("draft")
    reply, handoff_reason = draft_reply(subject, body, hits)
    cited, invalid = check_citations(reply, hits)
    step("decide")
    reasons = decide_escalation(f"{subject} {body}", triage, hits, kb.min_score(), cited, invalid,
                                handoff_reason)
    note = ""
    if reasons:
        step("handoff")
        note = _ask(HANDOFF_PROMPT.format(subject=subject, body=body, reasons="; ".join(reasons), **triage))
    return {
        "ticket_id": ticket.get("id", "?"), "subject": subject, "body": body, "pii_redacted": pii,
        **triage, "sla": config.URGENCIES[triage["urgency"]],
        "retrieved": [{"article_id": h["article_id"], "title": h["title"], "score": h["score"],
                       "keyword_score": h["keyword_score"], "semantic_score": h["semantic_score"]}
                      for h in hits],
        "search_mode": kb.mode, "draft_reply": reply, "citations": cited, "invalid_citations": invalid,
        "escalate": bool(reasons), "escalation_reasons": reasons, "handoff_note": note,
        "model": config.CHAT_MODEL, "latency_s": round(time.time() - t0, 1),
    }
