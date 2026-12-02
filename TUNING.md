# Labels and tuning notes

## How the gold labels were decided

The 40 tickets in `data/tickets/sample_tickets.jsonl` carry the answer a support lead would give:
category, urgency and whether a human must handle it (`gold_escalate`). `gold_article` is the help
article that answers the ticket, or `null` when none does.

Label rules, so the numbers mean something:

- **Escalate** when: suspected fraud, phishing or account takeover; data loss; the customer asks for a
  person, threatens a chargeback, complaint or legal action; the help center says a person must act
  (refunds over $100 or after 14 days, identity verification); no article covers the request
  (feature requests, legal letters); the ticket isn't in English; a duplicate charge.
- **Don't escalate** when an article fully covers the fix, even if the customer is blocked (T-004
  is P2 but the password-reset article solves it).
- **Urgency:** P1 = security incident, phishing, data loss, outage for many; P2 = blocked or at risk
  (can't log in, payment failing, double charge, just lost work); P3 = how-to or partial problem;
  P4 = feature requests and general questions.
- Feature requests are escalated: there's no article to ground a reply, and product should see them.

Judgment calls are normal. Writing the rules down is what makes disagreements discussable.

## Search and the "no strong match" threshold

Measured with keyword search only (no model needed), on the 31 tickets that have a `gold_article`:

| | Result |
|---|---|
| Right article ranked #1 | 25 / 31 |
| Right article in the top 3 | 31 / 31 |

Keyword match strength of the best article (squashed BM25, 0 to 1):

- Tickets that an article answers: mostly 0.44 to 0.74, with two low ones (T-012 at 0.39, T-034 at 0.37).
- Tickets no article covers: 0 to 0.52.

The two groups overlap, so no threshold is perfect. `MIN_KEYWORD_SCORE = 0.4` escalates three
uncovered tickets (T-025, T-026, T-037) and over-escalates two covered ones (T-012, T-034). That
trade is deliberate: over-escalating costs a few minutes of a person's time; under-escalating
costs a customer. The other rules catch the uncovered tickets that score above 0.4.

With an embedding model the gate uses cosine similarity instead (`MIN_RETRIEVAL_SCORE = 0.6`, the
level where nomic-embed-text separated real matches from unrelated ones in the original tests).

## Changes and why

- **Added a "help article requires a person" rule.** Refunds over $100 or after 14 days (T-013,
  T-039) and lost-email identity checks (T-021) were fully covered by an article, so nothing else
  fired. The draft step now ends with `HANDOFF: <reason>` when the article says a person must act.
- **Added a language rule.** T-026 (Spanish) would otherwise get an English draft.
- **Risk words now match whole words**, and "charged twice", "double charged", "manager" and "BBB"
  were added after T-025 and T-029.
- **Masked PII before the model** sees anything: T-021 contains an email and a phone number.
- **Stemming and unit handling in keyword search** ("syncing" matches "sync", "20 amp" matches "20 A").

## Real model runs

**Run 1: Llama 3.1 8B + nomic embeddings, 40 tickets (about 24 s per ticket on a laptop with a 4 GB GPU).**
Category 92%, urgency 70% (95% within one level), escalation recall 100% (16/16), but precision only
40%: **every** ticket was escalated, so nothing was auto-handled.

Why: the draft prompt let the model add a free-text `HANDOFF: <reason>` line, and the 8B model added
one to every draft with an invented reason ("Feature request for true black dark mode"). The
"customer asked for a human" flag was also set on 12 tickets, and 13 drafts had no `[KB-xxx]` citation.

Fixes:
- Articles now declare their person-required cases in a `handoff:` header line (KB-001, KB-005,
  KB-006, KB-014). The draft prompt only lists those rules for the articles retrieved, and a handoff
  only counts if the model names one of them (`HANDOFF: [KB-001]`). Free-text reasons are ignored.
- The model's "wants a human" flag only counts when the ticket's own words back it up (person,
  manager, chargeback, complaint...).
- The draft prompt shows the exact citation format and requires at least one citation; the citation
  check also accepts `(KB-4)` or a bare `KB-004`.

**Run 2: same model, after those fixes.**

| | Embeddings (hybrid) | Keyword only |
|---|---|---|
| Category accuracy | 92% | 92% |
| Urgency (exact / within one level) | 70% / 95% | 70% / 95% |
| Escalation recall | 12/16 (75%) | 12/16 (75%) |
| Escalation precision | 71% | 63% |
| Auto-handled | 58% | 52% |
| Drafts with citations | 34/40 | 35/40 |

Precision and auto-handling recovered, but recall, the safety number, dropped to 75%. Misses:
- **Feature requests (T-005, T-015, T-035).** No rule covered them: with embeddings the "no strong
  match" gate didn't fire, and the model cited a loosely related article.
- **T-017, "all my notebooks are empty".** The model rated it P2 instead of P1 and no keyword matched.
- **T-039, refund after 2 months.** The model didn't name the refund rule. It also named rules
  wrongly elsewhere: T-001 and T-027 cited the refund rule, T-019 (invoice details) the fraud rule.

Fixes:
- **Handoff rules are now decided by code, not the model.** Each article with a person-required case
  states it as a `handoff_if:` pattern on the ticket text (e.g. a refund plus an amount over $100 or a
  date more than 14 days back). Asking the model to flag handoffs failed both ways in two runs.
- **Feature requests always go to a person**, matching the label rules.
- **Data-loss phrases** ("all my notebooks", "everything is gone") were added to the risk words.

Caveat: these rules were written after seeing these 40 tickets, so the next run measures the fix,
not generalization. New tickets are the honest test.

<!-- RESULTS-LOG: later runs are added here -->
