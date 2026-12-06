# Ticket Triage Agent

**An AI agent that works a support queue the way a good Tier 1 lead would:** it reads each ticket, labels its category, urgency and sentiment, drafts a reply from the help center with citations, and sends anything risky to a human along with a handoff note that explains why.

![Demo](docs/demo.gif)

It runs entirely on your own computer with a local model in [LM Studio](https://lmstudio.ai). No API keys, no cloud, and no customer data leaves the machine.

![Triaging one ticket: labels, cited draft reply and the reasons it goes to a person](docs/screenshots/01-single-ticket-T-007.png)

| Working the whole queue | Scorecard against the hand labels |
|---|---|
| ![Queue view](docs/screenshots/02-queue.png) | ![Scorecard](docs/screenshots/03-scorecard.png) |

## What it shows

| Support skill | Where you see it |
|---|---|
| Triage, priority and SLAs | Every ticket gets a category, a P1 to P4 urgency and a first-response target |
| Answers grounded in the help center | Drafts may only use the retrieved articles and must cite them, e.g. `[KB-004]`. Citations are checked in code |
| Knowing when AI should stop | Plain, auditable rules decide escalation, and every reason is recorded |
| A useful handoff | The human gets a four-line note: issue, customer state, why it was escalated, next step |
| Privacy | Emails, phone numbers and card numbers are masked before the model sees the ticket |
| Measuring it | 40 hand-labeled tickets: category and urgency accuracy, escalation recall and precision, auto-handled rate |

## Results on 40 hand-labeled tickets (fictional company)

Real run on a laptop (Intel i5, 4 GB NVIDIA GPU) with Llama 3.1 8B in LM Studio, plus the nomic
embedding model for search. Full numbers: [`docs/results/summary.json`](docs/results/summary.json).

| | Search with embeddings | Keyword search only |
|---|---|---|
| **Tickets that needed a person and got one** | **16 of 16** | **16 of 16** |
| Escalations that were really needed (precision) | 94% | 80% |
| Handled without a person | 58% | 50% |
| Category correct | 92% | 92% |
| Urgency exact / within one level | 70% / 95% | 70% / 95% |
| Drafts with valid citations | 37 of 40 | 37 of 40 |
| Right help article ranked first | 90% | 81% |
| Time per ticket | about 22 s | about 21 s |

Missing a ticket that needs a person is the costly mistake, so recall is the number that matters
most. It took three real runs to get there; [`TUNING.md`](TUNING.md) logs what broke each time and
how it was fixed (for example, the 8B model asked for a handoff on every ticket until that decision
moved from the model into code).

Measured without any model (search only): keyword search puts the right help article in the **top 3 for 31 of 31** tickets that have one, and at **#1 for 25 of 31**.

## How it decides to escalate

The model provides signals. Code makes the decision. Any one of these sends a ticket to a person:

| Rule | Why |
|---|---|
| Risk words ("stolen", "chargeback", "lawyer", "charged twice"...) | A safety net that works even if the model mislabels the ticket |
| Category is fraud/security | AI never handles account takeovers or phishing alone |
| P1 urgency | The most serious tickets always get human eyes |
| Customer asks for a person or manager | Respect the request |
| Ticket isn't in English | Route to someone who speaks the language |
| Classifier confidence below 0.7, or unreadable output | The model isn't sure, so fail safe |
| No help article matches well | Any draft would be a guess |
| The help article itself says a person must handle it | e.g. refunds over $100 or after 14 days, identity checks |
| Draft has no citations, or cites an article it wasn't given | The draft isn't grounded |

**Escalation recall is the number that matters most:** of the tickets that needed a human, how many went to one. Missing a fraud ticket is far worse than escalating an easy one.

How the gold labels were decided, and how thresholds were tuned: [TUNING.md](TUNING.md).

## Run it

**Easiest: download and run.** No Python or install needed.

- **Windows:** `TicketTriage.exe`
- **Linux (including Arch/Omarchy):** `TicketTriage-x86_64.AppImage` (then `chmod +x` it and run it)

Both are on the [Releases](../../releases) page. Opening one starts the app in your browser.

1. In LM Studio, download a chat model (an 7-8B instruct model such as Qwen3 8B is a good start), then open the **Developer** tab and switch on **Start server**.
2. Open the app. It finds LM Studio on its own, reads your hardware, and suggests a model. Change it under **Settings** if you like. An embedding model is optional (LM Studio ships one); without it the app uses keyword search.
3. **Triage a ticket** to try one, or **Run the queue** to triage all 40 and see the **Scorecard**.

Settings and results are saved in a `TicketTriage` folder in your home folder.

**From source** (Windows or Linux, Python 3.10+):

```bash
pip install -r requirements.txt
python src/app.py                 # the app
python src/run_batch.py           # or: triage all tickets from the terminal
python src/evaluate.py            # score the last run against the gold labels
python src/discover.py            # show your hardware and the models LM Studio offers
```

Any OpenAI-compatible server works (LM Studio, Ollama, vLLM...). Set `LLM_BASE_URL` to point somewhere else.

## How it works

```
ticket ─► mask PII ─► classify (JSON) ─► search help center ─► draft reply with [KB-xxx] citations
                                         (keywords + optional        │
                                          embeddings, fused)         ▼
                                                           escalation rules ─► human queue + handoff note
                                                                   └─────────► AI draft, quick review, send
```

- `src/triage.py`: the agent (prompts, citation check, escalation rules)
- `src/retrieval.py`: hybrid search: BM25 keyword search plus optional embeddings, merged with reciprocal rank fusion. No vector database
- `src/pii.py`: masking
- `src/evaluate.py`: the metrics; `src/report.py`: a shareable HTML report
- `src/app.py` + `src/ui.html`: the local web app; `src/discover.py`: LM Studio and hardware detection
- `data/kb/`: 22 help articles; `data/tickets/sample_tickets.jsonl`: 40 tickets with gold labels

Tests run on Windows, Ubuntu and Arch Linux on every push, and the Windows .exe and Linux AppImage are built and smoke-tested (the AppImage inside Arch Linux too).

## Limitations

- 40 tickets is enough to show the method, not a benchmark. Some thresholds were tuned on the same tickets they're measured on (see TUNING.md).
- The model's self-reported confidence is a weak signal; that's why it's only one of nine rules.
- The company (Nimbus Notes), articles and tickets are fictional.
