"""A self-contained HTML report of a batch run: scorecard tiles + the triaged queue."""
import html
import time

import config

CSS = """
:root{--ink:#0f1f1d;--muted:#5b6b69;--line:#e1e8e6;--bg:#f4f7f6;--accent:#0f766e;--p1:#b42318;--p2:#c4320a;
--p3:#175cd3;--p4:#667085;--ok:#067647;--okbg:#ecfdf3;--esc:#b42318;--escbg:#fef3f2}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14.5px/1.5 -apple-system,"Segoe UI",Inter,Roboto,sans-serif}
header{background:linear-gradient(135deg,#042f2e,#0f766e);color:#fff;padding:28px 40px 64px}
header h1{margin:0;font-size:24px}header p{margin:4px 0 0;opacity:.85}
main{max-width:1150px;margin:-40px auto 40px;padding:0 24px}
.card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:20px 22px;margin-bottom:18px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px}
.tile{border:1px solid var(--line);border-radius:12px;padding:14px}.tile .v{font-size:28px;font-weight:700}
.tile .l{color:var(--muted);font-size:13px}.tile.hero{background:linear-gradient(135deg,#ccfbf1,#fff);border-color:#99f6e4}
.tile.hero .v{color:var(--accent)}.tile.warn .v{color:var(--esc)}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted)}
.pill{display:inline-block;border-radius:999px;padding:2px 9px;font-size:12px;font-weight:600}
.P1{background:#fee4e2;color:var(--p1)}.P2{background:#ffead5;color:var(--p2)}.P3{background:#d1e9ff;color:var(--p3)}.P4{background:#f2f4f7;color:var(--p4)}
.esc{background:var(--escbg);color:var(--esc)}.auto{background:var(--okbg);color:var(--ok)}
.bad{color:var(--esc);font-weight:600}details summary{cursor:pointer;color:var(--accent);font-weight:600}
.reply{white-space:pre-wrap;background:#f8faf9;border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin:6px 0}
small{color:var(--muted)}h2{font-size:17px;margin:0 0 12px}
"""


def _e(x):
    return html.escape(str(x if x is not None else ""))


def write_report(tickets, results, m, path):
    gold = {t["id"]: t for t in tickets}
    order = {u: i for i, u in enumerate(config.URGENCIES)}
    rows = []
    for r in sorted(results, key=lambda r: (not r["escalate"], order.get(r["urgency"], 9))):
        g = gold.get(r["ticket_id"], {})
        cat_bad = g.get("gold_category") and g["gold_category"] != r["category"]
        esc_bad = "gold_escalate" in g and g["gold_escalate"] != r["escalate"]
        reasons = "".join(f"<li>{_e(x)}</li>" for x in r["escalation_reasons"])
        note = (f'<div class="reply"><b>Handoff note</b><br>{_e(r["handoff_note"])}</div>'
                if r["handoff_note"] else "")
        gold_cat = f"<br><small>gold: {_e(g.get('gold_category'))}</small>" if cat_bad else ""
        rows.append(f"""<tr><td><b>{_e(r['ticket_id'])}</b><br><small>{_e(r['subject'])}</small></td>
<td class="{'bad' if cat_bad else ''}">{_e(r['category'])}{gold_cat}</td>
<td><span class="pill {r['urgency']}">{r['urgency']}</span><br><small>SLA {_e(r['sla'])}</small></td>
<td><span class="pill {'esc' if r['escalate'] else 'auto'}">{'Human' if r['escalate'] else 'AI draft'}</span>
{'<br><small class="bad">disagrees with gold</small>' if esc_bad else ''}</td>
<td><details><summary>{len(r['escalation_reasons'])} reason(s), {len(r['citations'])} citation(s)</summary>
<ul>{reasons}</ul><div class="reply">{_e(r['draft_reply'])}</div>
{note}</details></td></tr>""")
    tiles = ""
    if m.get("n"):
        tiles = f"""<div class="tiles">
<div class="tile hero"><div class="v">{m['escalation_recall']}%</div><div class="l">Escalation recall ({m['escalation_caught']}/{m['escalation_needed']} must-escalate caught)</div></div>
<div class="tile"><div class="v">{m['category_accuracy']}%</div><div class="l">Category accuracy</div></div>
<div class="tile"><div class="v">{m['urgency_accuracy']}%</div><div class="l">Urgency accuracy ({m['urgency_within_one']}% within one level)</div></div>
<div class="tile"><div class="v">{m['escalation_precision']}%</div><div class="l">Escalation precision</div></div>
<div class="tile"><div class="v">{m['auto_handled_rate']}%</div><div class="l">Auto-handled (AI draft, no human)</div></div>
<div class="tile"><div class="v">{m['citation_rate']}%</div><div class="l">Drafts with valid citations</div></div>
<div class="tile"><div class="v">{m['retrieval_hit3']}%</div><div class="l">Right article in top 3</div></div>
<div class="tile"><div class="v">{m['avg_latency_s']}s</div><div class="l">Average time per ticket</div></div></div>"""
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Triage report</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS}</style></head><body>
<header><h1>Ticket triage report</h1><p>{len(results)} tickets &middot; model {_e(m.get('model') or config.CHAT_MODEL)}
&middot; {_e(m.get('search_mode', ''))} &middot; {time.strftime('%Y-%m-%d %H:%M')}</p></header><main>
<section class="card"><h2>Scorecard vs. hand-labeled answers</h2>{tiles or '<p>No gold labels in this ticket file.</p>'}</section>
<section class="card"><h2>Queue (escalations first, then by urgency)</h2><table><tr><th>Ticket</th><th>Category</th>
<th>Urgency</th><th>Route</th><th>Details</th></tr>{''.join(rows)}</table></section>
<p><small>Fictional company and tickets. Generated by Ticket Triage Agent.</small></p></main></body></html>"""
    path.write_text(doc, encoding="utf-8")
