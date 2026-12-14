"""Step 5 (REPORT): a pass/fail table saved as HTML and JSON."""
import html
import json
from pathlib import Path

CSS = """
*{box-sizing:border-box}body{margin:0;background:#f6f7fb;color:#14161f;font:14px/1.5 system-ui,Segoe UI,Roboto,sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:24px 16px 60px}
.card{background:#fff;border:1px solid #e3e5ee;border-radius:10px;padding:18px 20px;margin-bottom:16px}
h1{font-size:22px;margin:0 0 4px}.sub{color:#6b7085;font-size:12px}
.pill{display:inline-block;border:1px solid #d6d9e6;border-radius:99px;padding:1px 10px;font-size:11px;color:#555;margin:6px 6px 0 0}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:10px;margin-top:14px}
.stat{border:1px solid #e3e5ee;border-radius:8px;padding:10px 12px}.stat b{display:block;font-size:24px}
.stat span{font-size:10px;letter-spacing:.06em;color:#6b7085;text-transform:uppercase}
.green{color:#15803d}.red{color:#b91c1c}.amber{color:#b45309}
.gate{padding:12px 16px;border-radius:8px;font-weight:600;margin-bottom:16px}
.gate.ok{background:#dcfce7;color:#14532d}.gate.bad{background:#fee2e2;color:#7f1d1d}
.gate ul{margin:6px 0 0;font-weight:400;padding-left:18px}
.tools{display:flex;gap:10px;margin-bottom:12px;flex-wrap:wrap}
input,select{padding:7px 10px;border:1px solid #d6d9e6;border-radius:6px;font:inherit;background:#fff}input{flex:1;min-width:200px}
.row{display:grid;grid-template-columns:minmax(200px,1fr) 2fr;gap:0;border:1px solid #e3e5ee;border-radius:10px;margin-bottom:12px;background:#fff;overflow:hidden}
.row .q{padding:14px 16px;border-right:1px solid #e3e5ee}.row .a{padding:14px 16px}
.row.PASS .a{background:linear-gradient(#fff,#f3fbf5)}.row.FAIL .a{background:linear-gradient(#fff,#fff3f3)}.row.ERROR .a{background:linear-gradient(#fff,#fff8eb)}
.badge{font-size:11px;font-weight:700;padding:2px 8px;border-radius:5px;margin-right:6px}
.PASS .badge{background:#dcfce7;color:#166534}.FAIL .badge{background:#fee2e2;color:#991b1b}.ERROR .badge{background:#fef3c7;color:#92400e}
.lbl{font-size:10px;letter-spacing:.06em;color:#6b7085;text-transform:uppercase;margin:10px 0 2px}
.out{white-space:pre-wrap}ul.chk{margin:0;padding:0;list-style:none}ul.chk li{font-size:12.5px;padding:1px 0}
ul.chk li.p::before{content:"\\2713 ";color:#15803d}ul.chk li.f::before{content:"\\2717 ";color:#b91c1c}
details{margin-top:8px;font-size:12px;color:#444}pre{white-space:pre-wrap;background:#f6f7fb;padding:8px;border-radius:6px;margin:6px 0}
.cat{font-size:11px;color:#6b7085}.mock{background:#fef3c7;color:#92400e;padding:8px 12px;border-radius:8px;margin-bottom:12px;font-size:13px}
@media(max-width:700px){.row{grid-template-columns:1fr}.row .q{border-right:0;border-bottom:1px solid #e3e5ee}}
"""

JS = """
function f(){const s=document.getElementById('s').value.toLowerCase(),st=document.getElementById('st').value;let n=0;
document.querySelectorAll('.row').forEach(r=>{const ok=(!st||r.classList.contains(st))&&r.textContent.toLowerCase().includes(s);r.style.display=ok?'':'none';if(ok)n++});
document.getElementById('n').textContent=n+' of '+document.querySelectorAll('.row').length+' rows shown'}
"""


def summarize(results):
    total = len(results)
    passed = sum(r["status"] == "PASS" for r in results)
    failed = sum(r["status"] == "FAIL" for r in results)
    errors = sum(r["status"] == "ERROR" for r in results)
    rate = passed / total if total else 0.0
    cats = {}
    for r in results:
        c = cats.setdefault(r["category"], {"total": 0, "passed": 0})
        c["total"] += 1
        c["passed"] += r["status"] == "PASS"
    retr = [r["retrieval_hit"] for r in results if r["retrieval_hit"] is not None]
    return {"total": total, "passed": passed, "failed": failed, "errors": errors, "pass_rate": rate,
            "by_category": cats, "retrieval_hit_rate": (sum(retr) / len(retr)) if retr else None}


def e(x):
    return html.escape(str(x))


def render_html(run):
    s, g = run["summary"], run["gate"]
    rate_cls = "green" if g["passed"] else "red"
    rows = []
    for r in run["results"]:
        chk = "".join(f"<li class='{'p' if c['passed'] else 'f'}'>{e(c['reason'])}</li>" for c in r["checks"])
        j = r.get("judge")
        if j:
            chk += f"<li class='{'p' if j['passed'] else 'f'}'>LLM judge ({j['score']:.2f}): {e(j['reason'])}</li>"
        retr = ""
        if r["retrieval_hit"] is not None:
            retr = f"<li class='{'p' if r['retrieval_hit'] else 'f'}'>retrieval: expected text {'found' if r['retrieval_hit'] else 'NOT found'} in top-k chunks</li>"
        err = f"<div class='lbl'>Error</div><div class='red'>{e(r['error'])}</div>" if r.get("error") else ""
        chunks = "".join(f"<pre>{e(c)}</pre>" for c in r["retrieved_chunks"])
        rows.append(f"""<div class="row {r['status']}"><div class="q"><b>{e(r['question'])}</b><div class="cat">{e(r['id'])} · {e(r['category'])}</div></div>
<div class="a"><span class="badge">{r['status']}</span><span class="sub">Score {r['score']:.2f} · {r['latency_s']:.1f}s</span>
<div class="lbl">Output</div><div class="out">{e(r['answer'])}</div>{err}
<div class="lbl">Checks</div><ul class="chk">{retr}{chk}</ul>
<details><summary>Retrieved chunks ({len(r['retrieved_chunks'])})</summary>{chunks}</details></div></div>""")
    cats = " ".join(f"<span class='pill'>{e(k)}: {v['passed']}/{v['total']}</span>" for k, v in s["by_category"].items())
    hit = f"{s['retrieval_hit_rate']:.0%}" if s["retrieval_hit_rate"] is not None else "n/a"
    reasons = "".join(f"<li>{e(x)}</li>" for x in g["reasons"])
    mock = "<div class='mock'>MOCK MODE: offline stand-in model + judge. This only proves the pipeline runs; the scores are not a real quality measurement.</div>" if run["meta"]["mock"] else ""
    m = run["meta"]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PDF chatbot eval report</title><style>{CSS}</style></head><body><div class="wrap">{mock}
<div class="card"><h1>PDF Q&amp;A chatbot evaluation</h1><div class="sub">{e(m['timestamp'])}</div>
<span class="pill">generator: {e(m['generator_model'])}</span><span class="pill">judge: {e(m['judge_model'])}</span><span class="pill">top_k: {m['top_k']}</span><span class="pill">chunk: {m['chunk_size']}/{m['chunk_overlap']}</span>
<div class="stats"><div class="stat"><span>Total</span><b>{s['total']}</b></div>
<div class="stat"><span>Pass rate</span><b class="{rate_cls}">{s['pass_rate']:.1%}</b></div>
<div class="stat"><span>Passed</span><b class="green">{s['passed']}</b></div>
<div class="stat"><span>Failed</span><b class="red">{s['failed']}</b></div>
<div class="stat"><span>Errors</span><b class="amber">{s['errors']}</b></div>
<div class="stat"><span>Retrieval hit</span><b>{hit}</b></div></div><div>{cats}</div></div>
<div class="gate {'ok' if g['passed'] else 'bad'}">GATE: {'PASS - safe to keep the change' if g['passed'] else 'FAIL - stop the change'}<ul>{reasons}</ul></div>
<div class="tools"><input id="s" placeholder="Search rows, outputs, reasons" oninput="f()"><select id="st" onchange="f()">
<option value="">All results</option><option>PASS</option><option>FAIL</option><option>ERROR</option></select><span class="sub" id="n" style="align-self:center">{s['total']} of {s['total']} rows shown</span></div>
{''.join(rows)}</div><script>{JS}</script></body></html>"""


def save(run, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = run["meta"]["timestamp"].replace(":", "-")[:19]
    paths = {}
    for name, content in (("html", render_html(run)), ("json", json.dumps(run, indent=2, ensure_ascii=False))):
        for fn in (f"report-{stamp}.{name}", f"latest.{name}"):
            (out_dir / fn).write_text(content, encoding="utf-8")
        paths[name] = out_dir / f"latest.{name}"
    return paths
