"""Build docs/eval_viewer.html: every multi-facet question, each method's top 10, and every grade.

One self-contained page (data inlined, no network), so anyone can check a score by reading the passages
behind it. Rankings are framing run 0 for TLF variants. Built from the caches in data/eval/multifacet/.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.modules.eval.multifacet_harness import MF_VARIANTS, question_metrics
from app.modules.retrieval.index import CorpusIndex

DEFAULT_COLUMNS = ["dense + rerank", "hybrid + rerank", "tlf + rerank", "tlf-tags + rerank"]
EXCERPT_CHARS = 1200


def viewer_data(index: CorpusIndex, out_dir: Path, results: dict | None = None, k: int = 10) -> dict:
    load = lambda name: json.loads((out_dir / name).read_text()) if (out_dir / name).exists() else {}  # noqa: E731
    questions, rankings, qrels = load("questions.json"), load("rankings.json"), load("qrels_v2.json")
    tags_fr, gaps = load("framings_tags_r0.json"), load("framings_tags_r0_not_covered.json")
    names = [v.name for v in MF_VARIANTS if v.name in rankings]
    used: set[str] = set()
    qs = []
    for qid in sorted(questions):
        q = questions[qid]
        grades = qrels.get(qid, {})
        ranks = {n: rankings[n][0].get(qid, [])[:k] for n in names}
        for r in ranks.values():
            used.update(r)
        used.update(f["seed"] for f in q["facets"])
        fr = tags_fr.get(q["situation"], {})
        qs.append({
            "id": qid, "situation": q["situation"],
            "facets": [{"lens": f["lens"], "need": f["need"], "seed": f["seed"]} for f in q["facets"]],
            "rankings": ranks,
            "grades": {u: g for u, g in grades.items() if any(u in r for r in ranks.values())
                       or any(u == f["seed"] for f in q["facets"])},
            "metrics": {n: {m: round(v, 3) for m, v in
                            question_metrics(ranks[n], grades, len(q["facets"]), k).items()}
                        for n in names if grades},
            "tag_framing": [{"lens": l, "weight": d["weight"], "questions": d["questions"],
                             "tags": [[t, len(index.tag_units.get(t, ()))] for t in d.get("tags", [])]}
                            for l, d in sorted(fr.items(), key=lambda kv: -kv[1]["weight"])],
            "not_covered": gaps.get(q["situation"], []),
        })
    units = {}
    for u in index.units:
        if u.id in used:
            body = u.content.strip()
            units[u.id] = {"concept": u.concept or u.title, "book": u.book, "synopsis": u.synopsis,
                           "excerpt": body[:EXCERPT_CHARS] + ("…" if len(body) > EXCERPT_CHARS else "")}
    books = {s: f"{b.title}, {b.author} ({b.year})" if b.year else b.title for s, b in index.books.items()}
    summary = {}
    for n, s in ((results or {}).get("retrieval") or {}).items():
        summary[n] = {m: round(s[m], 3) for m in ("ndcg", "alpha_ndcg", "facet_recall", "all_facets")
                      if m in s}
    return {"variants": names, "columns": [c for c in DEFAULT_COLUMNS if c in names] or names[:4],
            "questions": qs, "units": units, "books": books, "summary": summary,
            "grader": (results or {}).get("grader")}


def build_html(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.replace("__DATA__", payload)


def write_viewer(index: CorpusIndex, out_dir: Path, target: Path, results: dict | None = None) -> Path:
    target.write_text(build_html(viewer_data(index, out_dir, results)), encoding="utf-8")
    return target


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TLF-RAG · multi-facet retrieval viewer</title>
<style>
  :root {
    --bg: #fafaf9; --card: #fff; --ink: #1c1917; --body: #44403c; --muted: #78716c; --line: #e7e5e4;
    --soft: #f5f5f4; --accent: #b45309;
    --f1: #0f766e; --f2: #6d28d9; --f3: #be123c;
    --serif: "Iowan Old Style", "Palatino Linotype", Georgia, serif;
    --sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--body); font: 14px/1.5 var(--sans); }
  header { padding: 28px 32px 18px; border-bottom: 1px solid var(--line); background: var(--card); }
  h1 { font: 600 32px/1.15 var(--serif); color: var(--ink); margin: 0; }
  header p { margin: 6px 0 0; max-width: 80ch; color: var(--muted); }
  .layout { display: grid; grid-template-columns: 300px 1fr; min-height: calc(100vh - 120px); }
  nav { border-right: 1px solid var(--line); background: var(--card); overflow-y: auto; max-height: calc(100vh - 120px);
        position: sticky; top: 0; }
  nav input { width: calc(100% - 24px); margin: 12px; padding: 7px 10px; border: 1px solid var(--line);
              border-radius: 6px; font: inherit; }
  nav button { display: block; width: 100%; text-align: left; border: 0; background: none; padding: 9px 14px;
               border-top: 1px solid var(--soft); cursor: pointer; font: inherit; color: var(--body); }
  nav button:hover { background: var(--soft); }
  nav button[aria-current="true"] { background: #fef3c7; }
  nav .qid { font: 12px var(--mono); color: var(--muted); }
  nav .lenses { display: block; font-size: 12px; color: var(--muted); }
  main { padding: 24px 32px 48px; min-width: 0; }
  h2 { font: 600 22px/1.3 var(--serif); color: var(--ink); margin: 0 0 10px; }
  h3 { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); margin: 22px 0 8px; }
  .situation { font: 18px/1.55 var(--serif); color: var(--ink); max-width: 85ch; margin: 0; }
  .facets { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin-top: 14px; }
  .facet { background: var(--card); border: 1px solid var(--line); border-top: 3px solid; border-radius: 6px; padding: 10px 12px; }
  .facet b { display: block; font-size: 13px; }
  .facet span { font-size: 13px; }
  table.summary { border-collapse: collapse; background: var(--card); border: 1px solid var(--line); font-size: 13px; }
  table.summary th, table.summary td { padding: 6px 12px; border-bottom: 1px solid var(--soft); text-align: right; }
  table.summary th:first-child, table.summary td:first-child { text-align: left; }
  table.summary th { font-weight: 600; color: var(--muted); }
  .framing { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 10px; }
  .lens { background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 10px 12px; }
  .lens .head { display: flex; justify-content: space-between; font-weight: 600; color: var(--ink); }
  .lens ul { margin: 6px 0; padding-left: 18px; }
  .tag { display: inline-block; font: 12px var(--mono); background: var(--soft); border-radius: 4px; padding: 1px 6px; margin: 2px 4px 0 0; }
  .gaps { margin-top: 8px; color: var(--muted); }
  .pickers { display: flex; flex-wrap: wrap; gap: 8px; }
  select { font: inherit; padding: 5px 8px; border: 1px solid var(--line); border-radius: 6px; background: var(--card); }
  .cols { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-top: 12px; }
  .col { min-width: 0; }
  .colhead { background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; margin-bottom: 8px; }
  .colhead b { color: var(--ink); }
  .scores { font: 12px var(--mono); color: var(--muted); margin-top: 2px; }
  .hit { background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; margin-bottom: 6px; cursor: pointer; }
  .hit.same { outline: 2px solid var(--accent); }
  .hit .top { display: flex; gap: 8px; align-items: baseline; }
  .rank { font: 12px var(--mono); color: var(--muted); min-width: 18px; }
  .concept { color: var(--ink); font-weight: 600; }
  .book { font-size: 12px; color: var(--muted); }
  .badges { display: flex; gap: 4px; margin-top: 6px; align-items: center; }
  .ov { font: 11px var(--mono); border-radius: 4px; padding: 1px 6px; }
  .ov0 { background: var(--soft); color: var(--muted); }
  .ov1 { background: #fde68a; color: #78350f; }
  .ov2 { background: var(--accent); color: #fff; }
  .dot { width: 18px; height: 18px; border-radius: 50%; border: 2px solid; font: 10px/14px var(--mono); text-align: center; }
  .more { display: none; margin-top: 8px; font-size: 13px; border-top: 1px solid var(--soft); padding-top: 8px; }
  .hit.open .more { display: block; }
  .more p { margin: 0 0 6px; }
  .legend { font-size: 13px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin-top: 8px; }
  @media (max-width: 1100px) { .cols { grid-template-columns: repeat(2, minmax(0, 1fr)); } .layout { grid-template-columns: 1fr; } nav { position: static; max-height: 320px; } }
</style>
</head>
<body>
<header>
  <h1>Multi-facet retrieval, question by question</h1>
  <p>Each question is one plain message a trader might send. A full analysis needs three angles. Every
  method's top 10 was pooled and graded by Claude, reading each passage in full: <b>overall</b> usefulness
  0/1/2, and a 0/1/2 for each angle. Click a passage to read it; passages retrieved by several methods
  light up together on hover. TLF rankings are from framing run 1 of 3.</p>
</header>
<div class="layout">
  <nav>
    <input id="filter" type="search" placeholder="Filter questions or lenses" aria-label="Filter questions">
    <div id="list"></div>
  </nav>
  <main id="main"></main>
</div>
<script>
const D = __DATA__;
const FC = ["var(--f1)", "var(--f2)", "var(--f3)"];
let cur = 0;
const cols = D.columns.slice();
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
const fmt = (x) => x == null ? "–" : x.toFixed(3);

function renderList() {
  const f = document.getElementById("filter").value.toLowerCase();
  const list = document.getElementById("list");
  list.replaceChildren();
  D.questions.forEach((q, i) => {
    const lenses = q.facets.map((x) => x.lens).join(" · ");
    if (f && !(q.situation + " " + lenses + " " + q.id).toLowerCase().includes(f)) return;
    const b = el("button");
    b.setAttribute("aria-current", i === cur ? "true" : "false");
    b.append(el("span", "qid", q.id + "  "), document.createTextNode(q.situation.slice(0, 90) + "…"),
             el("span", "lenses", lenses));
    b.onclick = () => { cur = i; renderList(); render(); window.scrollTo(0, 0); };
    list.append(b);
  });
}

function summaryTable() {
  const names = Object.keys(D.summary);
  if (!names.length) return null;
  const t = el("table", "summary");
  const head = el("tr");
  ["variant (all 60 questions)", "nDCG@10", "α-nDCG@10", "angles covered", "all 3"].forEach((h) => head.append(el("th", "", h)));
  t.append(head);
  for (const n of names) {
    const s = D.summary[n], tr = el("tr");
    [n, fmt(s.ndcg), fmt(s.alpha_ndcg), fmt(s.facet_recall), fmt(s.all_facets)].forEach((v) => tr.append(el("td", "", v)));
    t.append(tr);
  }
  return t;
}

function badgeRow(g) {
  const row = el("div", "badges");
  if (!g) { row.append(el("span", "ov ov0", "not graded")); return row; }
  row.append(el("span", "ov ov" + g.overall, "overall " + g.overall));
  g.f.forEach((v, j) => {
    const d = el("span", "dot", v ? String(v) : "");
    d.style.borderColor = FC[j];
    d.style.background = v === 2 ? FC[j] : v === 1 ? "color-mix(in srgb, " + FC[j] + " 25%, white)" : "transparent";
    d.style.color = v === 2 ? "#fff" : FC[j];
    d.title = "angle F" + (j + 1) + ": " + v;
    row.append(d);
  });
  return row;
}

function hitCard(q, uid, rank) {
  const u = D.units[uid] || { concept: uid, book: "", synopsis: "", excerpt: "" };
  const card = el("div", "hit");
  card.dataset.uid = uid;
  const top = el("div", "top");
  top.append(el("span", "rank", String(rank)));
  const t = el("div");
  t.append(el("div", "concept", u.concept || "(untitled)"), el("div", "book", (D.books[u.book] || u.book)));
  top.append(t);
  card.append(top, badgeRow(q.grades[uid]));
  const more = el("div", "more");
  if (u.synopsis) more.append(el("p", "", u.synopsis));
  more.append(el("p", "", u.excerpt));
  card.append(more);
  card.onclick = () => card.classList.toggle("open");
  card.onmouseenter = () => document.querySelectorAll('.hit[data-uid="' + CSS.escape(uid) + '"]').forEach((n) => n.classList.add("same"));
  card.onmouseleave = () => document.querySelectorAll(".hit.same").forEach((n) => n.classList.remove("same"));
  return card;
}

function render() {
  const q = D.questions[cur];
  const main = document.getElementById("main");
  main.replaceChildren();
  main.append(el("h2", "", q.id), el("p", "situation", q.situation));
  const fx = el("div", "facets");
  q.facets.forEach((f, j) => {
    const c = el("div", "facet");
    c.style.borderTopColor = FC[j];
    const b = el("b", "", "F" + (j + 1) + " · " + f.lens);
    b.style.color = FC[j];
    c.append(b, el("span", "", f.need));
    fx.append(c);
  });
  main.append(fx);

  if (q.tag_framing.length) {
    main.append(el("h3", "", "How tlf-tags framed it (run 1)"));
    const fr = el("div", "framing");
    for (const l of q.tag_framing) {
      const c = el("div", "lens");
      const h = el("div", "head");
      h.append(el("span", "", l.lens), el("span", "scores", "weight " + l.weight));
      const ul = el("ul");
      l.questions.forEach((x) => ul.append(el("li", "", x)));
      c.append(h, ul);
      l.tags.forEach(([t, n]) => c.append(el("span", "tag", t + " · " + n)));
      fr.append(c);
    }
    main.append(fr);
    if (q.not_covered.length) main.append(el("p", "gaps", "Flagged as not in the books: " + q.not_covered.join("; ") + "."));
  }

  main.append(el("h3", "", "Top 10 per method"));
  const pick = el("div", "pickers");
  cols.forEach((name, ci) => {
    const s = el("select");
    s.setAttribute("aria-label", "Column " + (ci + 1));
    D.variants.forEach((v) => { const o = el("option", "", v); o.value = v; if (v === name) o.selected = true; s.append(o); });
    s.onchange = () => { cols[ci] = s.value; render(); };
    pick.append(s);
  });
  main.append(pick);
  const legend = el("div", "legend");
  legend.append(el("span", "ov ov2", "overall 2"), el("span", "ov ov1", "overall 1"), el("span", "ov ov0", "overall 0"));
  q.facets.forEach((f, j) => { const d = el("span", "dot", "2"); d.style.borderColor = FC[j]; d.style.background = FC[j]; d.style.color = "#fff"; legend.append(d, el("span", "", "F" + (j + 1) + " grade (filled = 2, tinted = 1)")); });
  main.append(legend);

  const grid = el("div", "cols");
  for (const name of cols) {
    const col = el("div", "col");
    const head = el("div", "colhead");
    head.append(el("b", "", name));
    const m = q.metrics[name];
    if (m) head.append(el("div", "scores", "nDCG " + fmt(m.ndcg) + " · α " + fmt(m.alpha_ndcg) + " · angles " + Math.round(m.facet_recall * 3) + "/3"));
    col.append(head);
    (q.rankings[name] || []).forEach((uid, i) => col.append(hitCard(q, uid, i + 1)));
    grid.append(col);
  }
  main.append(grid);

  const t = summaryTable();
  if (t) { main.append(el("h3", "", "Averages over all questions")); main.append(t); }
}

document.getElementById("filter").oninput = renderList;
renderList();
render();
</script>
</body>
</html>
"""
