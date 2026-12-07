// TLF-RAG page: plain DOM, no framework. All model and corpus text goes in via textContent.
const $ = (id) => document.getElementById(id);
let lastAction = "ask";

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = text;
  return n;
}

async function api(path, body) {
  const res = await fetch(path, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : undefined);
  const json = await res.json().catch(() => ({ success: false, message: res.statusText }));
  if (!res.ok || !json.success) throw new Error(json.message || `HTTP ${res.status}`);
  return json.data;
}

async function loadCorpus() {
  try {
    const d = await api("/api/books");
    $("corpus").textContent = `${d.books.length} books · ${d.total_units.toLocaleString()} concept units`;
  } catch (e) {
    $("corpus").textContent = `Corpus not loaded: ${e.message}`;
  }
}

function renderAnswer(text, hitCount) {
  const box = $("answer");
  box.replaceChildren();
  // Split on [n] markers; turn valid ones into links to the matching source card.
  const parts = text.split(/(\[\d+\])/g);
  for (const part of parts) {
    const m = part.match(/^\[(\d+)\]$/);
    if (m && +m[1] >= 1 && +m[1] <= hitCount) {
      const a = el("a", "cite text-amber-800 font-sans text-sm align-super", `[${m[1]}]`);
      a.href = `#hit-${m[1]}`;
      a.addEventListener("click", (ev) => {
        ev.preventDefault();
        const card = $(`hit-${m[1]}`);
        card.scrollIntoView({ behavior: "smooth", block: "center" });
        card.classList.remove("flash"); void card.offsetWidth; card.classList.add("flash");
      });
      box.append(a);
    } else {
      box.append(document.createTextNode(part));
    }
  }
  $("answer-wrap").classList.remove("hidden");
}

function renderQuestions(questions) {
  const wrap = $("lenses");
  wrap.replaceChildren();
  $("lenses-title").textContent = "Searched as";
  questions.forEach((q, i) => {
    const card = el("div", "bg-white border border-stone-200 rounded-md p-3");
    const head = el("div", "flex items-baseline gap-2");
    head.append(el("span", "font-mono text-xs text-stone-400", `Q${i + 1}`));
    head.append(el("span", "text-sm text-stone-900", q.question));
    card.append(head);
    if (q.tags.length) {
      const tags = el("div", "mt-2 flex flex-wrap gap-1");
      for (const t of q.tags) {
        tags.append(el("span", "text-xs rounded bg-stone-100 px-1.5 py-0.5 font-mono", `${t.tag} · ${t.passages}`));
      }
      card.append(tags);
    }
    wrap.append(card);
  });
  $("lenses-wrap").classList.remove("hidden");
}

function renderLenses(lenses) {
  const wrap = $("lenses");
  wrap.replaceChildren();
  $("lenses-title").textContent = "How the query was framed";
  if (!lenses || !lenses.length) { $("lenses-wrap").classList.add("hidden"); return; }
  for (const l of lenses) {
    const card = el("div", "bg-white border border-stone-200 rounded-md p-3");
    const head = el("div", "flex items-center justify-between");
    head.append(el("span", "font-medium text-stone-900", l.lens));
    head.append(el("span", "text-xs font-mono text-stone-500",
      `weight ${l.weight} · ${(l.share * 100).toFixed(0)}%`));
    card.append(head);
    const bar = el("div", "mt-1 h-1 rounded bg-stone-100");
    const fill = el("div", "h-1 rounded bg-amber-600");
    fill.style.width = `${Math.round(l.share * 100)}%`;
    bar.append(fill);
    card.append(bar);
    card.append(el("p", "mt-2 text-sm text-stone-700", l.phrase));
    const tags = el("div", "mt-2 flex flex-wrap gap-1");
    for (const t of l.resolved_tags.map((x) => x.tag)) {
      tags.append(el("span", "text-xs rounded bg-stone-100 px-1.5 py-0.5 font-mono", t));
    }
    card.append(tags);
    wrap.append(card);
  }
  $("lenses-wrap").classList.remove("hidden");
}

function renderNotCovered(gaps) {
  const node = $("not-covered");
  if (!node) return;
  node.textContent = gaps && gaps.length ? `Not in the books: ${gaps.join(", ")}.` : "";
  node.classList.toggle("hidden", !(gaps && gaps.length));
}

function renderHits(hits, cited) {
  const list = $("hits");
  list.replaceChildren();
  const citedSet = new Set(cited || []);
  for (const h of hits) {
    const li = el("li", "bg-white border rounded-md p-4 " +
      (citedSet.has(h.rank) ? "border-amber-400" : "border-stone-200"));
    li.id = `hit-${h.rank}`;
    const head = el("div", "flex flex-wrap items-baseline gap-x-2");
    head.append(el("span", "font-mono text-xs text-stone-400", `[${h.rank}]`));
    head.append(el("span", "text-lg font-medium text-stone-900", h.concept || h.title));
    const via = h.lens && /^q\d+$/.test(h.lens) ? `via Q${h.lens.slice(1)}` : h.lens;
    if (via) head.append(el("span", "text-xs rounded bg-amber-50 text-amber-800 px-1.5", via));
    li.append(head);
    const who = [h.book_title, h.author, h.year].filter(Boolean).join(" · ");
    li.append(el("div", "text-xs text-stone-500 mt-0.5", `${who} — ${h.chapter.replace(/_/g, " ")}`));
    if (h.synopsis) li.append(el("p", "mt-2 text-sm text-stone-700", h.synopsis));
    const det = el("details", "mt-2");
    det.append(el("summary", "text-xs text-stone-500 cursor-pointer", "Passage"));
    det.append(el("p", "mt-1 font-serif text-sm leading-relaxed whitespace-pre-line text-stone-700",
      h.excerpt));
    li.append(det);
    list.append(li);
  }
  $("hits-wrap").classList.toggle("hidden", !hits.length);
}

function reset() {
  for (const id of ["answer-wrap", "lenses-wrap", "hits-wrap"]) $(id).classList.add("hidden");
}

$("form").addEventListener("click", (ev) => {
  const b = ev.target.closest("button[data-action]");
  if (b) lastAction = b.dataset.action;
});

$("form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const action = (ev.submitter && ev.submitter.dataset.action) || lastAction;
  const query = $("q").value.trim();
  if (query.length < 3) return;
  const mode = $("mode").value;
  const rerank = $("rerank").checked;
  const buttons = $("form").querySelectorAll("button");
  buttons.forEach((b) => (b.disabled = true));
  reset();
  $("status").textContent = action === "ask" ? "Retrieving and writing an answer…" : "Retrieving…";
  const t0 = performance.now();
  try {
    const d = action === "ask"
      ? await api("/api/ask", { question: query, mode, rerank })
      : await api("/api/search", { query, mode, rerank, k: 10 });
    if (action === "ask") renderAnswer(d.answer, d.hits.length);
    if (d.questions && d.questions.length) renderQuestions(d.questions);
    else renderLenses(d.lenses);
    renderNotCovered(d.not_covered);
    renderHits(d.hits, d.cited);
    const parts = Object.entries(d.timings_ms).map(([k, v]) => `${k} ${Math.round(v)}ms`);
    $("timing").textContent = parts.join(" · ");
    $("status").textContent = `${d.hits.length} sources in ${((performance.now() - t0) / 1000).toFixed(1)}s`;
  } catch (e) {
    $("status").textContent = `Error: ${e.message}`;
  } finally {
    buttons.forEach((b) => (b.disabled = false));
  }
});

loadCorpus();
