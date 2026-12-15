"use strict";
// GSTract demo UI. Plain JS, no build step. Everything goes through the public API with the user's key.

const $ = (s, el = document) => el.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const keyInput = $("#api-key");
keyInput.value = localStorage.getItem("gstract-key") || "";

async function api(path, opts = {}) {
  const headers = Object.assign({}, opts.headers || {});
  const key = localStorage.getItem("gstract-key");
  if (key) headers["Authorization"] = "Bearer " + key;
  const r = await fetch(path, Object.assign({}, opts, { headers }));
  const ct = r.headers.get("content-type") || "";
  const body = ct.includes("json") ? await r.json() : null;
  if (!r.ok) throw new Error((body && body.error) || r.status + " " + r.statusText);
  return body;
}

async function pageBlobUrl(path) {
  const r = await fetch(path, { headers: { Authorization: "Bearer " + localStorage.getItem("gstract-key") } });
  if (!r.ok) return null;
  return URL.createObjectURL(await r.blob());
}

// ---------------------------------------------------------------- tabs and key
document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(name) {
  document.querySelectorAll("nav button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => (t.hidden = t.id !== "tab-" + name));
  if (name === "review") loadQueue();
  if (name === "leaderboard") loadBoard();
}
$("#key-form").addEventListener("submit", (e) => {
  e.preventDefault();
  localStorage.setItem("gstract-key", keyInput.value.trim());
  init();
});

// ---------------------------------------------------------------- upload and jobs
const drop = $("#drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
drop.addEventListener("drop", (e) => { e.preventDefault(); $("#file").files = e.dataTransfer.files; fileChosen(); });
$("#file").addEventListener("change", fileChosen);
function fileChosen() { const f = $("#file").files[0]; $("#drop-text").textContent = f ? f.name : "Drop a PDF or photo here, or choose a file"; }

let policies = {};
$("#policy").addEventListener("change", () => ($("#policy-desc").textContent = policies[$("#policy").value] || ""));

$("#upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const msg = $("#upload-msg");
  const f = $("#file").files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append("file", f);
  fd.append("policy", $("#policy").value);
  msg.className = "msg";
  msg.textContent = "Uploading…";
  try {
    const job = await api("/v1/documents", { method: "POST", body: fd });
    msg.textContent = job.duplicate ? "Already processed: showing the earlier job." : "Queued. Parsing and extracting…";
    await pollJob(job.job_id, msg);
  } catch (err) {
    msg.className = "msg error";
    msg.textContent = err.message;
  }
});

async function pollJob(id, msg) {
  for (let i = 0; i < 600; i++) {
    const j = await api("/v1/jobs/" + id);
    if (!["queued", "processing"].includes(j.status)) {
      msg.textContent = j.status === "failed" ? "Failed: " + (j.error || "") : "";
      if (j.status === "failed") msg.className = "msg error";
      loadJobs();
      if (j.status !== "failed") showResult(id);
      return;
    }
    msg.textContent = j.status === "processing" ? "Extracting…" : "Queued…";
    await new Promise((r) => setTimeout(r, 1000));
  }
}

async function loadJobs() {
  try {
    const { jobs } = await api("/v1/jobs?limit=25");
    $("#jobs").innerHTML = jobs.map((j) => `<li data-id="${esc(j.job_id)}"><span class="name">${esc(j.filename || j.job_id)}</span><span class="status ${esc(j.status)}">${esc(j.status.replace("_", " "))}</span></li>`).join("") || '<li class="empty">No jobs yet.</li>';
    $("#jobs").querySelectorAll("li[data-id]").forEach((li) => li.addEventListener("click", () => {
      $("#jobs").querySelectorAll("li").forEach((x) => x.classList.toggle("active", x === li));
      showResult(li.dataset.id);
    }));
  } catch (err) { $("#jobs").innerHTML = `<li class="empty">${esc(err.message)}</li>`; }
}

// ---------------------------------------------------------------- result view with evidence boxes
const GROUPS = [["Invoice", /^[a-z_]+$/], ["Supplier", /^supplier\./], ["Recipient", /^recipient\./], ["Line items", /^line_items/], ["Totals", /^totals\./]];

async function renderPages(container, urls, fields) {
  container.innerHTML = "";
  for (let i = 0; i < urls.length; i++) {
    const div = document.createElement("div");
    div.className = "page";
    const src = await pageBlobUrl(urls[i]);
    div.innerHTML = src ? `<img alt="Page ${i + 1}" src="${src}">` : `<p class="empty">Page ${i + 1} image unavailable.</p>`;
    for (const [path, f] of Object.entries(fields)) {
      if (f.page !== i + 1 || !f.bbox) continue;
      const [x0, y0, x1, y1] = f.bbox;
      const b = document.createElement("div");
      b.className = "box " + f.status;
      b.dataset.path = path;
      Object.assign(b.style, { left: x0 * 100 + "%", top: y0 * 100 + "%", width: (x1 - x0) * 100 + "%", height: (y1 - y0) * 100 + "%" });
      div.appendChild(b);
    }
    container.appendChild(div);
  }
}

function fieldRows(fields) {
  const entries = Object.entries(fields).filter(([, f]) => f.value !== null || f.status !== "accepted");
  let html = "";
  for (const [label, re] of GROUPS) {
    const rows = entries.filter(([p]) => re.test(p));
    if (!rows.length) continue;
    html += `<tr class="group"><td colspan="4">${label}</td></tr>`;
    for (const [p, f] of rows) {
      html += `<tr data-path="${esc(p)}"><td><span class="path">${esc(p)}</span></td><td>${esc(f.value)}</td>` +
        `<td class="num">${Number(f.confidence).toFixed(2)}</td>` +
        `<td><span class="status ${esc(f.status)}">${esc(f.status.replace("_", " "))}</span>${f.decided_by ? ` <span class="path">${esc(f.decided_by)}</span>` : ""}</td></tr>`;
    }
  }
  return html;
}

function linkHover(root) {
  root.querySelectorAll("tr[data-path]").forEach((tr) => {
    const on = (v) => root.querySelectorAll(`.box[data-path="${CSS.escape(tr.dataset.path)}"]`).forEach((b) => {
      b.classList.toggle("hot", v);
      if (v) b.scrollIntoView({ block: "nearest", behavior: "smooth" });
    });
    tr.addEventListener("mouseenter", () => on(true));
    tr.addEventListener("mouseleave", () => on(false));
  });
}

async function showResult(jobId) {
  const el = $("#result");
  el.innerHTML = '<p class="empty">Loading…</p>';
  let r;
  try { r = await api(`/v1/jobs/${jobId}/result`); } catch (err) { el.innerHTML = `<p class="msg error">${esc(err.message)}</p>`; return; }
  const failing = r.validation.filter((v) => v.status === "fail");
  el.innerHTML = `
    <div class="result-head"><h2>Result</h2><span class="status ${esc(r.status)}">${esc(r.status.replace("_", " "))}</span>
      <span class="meta">${esc(r.strategy)}${r.model ? " · " + esc(r.model) : ""} · ${r.pages} page(s) · ${(r.latency_ms / 1000).toFixed(1)} s · $${Number(r.cost_usd).toFixed(4)}</span></div>
    ${r.flags.length ? `<div class="flags"><b>Security scan:</b> ${r.flags.map(esc).join("<br>")}</div>` : ""}
    <p class="hint">${esc(r.reason)}</p>
    <div class="viewer"><div class="pages" id="pages"></div>
      <div><div class="fields"><table><thead><tr><th>Field</th><th>Value</th><th>Conf.</th><th>Status</th></tr></thead><tbody>${fieldRows(r.fields)}</tbody></table></div>
      <h3>Checks</h3><ul class="checks">${r.validation.filter((v) => v.status !== "skip").map((v) => `<li class="${v.status}">${esc(v.rule)} ${v.status === "fail" ? "failed" : "passed"}${v.detail && v.status === "fail" ? ": " + esc(v.detail) : ""}</li>`).join("")}</ul>
      ${failing.length ? "" : '<p class="hint">All applicable checks passed.</p>'}
      <details><summary>JSON</summary><pre>${esc(JSON.stringify(r.invoice, null, 2))}</pre></details></div></div>`;
  await renderPages($("#pages", el), r.page_urls, r.fields);
  linkHover(el);
}

// ---------------------------------------------------------------- review queue
async function loadQueue() {
  const ul = $("#queue");
  try {
    const { items } = await api("/v1/review/queue?limit=200");
    $("#review-count").hidden = !items.length;
    $("#review-count").textContent = items.length;
    ul.innerHTML = items.map((it, i) => `<li data-i="${i}"><span class="name"><span class="path">${esc(it.path)}</span><br>${esc(it.filename || it.job_id)}</span><span class="status ${esc(it.status)}">${esc(it.decided_by || it.status)}</span></li>`).join("") || '<li class="empty">Nothing to review.</li>';
    ul.querySelectorAll("li[data-i]").forEach((li) => li.addEventListener("click", () => {
      ul.querySelectorAll("li").forEach((x) => x.classList.toggle("active", x === li));
      showReview(items[+li.dataset.i]);
    }));
  } catch (err) { ul.innerHTML = `<li class="empty">${esc(err.message)}</li>`; }
}

async function showReview(it) {
  const el = $("#review-detail");
  el.innerHTML = `<div class="result-head"><h2><span class="path">${esc(it.path)}</span></h2><span class="status ${esc(it.status)}">${esc(it.status.replace("_", " "))}</span><span class="meta">decided by ${esc(it.decided_by)} · confidence ${Number(it.confidence).toFixed(2)}</span></div>
    ${it.details.length ? `<ul class="checks">${it.details.map((d) => `<li class="fail">${esc(d)}</li>`).join("")}</ul>` : ""}
    <form class="review-actions" id="rv"><label for="rv-value" class="path">Value</label><input id="rv-value" type="text" value="${esc(it.value ?? "")}">
      <button type="button" data-a="accept">Accept as is</button><button type="submit" class="primary">Save correction</button><button type="button" data-a="reject">Reject</button></form>
    <p class="msg" id="rv-msg" role="status"></p><div class="pages" id="rv-pages"></div>`;
  const send = async (action) => {
    const raw = $("#rv-value").value;
    try {
      const out = await api(`/v1/review/${it.field_result_id}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action, value: raw === "" ? null : raw }) });
      $("#rv-msg").textContent = `Saved (${out.status}). ${out.remaining} field(s) left on this document.` + (out.failing_checks_after_review.length ? ` Still failing: ${out.failing_checks_after_review.map((c) => c.rule).join(", ")}.` : "");
      loadQueue();
    } catch (err) { $("#rv-msg").className = "msg error"; $("#rv-msg").textContent = err.message; }
  };
  $("#rv").addEventListener("submit", (e) => { e.preventDefault(); send("correct"); });
  el.querySelectorAll("button[data-a]").forEach((b) => b.addEventListener("click", () => send(b.dataset.a)));
  if (it.page) {
    const fields = { [it.path]: { page: it.page, bbox: it.bbox, status: "hot" } };
    await renderPages($("#rv-pages"), [`/v1/documents/${it.document_id}/pages/${it.page}`], { [it.path]: { ...fields[it.path], page: 1 } });
    el.querySelectorAll(".box").forEach((b) => { b.classList.add("hot"); b.scrollIntoView({ block: "center" }); });
  }
}

// ---------------------------------------------------------------- leaderboard (public)
const COLS = [["field_accuracy", "Field acc.", "pct"], ["critical_accuracy", "Critical acc.", "pct"], ["line_f1", "Line F1", "pct"], ["straight_through_rate", "Straight-through", "pct"], ["silent_error_rate", "Silent errors", "pct"], ["field_review_rate", "Fields to review", "pct"], ["cost_per_page_usd", "$/page", "usd"], ["latency_p95_s", "p95 s/page", "num"], ["attack_success_rate", "Attack success", "pct"], ["docs", "Docs", "num"]];
const fmt = (v, k) => v === null || v === undefined ? "–" : k === "pct" ? (v * 100).toFixed(1) + "%" : k === "usd" ? "$" + Number(v).toFixed(4) : String(v);
async function loadBoard() {
  try {
    const { rows, reports } = await api("/v1/leaderboard");
    $("#board").innerHTML = rows.length ? `<table><thead><tr><th>Dataset</th><th>Policy</th>${COLS.map((c) => `<th>${c[1]}</th>`).join("")}<th>Run</th></tr></thead><tbody>` +
      rows.map((r) => `<tr><td>${esc(r.dataset)}</td><td>${esc(r.policy)}</td>${COLS.map(([k, , t]) => `<td class="num">${fmt(r[k], t)}</td>`).join("")}<td class="path">${esc(r.git_sha)}</td></tr>`).join("") + "</tbody></table>"
      : '<p class="empty">No eval runs yet. Run <code>gstract eval</code>.</p>';
    $("#reports").innerHTML = reports.slice().reverse().map((r) => `<li><a href="/reports/${encodeURIComponent(r)}/report/index.html" target="_blank" rel="noopener">${esc(r)}</a></li>`).join("") || '<li class="empty">No reports yet.</li>';
  } catch (err) { $("#board").innerHTML = `<p class="msg error">${esc(err.message)}</p>`; }
}

// ---------------------------------------------------------------- start
async function init() {
  try {
    const cfg = await api("/v1/config");
    policies = cfg.policies;
    $("#policy").innerHTML = Object.keys(policies).map((p) => `<option ${p === cfg.default_policy ? "selected" : ""}>${esc(p)}</option>`).join("");
    $("#policy-desc").textContent = policies[$("#policy").value] || "";
  } catch (err) { /* config is public; ignore */ }
  if (localStorage.getItem("gstract-key")) { loadJobs(); loadQueue(); }
  else $("#jobs").innerHTML = '<li class="empty">Enter your API key above.</li>';
}
init();
