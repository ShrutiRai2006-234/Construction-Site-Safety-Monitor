"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 1) => (x == null || isNaN(x) ? "–" : (x * 100).toFixed(d) + "%");
const num = (x, d = 3) => (x == null || isNaN(x) ? "–" : Number(x).toFixed(d));
const tm = (t) => new Date(t * 1000).toLocaleTimeString();
const SEV = { critical: "crit", high: "bad", medium: "warn", low: "info" };

function toast(msg) {
  const t = document.createElement("div"); t.className = "toast"; t.textContent = msg; document.body.append(t);
  setTimeout(() => t.remove(), 5000);
}
async function api(path, opts = {}) {
  const o = { ...opts };
  if (o.json !== undefined) { o.body = JSON.stringify(o.json); o.headers = { "Content-Type": "application/json" }; delete o.json; }
  const r = await fetch(path, o);
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch (_) {} toast(`${path}: ${m}`); throw new Error(m); }
  return r.headers.get("content-type")?.includes("json") ? r.json() : r;
}
async function uploadFile(file) { const fd = new FormData(); fd.append("file", file); return api("/api/upload", { method: "POST", body: fd }); }

/* ---------- charts ---------- */
Chart.defaults.color = "#8a96a3"; Chart.defaults.borderColor = "#262e38"; Chart.defaults.font.family = "Segoe UI, system-ui, sans-serif";
Chart.defaults.animation = false; Chart.defaults.plugins.legend.labels.boxWidth = 10;
const lineOpts = (yMax) => ({ responsive: true, maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
  scales: { x: { ticks: { maxTicksLimit: 6 } }, y: { beginAtZero: true, max: yMax, ticks: { precision: 0 } } }, elements: { point: { radius: 0 }, line: { tension: .3, borderWidth: 2 } } });
const chRisk = new Chart($("#ch-risk"), { type: "line", data: { labels: [], datasets: [
  { label: "risk", data: [], borderColor: "#f2555a", backgroundColor: "#f2555a22", fill: true }] }, options: { ...lineOpts(1), plugins: { legend: { display: false } } } });
const chComp = new Chart($("#ch-comp"), { type: "line", data: { labels: [], datasets: [
  { label: "workers", data: [], borderColor: "#4ea1ff" }, { label: "helmet observed", data: [], borderColor: "#34c77b" },
  { label: "vest observed", data: [], borderColor: "#f5a524" }, { label: "in zone", data: [], borderColor: "#ff4d8d" }] }, options: lineOpts() });
let chTimeline = null; const charts = {};

/* ---------- router ---------- */
const TITLES = { live: "Live Monitor", zones: "Zone Designer", incidents: "Incidents & Timeline", review: "Review Queue",
  models: "Model Performance", lab: "Research Lab · Units I–III", codemap: "Code Map", xai: "Explainability", settings: "Settings" };
const LOADERS = {};
function route() {
  const [p, qs] = (location.hash || "#live").slice(1).split("?"); const page = TITLES[p] ? p : "live"; route.qs = new URLSearchParams(qs || "");
  $$(".page").forEach((s) => (s.hidden = s.id !== `page-${page}`));
  $$("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.page === page));
  $("#page-title").textContent = TITLES[page]; $(".sidebar").classList.remove("open");
  LOADERS[page]?.();
}
window.addEventListener("hashchange", route);
$("#menu").onclick = () => $(".sidebar").classList.toggle("open");
setInterval(() => ($("#clock").textContent = new Date().toLocaleTimeString()), 1000);

/* ---------- live ---------- */
let srcKind = "webcam";
$$("#src-tabs button").forEach((b) => (b.onclick = () => {
  srcKind = b.dataset.src; $$("#src-tabs button").forEach((x) => x.classList.toggle("active", x === b));
  $("#opt-webcam").hidden = srcKind !== "webcam"; $("#opt-file").hidden = !["video", "image"].includes(srcKind);
  $("#file-in").accept = srcKind === "image" ? "image/*" : "video/*";
}));
$("#btn-start").onclick = async () => {
  const camera = $("#cam-id").value.trim() || "cam0"; const body = { kind: srcKind, camera };
  try {
    $("#btn-start").disabled = true;
    if (srcKind === "webcam") body.index = +$("#cam-index").value || 0;
    if (srcKind === "video" || srcKind === "image") {
      const f = $("#file-in").files[0]; if (!f) { toast("Choose a file first"); return; }
      $("#run-info").textContent = "Uploading…"; const up = await uploadFile(f); body.path = up.path; body.name = up.name;
    }
    $("#run-info").textContent = srcKind === "image" ? "Analysing…" : "Starting…";
    await api("/api/source", { method: "POST", json: body });
    $("#stream").src = "/stream.mjpg?" + Date.now();
  } finally { $("#btn-start").disabled = false; }
};
$("#btn-stop").onclick = () => api("/api/source", { method: "POST", json: { kind: "stop" } });
$("#seg-toggle").onchange = (e) => api("/api/segmentation", { method: "POST", json: { on: e.target.checked } });

function kpi(label, val, sub, tone) { return `<div class="kpi" style="--tone:${tone}"><div class="k-label">${label}</div><div class="k-val">${val}</div><div class="k-sub">${sub}</div></div>`; }
const tone = (x, good = .9, ok = .7) => (x == null ? "var(--line-2)" : x >= good ? "var(--ok)" : x >= ok ? "var(--warn)" : "var(--bad)");
const stTag = (s) => `<span class="tag ${{ compliant: "ok", violation: "bad", uncertain: "warn", observing: "dim" }[s] || "dim"}">${esc(s)}</span>`;

function renderStatus(s) {
  const r = s.runner || {}; const running = r.status === "running";
  const pr = $("#pill-run"); pr.className = "pill " + (running ? "run" : r.status === "error" ? "bad" : "");
  pr.lastChild.textContent = running ? `Live · ${r.name}` : r.status === "error" ? "Error" : r.status === "finished" ? "Finished" : "Idle";
  const h = s.health || {}; const ph = $("#pill-health");
  ph.className = "pill " + (h.status === "ok" ? "ok" : h.status === "degraded" ? "warn" : h.status === "disconnected" ? "bad" : "");
  ph.lastChild.textContent = h.status === "ok" ? "Camera OK" : h.status === "idle" ? "Camera idle" : `Camera ${h.status}`;
  $("#pill-device").textContent = `${s.gpu} · ${s.detector}`;
  const active = s.active_alerts || [];
  $("#kpis").innerHTML = [
    kpi("Workers in view", s.workers, `${s.uncertain} uncertain observation${s.uncertain === 1 ? "" : "s"}`, "var(--info)"),
    kpi("Helmet compliance", pct(s.helmet_compliance, 0), "of workers with visible head", tone(s.helmet_compliance)),
    kpi("Vest compliance", pct(s.vest_compliance, 0), "of workers with visible torso", tone(s.vest_compliance)),
    kpi("Zone occupancy", s.in_zone, `${s.zones} restricted zone${s.zones === 1 ? "" : "s"} on ${esc(s.camera)}`, s.in_zone ? "var(--crit)" : "var(--ok)"),
    kpi("Active alerts", active.length, `${s.review_pending} awaiting review`, active.length ? "var(--bad)" : "var(--ok)"),
    kpi("Processing", `${num(s.fps, 1)} <small class="muted">FPS</small>`, `mean ${num(s.latency_ms, 0)} ms · p95 ${num(s.latency_p95_ms, 0)} ms`, s.fps >= 10 ? "var(--ok)" : "var(--warn)"),
    kpi("Model confidence", pct(s.model_confidence, 0), "mean detection score", "var(--accent)"),
  ].join("");
  $("#alert-count").textContent = `${active.length} active`;
  $("#alert-list").innerHTML = active.length ? active.slice().reverse().map((a) => `
    <div class="alert" style="--sev:var(--${SEV[a.severity] || "info"})"><div class="bar"></div>
      <div><div class="msg">${esc(a.message)}</div><div class="meta"><span class="tag ${SEV[a.severity]}">${esc(a.severity)}</span> ${esc(a.camera)} · since ${tm(a.start)} · ${(a.end - a.start).toFixed(0)} s</div></div>
    </div>`).join("") : `<div class="empty">No active alerts</div>`;
  $("#health").innerHTML = h.status && h.status !== "idle" ? `<div class="h-status">${h.reliable ? "Feed reliable for safety decisions" : "⚠ " + esc((h.issues || []).join(", ") || h.status)}</div>
      <div class="muted">Sharpness</div><div>${num(h.blur, 0)}</div><div class="muted">Brightness</div><div>${num(h.brightness, 0)}</div>
      <div class="muted">Scene similarity</div><div>${num(h.scene_similarity, 2)}</div><div class="muted">Frames processed</div><div>${s.frames}</div>`
    : `<div class="empty" style="grid-column:1/-1">No camera connected</div>`;
  const tr = s.trend || []; const lab = tr.map((x) => new Date(x.t * 1000).toLocaleTimeString());
  chRisk.data.labels = lab; chRisk.data.datasets[0].data = tr.map((x) => x.risk); chRisk.update();
  chComp.data.labels = lab; ["workers", "helmet_ok", "vest_ok", "in_zone"].forEach((k, i) => (chComp.data.datasets[i].data = tr.map((x) => x[k]))); chComp.update();
  $("#tracks tbody").innerHTML = (s.tracks || []).map((t) => `<tr><td><b>#${t.track_id}</b></td><td>${stTag(t.helmet)}</td><td>${stTag(t.vest)}</td>
    <td>${t.in_zone ? '<span class="tag crit">inside</span>' : '<span class="tag dim">outside</span>'}</td>
    <td class="num">${t.zone_dist < -1e8 ? "no zone" : t.zone_dist >= 0 ? Math.round(t.zone_dist) + " px inside" : Math.round(-t.zone_dist) + " px away"}</td>
    <td class="num">${t.risk == null ? "–" : num(t.risk, 2)}</td><td class="num">${num(t.conf, 2)}</td></tr>`).join("") || `<tr><td colspan="7" class="empty">No workers tracked</td></tr>`;
  const prog = r.progress; $("#progress div").style.width = prog == null ? "0" : `${Math.round(prog * 100)}%`;
  $("#run-info").textContent = r.status === "error" ? (r.error || "error") : r.name ? `${r.kind}: ${r.name}` : "";
  const ex = $("#export-link"); ex.hidden = !r.export; if (r.export) ex.href = `/exports/${encodeURIComponent(r.export)}`;
  $("#seg-toggle").checked = !!s.show_seg;
  $("#nav-alerts").textContent = active.length || ""; $("#nav-review").textContent = s.review_pending || "";
  window._status = s;
}
async function poll() { try { renderStatus(await (await fetch("/api/status")).json()); } catch (_) {} setTimeout(poll, 1000); }

/* ---------- zones ---------- */
const zc = $("#z-canvas"), zx = zc.getContext("2d"); let zImg = null, zones = [], draft = [];
function zDraw() {
  zx.clearRect(0, 0, zc.width, zc.height);
  if (zImg) zx.drawImage(zImg, 0, 0, zc.width, zc.height); else { zx.fillStyle = "#111"; zx.fillRect(0, 0, zc.width, zc.height); zx.fillStyle = "#666"; zx.font = "16px Segoe UI"; zx.fillText("Load a live frame or upload a frame from this camera", 30, 40); }
  const poly = (pts, fill, stroke, closed) => {
    if (!pts.length) return; zx.beginPath(); pts.forEach(([x, y], i) => (i ? zx.lineTo : zx.moveTo).call(zx, x * zc.width, y * zc.height));
    if (closed) { zx.closePath(); zx.fillStyle = fill; zx.fill(); } zx.strokeStyle = stroke; zx.lineWidth = 2; zx.stroke();
    pts.forEach(([x, y]) => { zx.fillStyle = stroke; zx.fillRect(x * zc.width - 3, y * zc.height - 3, 6, 6); });
  };
  zones.forEach((z) => { poly(z.points, "#f2555a33", "#f2555a", true); zx.fillStyle = "#fff"; zx.font = "bold 14px Segoe UI"; zx.fillText(z.name, z.points[0][0] * zc.width + 6, z.points[0][1] * zc.height - 6); });
  poly(draft, "#f5a52433", "#f5a524", false);
  $("#z-list").innerHTML = zones.map((z, i) => `<li><span>${esc(z.name)} <span class="muted small">(${z.points.length} pts)</span></span><button class="btn small danger" data-del="${i}">Delete</button></li>`).join("") || `<li class="muted small">No zones defined for this camera</li>`;
  $$("[data-del]").forEach((b) => (b.onclick = () => { zones.splice(+b.dataset.del, 1); zDraw(); }));
}
function zLoadImg(src) { const im = new Image(); im.onload = () => { zImg = im; zc.height = Math.round(zc.width * im.height / im.width); zDraw(); }; im.src = src; }
zc.onclick = (e) => { const r = zc.getBoundingClientRect(); draft.push([(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]); zDraw(); };
$("#z-close").onclick = () => { if (draft.length < 3) return toast("A zone needs at least 3 points"); zones.push({ name: $("#z-name").value || "zone", points: draft }); draft = []; zDraw(); };
$("#z-undo").onclick = () => { draft.pop(); zDraw(); };
$("#z-clear").onclick = () => { draft = []; zDraw(); };
$("#z-snap").onclick = () => zLoadImg("/api/snapshot?" + Date.now());
$("#z-file").onchange = (e) => { const f = e.target.files[0]; if (f) zLoadImg(URL.createObjectURL(f)); };
$("#z-cam").onchange = LOADERS.zones = async () => { zones = (await api(`/api/zones/${encodeURIComponent($("#z-cam").value)}`)).zones; if (!zImg) zLoadImg("/api/snapshot?" + Date.now()); zDraw(); };
$("#z-save").onclick = async () => {
  await api(`/api/zones/${encodeURIComponent($("#z-cam").value)}`, { method: "PUT", json: { zones } });
  $("#z-msg").textContent = `Saved ${zones.length} zone(s) · ${new Date().toLocaleTimeString()}`;
};

/* ---------- incidents ---------- */
LOADERS.incidents = async () => {
  const q = new URLSearchParams({ type: $("#f-type").value, severity: $("#f-sev").value, status: $("#f-status").value });
  const rows = await api("/api/alerts?" + q);
  $("#inc tbody").innerHTML = rows.map((a) => `<tr>
    <td>${a.uid}</td><td>${new Date(a.start * 1000).toLocaleString()}</td><td>${esc(a.camera)}</td><td>#${a.track_id}</td>
    <td><span class="tag info">${esc(a.type)}</span></td><td><span class="tag ${SEV[a.severity]}">${esc(a.severity)}</span></td>
    <td class="num">${(a.end - a.start).toFixed(1)} s</td><td>${esc(a.status)}</td>
    <td><select data-rev="${a.uid}">${["pending", "confirmed", "false_alert"].map((v) => `<option ${v === a.review ? "selected" : ""}>${v}</option>`).join("")}</select></td>
    <td>${a.screenshot ? `<img class="thumb" src="/incidents/${encodeURIComponent(a.screenshot)}" data-zoom alt="evidence">` : ""}</td>
    <td>${a.status === "active" ? `<button class="btn small" data-ack="${a.uid}">Acknowledge</button>` : ""}</td></tr>`).join("") || `<tr><td colspan="11" class="empty">No alerts recorded yet</td></tr>`;
  $$("[data-ack]").forEach((b) => (b.onclick = async () => { await api(`/api/alerts/${b.dataset.ack}/ack`, { method: "POST" }); LOADERS.incidents(); }));
  $$("[data-rev]").forEach((s) => (s.onchange = () => api(`/api/alerts/${s.dataset.rev}/review`, { method: "POST", json: { verdict: s.value } })));
  const sess = rows[0]?.session; const ev = rows.filter((a) => a.session === sess).reverse();
  const t0 = Math.min(...ev.map((a) => a.start)); const workers = [...new Set(ev.map((a) => `Worker #${a.track_id}`))];
  const col = { zone: "#ff4d8d", helmet: "#f2555a", vest: "#f0b429" };
  const ds = Object.keys(col).map((k) => ({ label: k, backgroundColor: col[k], borderSkipped: false, barThickness: 14,
    data: ev.filter((a) => a.type === k).map((a) => ({ x: [a.start - t0, Math.max(a.end - t0, a.start - t0 + 0.5)], y: `Worker #${a.track_id}` })) }));
  chTimeline?.destroy();
  chTimeline = new Chart($("#ch-timeline"), { type: "bar", data: { labels: workers, datasets: ds }, options: { indexAxis: "y", responsive: true, maintainAspectRatio: false,
    scales: { x: { type: "linear", title: { display: true, text: "seconds since first alert of session" } }, y: { stacked: true } },
    plugins: { tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.raw.x[0].toFixed(1)}–${c.raw.x[1].toFixed(1)} s` } } } } });
};
["#f-type", "#f-sev", "#f-status"].forEach((s) => ($(s).onchange = LOADERS.incidents));

/* ---------- review ---------- */
LOADERS.review = async () => {
  const items = await api(`/api/review?verdict=${$("#r-filter").value}`);
  $("#r-grid").innerHTML = items.map((r) => `<div class="r-card"><img src="/review-img/${encodeURIComponent(r.image)}" data-zoom alt="crop">
    <div class="r-body"><div><b>Worker #${r.track_id}</b> · ${esc(r.camera)} · ${tm(r.created)}</div>
    <div class="muted">${esc(r.kind)} evidence: <b>${esc(r.predicted)}</b> (conf ${num(r.confidence, 2)})</div>
    ${r.verdict === "pending" ? `<div class="row"><button class="btn small" data-v="confirmed" data-id="${r.uid}">Confirm</button>
      <button class="btn small danger" data-v="false_alert" data-id="${r.uid}">False alert</button></div>
      <div class="row"><select id="c-${r.uid}">${["helmet", "no_helmet", "vest", "no_vest", "not_a_person"].map((c) => `<option>${c}</option>`).join("")}</select>
      <button class="btn small" data-v="corrected" data-id="${r.uid}">Correct</button></div>` : `<span class="tag">${esc(r.verdict)} ${esc(r.corrected || "")}</span>`}
    </div></div>`).join("") || `<div class="empty">Queue is empty</div>`;
  $$("[data-v]").forEach((b) => (b.onclick = async () => {
    const id = b.dataset.id; await api(`/api/review/${id}`, { method: "POST", json: { verdict: b.dataset.v, corrected: b.dataset.v === "corrected" ? $(`#c-${id}`).value : null } });
    LOADERS.review();
  }));
};
$("#r-filter").onchange = LOADERS.review;

/* ---------- report helpers ---------- */
const table = (head, rows, cls = "") => `<div class="table-wrap"><table class="${cls}"><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const card = (title, body, sub = "") => `<div class="card"><div class="card-head"><h3>${title}</h3><span class="muted small">${sub}</span></div>${body}</div>`;
const pending = (what, cmd) => `<div class="empty">${what} not available yet — run <code>${cmd}</code></div>`;
const figs = (names, all) => `<div class="figs">${names.filter((n) => all.includes(n)).map((n) => `<figure><img class="fig" src="/figures/${n}" data-zoom alt="${n}"><figcaption>${n}</figcaption></figure>`).join("")}</div>`;
function cmTable(cm, names) {
  const mx = Math.max(...cm.flat());
  return `<div class="table-wrap"><table class="cm"><thead><tr><th>true \\ pred</th>${names.map((n) => `<th>${n}</th>`).join("")}</tr></thead><tbody>${cm.map((r, i) => `<tr><th>${names[i]}</th>${r.map((v, j) => `<td style="background:rgba(${i === j ? "52,199,123" : "242,85,90"},${(v / mx) * .7})">${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
function bar(id, labels, sets) {
  charts[id]?.destroy();
  const pal = ["#f5a524", "#4ea1ff", "#34c77b", "#ff4d8d"];
  charts[id] = new Chart($("#" + id), { type: "bar", data: { labels, datasets: sets.map((s, i) => ({ ...s, backgroundColor: pal[i % 4] })) },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { beginAtZero: true, max: 1 } } } });
}

/* ---------- model metrics (recalculated from stored test predictions: reports/metrics.json) ---------- */
function metricsSection(M) {
  if (!M) return card("Model metrics", pending("Recalculated metrics", "python tools/export_predictions.py && python tools/build_metrics.py"));
  const ok = M.checks.filter((c) => c.ok).length, list = (a) => a.map(esc).join(", ") || "nothing";
  let h = `<h2 class="sec">Model metrics <span class="tag ${M.all_checks_ok ? "ok" : "bad"}">${ok}/${M.checks.length} recalculated values equal the reported ones</span></h2>`;
  h += card("Which metrics, and why", table(["Task", "Metrics", "Why these metrics", "Computed in"], M.guide.map((g) => [esc(g.task), esc(g.metrics), esc(g.why), `<code>${esc(g.file)}</code>`]), "wrap"), esc(M.source));
  const c = M.classification, w = c.weakest, mb = c.majority_baseline;
  h += `<div class="grid two">` + card("Classification — PPE crops", table(["Average", "Precision", "Recall", "F1"], [["macro (every class equal)", pct(c.macro.precision), pct(c.macro.recall), pct(c.macro.f1)],
      ["weighted (by support)", pct(c.weighted.precision), pct(c.weighted.recall), pct(c.weighted.f1)]]) +
      table(["Class", "Precision", "Recall", "F1", "Support"], M.crop_classes.map((n) => { const x = c.per_class[n]; return [n, pct(x.precision), pct(x.recall), pct(x.f1), x.support]; })) +
      `<div class="note"><b>Accuracy alone misleads:</b> always predicting the most common training class (<b>${esc(mb.always_predict)}</b>) scores accuracy <b>${pct(mb.accuracy)}</b> but macro-F1 only <b>${pct(mb.macro_f1)}</b>, and never finds a single violation. The model: accuracy ${pct(c.accuracy)}, macro-F1 ${pct(c.macro.f1)}.</div>` +
      `<div class="note"><b>Weakest class: ${esc(w.class)}</b> (F1 ${pct(w.score)}). ${w.missed} of its ${c.per_class[w.class].support} test crops were missed — mistaken for ${list(w.confused_as)} (${w.confused_as_count} each). Most often wrongly predicted as ${esc(w.class)}: ${list(w.false_from)} (${w.false_from_count}).</div>`,
      `accuracy ${pct(c.accuracy)} · ${c.n_test} test crops`) +
    card("Confusion matrix (rows = true class, columns = predicted)", cmTable(c.confusion_matrix, M.crop_classes) + `<p class="pad muted small">Diagonal (green) = correct. Off-diagonal (red) = errors; darker = more.</p>`) + `</div>`;
  for (const [name, d] of Object.entries(M.detection)) {
    const wk = d.weakest;
    h += card(`Detection — ${esc(name)}`, table(["mAP@0.5", "mAP@0.5:0.95", "Mean IoU of matched boxes", "Precision / recall (conf ≥ 0.25)", "TP / FP / FN"],
        [[pct(d.mAP50), pct(d.mAP50_95), pct(d.mean_iou_tp), `${pct(d.precision)} / ${pct(d.recall)}`, `${d.tp} / ${d.false_positives} / ${d.fn}`]]) +
      table(["Class", "AP@0.5", "AP@0.5:0.95", "Best F1", "at precision / recall", "score threshold", "Mean IoU"], M.detection_classes.map((n, i) => { const b = d.per_class_best_f1[i] || {};
        return [n === wk.class ? `<b>${n}</b>` : n, pct(d.per_class_AP50[i]), pct(d.per_class_AP50_95[i]), pct(b.f1), `${pct(b.precision)} / ${pct(b.recall)}`, num(b.score_threshold, 2), pct(d.per_class_mean_iou_tp[i])]; })) +
      `<div class="note"><b>Weakest class: ${esc(wk.class)}</b> (AP@0.5 ${pct(wk.score)}). Of its ground-truth boxes, ${wk.missed_entirely} had no prediction at all (IoU ≥ 0.5, conf ≥ 0.25) and ${wk.missed} detected as another class (${list(wk.confused_as)}). Wrong detections labelled ${esc(wk.class)} came mostly from ${list(wk.false_from)} (${wk.false_from_count}).</div>`, "test split, 80 images · csm/detect_eval.py");
  }
  const s = M.segmentation;
  h += `<div class="grid two">` + card("Segmentation — U-Net (box-derived masks)", table(["Class", "IoU", "Dice"], s.classes.map((k) => [k, pct(s.per_class_IoU[k]), pct(s.per_class_Dice[k])])) +
      table(["Mean IoU", "Mean Dice", "Pixel accuracy"], [[pct(s.mIoU), pct(s.mean_Dice), pct(s.pixel_accuracy)]]) +
      `<div class="note">Pixel accuracy (${pct(s.pixel_accuracy)}) is higher than mean IoU (${pct(s.mIoU)}) because background is most of the image. Masks are rectangles painted from boxes, not true outlines.</div>`) +
    card("Zone-entry alerts — 2×2 tables (SIMULATED trajectories)", Object.entries(M.alerts).map(([k, a]) => { const f = a.frame_2x2, e = a.event;
      return `<h4>${esc(k)}</h4>` + table(["frames", "alert", "no alert"], [["unsafe (truth)", `TP ${f.tp.toLocaleString()}`, `FN ${f.fn.toLocaleString()}`], ["safe (truth)", `FP ${f.fp.toLocaleString()}`, `TN ${f.tn.toLocaleString()}`]]) +
        `<p class="pad small">Frame-level P ${pct(f.precision)} · R ${pct(f.recall)} · F1 ${pct(f.f1)}. Event-level (no TN for events): TP ${e.tp} · FP ${e.fp} · FN ${e.fn} → P ${pct(e.precision)} · R ${pct(e.recall)} · F1 ${pct(e.f1)} · ${num(e.false_alerts_per_hour, 1)} false alerts/h</p>`; }).join("")) + `</div>`;
  h += card("Recalculation checks", table(["Value", "Reported", "Recalculated", "|diff|", ""], M.checks.map((x) => [esc(x.name), num(x.reported, 4), num(x.recalculated, 4), num(x.abs_diff, 4), `<span class="tag ${x.ok ? "ok" : "bad"}">${x.ok ? "equal" : "differs"}</span>`])), "tests/test_metrics.py checks these");
  return h + `<h2 class="sec">Benchmarks & experiments</h2>`;
}

/* ---------- models ---------- */
LOADERS.models = async () => {
  const R = await api("/api/reports"); const F = R._figures; let h = metricsSection(R.metrics);
  const d = R.detection;
  if (d) {
    const ms = ["YOLO11s", "RetinaNet-R50-FPN"].filter((k) => d[k]);
    const best = (k, hi = true) => { const v = ms.map((m) => d[m][k]); return (m) => (d[m][k] === (hi ? Math.max(...v) : Math.min(...v)) && ms.length > 1 ? "best" : ""); };
    const rowsDef = [["mAP@0.5", "mAP50", pct], ["mAP@0.5:0.95", "mAP50_95", pct], ["Precision (conf≥0.25)", "precision", pct], ["Recall (conf≥0.25)", "recall", pct],
      ["False positives", "false_positives", (x) => x, false], ["Latency mean (ms)", "latency_ms_mean", (x) => num(x, 1), false], ["Latency p95 (ms)", "latency_ms_p95", (x) => num(x, 1), false],
      ["FPS", "fps", (x) => num(x, 1)], ["Parameters (M)", "params_M", (x) => num(x, 1), false], ["Model size (MB)", "model_size_mb", (x) => num(x, 1), false], ["Peak GPU memory (MB)", "peak_gpu_mem_mb", (x) => num(x, 0), false]];
    h += card("Object detection benchmark", table(["Metric", ...ms], rowsDef.map(([l, k, f, hi = true]) => [l, ...ms.map((m) => `<span class="${best(k, hi)(m)}">${f(d[m][k])}</span>`)])) +
      `<div class="chart tall"><canvas id="c-ap"></canvas></div>`, `${esc(d.split)} · same evaluator for both`);
    const rb = d.robustness_YOLO11s;
    h += `<div class="grid two">` + card("Robustness (YOLO11s)", table(["Condition", "mAP@0.5", "Recall", "Δ mAP vs clean"], Object.entries(rb).map(([k, v]) => [k.replace("_", " "), pct(v.mAP50), pct(v.recall), k === "clean" ? "–" : pct(v.mAP50 - rb.clean.mAP50)])), "synthetic perturbations of the test split") +
      card("Robustness chart", figs(["det_robustness.png"], F), "YOLO training curves: experiments/yolo/ppe_yolo11s/results.png") + `</div>`;
  } else h += card("Object detection benchmark", pending("Detection benchmark", "python tools/evaluate_detectors.py"));
  const c = R.classifier;
  h += c ? `<div class="grid two">` + card("PPE crop classifier (ResNet-style CNN)", table(["Metric", "Test"], [["Accuracy", pct(c.test.accuracy)], ["Macro F1", pct(c.test.macro_f1)],
      ...c.classes.map((n) => [`${n} precision / recall`, `${pct(c.test.precision[n])} / ${pct(c.test.recall[n])}`]), ["Parameters", c.n_params.toLocaleString()], ["Latency per crop", `${num(c.latency_ms_per_crop, 2)} ms (${c.device})`]]), "helmet / no_helmet / vest / no_vest") +
      card("Confusion matrix (test)", cmTable(c.test.confusion_matrix, c.classes) + `<h4>Ablations</h4>` + table(["Configuration", "Test acc.", "Test macro-F1", "Best val macro-F1"],
      Object.entries(c.ablations).map(([k, v]) => [k, pct(v.test_accuracy), pct(v.test_macro_f1), pct(v.best_val_macro_f1)]))) + `</div>`
    : card("PPE crop classifier", pending("Classifier results", "python tools/train_classifier.py"));
  const s = R.segmentation;
  h += s ? card("Segmentation", table(["Model", "Task", "Metric", "Value", "Labels"], [
      ["Lightweight U-Net", "semantic (bg/person/vest/helmet)", "mIoU / mean Dice", `${pct(s.semantic_unet.test.mIoU)} / ${pct(s.semantic_unet.test.mean_Dice)}`, s.semantic_unet.labels],
      ...Object.entries(s.semantic_unet.test.per_class_IoU).map(([k, v]) => ["", `IoU ${k}`, "", pct(v), ""]),
      ["YOLO11n-seg", "instance (person)", "box AP@0.5 / AP@0.5:0.95", `${pct(s.instance_yolo11n_seg.person_instance_box_AP50)} / ${pct(s.instance_yolo11n_seg.person_instance_box_AP50_95)}`, s.instance_yolo11n_seg.weights]]) +
      `<div class="note">Construction-PPE provides boxes only: semantic masks are box-derived weak labels and mask AP cannot be measured. Instance masks come from a COCO-pretrained model.</div>` + figs(["seg_examples.png"], F))
    : card("Segmentation", pending("Segmentation results", "python tools/train_segmentation.py"));
  const l = R.lstm;
  h += l ? card("Temporal unsafe-event model (2-layer LSTM)", `<div class="note">${esc(l.data)}. Event = entering a restricted zone; forecast horizon ${l.horizon_frames / l.fps} s.</div>` +
      table(["Method", "Event precision", "Event recall", "Event F1", "False alerts / h", "Mean delay (s, <0 = early)"], Object.entries(l.results).map(([k, v]) => [k, pct(v.precision), pct(v.recall), pct(v.f1), num(v.false_alerts_per_hour, 1), num(v.mean_delay_s, 2)])) + figs(["lstm_eval.png"], F),
      `test sequences: ${l.splits.test}`) : card("LSTM", pending("LSTM results", "python tools/train_lstm.py"));
  const v = R.vae;
  h += v ? card("Conditional VAE — rare-event augmentation", table(["Training data", "Train size", "Test accuracy", "Test macro-F1", "no_helmet recall", "no_vest recall"],
      Object.entries(v.augmentation_experiment).map(([k, x]) => [k, x.train_size, pct(x.test_accuracy), pct(x.test_macro_f1), pct(x.test_recall.no_helmet), pct(x.test_recall.no_vest)])) +
      `<div class="note">${esc(v.note)}. Synthetic crops added: ${Object.entries(v.synthetic_added).map(([k, n]) => `${k} ${n}`).join(", ")}.</div>` + figs(["vae_latent.png", "vae_samples.png"], F), `latent dim ${v.latent_dim}`)
    : card("Conditional VAE", pending("VAE results", "python tools/train_cvae.py"));
  $("#models-body").innerHTML = `<div class="page">${h}</div>`;
  if (d) { const ms = ["YOLO11s", "RetinaNet-R50-FPN"].filter((k) => d[k]); bar("c-ap", d.classes, ms.map((m) => ({ label: `${m} AP@0.5`, data: d[m].per_class_AP50 }))); }
};

/* ---------- lab ---------- */
LOADERS.lab = async () => {
  const [R, J] = await Promise.all([api("/api/reports"), api("/api/jobs")]); const F = R._figures; let h = "";
  const jobBtn = (k, label) => `<button class="btn small" data-job="${k}">${label}</button> <span class="tag ${{ passed: "ok", failed: "bad", running: "warn" }[J[k]?.status] || "dim"}">${J[k]?.status || "not run"}</span>`;
  h += card("Automated tests & lab runners", `<div class="row pad">${jobBtn("tests", "Run unit tests")} ${jobBtn("lab_unit1", "Re-run Unit I")} ${jobBtn("lab_unit2", "Re-run Unit II")} ${jobBtn("lab_unit3", "Re-run Unit III")} ${jobBtn("train_lstm", "Re-train LSTM")}</div>` +
    Object.entries(J).filter(([, j]) => j.tail).map(([k, j]) => `<h4>${k}</h4><pre class="log">${esc(j.tail)}</pre>`).join(""));
  const u1 = R.unit1;
  if (u1) {
    const mp = Object.entries(u1.mcculloch_pitts).map(([g, t]) => [g, ...Object.values(t)]);
    h += card("Unit I — neurons, MLP, backpropagation, optimizers (from-scratch NumPy)",
      `<div class="grid two"><div>${table(["Gate", "x=[0,0]", "[0,1]", "[1,0]", "[1,1]"], mp)}<p class="pad muted small">McCulloch-Pitts threshold units. Sigmoid neuron output at x=[1,2]: ${num(u1.sigmoid_neuron.output)}. Gradient check (max relative error, backprop vs central difference): <b>${u1.gradient_check_max_rel_error.toExponential(2)}</b>. Data: ${esc(u1.data.source)}, ${u1.data.train} train / ${u1.data.val} val.</p></div>
       <div>${table(["Experiment", "Setting", "Train acc.", "Val acc."], Object.entries(u1.experiments).flatMap(([e, v]) => Object.entries(v).map(([k, x], i) => [i ? "" : e.replace("_", " "), k, pct(x.final_train_acc), pct(x.final_val_acc)])))}</div></div>` +
      `<h4>SVD feature analysis</h4><p class="pad">${u1.svd.components_for_90pct} singular components explain 90% of variance; MLP on these SVD features: val acc ${pct(u1.svd.mlp_on_svd_features.final_val_acc)}.</p>` +
      `<h4>Parameters vs hyperparameters</h4><p class="pad">${Object.entries(u1.parameters_vs_hyperparameters["parameters (learned)"]).map(([k, n]) => `${k}: <b>${n.toLocaleString()}</b> learned parameters`).join(" · ")}<br><span class="muted">Hyperparameters (chosen, not learned): ${u1.parameters_vs_hyperparameters["hyperparameters (chosen)"].join(", ")}</span></p>` +
      figs(["u1_optimizers.png", "u1_initialization.png", "u1_activation.png", "u1_activations.png", "u1_loss_function.png", "u1_learning_rate.png", "u1_batch_size.png", "u1_regularization.png", "u1_overfitting.png", "u1_augmentation.png", "u1_svd.png", "u1_eigen_crops.png"], F));
  } else h += card("Unit I", pending("Unit I results", "python tools/lab_unit1.py"));
  const u2 = R.unit2;
  h += u2 ? card("Unit II — tensor mathematics", table(["Operation", "Result"], [["Tensor creation", `shape ${u2.creation.shape}, rank ${u2.creation.rank}`],
      ...Object.entries(u2.reshape).map(([k, v]) => [`reshape ${k}`, String(v)]), ["Broadcasting (6,1)*(1,4)", String(u2.broadcasting["(6,1)*(1,4) shape"])],
      ["Inner product u·v / einsum", `${num(u2.inner_product["u.v"])} / ${num(u2.inner_product.einsum)}`], ["Matmul equals einsum", String(u2.matmul.matches_einsum)],
      ["Expression NumPy == torch", String(u2.expression.numpy_equals_torch)], ["Gradient: analytical vs numerical", u2.gradient_check.analytical_vs_numerical_rel_err.toExponential(2)],
      ["Gradient: analytical vs autograd", u2.gradient_check.analytical_vs_autograd_rel_err.toExponential(2)],
      ...Object.entries(u2.svd.rank_k_compression).map(([k, v]) => [`SVD rank-${k} compression`, `error ${pct(v.rel_error)} at ${pct(v.storage_ratio)} storage`])]) + figs(["u2_tensor_ops.png", "u2_gradients_svd.png"], F))
    : card("Unit II", pending("Unit II results", "python tools/lab_unit2.py"));
  const u3 = R.unit3;
  h += u3 ? card("Unit III — learning rules & convolution", table(["Rule", "Behaviour", "Observation"], [
      ["Hebbian", esc(u3.comparison.Hebbian), `|w| = ${u3.hebbian.final_norm.toExponential(2)}, cos(PC1) = ${num(u3.hebbian.cos_to_pc1)}`],
      ["Oja (modified Hebbian)", esc(u3.comparison.Oja), `|w| = ${num(u3.oja_modified_hebbian.final_norm)}, cos(PC1) = ${num(u3.oja_modified_hebbian.cos_to_pc1)}`],
      ["Competitive", esc(u3.comparison.Competitive), `quantisation error ${num(u3.competitive.quantisation_error_per_epoch[0], 2)} → ${num(u3.competitive.quantisation_error_per_epoch.at(-1), 2)}`],
      ["Error-correction", esc(u3.comparison["Error-correction"]), `errors/epoch ${u3.error_correction.errors_per_epoch[0]} → ${u3.error_correction.errors_per_epoch.at(-1)}`],
      ["Hopfield energy", esc(u3.comparison["Boltzmann/energy"]), `E ${num(u3.hopfield_energy.start_energy, 1)} → ${num(u3.hopfield_energy.final_energy, 1)}, recall overlap ${num(u3.hopfield_energy.recall_overlap, 2)}`],
      ["Boltzmann (annealed)", esc(u3.boltzmann_annealing.behaviour), `E → ${num(u3.boltzmann_annealing.final_energy, 1)}, overlap ${num(u3.boltzmann_annealing.recall_overlap, 2)} (−1 = inverted mirror state, equal energy)`],
      ["2D / 3D convolution", esc(u3.convolution.note), `2D ${u3.convolution.conv2d_input}→${u3.convolution.conv2d_output}; 3D ${u3.convolution.conv3d_input}→${u3.convolution.conv3d_output}`]]) +
      figs(["u3_hebbian_oja.png", "u3_competitive.png", "u3_energy.png", "u3_conv2d.png", "u3_conv3d.png"], F))
    : card("Unit III", pending("Unit III results", "python tools/lab_unit3.py"));
  $("#lab-body").innerHTML = `<div class="page">${h}</div>`;
  $$("[data-job]").forEach((b) => (b.onclick = async () => { await api(`/api/jobs/${b.dataset.job}`, { method: "POST" }); LOADERS.lab(); pollJobs(); }));
};
function pollJobs() { setTimeout(async () => { const J = await api("/api/jobs"); if (location.hash === "#lab") { LOADERS.lab(); if (Object.values(J).some((j) => j.status === "running")) pollJobs(); } }, 2500); }

/* ---------- code map ---------- */
let cmSel = null;
async function cmShow(file, line) {
  const f = await api(`/api/codemap/file?path=${encodeURIComponent(file)}`); cmSel = { path: f.path, line };
  $("#cm-file").textContent = line ? `${f.path}:${line}` : f.path; $("#cm-open").disabled = false;
  $("#cm-code").innerHTML = f.lines.map((l, i) => `<div class="cm-line${i + 1 === line ? " hl" : ""}" id="cm-l${i + 1}"><span class="ln">${i + 1}</span><span>${esc(l)}</span></div>`).join("");
  $(`#cm-l${line || 1}`)?.scrollIntoView({ block: "center" });
}
const cmHit = (file, line, label) => `<button class="cm-hit" data-file="${esc(file)}" data-line="${line ?? ""}"><code>${esc(file)}:${line ?? "?"}</code> ${line == null ? `<span class="stale">(text not found)</span> ` : ""}<span class="muted">${esc(label)}</span></button>`;
async function cmSearch(q) {
  const r = await api(`/api/codemap?q=${encodeURIComponent(q)}`);
  const n = r.topics.reduce((a, t) => a + t.places.length, 0);
  $("#cm-count").textContent = r.topics.length ? `${r.topics.length} topics · ${n} places` : r.fallback.length ? `no topic — ${r.fallback.length} plain-text matches` : "nothing found";
  $("#cm-results").innerHTML = r.topics.map((t) => `<div class="cm-topic"><h5>${esc(t.title)} <span class="tag dim">${esc(t.group)}</span></h5><p>${esc(t.summary)}</p>${t.places.map((p) => cmHit(p.file, p.line, p.note)).join("")}</div>`).join("") +
    (r.fallback.length ? `<div class="cm-topic"><h5>Plain-text search of the code</h5>${r.fallback.map((h) => cmHit(h.file, h.line, h.text)).join("")}</div>` : "") || `<div class="empty">No topic or code line matches “${esc(q)}”.</div>`;
  $$(".cm-hit").forEach((b) => (b.onclick = () => { $$(".cm-hit.active").forEach((x) => x.classList.toggle("active", false)); b.classList.add("active"); cmShow(b.dataset.file, +b.dataset.line || null); }));
  return r;
}
$("#cm-go").onclick = () => cmSearch($("#cm-q").value);
$("#cm-q").onkeydown = (e) => { if (e.key === "Enter") cmSearch($("#cm-q").value); };
$("#cm-open").onclick = async () => { if (!cmSel) return; const r = await api("/api/codemap/open", { method: "POST", json: cmSel }); toast(`Opened in ${r.editor === "code" ? "VS Code" : "Notepad"}: ${cmSel.path}:${cmSel.line || 1}`); };
LOADERS.codemap = async () => {  // #codemap?q=backpropagation opens the first result (used for screenshots / links)
  const q = route.qs.get("q"); if (q == null) { if (!$("#cm-results").innerHTML) cmSearch(""); return; }
  $("#cm-q").value = q; await cmSearch(q); $(".cm-hit")?.click();
};

/* ---------- xai ---------- */
$("#x-file").onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return; const fd = new FormData(); fd.append("file", f);
  $("#x-out").innerHTML = `<div class="empty">Explaining…</div>`;
  try { const r = await api("/api/gradcam", { method: "POST", body: fd });
    $("#x-out").innerHTML = `<img src="${r.image}?${Date.now()}" alt="Grad-CAM"><p class="muted small">${r.predictions.map((p) => `${p.class} ${num(p.prob, 2)}`).join(" · ")} — left: input crop, right: Grad-CAM (red = most influential)</p>`;
  } catch (_) { $("#x-out").innerHTML = ""; }
};
LOADERS.xai = async () => {
  const R = await api("/api/reports"); const t = R.classifier?.gradcam_deletion_test;
  $("#x-del").innerHTML = t ? `Deleting the <b>top-20% Grad-CAM pixels</b> drops classifier confidence by <b>${pct(t.mean_conf_drop_gradcam_top20)}</b> on average vs <b>${pct(t.mean_conf_drop_random20)}</b> for 20% random pixels (n=${t.n} test crops). ${t.mean_conf_drop_gradcam_top20 > t.mean_conf_drop_random20 ? "The maps highlight regions the model actually relies on." : "Maps are not more faithful than random here — interpret with caution."}` : pending("Deletion test", "python tools/train_classifier.py");
};

/* ---------- settings ---------- */
LOADERS.settings = async () => {
  const p = await api("/api/policy"); const s = window._status || {};
  const label = { require_helmet: "Require helmet", require_vest: "Require vest", window_frames: "Observation window (frames)", violation_fraction: "Violation fraction of window",
    min_confidence: "Min. evidence confidence", uncertain_fraction: "Uncertain fraction of window", zone_tolerance_px: "Zone boundary tolerance (px)",
    zone_persistence_frames: "Zone persistence (frames)", cooldown_s: "Alert cooldown (s)" };
  $("#policy").innerHTML = Object.entries(label).map(([k, l]) => typeof p[k] === "boolean"
    ? `<label>${l}<input type="checkbox" name="${k}" ${p[k] ? "checked" : ""} style="width:auto"></label>`
    : `<label>${l}<input name="${k}" type="number" step="any" value="${p[k]}"></label>`).join("") +
    `<div class="muted small">Severity: ${Object.entries(p.severity).map(([k, v]) => `${k} → ${v}`).join(" · ")}</div>`;
  $("#sys").innerHTML = [["Compute", s.gpu], ["Device", s.device], ["Detector", s.detector], ["GPU memory in use", s.gpu_mem_mb == null ? "–" : `${num(s.gpu_mem_mb, 0)} MB`],
    ["Active camera", s.camera], ["Frames processed", s.frames]].map(([k, v]) => `<div>${k}</div><div>${esc(v)}</div>`).join("");
};
$("#p-save").onclick = async () => {
  const body = {}; $$("#policy input").forEach((i) => (body[i.name] = i.type === "checkbox" ? i.checked : +i.value));
  await api("/api/policy", { method: "PUT", json: body }); $("#p-msg").textContent = "Policy applied · " + new Date().toLocaleTimeString();
};

/* ---------- modal ---------- */
document.addEventListener("click", (e) => { if (e.target.matches("[data-zoom]")) { $("#modal-img").src = e.target.src; $("#modal").hidden = false; } });
$("#modal-close").onclick = $("#modal").onclick = (e) => { if (e.target.id !== "modal-img") $("#modal").hidden = true; };
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#modal").hidden = true; });

route(); poll(); zDraw();
