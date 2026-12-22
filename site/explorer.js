// 3D cluster explorer: click through test 8's datasets; left = true groups, right = the picker's answer (or any option).
// Data: viz_data.json (made on the rented GPU by site/viz_labels.py). Plain canvas, no libraries.
(() => {
  const host = document.getElementById("explorer");
  if (!host) return;
  const PAL = ["#2f6feb", "#e5407a", "#10a374", "#e89a0c", "#7b5cfa", "#0b9bbe", "#f2661f", "#5b6683", "#c2185b", "#2e7d32",
    "#8d6e63", "#00838f", "#ad1457", "#6a1b9a", "#9e9d24", "#ef6c00", "#1565c0", "#4e342e", "#00695c", "#d84315"];
  const NAMES = { GMM: "GMM + BIC", SPHERE: "Sphere GMM", HDBSCAN: "HDBSCAN", SHAPES: "Shapes model", GRAPH: "kNN graph" };
  const PRETTY = window.T8 ? Object.fromEntries([...window.T8.real].map((r) => [r.id, r.name])) : {};
  // official test 8 scores (mean of 3 samples, every point; final8/raw8.json via compare_data.js)
  const OFF = window.T8 ? Object.fromEntries([...window.T8.real, ...window.T8.shapes].map((r) => [r.id, r])) : {};
  const score = (d, m) => { const r = OFF[d.id]; return r ? (m === "PICK" ? r.picker : r.opt[m]) : null; };
  const f3 = (v) => (v == null ? "–" : v.toFixed(3));
  host.innerHTML = `
    <div class="ex-top">
      <button class="ex-nav" data-d="-1" aria-label="Previous dataset">&larr;</button>
      <select class="ex-sel" aria-label="Dataset"></select>
      <button class="ex-nav" data-d="1" aria-label="Next dataset">&rarr;</button>
      <span class="ex-meta"></span>
    </div>
    <div class="ex-grid">
      <figure><figcaption><b>The true groups</b><span class="ex-k"></span></figcaption><canvas class="ex-c" data-side="truth"></canvas></figure>
      <figure><figcaption><b class="ex-rt"></b><span class="ex-ari"></span></figcaption><canvas class="ex-c" data-side="pred"></canvas></figure>
    </div>
    <div class="ex-chips"></div>
    <p class="ex-hint">Drag to turn the cloud. Each dot is one data point (800 sampled, squeezed from 16 dimensions to 3 for the picture). Colours on the right are matched to the true groups where they overlap; grey = called noise. Scores are test 8's official ones (3 samples, every point; noise points go to their nearest group).</p>`;
  const sel = host.querySelector(".ex-sel"), meta = host.querySelector(".ex-meta"), chips = host.querySelector(".ex-chips");
  const cv = [...host.querySelectorAll(".ex-c")];
  let D = [], i = 0, view = "PICK", ry = 0.6, rx = -0.35, auto = true, drag = null;

  function matchColors(truth, pred) {
    // give each predicted group the colour of the true group it overlaps most (greedy, largest first)
    const groups = [...new Set(pred)].filter((g) => g >= 0), over = {};
    groups.forEach((g) => { over[g] = {}; });
    pred.forEach((g, j) => { if (g >= 0) over[g][truth[j]] = (over[g][truth[j]] || 0) + 1; });
    const pairs = [];
    groups.forEach((g) => Object.entries(over[g]).forEach(([t, n]) => pairs.push([n, g, +t])));
    pairs.sort((a, b) => b[0] - a[0]);
    const col = {}, used = new Set();
    for (const [, g, t] of pairs) if (!(g in col) && !used.has(t)) { col[g] = t; used.add(t); }
    let extra = 0;
    groups.forEach((g) => { if (!(g in col)) { while (used.has(extra)) extra++; col[g] = extra; used.add(extra); } });
    return pred.map((g) => (g < 0 ? -1 : col[g]));
  }

  function draw() {
    const d = D[i]; if (!d) return;
    const pred = view === "PICK" ? d.labels[d.pick] : d.labels[view];
    const cols = { truth: d.truth, pred: matchColors(d.truth, pred) };
    const cy = Math.cos(ry), sy = Math.sin(ry), cx = Math.cos(rx), sx = Math.sin(rx);
    const P = d.pts.map(([a, b, c]) => { const x1 = a * cy + c * sy, z1 = -a * sy + c * cy; return [x1, b * cx - z1 * sx, b * sx + z1 * cx]; });
    const order = P.map((p, j) => j).sort((a, b) => P[a][2] - P[b][2]);
    for (const c of cv) {
      const dpr = window.devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
      if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
      const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
      const s = Math.min(w, h) * 0.43, lab = cols[c.dataset.side];
      for (const j of order) {
        const [x, y, z] = P[j], k = 1 / (1.9 - z * 0.45), r = 2.1 + 1.6 * (z + 1) / 2;
        g.beginPath(); g.arc(w / 2 + x * s * k, h / 2 - y * s * k, r, 0, 6.2832);
        g.fillStyle = lab[j] < 0 ? "#c4cad8" : PAL[lab[j] % PAL.length];
        g.globalAlpha = 0.55 + 0.4 * (z + 1) / 2; g.fill();
      }
      g.globalAlpha = 1;
    }
  }

  function setInfo() {
    const d = D[i], m = view === "PICK" ? d.pick : view;
    meta.innerHTML = `${d.kind === "shapes" ? "synthetic shapes" : d.kind} &middot; ${d.k} true groups &middot; test 8 score (ARI): your picker <b>${d.full.picker.toFixed(3)}</b>, GMM ${d.full.gmm.toFixed(3)}`;
    host.querySelector(".ex-k").textContent = ` · ${d.k} groups`;
    host.querySelector(".ex-rt").textContent = view === "PICK" ? `Your picker's answer (it chose ${NAMES[d.pick]})` : `${NAMES[m]}'s answer`;
    const found = new Set(d.labels[m].filter((g) => g >= 0)).size;
    host.querySelector(".ex-ari").textContent = ` · ${found} groups · score ${f3(score(d, view))}`;
    chips.innerHTML = [["PICK", `Your picker (${NAMES[d.pick]})`], ...Object.keys(NAMES).map((k) => [k, NAMES[k]])]
      .map(([k, t]) => `<button class="chip ${view === k ? "on" : ""}" data-v="${k}">${t}${k === "PICK" ? "" : ` <span style="opacity:.65">${f3(score(d, k))}</span>`}</button>`).join("");
    sel.value = i;
  }

  function go(j) { i = (j + D.length) % D.length; view = "PICK"; setInfo(); draw(); }
  host.querySelectorAll(".ex-nav").forEach((b) => (b.onclick = () => go(i + +b.dataset.d)));
  sel.onchange = () => go(+sel.value);
  chips.onclick = (e) => { const b = e.target.closest("[data-v]"); if (b) { view = b.dataset.v; setInfo(); draw(); } };
  cv.forEach((c) => {
    c.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY, ry, rx]; auto = false; c.setPointerCapture(e.pointerId); });
    c.addEventListener("pointermove", (e) => { if (!drag) return; ry = drag[2] + (e.clientX - drag[0]) * 0.01; rx = Math.max(-1.5, Math.min(1.5, drag[3] + (e.clientY - drag[1]) * 0.01)); draw(); });
    c.addEventListener("pointerup", () => { drag = null; });
  });
  const loop = () => { if (auto && D.length && !document.hidden) { ry += 0.004; draw(); } requestAnimationFrame(loop); };
  addEventListener("resize", draw);

  fetch("/viz_data.json").then((r) => r.json()).then((data) => {
    D = data;
    // scale each cloud by its 95th-percentile spread (one far point otherwise shrinks the rest), clip the rare outliers
    for (const d of D) {
      const q = [0, 1, 2].map((a) => { const v = d.pts.map((p) => Math.abs(p[a])).sort((x, y) => x - y); return v[Math.floor(v.length * 0.95)] || 1; });
      const m = Math.max(...q) || 1;
      d.pts = d.pts.map((p) => p.map((v) => Math.max(-1.35, Math.min(1.35, v / m))));
    }
    sel.innerHTML = D.map((d, j) => `<option value="${j}">${d.kind === "shapes" ? "Shapes " + d.id.replace("synth", "#") : (PRETTY[d.id] || d.id)} (${d.kind}${OFF[d.id] ? (OFF[d.id].picker - OFF[d.id].gmm >= 0 ? ", picker +" : ", picker −") + Math.abs(OFF[d.id].picker - OFF[d.id].gmm).toFixed(2) : ""})</option>`).join("");
    const start = D.findIndex((d) => d.id === "whu_rs19");
    go(start >= 0 ? start : 0); loop();
  }).catch(() => { host.innerHTML = `<p class="ex-hint">The 3D explorer's data is not available here.</p>`; });
})();
