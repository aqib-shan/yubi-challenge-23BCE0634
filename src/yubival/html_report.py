"""Self-contained HTML report (no external assets): reports/index.html.

Sections: headline tiles, coverage by scenario vs. the 90% target, accuracy vs.
matrix pricing, calibration curve, and a searchable bond explorer showing each
bond's price band, point estimate and (simulated) true value.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>yubival: illiquid bond valuation report</title>
<style>
.viz-root{color-scheme:light;--surface-0:#f6f6f4;--surface-1:#ffffff;--border:#e2e2df;--grid:#ececea;
  --text-primary:#191919;--text-secondary:#666666;--series-1:#257de0;--series-2:#f47230;--ref:#9a9a9a;
  --good:#0a7d32;--warn:#b25e00;--band:#d9d9d5;}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
  --surface-0:#121212;--surface-1:#191919;--border:#2e2e2e;--grid:#262626;--text-primary:#efefef;
  --text-secondary:#9c9c9c;--series-1:#338ced;--series-2:#e76624;--ref:#6e6e6e;--good:#3fb860;--warn:#e39a3b;--band:#4a4a4a;}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-0:#121212;--surface-1:#191919;--border:#2e2e2e;
  --grid:#262626;--text-primary:#efefef;--text-secondary:#9c9c9c;--series-1:#338ced;--series-2:#e76624;--ref:#6e6e6e;
  --good:#3fb860;--warn:#e39a3b;--band:#4a4a4a;}
*{box-sizing:border-box}
body{margin:0}
.viz-root{background:var(--surface-0);color:var(--text-primary);font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;min-height:100vh}
.wrap{max-width:1180px;margin:0 auto;padding:28px 20px 60px}
header{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:0 0 2px}
.sub{color:var(--text-secondary);margin:0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:22px 0}
.tile,.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:16px}
.tile .v{font-size:28px;font-weight:650;letter-spacing:-.5px}.tile .l{color:var(--text-secondary);font-size:12.5px}
.card h3{font-size:13px;font-weight:600;margin:6px 0 8px;color:var(--text-secondary)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:860px){.grid2{grid-template-columns:1fr}}
.card{margin-bottom:14px}.note{color:var(--text-secondary);font-size:12.5px;margin:4px 0 10px}
svg text{fill:var(--text-secondary);font-size:11.5px}svg .lab{fill:var(--text-primary)}
.legend{display:flex;gap:14px;font-size:12.5px;color:var(--text-secondary);margin-bottom:4px;flex-wrap:wrap}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);
  border-radius:8px;padding:8px 10px;font-size:12.5px;box-shadow:0 4px 14px rgba(0,0,0,.18);display:none;z-index:9;max-width:300px}
.controls{display:flex;gap:10px;flex-wrap:wrap;margin:6px 0 10px}
input,select,button{font:inherit;color:var(--text-primary);background:var(--surface-0);border:1px solid var(--border);border-radius:7px;padding:6px 9px}
button{cursor:pointer}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th:first-child,td:first-child,th.l,td.l{text-align:left}
th{color:var(--text-secondary);font-weight:600;position:sticky;top:0;background:var(--surface-1);cursor:pointer}
.scroll{max-height:520px;overflow:auto;border:1px solid var(--grid);border-radius:8px}
.pill{display:inline-block;padding:1px 7px;border-radius:99px;font-size:11.5px;border:1px solid var(--border);color:var(--text-secondary)}
.ok{color:var(--good)}.miss{color:var(--warn)}
details summary{cursor:pointer;color:var(--text-secondary);font-size:12.5px;margin-top:8px}
</style>
</head>
<body>
<div class="viz-root"><div class="wrap">
<header>
  <div><h1>Illiquid bond valuation: calibrated fair values</h1>
  <p class="sub">Problem 2: Illiquid Asset Valuation &amp; Uncertainty Calibration &middot; yubival __VERSION__ &middot;
  stress tests vs. <b>simulated</b> truth, plus a backtest on <b>real NSE prints</b></p></div>
  <button id="theme" type="button" aria-label="Toggle dark mode">Toggle theme</button>
</header>
<section class="tiles" id="tiles"></section>

<div class="grid2">
  <div class="card"><h2>Coverage of the 90% band, by stress scenario</h2>
    <p class="note">Share of bonds whose true price falls inside the band; the stem shows the distance from the 90% target. __COVSRC__</p>
    <div id="cov"></div>
    <details><summary>Table view</summary><div id="covT"></div></details></div>
  <div class="card"><h2>Pricing error vs. industry baseline</h2>
    <p class="note">Mean absolute error of the spread (bp), lower is better.</p>
    <div class="legend"><span><span class="sw" style="background:var(--series-1)"></span>This model</span>
      <span><span class="sw" style="background:var(--series-2)"></span>Matrix pricing</span></div>
    <div id="mae"></div>
    <details><summary>Table view</summary><div id="maeT"></div></details></div>
</div>

<div class="card"><h2>Calibration curve: nominal vs. empirical coverage (all bonds)</h2>
  <p class="note">A calibrated model sits on the dashed diagonal at every confidence level, not only at 90%.</p>
  <div class="controls"><label>Scenario <select id="calSel"></select></label></div>
  <div id="cal"></div></div>

<div class="card" id="realCard" hidden><h2>Real market data: NSE corporate bond prints, walk-forward</h2>
  <p class="note" id="realNote"></p>
  <h3>Next-print coverage of the 90% band, by what the model knew before the print</h3>
  <div id="real" style="max-width:760px"></div>
  <div id="realT"></div>
  <p class="note" id="realLim"></p></div>

<div class="card"><h2>Bond explorer: __EXPLORER_SCN__ scenario</h2>
  <p class="note">Each row: the 90% price band (bar), the estimate (dot) and the simulated true price (tick).
  The class says what information the bond had: its own prints, only its issuer's, or none.</p>
  <div class="controls">
    <input id="q" placeholder="Search ISIN / issuer / rating" size="28">
    <select id="cls"><option value="">All classes</option><option>OWN</option><option>ISSUER</option><option>NONE</option></select>
    <select id="hit"><option value="">Covered and missed</option><option value="1">Covered only</option><option value="0">Missed only</option></select>
    <span class="note" id="count"></span>
  </div>
  <div class="scroll"><table id="bt"><thead><tr>
    <th class="l" data-k="isin">ISIN</th><th class="l" data-k="issuer_id">Issuer</th><th class="l" data-k="rating">Rating</th>
    <th class="l" data-k="info_class">Class</th><th data-k="n_prints">Prints</th><th data-k="spread_bp">Spread bp</th>
    <th data-k="clean_price">Price</th><th data-k="w">Band width</th><th class="l">Band (scaled per row)</th><th data-k="hit">True value</th>
  </tr></thead><tbody></tbody></table></div>
</div>

<div class="grid2">
  <div class="card"><h2>Performance</h2><div id="perf"></div></div>
  <div class="card"><h2>Fitted market state (__EXPLORER_SCN__)</h2><div id="state"></div></div>
</div>
</div><div class="tip" id="tip"></div></div>

<script>
const D = __DATA__;
const $ = s => document.querySelector(s);
const fmt = (x, d = 1) => (x == null || isNaN(x)) ? "-" : Number(x).toFixed(d);
const pct = x => fmt(100 * x, 1) + "%";
const tip = $("#tip");
function showTip(e, html) { tip.innerHTML = html; tip.style.display = "block";
  const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8); tip.style.left = x + "px"; tip.style.top = (e.clientY + 14) + "px"; }
function hideTip() { tip.style.display = "none"; }
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent, text) { const n = document.createElementNS(NS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]); if (text != null) n.textContent = text; parent && parent.appendChild(n); return n; }
function table(rows, cols) { return "<table><thead><tr>" + cols.map((c, i) => `<th class="${i ? "" : "l"}">${c[0]}</th>`).join("") +
  "</tr></thead><tbody>" + rows.map(r => "<tr>" + cols.map((c, i) => `<td class="${i ? "" : "l"}">${c[1](r)}</td>`).join("") + "</tr>").join("") + "</tbody></table>"; }

// ---- tiles ----
(function () {
  const t = D.tiles, box = $("#tiles");
  t.forEach(x => { box.insertAdjacentHTML("beforeend", `<div class="tile"><div class="v">${x.v}</div><div class="l">${x.l}</div></div>`); });
})();

// ---- dot plot: coverage (non-zero axis -> dots, not bars) ----
function dotplot(target, rows, valKey, opts) {
  const W = opts.W || 520, rowH = 30, padL = opts.padL || 112, padR = 64, padT = 20, H = rows.length * rowH + padT + 24;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": opts.aria }, null);
  const x = v => padL + (v - opts.min) / (opts.max - opts.min) * (W - padL - padR);
  opts.ticks.forEach(tk => { el("line", { x1: x(tk), x2: x(tk), y1: padT - 4, y2: H - 22, stroke: "var(--grid)" }, svg);
    el("text", { x: x(tk), y: H - 6, "text-anchor": "middle" }, svg, opts.tickFmt(tk)); });
  el("line", { x1: x(opts.ref), x2: x(opts.ref), y1: padT - 4, y2: H - 22, stroke: "var(--text-primary)", "stroke-dasharray": "4 3", "stroke-width": 1.5 }, svg);
  el("text", { x: x(opts.ref), y: padT - 8, "text-anchor": "middle", class: "lab" }, svg, opts.refLab);
  rows.forEach((r, i) => { const y = padT + i * rowH + rowH / 2, v = r[valKey];
    el("text", { x: padL - 10, y: y + 4, "text-anchor": "end", class: "lab" }, svg, r.label);
    el("line", { x1: x(opts.ref), x2: x(v), y1: y, y2: y, stroke: "var(--series-1)", "stroke-width": 2 }, svg);
    el("circle", { cx: x(v), cy: y, r: 5.5, fill: "var(--series-1)", stroke: "var(--surface-1)", "stroke-width": 2 }, svg);
    el("text", { x: W - 6, y: y + 4, "text-anchor": "end", class: "lab" }, svg, opts.valFmt(v));
    const hit = el("rect", { x: 0, y: y - rowH / 2, width: W, height: rowH, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", e => showTip(e, opts.tip(r))); hit.addEventListener("mouseleave", hideTip); });
  $(target).appendChild(svg);
}
dotplot("#cov", D.scen, "cov", { min: 0.8, max: 1.0, ticks: [0.8, 0.85, 0.9, 0.95, 1.0], tickFmt: v => Math.round(v * 100) + "%", valFmt: pct, ref: 0.9, refLab: "90% target",
  aria: "Coverage by scenario", tip: r => `<b>${r.label}</b><br>coverage ${pct(r.cov)} of ${r.n.toLocaleString()} bonds<br>own prints ${pct(r.covOWN)} &middot; issuer only ${pct(r.covISSUER)} &middot; none ${pct(r.covNONE)}` });
$("#covT").innerHTML = table(D.scen, [["Scenario", r => r.label], ["Bonds", r => r.n.toLocaleString()], ["Coverage", r => pct(r.cov)],
  ["Own prints", r => pct(r.covOWN)], ["Issuer only", r => pct(r.covISSUER)], ["None", r => pct(r.covNONE)]]);

// ---- grouped bars: MAE ----
(function () {
  const rows = D.scen, W = 520, rowH = 38, padL = 112, padR = 50, H = rows.length * rowH + 30;
  const max = Math.ceil(Math.max(...rows.map(r => r.maeMp)) / 10) * 10;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": "MAE by scenario" });
  const x = v => padL + v / max * (W - padL - padR);
  for (let t = 0; t <= max; t += 10) { el("line", { x1: x(t), x2: x(t), y1: 4, y2: H - 22, stroke: "var(--grid)" }, svg);
    el("text", { x: x(t), y: H - 6, "text-anchor": "middle" }, svg, t); }
  rows.forEach((r, i) => { const y = 6 + i * rowH;
    el("text", { x: padL - 10, y: y + 18, "text-anchor": "end", class: "lab" }, svg, r.label);
    [["mae", "var(--series-1)", 0], ["maeMp", "var(--series-2)", 15]].forEach(([k, c, dy]) => {
      el("rect", { x: x(0), y: y + 3 + dy, width: Math.max(x(r[k]) - x(0), 2), height: 11, rx: 4, fill: c }, svg);
      el("text", { x: x(r[k]) + 5, y: y + 12 + dy, class: "lab" }, svg, fmt(r[k])); });
    const hit = el("rect", { x: 0, y: y, width: W, height: rowH, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", e => showTip(e, `<b>${r.label}</b><br>model ${fmt(r.mae)} bp<br>matrix pricing ${fmt(r.maeMp)} bp<br>${fmt(r.maeMp / r.mae)}&times; more accurate`));
    hit.addEventListener("mouseleave", hideTip); });
  $("#mae").appendChild(svg);
  $("#maeT").innerHTML = table(rows, [["Scenario", r => r.label], ["Model bp", r => fmt(r.mae)], ["Matrix bp", r => fmt(r.maeMp)], ["Ratio", r => fmt(r.maeMp / r.mae) + "×"]]);
})();

// ---- calibration curve ----
(function () {
  const sel = $("#calSel");
  Object.keys(D.calib).forEach(k => sel.insertAdjacentHTML("beforeend", `<option>${k}</option>`));
  function draw() {
    const pts = D.calib[sel.value], W = 900, H = 260, pl = 48, pr = 20, pt = 12, pb = 34;
    const x = v => pl + (v - 0.4) / 0.6 * (W - pl - pr), y = v => pt + (1 - (v - 0.4) / 0.6) * (H - pt - pb);
    const box = $("#cal"); box.innerHTML = "";
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": "Calibration curve" }, box);
    [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(v => {
      el("line", { x1: pl, x2: W - pr, y1: y(v), y2: y(v), stroke: "var(--grid)" }, svg);
      el("text", { x: pl - 8, y: y(v) + 4, "text-anchor": "end" }, svg, Math.round(v * 100) + "%");
      el("text", { x: x(v), y: H - 12, "text-anchor": "middle" }, svg, Math.round(v * 100) + "%"); });
    el("text", { x: (W + pl) / 2, y: H, "text-anchor": "middle" }, svg, "nominal level");
    el("line", { x1: x(0.4), y1: y(0.4), x2: x(1), y2: y(1), stroke: "var(--ref)", "stroke-dasharray": "5 4", "stroke-width": 1.5 }, svg);
    el("polyline", { points: pts.map(p => `${x(p[0])},${y(p[1])}`).join(" "), fill: "none", stroke: "var(--series-1)", "stroke-width": 2 }, svg);
    pts.forEach(p => { const c = el("circle", { cx: x(p[0]), cy: y(p[1]), r: 5, fill: "var(--series-1)", stroke: "var(--surface-1)", "stroke-width": 2 }, svg);
      const hit = el("circle", { cx: x(p[0]), cy: y(p[1]), r: 14, fill: "transparent" }, svg);
      hit.addEventListener("mousemove", e => showTip(e, `nominal ${Math.round(p[0] * 100)}% &rarr; empirical <b>${pct(p[1])}</b>`));
      hit.addEventListener("mouseleave", hideTip);
      el("text", { x: x(p[0]) + 9, y: y(p[1]) - 8, class: "lab" }, svg, pct(p[1])); });
  }
  sel.addEventListener("change", draw); draw();
})();

// ---- bond explorer ----
(function () {
  const rows = D.bonds; let sortK = "w", sortDir = -1;
  rows.forEach(r => { r.w = r.price_hi - r.price_lo; r.hit = r.truth == null ? null : (r.truth >= r.price_lo && r.truth <= r.price_hi ? 1 : 0); });
  const tb = $("#bt tbody");
  function bandSvg(r) {
    const lo = Math.min(r.price_lo, r.truth ?? r.price_lo), hi = Math.max(r.price_hi, r.truth ?? r.price_hi), pad = (hi - lo) * 0.15 || 0.5;
    const a = lo - pad, b = hi + pad, X = v => 4 + (v - a) / (b - a) * 152;
    let s = `<svg width="160" height="16" viewBox="0 0 160 16" aria-hidden="true"><rect x="${X(r.price_lo)}" y="4" width="${Math.max(X(r.price_hi) - X(r.price_lo), 2)}" height="8" rx="4" fill="var(--band)"/>`;
    s += `<circle cx="${X(r.clean_price)}" cy="8" r="3.5" fill="var(--series-1)"/>`;
    if (r.truth != null) s += `<line x1="${X(r.truth)}" x2="${X(r.truth)}" y1="1" y2="15" stroke="var(--text-primary)" stroke-width="2"/>`;
    return s + "</svg>";
  }
  function render() {
    const q = $("#q").value.trim().toLowerCase(), c = $("#cls").value, h = $("#hit").value;
    let v = rows.filter(r => (!q || (r.isin + " " + r.issuer_id + " " + r.rating).toLowerCase().includes(q)) && (!c || r.info_class === c) && (h === "" || String(r.hit) === h));
    v.sort((p, q2) => { const A = p[sortK], B = q2[sortK]; return (A > B ? 1 : A < B ? -1 : 0) * sortDir; });
    $("#count").textContent = `${v.length.toLocaleString()} of ${rows.length.toLocaleString()} bonds`;
    tb.innerHTML = v.slice(0, 400).map(r => `<tr data-i="${rows.indexOf(r)}"><td class="l">${r.isin}</td><td class="l">${r.issuer_id}</td><td class="l">${r.rating}</td>
      <td class="l"><span class="pill">${r.info_class}</span></td><td>${r.n_prints}</td><td>${fmt(r.spread_bp)}</td><td>${fmt(r.clean_price, 2)}</td>
      <td>${fmt(r.w, 2)}</td><td class="l">${bandSvg(r)}</td><td>${r.hit == null ? "-" : r.hit ? '<span class="ok">&#10003; inside</span>' : '<span class="miss">&#9888; outside</span>'}</td></tr>`).join("");
  }
  tb.addEventListener("mousemove", e => { const tr = e.target.closest("tr"); if (!tr) return; const r = rows[+tr.dataset.i];
    showTip(e, `<b>${r.isin}</b> &middot; ${r.rating} &middot; ${r.info_class}<br>price ${fmt(r.clean_price, 3)} [${fmt(r.price_lo, 3)}, ${fmt(r.price_hi, 3)}]` +
      (r.truth != null ? `<br>true (simulated) ${fmt(r.truth, 3)}` : "") + `<br>spread ${fmt(r.spread_bp)} bp [${fmt(r.spread_lo_bp)}, ${fmt(r.spread_hi_bp)}]<br>${r.n_prints} prints` +
      (r.last_print_age_bd != null ? `, last ${r.last_print_age_bd} business days ago` : "")); });
  tb.addEventListener("mouseleave", hideTip);
  document.querySelectorAll("#bt th[data-k]").forEach(th => th.addEventListener("click", () => {
    const k = th.dataset.k; sortDir = sortK === k ? -sortDir : 1; sortK = k; render(); }));
  ["#q", "#cls", "#hit"].forEach(s => $(s).addEventListener("input", render));
  render();
})();

// ---- performance & state ----
// ---- real data (NSE walk-forward) ----
if (D.real) {
  const R = D.real; $("#realCard").hidden = false;
  $("#realNote").innerHTML = R.note;
  $("#realLim").innerHTML = R.lim;
  dotplot("#real", R.rows.filter(r => r.n >= 20), "cov", { W: 760, padL: 170, min: 0.6, max: 1.0, ticks: [0.6, 0.7, 0.8, 0.9, 1.0], tickFmt: v => Math.round(v * 100) + "%",
    valFmt: pct, ref: 0.9, refLab: "90% target", aria: "Real-data next-print coverage",
    tip: r => `<b>${r.label}</b><br>${r.n.toLocaleString()} real prints<br>coverage ${pct(r.cov)} &middot; median band ${fmt(r.w, 0)} bp<br>error: model ${fmt(r.mae)} bp &middot; last print ${fmt(r.maeLast)} bp` });
  $("#realT").innerHTML = table(R.rows, [["Group", r => r.label], ["Prints", r => r.n.toLocaleString()], ["Coverage", r => pct(r.cov)],
    ["Median band bp", r => fmt(r.w, 0)], ["MAE model", r => fmt(r.mae)], ["MAE last print", r => fmt(r.maeLast)], ["MAE matrix", r => fmt(r.maeMp)]]);
}
$("#perf").innerHTML = table(D.perf, [["Metric", r => r[0]], ["Value", r => r[1]]]);
$("#state").innerHTML = table(D.state, [["Quantity", r => r[0]], ["Value", r => r[1]]]);

// ---- theme toggle ----
$("#theme").addEventListener("click", () => { const r = document.documentElement;
  const dark = r.dataset.theme ? r.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  r.dataset.theme = dark ? "light" : "dark"; });
</script>
</body></html>
"""

LABELS = {"base": "Normal market", "sparse": "Sparse trading", "spread_shock": "Spread shock", "rate_shock": "Rate shock",
          "fat_finger": "Fat-finger prints", "dark_issuers": "Dark issuers", "noisy": "2x noise"}


def _num(x: str):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def build(out: Path, version: str, explorer: str = "base") -> Path:
    out = Path(out)
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    study_p = out / "study.json"
    bench_p = out / "benchmark.json"
    scen = []
    calib = {}
    if study_p.exists():  # pooled multi-seed numbers are the headline when available
        study = json.loads(study_p.read_text(encoding="utf-8"))
        seeds = sorted({r["seed"] for r in study})
        cov_src = f"Pooled over {len(seeds)} seeds (make study)."
        for name in LABELS:
            rs = [r for r in study if r["scenario"] == name]
            if not rs:
                continue
            row = {"label": LABELS[name]}
            for c in ("ALL", "OWN", "ISSUER", "NONE"):
                n = sum(r["by_class"][c]["n"] for r in rs if c in r["by_class"])
                k = sum(r["by_class"][c]["covered"] for r in rs if c in r["by_class"])
                row["cov" if c == "ALL" else "cov" + c] = k / n if n else None
                if c == "ALL":
                    row["n"] = n
                    row["mae"] = sum(r["by_class"][c]["mae_bp"] * r["by_class"][c]["n"] for r in rs) / n
                    row["maeMp"] = sum(r["by_class"][c]["mae_matrix_bp"] * r["by_class"][c]["n"] for r in rs) / n
            scen.append(row)
            levels = ("50", "80", "90", "95")
            calib[LABELS[name]] = [[int(lv) / 100, sum(r["by_class"]["ALL"]["cal"][lv] * r["by_class"]["ALL"]["n"] for r in rs)
                                    / sum(r["by_class"]["ALL"]["n"] for r in rs)] for lv in levels]
    else:
        cov_src = "Single seed (run make study for pooled numbers)."
        for r in results:
            ev = r["evaluation"]["by_class"]
            row = {"label": LABELS.get(r["scenario"], r["scenario"]), "n": ev["ALL"]["n"], "cov": ev["ALL"]["coverage_90"],
                   "mae": ev["ALL"]["model"]["mae_bp"], "maeMp": ev["ALL"]["matrix_pricing"]["mae_bp"]}
            for c in ("OWN", "ISSUER", "NONE"):
                row["cov" + c] = ev[c]["coverage_90"] if c in ev else None
            scen.append(row)
            calib[row["label"]] = [[int(k) / 100, v["coverage"]] for k, v in ev["ALL"]["calibration"].items()]

    # bond explorer from the demo's valuations + truth
    bonds = []
    vpath = out / f"valuations_{explorer}.csv"
    tpath = out / "data" / explorer / "truth.csv"
    truth = {}
    if tpath.exists():
        for t in csv.DictReader(tpath.open(encoding="utf-8")):
            truth[t["isin"]] = float(t["true_clean_price"])
    if vpath.exists():
        for r in csv.DictReader(vpath.open(encoding="utf-8")):
            if r["status"] != "OK":
                continue
            bonds.append({"isin": r["isin"], "issuer_id": r["issuer_id"], "rating": r["rating"], "info_class": r["info_class"],
                          "n_prints": int(r["n_prints"]), "last_print_age_bd": _num(r["last_print_age_bd"]),
                          "spread_bp": _num(r["spread_bp"]), "spread_lo_bp": _num(r["spread_lo_bp"]),
                          "spread_hi_bp": _num(r["spread_hi_bp"]), "clean_price": _num(r["clean_price"]),
                          "price_lo": _num(r["price_lo"]), "price_hi": _num(r["price_hi"]), "truth": truth.get(r["isin"])})

    base = next((r for r in results if r["scenario"] == explorer), results[0])
    dg, tm = base["diagnostics"], base["timings"]
    allrow = next((s for s in scen if s["label"] == LABELS.get(explorer)), scen[0])
    tiles = [{"v": f"{allrow['cov'] * 100:.1f}%", "l": f"of true prices inside the 90% band ({LABELS.get(explorer)})"},
             {"v": f"{min(s['cov'] for s in scen) * 100:.0f}-{max(s['cov'] for s in scen) * 100:.0f}%",
              "l": f"coverage range across all {len(scen)} stress scenarios"},
             {"v": f"{allrow['maeMp'] / allrow['mae']:.1f}x", "l": "more accurate than matrix pricing"}]
    perf = [["Full fit + calibration", f"{tm['total_s']:.1f} s ({dg['n_bonds']:,} bonds, {dg['n_prints']:,} prints)"]]
    if bench_p.exists():
        bm = json.loads(bench_p.read_text(encoding="utf-8"))
        tiles.append({"v": f"{bm['quote_latency']['p99_ms']:.2f} ms", "l": "p99 latency to quote a new bond"})
        pk, zs = bm["pricing_kernel"], bm["zspread_solver"]
        perf += [["Vectorised pricing", f"{pk['bonds_per_sec']:,.0f} bonds/s ({pk['speedup_x']:.0f}x vs scalar loop)"],
                 ["Z-spread solver", f"{zs['solves_per_sec']:,.0f} solves/s, round-trip error {zs['max_roundtrip_err_bp']:.1e} bp"],
                 ["Quote latency p50 / p95 / p99", " / ".join(f"{bm['quote_latency'][k]:.2f} ms" for k in ("p50_ms", "p95_ms", "p99_ms"))],
                 ["Scaling 1x -> 3x data", f"{bm['scaling']['x1']['total_s']:.1f} s -> {bm['scaling']['x3']['total_s']:.1f} s"]]
    q = dg["factor_q_bp2_per_day"]
    state = [["Print noise sd (bp)", f"{dg['noise_a_bp']:.1f} + {dg['noise_b_bp']:.1f} / sqrt(size/100cr)"],
             ["Noise tail (Student-t dof)", f"{dg['noise_tail_dof']:.1f}"],
             ["Issuer dispersion AAA / A / BBB- (bp)", " / ".join(f"{v:.0f}" for v in dg["tau_issuer_bp"].values())],
             ["Bond-level dispersion (bp)", f"{dg['tau_bond_bp']:.1f}"],
             ["Factor vol parallel / DTS / tilt (bp/day)", " / ".join(f"{v ** 0.5:.2f}" for v in q.values())],
             ["Recent-regime vol multiplier", f"{dg['recent_vol_multiplier']:.2f}"],
             ["Prints screened as outliers", f"{dg['n_prints_screened']}"],
             ["Calibration scores own / issuer / none", " / ".join(str(v) for v in dg["calib_scores"].values())]]
    real_p = out / "realdata.json"
    real = None
    if real_p.exists():
        rd = json.loads(real_p.read_text(encoding="utf-8"))

        def _row(label: str, g: dict) -> dict | None:
            if not g.get("n"):
                return None
            return {"label": label, "n": g["n"], "cov": g["coverage"], "w": g["width_bp"], "mae": g["mae_bp"]["model"],
                    "maeLast": g["mae_bp"]["last"], "maeMp": g["mae_bp"]["matrix"]}
        rows = [_row("All prints", rd["overall"])]
        rows += [_row(f"Own prints, {k}", g) for k, g in rd["by_age"].items()]
        rows += [_row("Issuer only", rd["by_class"].get("ISSUER", {})), _row("No prints", rd["by_class"].get("NONE", {}))]
        o = rd["overall"]
        real = {"rows": [r for r in rows if r],
                "note": (f"{rd['source']}, {rd['window'][0]} to {rd['window'][1]} ({rd['n_days']} trading days). "
                         f"On each of the last {len(rd['test_days'])} days the model sees only earlier prints, then the "
                         f"{o['n']:,} prints that actually happen that day are scored. Model error {o['mae_bp']['model']:.1f} bp "
                         f"vs {o['mae_bp']['last']:.1f} bp for last print and {o['mae_bp']['matrix']:.1f} bp for matrix pricing. "
                         "Rows with fewer than 20 prints are left out of the chart."),
                "lim": ("How the band is calibrated: the model is re-run as of each of the last 5 days and predicts that day's "
                        "actual prints (rolling origin), so the scores contain real market moves; they are split by the age of "
                        "the bond's last print. The same validation picks the factor set. Each test day's market move is one "
                        "shared draw, so single days swing around the average. NSE publishes no ratings or issue sizes, so every "
                        "bond gets one placeholder rating; the risk-free curve uses NSE's thin G-sec slice, pooled as 20-day "
                        "median yields.")}
        tiles.append({"v": f"{(1 - o['mae_bp']['model'] / o['mae_bp']['last']) * 100:.0f}% lower",
                      "l": f"error than last-print pricing on {o['n']:,} real NSE prints"})
    data = {"real": real, "tiles": tiles, "scen": scen, "calib": calib, "bonds": bonds, "perf": perf, "state": state}
    html = (PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
            .replace("__VERSION__", version).replace("__COVSRC__", cov_src)
            .replace("__EXPLORER_SCN__", LABELS.get(explorer, explorer)))
    path = out / "index.html"
    path.write_text(html, encoding="utf-8")
    return path
