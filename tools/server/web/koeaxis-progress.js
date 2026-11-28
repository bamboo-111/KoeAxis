/* <koeaxis-progress> - framework-free progress widget for a KoeAxis fixed-chain run.
 *
 * Usage:
 *   <koeaxis-progress src="/api/runs/RUN-9/progress" interval="5000"></koeaxis-progress>
 *   or set el.snapshot = {...} yourself (JSON produced by modules.official.observe.progress_snapshot).
 *   Add the `compact` attribute to collapse finished runs into a sleek summary strip.
 */
(function () {
  const fmt = (s) => {
    if (s == null || !isFinite(s)) return "--";
    s = Math.max(0, Math.round(s));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
    return h ? `${h}h ${String(m).padStart(2, "0")}m` : m ? `${m}m ${String(r).padStart(2, "0")}s` : `${r}s`;
  };
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const STYLE = `
    :host {
      display: block;
      font: 13px/1.45 system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
      --_fg: var(--kp-fg, #0f172a);
      --_bg: var(--kp-bg, #f8fafc);
      --_bd: var(--kp-border, rgba(15, 23, 42, .08));
      --_muted: var(--kp-muted, #64748b);
      --_track: var(--kp-track, #e2e8f0);
      --_acc: var(--kp-accent, #2563eb);
      --_ok: var(--kp-ok, #16a34a);
      --_warn: var(--kp-warn, #d97706);
      --_bad: var(--kp-bad, #dc2626);
      color: var(--_fg);
    }
    @media (prefers-color-scheme: dark) {
      :host {
        --_fg: var(--kp-fg, #e2e8f0);
        --_bg: var(--kp-bg, #161b26);
        --_bd: var(--kp-border, rgba(255, 255, 255, .08));
        --_muted: var(--kp-muted, #94a3b8);
        --_track: var(--kp-track, #242c3d);
        --_acc: var(--kp-accent, #3b82f6);
        --_ok: var(--kp-ok, #22c55e);
        --_warn: var(--kp-warn, #f59e0b);
        --_bad: var(--kp-bad, #ef4444);
      }
    }
    .card { border: 1px solid var(--_bd); border-radius: 10px; padding: 12px 14px; background: var(--_bg); }
    .compact-bar {
      display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
      padding: 7px 11px; border: 1px solid var(--_bd); border-radius: 8px; background: var(--_bg);
    }
    .compact-left { display: flex; align-items: center; gap: 10px; }
    .compact-steps { display: grid; grid-template-columns: repeat(12, 1fr); gap: 3px; width: 108px; }
    .compact-steps .step { height: 5px; border-radius: 99px; }
    .compact-meta { font-size: 12px; color: var(--_muted); font-variant-numeric: tabular-nums; }
    .row { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
    .title { font-weight: 600; font-size: 13px; }
    .muted { color: var(--_muted); font-size: 12px; }
    .bar { height: 6px; border-radius: 99px; background: var(--_track); overflow: hidden; margin: 6px 0 10px; }
    .fill { height: 100%; border-radius: 99px; background: var(--_acc); transition: width .6s ease; }
    .fill.overrun { background: var(--_warn); }
    .fill.failed { background: var(--_bad); }
    .fill.done { background: var(--_ok); }
    .big { font-size: 18px; font-weight: 600; font-variant-numeric: tabular-nums; }
    .steps { display: grid; grid-template-columns: repeat(12, 1fr); gap: 4px; margin-top: 10px; }
    .step { height: 5px; border-radius: 99px; background: var(--_track); }
    .step.done { background: var(--_ok); }
    .step.running { background: var(--_acc); animation: pulse 1.6s ease-in-out infinite; }
    .step.failed { background: var(--_bad); }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: .45; } }
    .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 8px; }
    .grid div { background: rgba(128, 128, 128, .05); padding: 6px 8px; border-radius: 6px; }
    .grid div > span { display: block; }
    .num { font-variant-numeric: tabular-nums; font-weight: 600; font-size: 13px; margin-top: 1px; }
    .note { margin-top: 8px; font-size: 11px; color: var(--_muted); }`;

  class KoeAxisProgress extends HTMLElement {
    constructor() {
      super();
      this._snap = null; this._seen = 0; this._timer = null; this._tick = null;
      this.attachShadow({ mode: "open" });
    }
    static get observedAttributes() { return ["compact"]; }
    attributeChangedCallback() { if (this._snap) this._render(); }
    connectedCallback() {
      this._render();
      this._ensureTick();
      if (this.getAttribute("src")) { this._poll(); this._timer = setInterval(() => this._poll(), +(this.getAttribute("interval") || 5000)); }
    }
    disconnectedCallback() { clearInterval(this._timer); clearInterval(this._tick); this._tick = null; this._timer = null; }
    _ensureTick() {
      if (!this._tick) this._tick = setInterval(() => this._render(), 1000);
    }
    _stopTick() {
      if (this._tick) { clearInterval(this._tick); this._tick = null; }
    }
    set snapshot(value) {
      this._snap = value;
      this._seen = performance.now();
      if (value && value.run_status === "running") this._ensureTick();
      this._render();
    }
    get snapshot() { return this._snap; }
    async _poll() {
      try {
        const r = await fetch(this.getAttribute("src"), { cache: "no-store" });
        if (r.ok) this.snapshot = await r.json();
      } catch (_) { this._offline = true; }
    }
    _render() {
      const s = this._snap;
      if (!s) {
        this.shadowRoot.innerHTML = `<style>${STYLE}</style><div class="compact-bar"><span class="muted">等待进度数据...</span></div>`;
        return;
      }
      const live = s.run_status === "running";
      if (!live) this._stopTick();
      const drift = live ? (performance.now() - this._seen) / 1000 : 0;
      const o = s.overall, c = s.current;
      const elapsed = o.elapsed_s + drift;
      const steps = s.stages.map((x) => `<div class="step ${x.state}" title="${esc(x.label)}: ${x.state}"></div>`).join("");
      const est = s.estimate || {};

      if (this.hasAttribute("compact") && !live) {
        const parts = [`耗时 ${fmt(elapsed)}`];
        if (est.duration_s != null) parts.push(`片长 ${fmt(est.duration_s)}`);
        if (est.device) parts.push(String(est.device).toUpperCase());
        const doneCount = s.stages.filter((x) => x.state === "done").length;
        this.shadowRoot.innerHTML = `<style>${STYLE}</style><div class="compact-bar">
          <div class="compact-left">
            <div class="compact-steps">${steps}</div>
            <span class="compact-meta">${doneCount}/${s.stages.length} 阶段</span>
          </div>
          <span class="compact-meta">${esc(parts.join(" · "))}</span>
        </div>`;
        return;
      }

      const stageElapsed = c ? c.elapsed_s + drift : 0;
      const expired = c && stageElapsed >= c.expected_s;
      const stagePct = c ? (expired ? 99 : Math.min(99, 100 * stageElapsed / Math.max(1, c.expected_s))) : 100;
      const stageLeft = c && c.remaining_s != null && !expired ? Math.max(0, c.remaining_s - drift) : null;
      const totalLeft = o.remaining_s == null || expired ? null : Math.max(0, o.remaining_s - drift);
      const failed = s.run_status === "failed" || s.run_status === "cancelled", done = s.run_status === "completed";
      const cls = failed ? "failed" : done ? "done" : expired ? "overrun" : "";
      const overallPct = done ? 100 : Math.min(99.9, o.percent + (live && totalLeft != null && o.remaining_s ? 100 * drift / (o.elapsed_s + o.remaining_s) : 0));
      const head = done ? "已完成" : s.run_status === "cancelled" ? "已取消" : failed ? "运行失败" : c ? `${esc(c.label)} · ${c.index}/${c.total}` : "准备中";
      this.shadowRoot.innerHTML = `<style>${STYLE}</style><div class="card">
        <div class="row"><span class="title">${head}</span><span class="big">${overallPct.toFixed(1)}%</span></div>
        <div class="bar"><div class="fill ${cls}" style="width:${overallPct}%"></div></div>
        ${c ? `<div class="row"><span class="muted">当前阶段 ${c.index}/${c.total}</span><span class="num">${stagePct.toFixed(0)}%</span></div>
        <div class="bar"><div class="fill ${cls}" style="width:${stagePct}%"></div></div>` : ""}
        <div class="grid">
          <div><span class="muted">已运行</span><span class="num">${fmt(elapsed)}</span></div>
          <div><span class="muted">本阶段剩余</span><span class="num">${c ? (stageLeft == null ? (expired ? "超出预期" : "未知") : "约 " + fmt(stageLeft)) : "--"}</span></div>
          <div><span class="muted">预计总剩余</span><span class="num">${done ? "0s" : totalLeft == null ? "--" : "约 " + fmt(totalLeft)}</span></div>
        </div>
        <div class="steps">${steps}</div>
        <div class="note">估算依据：${esc(est.basis || "默认")} · 片长 ${fmt(est.duration_s)} · ${esc((est.device || "未知").toUpperCase())}${est.history_runs ? ` · 样本 ${est.history_runs}` : ""}${this._offline ? " · 连接中断" : ""}</div>
      </div>`;
    }
  }
  if (!customElements.get("koeaxis-progress")) customElements.define("koeaxis-progress", KoeAxisProgress);
})();
