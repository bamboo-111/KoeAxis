const $ = (id) => document.getElementById(id);
let TOKEN = localStorage.getItem("koeaxis_token") || "", ME = null, OPTS = null, UPLOAD = null;
let CURRENT_VIEW = "tasks", JOB_FILTER = "all", JOB_QUERY = "", ACTIVE_SPEAKERS = new Set();
let JOBS_CACHE = [], FLASH_JOB_ID = "", POLL_TIMER = null, POLL_BUSY = false;
const SNAP_CACHE = new Map(), cards = new Map();

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const STATE = { queued: "排队中", running: "运行中", completed: "已完成", failed: "失败", cancelled: "已取消" };
const VIDEO_EXT = new Set([".mp4", ".mkv", ".webm", ".mov", ".m4v"]);
const ERR_TEXT = {
  unauthorized: "凭证无效或已过期，请重新登录",
  bad_credentials: "用户名或密码错误",
  invalid_invite: "邀请码无效、已过期或已用尽",
  invalid_username: "用户名须为 2～24 位中英文、数字或下划线",
  username_taken: "该用户名已被注册",
  weak_password: "密码长度至少 8 位",
  too_many_attempts: "失败次数过多，请 5 分钟后再试",
  forbidden: "需要管理员权限",
  no_speech_detected: "未检测到可识别语音（请确认音视频含有效对白）",
  invalid_llm_mode: "无效的路由策略",
  invalid_llm_url: "API 端点 URL 格式不正确（须为 http/https）",
  invalid_llm_model: "模型名称未通过校验（请使用受支持的 Gemini 模型 ID）",
  invalid_llm_concurrency: "并发数须为 1～16 的整数",
};
const errMsg = (code) => ERR_TEXT[code] || code || "请求失败";

/* Theme Toggle */
const THEMES = ["auto", "light", "dark"];
const THEME_LABEL = { auto: "主题: 自动", light: "主题: 浅色", dark: "主题: 深色" };
function applyTheme(mode) {
  const m = THEMES.includes(mode) ? mode : "auto";
  document.documentElement.dataset.theme = m;
  localStorage.setItem("koeaxis_theme", m);
  if ($("themeBtn")) $("themeBtn").textContent = THEME_LABEL[m];
}
applyTheme(localStorage.getItem("koeaxis_theme") || "auto");
$("themeBtn").onclick = () => {
  const cur = document.documentElement.dataset.theme || "auto";
  applyTheme(THEMES[(THEMES.indexOf(cur) + 1) % THEMES.length]);
};

async function api(path, opt = {}) {
  const headers = { ...(opt.headers || {}) };
  if (TOKEN) headers.Authorization = "Bearer " + TOKEN;
  const r = await fetch("/api" + path, { ...opt, headers, cache: "no-store" });
  if (r.status === 401 && !opt.skipAuthReset) { showLogin(); throw new Error(ERR_TEXT.unauthorized); }
  return r;
}
async function json(path, opt) {
  const r = await api(path, opt), d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(errMsg(d.error || ("HTTP " + r.status)));
  return d;
}

/* View Router */
function setView(view) {
  CURRENT_VIEW = view;
  for (const v of ["tasks", "create", "library", "team"]) {
    const el = $("view-" + v);
    if (el) el.hidden = v !== view;
  }
  document.querySelectorAll(".nav-btn").forEach((b) => {
    const active = b.dataset.view === view;
    b.classList.toggle("active", active);
  });
  if (view === "team" && ME?.role === "admin") loadAdminPanel();
}
document.querySelectorAll(".nav-btn").forEach((b) => b.onclick = () => setView(b.dataset.view));
document.querySelectorAll("[data-go]").forEach((b) => b.onclick = () => setView(b.dataset.go));
$("quickNewBtn").onclick = () => setView("create");
$("topNewBtn").onclick = () => setView("create");

/* Auth */
function setAuthTab(tab) {
  document.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  $("loginPane").hidden = tab !== "login";
  $("regPane").hidden = tab !== "register";
  $("authErr").textContent = "";
}
document.querySelectorAll("[data-tab]").forEach((b) => b.onclick = () => setAuthTab(b.dataset.tab));

async function refreshAuthHint() {
  try {
    const s = await json("/auth/status", { skipAuthReset: true });
    $("regHint").textContent = s.initialized
      ? "请输入管理员提供的邀请码创建团队账号。"
      : "首次初始化：在邀请码栏填写服务器 webui.token 即可注册为首个管理员。";
    if (!s.initialized) setAuthTab("register");
  } catch (_) {}
}

function stopPolling() {
  if (POLL_TIMER) { clearTimeout(POLL_TIMER); POLL_TIMER = null; }
}
function showLogin() {
  stopPolling();
  ME = null;
  $("login").hidden = false;
  $("app").hidden = true;
  refreshAuthHint();
}

async function doLogin() {
  $("authErr").textContent = "";
  const username = $("loginUser").value.trim(), password = $("loginPw").value;
  if (!username || !password) { $("authErr").textContent = "请填写用户名和密码"; return; }
  $("loginBtn").disabled = true;
  try {
    const d = await json("/auth/login", {
      method: "POST", skipAuthReset: true,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    TOKEN = d.token; localStorage.setItem("koeaxis_token", TOKEN);
    $("loginPw").value = "";
    await init();
  } catch (e) { $("authErr").textContent = e.message; }
  finally { $("loginBtn").disabled = false; }
}

async function doRegister() {
  $("authErr").textContent = "";
  const username = $("regUser").value.trim(), password = $("regPw").value, invite_code = $("regInvite").value.trim();
  if (!username || !password || !invite_code) { $("authErr").textContent = "请完整填写用户名、密码和邀请码"; return; }
  $("regBtn").disabled = true;
  try {
    const d = await json("/auth/register", {
      method: "POST", skipAuthReset: true,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password, invite_code }),
    });
    TOKEN = d.token; localStorage.setItem("koeaxis_token", TOKEN);
    $("regPw").value = ""; $("regInvite").value = "";
    await init();
  } catch (e) { $("authErr").textContent = e.message; }
  finally { $("regBtn").disabled = false; }
}

$("loginBtn").onclick = doLogin;
$("regBtn").onclick = doRegister;
$("loginPw").onkeydown = (e) => { if (e.key === "Enter") doLogin(); };
$("regInvite").onkeydown = (e) => { if (e.key === "Enter") doRegister(); };
$("tokOk").onclick = () => {
  $("authErr").textContent = "";
  TOKEN = $("tok").value.trim();
  localStorage.setItem("koeaxis_token", TOKEN);
  init();
};
$("logoutBtn").onclick = async () => {
  try { if (TOKEN) await api("/auth/logout", { method: "POST", skipAuthReset: true }); } catch (_) {}
  TOKEN = ""; localStorage.removeItem("koeaxis_token");
  showLogin();
};

$("pwSaveBtn").onclick = async () => {
  $("pwMsg").textContent = "";
  try {
    const res = await json("/auth/password", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ old_password: $("oldPw").value, new_password: $("newPw").value }),
    });
    TOKEN = res.token; localStorage.setItem("koeaxis_token", TOKEN);
    $("oldPw").value = ""; $("newPw").value = "";
    $("pwMsg").textContent = "密码已更新";
  } catch (e) { $("pwMsg").textContent = e.message; }
};

async function loadAdminPanel() {
  try {
    const d = await json("/auth/invites");
    const now = Date.now() / 1000;
    const invEl = $("invList");
    if (!d.invites.length) {
      invEl.innerHTML = '<div class="muted">暂无邀请码，点击上方按钮生成。</div>';
    } else {
      invEl.innerHTML = d.invites.map((inv) => {
        const leftH = Math.max(0, Math.round((inv.expires_at - now) / 3600));
        const st = inv.active ? `剩余约 ${leftH} 小时` : "已失效";
        const note = inv.note ? ` · ${esc(inv.note)}` : "";
        return `<div class="mini-item">
          <div><code class="mono" style="font-weight:600">${esc(inv.code)}</code> <span class="muted">· ${inv.used_count}/${inv.max_uses} 次 · ${st}${note}</span></div>
          <div class="row">
            ${inv.active ? `<button type="button" class="subtle sm" data-cp="${esc(inv.code)}">复制</button>` : ""}
            <button type="button" class="ghost danger-ghost sm" data-del="${esc(inv.code)}">作废</button>
          </div>
        </div>`;
      }).join("");
      invEl.querySelectorAll("[data-cp]").forEach((b) => b.onclick = async () => {
        try { await navigator.clipboard.writeText(b.dataset.cp); $("invMsg").textContent = "已复制邀请码 " + b.dataset.cp; }
        catch (_) { $("invMsg").textContent = "邀请码：" + b.dataset.cp; }
      });
      invEl.querySelectorAll("[data-del]").forEach((b) => b.onclick = async () => {
        try { await json("/auth/invites/" + encodeURIComponent(b.dataset.del), { method: "DELETE" }); loadAdminPanel(); }
        catch (e) { $("invMsg").textContent = e.message; }
      });
    }
    $("userList").textContent = "已注册成员（" + d.users.length + "）：" +
      (d.users.map((u) => `@${u.username}${u.role === "admin" ? "(管理员)" : ""}`).join("、") || "无");
  } catch (e) { $("invMsg").textContent = e.message; }
  await loadLlmRoutes();
}

function renderLlmRoutes(d) {
  $("routeMode").value = d.mode || "failover";
  $("routeEffSummary").textContent = d.effective_summary || "";
  $("aiBaseUrl").value = d.aistudio?.base_url || "https://generativelanguage.googleapis.com/v1beta";
  $("aiModel").value = d.aistudio?.model || "gemini-4-hydrogen";
  $("aiConc").value = String(d.aistudio?.concurrency || 2);
  const kc = d.aistudio?.key_count || 0;
  $("aiKeyState").textContent = kc ? `已存 ${kc} 个 Key` : "未填写";
  $("aiKeyState").className = "pill " + (kc ? "ok" : "warn");
  $("aiMasked").textContent = kc ? ("已保存：" + (d.aistudio.masked_keys || []).join(" · ")) : "尚未保存 AI Studio Key";

  const useSrv = d.relay?.use_server_env !== false;
  $("relayUseSrv").checked = useSrv;
  $("relayCustomBox").hidden = useSrv;
  const srv = d.server_relay || {};
  $("relayState").textContent = useSrv ? (srv.detected ? "已继承现网中转" : "未检测到中转") : (d.relay?.has_custom_key ? "自定义已配" : "自定义未配");
  $("relayState").className = "pill " + ((useSrv && srv.detected) || (!useSrv && d.relay?.has_custom_key) ? "ok" : "warn");
  $("relaySrvInfo").textContent = srv.detected
    ? `服务器现网中转：${srv.host} · 模型 ${srv.model} · Key ${srv.masked_key}`
    : "服务器环境未检测到现网中转，可取消勾选并填写备用中转";
  $("relayBaseUrl").value = d.relay?.base_url || "";
  $("relayModel").value = d.relay?.model || "gemini-4-hydrogen-xhigh";
  $("relayConc").value = String(d.relay?.concurrency || 4);
  $("relayMasked").textContent = d.relay?.has_custom_key ? `已保存：${d.relay.masked_custom_key}` : "";
}

function buildRouteDraft() {
  return {
    mode: $("routeMode").value,
    aistudio: {
      base_url: $("aiBaseUrl").value.trim(),
      model: $("aiModel").value.trim(),
      concurrency: Number($("aiConc").value.trim() || 2),
      api_keys_text: $("aiKeys").value.trim(),
    },
    relay: {
      use_server_env: $("relayUseSrv").checked,
      base_url: $("relayBaseUrl").value.trim(),
      model: $("relayModel").value.trim(),
      concurrency: Number($("relayConc").value.trim() || 4),
      api_key: $("relayKey").value.trim(),
    },
  };
}

async function loadLlmRoutes() {
  try {
    const d = await json("/admin/llm-routes");
    renderLlmRoutes(d);
  } catch (e) { $("routeMsg").textContent = e.message; }
}

$("relayUseSrv").onchange = () => { $("relayCustomBox").hidden = $("relayUseSrv").checked; };

$("routeSaveBtn").onclick = async () => {
  $("routeMsg").textContent = "保存中...";
  try {
    const d = await json("/admin/llm-routes", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildRouteDraft()),
    });
    $("aiKeys").value = "";
    $("relayKey").value = "";
    renderLlmRoutes(d);
    $("routeMsg").textContent = "已保存，下一条任务即刻生效 ✓";
  } catch (e) { $("routeMsg").textContent = e.message; }
};

$("aiClearBtn").onclick = async () => {
  $("routeMsg").textContent = "";
  try {
    const d = await json("/admin/llm-routes", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ aistudio: { clear_keys: true } }),
    });
    $("aiKeys").value = "";
    renderLlmRoutes(d);
    $("routeMsg").textContent = "已清空 AI Studio Key";
  } catch (e) { $("routeMsg").textContent = e.message; }
};

$("relayClearBtn").onclick = async () => {
  $("routeMsg").textContent = "";
  try {
    const d = await json("/admin/llm-routes", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ relay: { clear_key: true } }),
    });
    $("relayKey").value = "";
    renderLlmRoutes(d);
    $("routeMsg").textContent = "已清空自定义中转 Key";
  } catch (e) { $("routeMsg").textContent = e.message; }
};

$("routeTestBtn").onclick = async () => {
  $("routeTestBtn").disabled = true;
  $("routeMsg").textContent = "正在探测主备线路...";
  $("routeProbeResult").innerHTML = "";
  try {
    const res = await json("/admin/llm-routes/test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildRouteDraft()),
    });
    const rows = [
      ["主线路 · AI Studio", res.aistudio || {}],
      ["备用 · 中转线路", res.relay || {}],
    ];
    $("routeProbeResult").innerHTML = rows.map(([title, item]) => {
      const ok = !!item.ok;
      const cls = ok ? "ok" : (item.configured ? "failed" : "warn");
      const badge = ok ? `连通 ${item.latency_ms ?? 0}ms` : (item.configured ? "失败" : "未配置");
      return `<div class="mini-item">
        <div><strong>${esc(title)}</strong> <span class="muted mono">(${esc(item.host || "-")} · ${esc(item.model || "-")})</span></div>
        <div class="row"><span class="pill ${cls}">${esc(badge)}</span><span class="muted">${esc(item.detail || "")}</span></div>
      </div>`;
    }).join("");
    $("routeMsg").textContent = "连通性检测完成";
  } catch (e) { $("routeMsg").textContent = e.message; }
  finally { $("routeTestBtn").disabled = false; }
};

$("invMakeBtn").onclick = async () => {
  $("invMsg").textContent = "";
  try {
    const inv = await json("/auth/invites", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ max_uses: Number($("invUses").value), expires_hours: Number($("invHours").value), note: $("invNote").value.trim() }),
    });
    $("invNote").value = "";
    try { await navigator.clipboard.writeText(inv.code); $("invMsg").textContent = "已生成并复制：" + inv.code; }
    catch (_) { $("invMsg").textContent = "已生成：" + inv.code; }
    loadAdminPanel();
  } catch (e) { $("invMsg").textContent = e.message; }
};

/* Options & Library Rendering */
function fill(sel, items, fmt) {
  sel.innerHTML = items.map((o) => `<option value="${esc(o.name)}"${o.default ? " selected" : ""}>${esc(fmt(o))}${o.default ? "（默认）" : ""}</option>`).join("");
}
function renderActiveSpeakers() {
  const o = OPTS?.enrollments.find((x) => x.name === $("enr").value);
  const wrap = $("activeSpkWrap");
  wrap.innerHTML = "";
  if (!o) return;
  const members = o.members || [];
  ACTIVE_SPEAKERS = new Set([...ACTIVE_SPEAKERS].filter((m) => members.includes(m)));
  const allChip = document.createElement("button");
  allChip.type = "button";
  allChip.className = "chip" + (ACTIVE_SPEAKERS.size === 0 ? " active" : "");
  allChip.textContent = "自动检测全部";
  allChip.onclick = () => { ACTIVE_SPEAKERS.clear(); renderActiveSpeakers(); };
  wrap.appendChild(allChip);
  for (const m of members) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip" + (ACTIVE_SPEAKERS.has(m) ? " active" : "");
    chip.textContent = m;
    chip.onclick = () => {
      if (ACTIVE_SPEAKERS.has(m)) ACTIVE_SPEAKERS.delete(m);
      else ACTIVE_SPEAKERS.add(m);
      if (ACTIVE_SPEAKERS.size === members.length) ACTIVE_SPEAKERS.clear();
      renderActiveSpeakers();
    };
    wrap.appendChild(chip);
  }
}
function renderLibraryLists() {
  if (!OPTS) return;
  $("enrLibList").innerHTML = OPTS.enrollments.map((o) => `
    <div class="mini-item">
      <div>
        <strong>${esc(o.label)}</strong>${o.default ? ' <span class="pill ok">默认</span>' : ""}
        <div class="muted">成员：${esc((o.members || []).join("、"))} · ${esc(o.model)} · hop ${esc(o.hop)}</div>
      </div>
    </div>`).join("");
  $("gloLibList").innerHTML = OPTS.glossaries.filter((g) => g.name !== "none").map((g) => `
    <div class="mini-item">
      <div><strong>${esc(g.label)}</strong>${g.default ? ' <span class="pill ok">默认</span>' : ""}</div>
    </div>`).join("") || '<div class="muted">当前仅有"不使用"选项，可上传 UTF-8 CSV 词表。</div>';
}
async function loadOptions(selectEnr) {
  OPTS = await json("/options");
  fill($("enr"), OPTS.enrollments, (o) => o.label);
  if (selectEnr && OPTS.enrollments.some((x) => x.name === selectEnr)) $("enr").value = selectEnr;
  fill($("glo"), OPTS.glossaries, (o) => o.label);
  fill($("pv"), OPTS.prompt_versions, (o) => o.label);
  fill($("ctx"), OPTS.contexts, (o) => o.label);
  $("cpMax").textContent = OPTS.max_custom_prompt;
  showEnr();
  renderLibraryLists();
}
function showEnr() {
  const o = OPTS?.enrollments.find((x) => x.name === $("enr").value);
  $("enrInfo").textContent = o ? `成员：${o.members.join("、")} · ${o.model} · hop ${o.hop}` : "";
  ACTIVE_SPEAKERS.clear();
  renderActiveSpeakers();
}
$("enr").onchange = showEnr;
$("cp").oninput = () => { $("cpCur").textContent = String($("cp").value.length); };

/* Audio Extraction & Uploads */
function encodeMonoWav(floatSamples, sampleRate) {
  const len = floatSamples.length, buf = new ArrayBuffer(44 + len * 2), view = new DataView(buf);
  const wStr = (off, str) => { for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i)); };
  wStr(0, "RIFF"); view.setUint32(4, 36 + len * 2, true); wStr(8, "WAVE"); wStr(12, "fmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  wStr(36, "data"); view.setUint32(40, len * 2, true);
  let off = 44;
  for (let i = 0; i < len; i++) {
    const s = Math.max(-1, Math.min(1, floatSamples[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    off += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}
function probeVideoDimensions(file) {
  return new Promise((resolve) => {
    const v = document.createElement("video");
    v.preload = "metadata";
    const url = URL.createObjectURL(file);
    const done = (res) => { URL.revokeObjectURL(url); resolve(res); };
    v.onloadedmetadata = () => done(v.videoWidth > 0 && v.videoHeight > 0 ? { w: v.videoWidth, h: v.videoHeight } : null);
    v.onerror = () => done(null);
    v.src = url;
  });
}
async function extractMono16kWav(file) {
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC || !window.OfflineAudioContext) throw new Error("浏览器不支持离线重采样");
  const arr = await file.arrayBuffer(), ctx = new AC();
  let decoded;
  try { decoded = await ctx.decodeAudioData(arr); } finally { await ctx.close().catch(() => {}); }
  const targetRate = 16000, frames = Math.max(1, Math.ceil(decoded.duration * targetRate));
  const off = new OfflineAudioContext(1, frames, targetRate), src = off.createBufferSource();
  src.buffer = decoded; src.connect(off.destination); src.start(0);
  const rendered = await off.startRendering();
  return encodeMonoWav(rendered.getChannelData(0), targetRate);
}
function putFile(kind, file, name, extraQuery = "", onProgress = null) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const qs = `?kind=${encodeURIComponent(kind)}&name=${encodeURIComponent(name || file.name)}${extraQuery}`;
    xhr.open("PUT", "/api/upload" + qs);
    xhr.setRequestHeader("Authorization", "Bearer " + TOKEN);
    if (onProgress) xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded, e.total); };
    xhr.onload = () => {
      if (xhr.status === 401) { showLogin(); reject(new Error(ERR_TEXT.unauthorized)); return; }
      let d = {}; try { d = JSON.parse(xhr.responseText || "{}"); } catch (_) {}
      if (xhr.status < 200 || xhr.status >= 300) { reject(new Error(errMsg(d.error || ("HTTP " + xhr.status)))); return; }
      resolve(d);
    };
    xhr.onerror = () => reject(new Error("网络错误"));
    xhr.send(file);
  });
}

function refreshRun() {
  $("run").disabled = !UPLOAD;
  $("runHint").textContent = UPLOAD ? `已就绪：${UPLOAD.name}` : "上传音视频完成后即可启动";
}
function resetDropZone() {
  UPLOAD = null;
  $("dropEmpty").hidden = false;
  $("dropActive").hidden = true;
  $("upBar").hidden = true;
  $("upBarFill").style.width = "0%";
  $("upState").textContent = "";
  refreshRun();
}
async function chooseMedia(file) {
  if (!file) return;
  UPLOAD = null; refreshRun();
  const origMb = (file.size / 1048576).toFixed(1);
  $("dropEmpty").hidden = true; $("dropActive").hidden = false;
  $("fileInfo").textContent = `${file.name} (${origMb} MB)`;
  $("upBar").hidden = true; $("upBarFill").style.width = "0%";

  const ext = (file.name.match(/\.[^.]+$/) || [""])[0].toLowerCase();
  const isVideo = (file.type || "").startsWith("video/") || VIDEO_EXT.has(ext);
  let videoMeta = null;
  if (isVideo) { $("upState").textContent = "读取视频画布尺寸..."; videoMeta = await probeVideoDimensions(file); }
  let payload = file, uploadName = file.name, notePrefix = "";
  if ($("extractAudio").checked && (isVideo || file.size > 30 * 1048576)) {
    try {
      $("upState").textContent = "正在浏览器端提取 16kHz 单声道 WAV 音轨...";
      const wavBlob = await extractMono16kWav(file);
      if (wavBlob.size < file.size) {
        payload = wavBlob;
        uploadName = file.name.replace(/\.[^.]+$/, "") + ".wav";
        notePrefix = `已抽轨（${origMb} MB → ${(wavBlob.size / 1048576).toFixed(1)} MB）· `;
      }
    } catch (_) { notePrefix = "当前封装回退原文件上传 · "; }
  }
  const extraQs = videoMeta ? `&video_w=${videoMeta.w}&video_h=${videoMeta.h}` : "";
  $("upBar").hidden = false;
  try {
    const res = await putFile("media", payload, uploadName, extraQs, (loaded, total) => {
      const pct = Math.min(100, Math.round((loaded / total) * 100));
      $("upBarFill").style.width = pct + "%";
      $("upState").textContent = `${notePrefix}上传中 ${pct}% (${(loaded / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB)`;
    });
    UPLOAD = { ...res, name: file.name };
    $("upBarFill").style.width = "100%";
    const dimTag = videoMeta ? ` · 画幅 ${videoMeta.w}×${videoMeta.h}` : "";
    $("upState").textContent = `${notePrefix}已就绪，点击右侧「开始运行任务」即可加入流水线${dimTag}`;
  } catch (e) { $("upState").textContent = "上传失败：" + e.message; }
  refreshRun();
}

const drop = $("drop");
drop.onclick = (e) => { if (!e.target.closest("button")) $("file").click(); };
$("rechooseBtn").onclick = (e) => { e.stopPropagation(); $("file").value = ""; $("file").click(); };
$("file").onchange = (e) => chooseMedia(e.target.files[0]);
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); chooseMedia(e.dataTransfer.files[0]); };

for (const [kind, inpId, btnId] of [["enrollment", "libEnr", "libEnrBtn"], ["glossary", "libGlo", "libGloBtn"]]) {
  $(btnId).onclick = () => $(inpId).click();
  $(inpId).onchange = async (e) => {
    const f = e.target.files[0]; if (!f) return;
    $("libMsg").textContent = `正在校验并上传 ${f.name}...`;
    try {
      const res = await putFile(kind, f);
      await loadOptions(kind === "enrollment" ? res.name : undefined);
      $("libMsg").textContent = `已入库：${res.name}`;
    } catch (err) { $("libMsg").textContent = "上传失败：" + err.message; }
    finally { e.target.value = ""; }
  };
}

function addSpeakerRow(defaultName = "") {
  const row = document.createElement("div");
  row.className = "enroll-row";
  row.innerHTML = `<input type="text" placeholder="说话人姓名" value="${esc(defaultName)}">
    <input type="file" accept="audio/*,video/*" multiple hidden>
    <button type="button" class="subtle sm" data-pick>选择干声片段</button>
    <span class="muted" data-cnt>未选择</span>
    <button type="button" class="ghost sm" data-rm>移除</button>`;
  const fInp = row.querySelector('input[type="file"]');
  row.querySelector("[data-pick]").onclick = () => fInp.click();
  fInp.onchange = () => { const n = fInp.files.length; row.querySelector("[data-cnt]").textContent = n ? `已选 ${n} 段` : "未选择"; };
  row.querySelector("[data-rm]").onclick = () => row.remove();
  $("spkRows").appendChild(row);
}
$("addSpkBtn").onclick = () => addSpeakerRow();
addSpeakerRow();
$("buildEnrBtn").onclick = async () => {
  const rawName = $("newEnrName").value.trim();
  if (!rawName) { $("buildEnrState").textContent = "请填写保存的 json 文件名"; return; }
  const outName = rawName.toLowerCase().endsWith(".json") ? rawName : rawName + ".json";
  const parsed = [];
  for (const r of $("spkRows").querySelectorAll(".enroll-row")) {
    const spk = r.querySelector("input[type=text]").value.trim();
    const files = [...r.querySelector("input[type=file]").files];
    if (spk && files.length) parsed.push({ speaker: spk, files });
  }
  if (!parsed.length) { $("buildEnrState").textContent = "请至少填写一位说话人并选择音频片段"; return; }
  $("buildEnrBtn").disabled = true;
  try {
    const members = [];
    for (const item of parsed) {
      const ids = [];
      for (const f of item.files) {
        $("buildEnrState").textContent = `正在上传 ${item.speaker} 的片段 ${f.name}...`;
        ids.push((await putFile("media", f)).upload_id);
      }
      members.push({ speaker: item.speaker, upload_ids: ids });
    }
    $("buildEnrState").textContent = "正在服务端提取 ReDimNet 声纹...";
    const created = await json("/enrollments/build", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: outName, members }),
    });
    await loadOptions(created.name);
    $("newEnrName").value = ""; $("spkRows").innerHTML = ""; addSpeakerRow();
    $("buildEnrState").textContent = `已生成声纹 ${created.name}（成员：${created.members.join("、")}）`;
  } catch (e) { $("buildEnrState").textContent = "生成失败：" + e.message; }
  finally { $("buildEnrBtn").disabled = false; }
};

/* Submit Job: optimistic prepend + jump to pinned dashboard */
$("run").onclick = async () => {
  $("err").textContent = "";
  $("run").disabled = true;
  try {
    const created = await json("/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        media_upload: UPLOAD.upload_id,
        media_name: UPLOAD.name,
        confirm_cost: true,
        enrollment: $("enr").value,
        glossary: $("glo").value,
        prompt_version: $("pv").value,
        content_context: $("ctx").value,
        custom_prompt: $("cp").value,
        allow_others: $("allowOthers").checked,
        active_speakers: ACTIVE_SPEAKERS.size ? [...ACTIVE_SPEAKERS] : null,
      }),
    });
    JOBS_CACHE = [created, ...JOBS_CACHE.filter((x) => x.id !== created.id)];
    FLASH_JOB_ID = created.id;
    JOB_FILTER = "all";
    document.querySelectorAll("#jobFilterTabs button").forEach((b) => b.classList.toggle("active", b.dataset.jf === "all"));
    resetDropZone();
    setView("tasks");
    renderJobsDom(JOBS_CACHE);
    window.scrollTo({ top: 0, behavior: "smooth" });
    refreshJobs();
    schedulePoll(1200);
  } catch (e) {
    $("err").textContent = "提交失败：" + e.message;
    refreshRun();
  }
};

/* Dashboard Rendering & Adaptive Real-Time Polling */
function optText(o) {
  const g = OPTS?.glossaries.find((x) => x.name === o.glossary);
  const parts = [
    `声纹 ${o.enrollment === "default" ? "默认" : o.enrollment}`,
    `词表 ${g ? g.label : o.glossary}`,
    `提示词 ${o.prompt_version}`,
  ];
  if (o.active_speakers && o.active_speakers.length) parts.push(`出席 ${o.active_speakers.join("、")}`);
  if (o.allow_others) parts.push("允许 others");
  if (o.content_context) parts.push(`上下文 ${o.content_context}`);
  if (o.custom_prompt) parts.push("含追加提示词");
  return parts.join(" · ");
}
async function dl(id, file, ext, lang = "bilingual", extra = {}) {
  const q = new URLSearchParams({ file, lang, ...extra });
  const r = await api(`/jobs/${id}/result?${q.toString()}`);
  if (!r.ok) { alert("下载失败"); return; }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(await r.blob());
  if (file === "review_bundle") {
    a.download = extra.audio === "none" ? `review-bundle-${id}-lite.zip` : `review-bundle-${id}.zip`;
  } else {
    const suffix = lang === "bilingual" ? `.${ext}` : `-${lang}.${ext}`;
    a.download = `subtitles-${id}${suffix}`;
  }
  a.click();
}
async function act(id, what) {
  try { await json(`/jobs/${id}${what === "delete" ? "" : "/" + what}`, { method: what === "delete" ? "DELETE" : "POST" }); }
  catch (e) { alert(e.message); }
  refreshJobs();
}

function orderedJobs(list) {
  const rank = (s) => (s === "running" ? 0 : s === "queued" ? 1 : 2);
  return [...list].sort((a, b) => (rank(a.state) - rank(b.state)) || ((b.created || 0) - (a.created || 0)));
}
function filterJobs(list) {
  const kw = JOB_QUERY.trim().toLowerCase();
  return list.filter((j) => {
    if (JOB_FILTER === "active" && !["running", "queued"].includes(j.state)) return false;
    if (JOB_FILTER === "completed" && j.state !== "completed") return false;
    if (JOB_FILTER === "other" && !["failed", "cancelled"].includes(j.state)) return false;
    if (kw && !String(j.media_name || "").toLowerCase().includes(kw)) return false;
    return true;
  });
}

function renderJobsDom(rawList) {
  const runningCnt = rawList.filter((j) => j.state === "running").length;
  const queuedCnt = rawList.filter((j) => j.state === "queued").length;
  const doneCnt = rawList.filter((j) => j.state === "completed").length;
  $("jobCount").textContent = String(rawList.length);
  $("stRunning").textContent = String(runningCnt);
  $("stQueued").textContent = String(queuedCnt);
  $("stDone").textContent = String(doneCnt);
  $("stTotal").textContent = String(rawList.length);
  $("activeNavDot").hidden = (runningCnt + queuedCnt) === 0;

  const list = filterJobs(orderedJobs(rawList));
  const box = $("jobs");
  if (!list.length) {
    box.innerHTML = `<div class="empty-state">${rawList.length ? "当前筛选条件下没有匹配的任务。" : "暂无任务，点击左上角「+ 新建字幕任务」开始。"}</div>`;
    cards.clear();
    return;
  }
  if (box.querySelector(".empty-state")) box.innerHTML = "";
  const ids = new Set(list.map((j) => j.id));
  for (const [id, el] of cards) if (!ids.has(id)) { el.remove(); cards.delete(id); }

  list.forEach((j, idx) => {
    let el = cards.get(j.id);
    if (!el) {
      el = document.createElement("article");
      el.className = "job-card";
      cards.set(j.id, el);
      el.dataset.state = "";
    }
    const anchor = box.children[idx];
    if (el !== anchor) box.insertBefore(el, anchor || null);

    el.classList.toggle("is-live", j.state === "running" || j.state === "queued");
    el.classList.toggle("flash", j.id === FLASH_JOB_ID);
    if (j.id === FLASH_JOB_ID) {
      setTimeout(() => { if (FLASH_JOB_ID === j.id) FLASH_JOB_ID = ""; el.classList.remove("flash"); }, 3500);
    }

    const qSig = JSON.stringify([j.quality, j.created_by, j.error, j.queue_position, j.options]);
    if (el.dataset.state !== j.state || el.dataset.qsig !== qSig) {
      el.dataset.state = j.state;
      el.dataset.qsig = qSig;
      const qStatus = j.quality?.status ? String(j.quality.status) : "";
      const qPill = j.quality
        ? `<span class="pill ${qStatus === "PASS" ? "ok" : qStatus === "FAIL" ? "failed" : "warn"}">质量 ${esc(qStatus || "已检")}</span>`
        : "";
      const who = j.created_by ? ` · @${esc(j.created_by)}` : "";
      el.innerHTML = `
        <div class="job-top">
          <div class="row" style="min-width:0">
            <span class="job-title">${esc(j.media_name)}</span>
            <span class="pill ${j.state}">${STATE[j.state] || j.state}${j.queue_position ? " #" + j.queue_position : ""}</span>
            ${qPill}
          </div>
          <span class="muted">${new Date(j.created * 1000).toLocaleString()}${who}</span>
        </div>
        <div class="job-meta">${esc(optText(j.options))}${j.error ? ` · <span style="color:var(--bad)">错误：${esc(errMsg(j.error))}</span>` : ""}</div>
        <div class="job-slot"></div>
        <div class="note muted" style="margin-top:6px"></div>
        <div class="job-foot">
          <div class="row">
            ${j.state === "completed" ? `<select class="dl-lang" title="导出语言" style="width:auto;min-height:28px;padding:0 8px;font-size:12px"><option value="bilingual">双语（中/日）</option><option value="zh">仅中文</option><option value="ja">仅日语</option></select><button type="button" class="subtle sm" data-a="srt">下载 SRT</button><button type="button" class="subtle sm" data-a="ass">下载 ASS</button><button type="button" class="subtle sm" data-a="review_bundle">下载校对包 (.zip)</button>` : ""}
            ${["failed", "cancelled"].includes(j.state) && j.audio_available ? `<button type="button" class="primary sm" data-a="retry">重试</button>` : ""}
          </div>
          <div class="row">
            ${["queued", "running"].includes(j.state) ? `<button type="button" class="ghost danger-ghost sm" data-a="cancel">取消</button>` : ""}
            ${["completed", "failed", "cancelled"].includes(j.state) ? `<button type="button" class="ghost danger-ghost sm" data-a="delete">删除</button>` : ""}
          </div>
        </div>`;
      el.querySelectorAll("button").forEach((b) => {
        if (b.dataset.a === "srt" || b.dataset.a === "ass") {
          b.onclick = () => {
            const sel = el.querySelector(".dl-lang");
            dl(j.id, b.dataset.a, b.dataset.a, sel ? sel.value : "bilingual");
          };
        }
        else if (b.dataset.a === "review_bundle") b.onclick = () => dl(j.id, "review_bundle", "zip", "bilingual", { audio: "full" });
        else b.onclick = () => act(j.id, b.dataset.a);
      });
      const p = document.createElement("koeaxis-progress");
      if (!["running", "queued"].includes(j.state)) p.setAttribute("compact", "");
      if (SNAP_CACHE.has(j.id)) { p.snapshot = SNAP_CACHE.get(j.id); }
      else if (j.state === "queued") p.snapshot = { run_status: "queued", queue_position: j.queue_position };
      el.querySelector(".job-slot").appendChild(p);
    }

    const p = el.querySelector("koeaxis-progress");
    if (p) {
      if (["running", "queued"].includes(j.state)) p.removeAttribute("compact");
      else p.setAttribute("compact", "");
      const needTerminalSync = ["completed", "failed", "cancelled"].includes(j.state) && p._fetchedState !== j.state;
      if (j.state === "queued") {
        p._fetchedState = "queued";
        p.snapshot = { run_status: "queued", queue_position: j.queue_position };
      } else if (j.state === "running" || !p._loaded || needTerminalSync) {
        p._fetchedState = j.state;
        json(`/jobs/${j.id}/progress`).then((s) => {
          SNAP_CACHE.set(j.id, s);
          p.snapshot = s;
          p._loaded = true;
          p._fetchedState = j.state;
          const noteEl = el.querySelector(".note");
          if (noteEl) noteEl.textContent = s.cloud_upload ? "云端转写中（首次处理的音频正在上传或等待转写结果）" : "";
        }).catch(() => {});
      }
    }
  });
}

function nextPollDelay(list) {
  if (list.some((j) => j.state === "queued")) return 1200;
  if (list.some((j) => j.state === "running")) return 2000;
  return 6000;
}
function schedulePoll(ms) {
  stopPolling();
  POLL_TIMER = setTimeout(async () => {
    await refreshJobs();
    if (!$("app").hidden) schedulePoll(nextPollDelay(JOBS_CACHE));
  }, ms);
}
async function refreshJobs() {
  if (POLL_BUSY || $("app").hidden) return;
  POLL_BUSY = true;
  try {
    const res = await json("/jobs");
    JOBS_CACHE = res.jobs || [];
    renderJobsDom(JOBS_CACHE);
    const t = new Date();
    $("syncLabel").textContent = `已同步 ${String(t.getHours()).padStart(2, "0")}:${String(t.getMinutes()).padStart(2, "0")}:${String(t.getSeconds()).padStart(2, "0")}`;
  } catch (e) {
    $("syncLabel").textContent = "等待重连...";
  } finally {
    POLL_BUSY = false;
  }
}

document.querySelectorAll("#jobFilterTabs button").forEach((b) => {
  b.onclick = () => {
    JOB_FILTER = b.dataset.jf;
    document.querySelectorAll("#jobFilterTabs button").forEach((x) => x.classList.toggle("active", x === b));
    renderJobsDom(JOBS_CACHE);
  };
});
$("jobSearch").oninput = (e) => { JOB_QUERY = e.target.value; renderJobsDom(JOBS_CACHE); };
$("manualRefreshBtn").onclick = () => refreshJobs();
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && !$("app").hidden) {
    refreshJobs();
    schedulePoll(nextPollDelay(JOBS_CACHE));
  }
});

async function init() {
  if (!TOKEN) return showLogin();
  try {
    const [me] = await Promise.all([json("/auth/me"), loadOptions()]);
    ME = me.user;
  } catch (e) {
    if ($("authErr") && !$("login").hidden) $("authErr").textContent = e.message;
    return;
  }
  $("login").hidden = true;
  $("app").hidden = false;
  $("userPill").textContent = `@${ME.display_name || ME.username}${ME.role === "admin" ? " · 管理员" : ""}`;
  $("meSummary").textContent = `当前登录账号：@${ME.username} · 角色：${ME.role === "admin" ? "管理员" : "团队成员"} · 认证方式：${ME.auth_type === "session" ? "用户名与密码会话" : "服务器静态访问令牌"}`;
  $("adminBox").hidden = ME.role !== "admin";
  $("llmRoutesBox").hidden = ME.role !== "admin";
  $("pwFormBox").hidden = ME.auth_type !== "session";
  setView(CURRENT_VIEW);
  await refreshJobs();
  schedulePoll(nextPollDelay(JOBS_CACHE));
}
init();
