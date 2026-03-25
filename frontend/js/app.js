/**
 * app.js  –  NeuralFace frontend
 * Vanilla JS, no external deps.
 */
(function () {
"use strict";

const API = "http://localhost:5000";
const SAMPLE_TARGET = 12;

// ── State ──────────────────────────────────────────────────────────────────
let token       = localStorage.getItem("nf_tok") || "";
let username    = localStorage.getItem("nf_usr") || "";
let liveCam     = null, liveScan = null;
let regCam      = null, regSampleCount = 0;
let verifyB64   = [null, null];
let allIdentities = [];

// ── Boot ───────────────────────────────────────────────────────────────────
window.addEventListener("DOMContentLoaded", () => {
  drawNeuralBg();
  bindNavigation();
  bindForms();
  bindVerify();

  setTimeout(() => {
    const sp = $("splash");
    sp.style.opacity = "0";
    setTimeout(() => sp.classList.add("hidden"), 800);
    if (!token) openModal("modal-login");
    else        bootApp();
  }, 2800);
});

function bootApp() {
  $("app").classList.remove("hidden");
  loadStats();
  loadSessions();
  loadLiveSessions();
  loadEnrolled();
  setInterval(loadStats, 12000);
  updateModelStatus();
}

// ── Neural-net animated canvas ─────────────────────────────────────────────
function drawNeuralBg() {
  const cv  = $("neural-canvas");
  const ctx = cv.getContext("2d");
  let W, H;
  const resize = () => { W = cv.width = innerWidth; H = cv.height = innerHeight; };
  resize(); window.addEventListener("resize", resize);

  // Build layered network nodes
  const layers = [4, 8, 12, 8, 4];
  const nodes  = [];
  const maxY = H * 0.88;
  const startY = H * 0.12;

  function rebuildNodes() {
    nodes.length = 0;
    const lx = W / (layers.length + 1);
    layers.forEach((n, li) => {
      const x  = lx * (li + 1);
      const ly = (maxY - startY) / (n + 1);
      for (let ni = 0; ni < n; ni++) {
        nodes.push({
          x, y: startY + ly * (ni + 1),
          r: 2 + Math.random() * 2,
          li, ni, n,
          pulse: Math.random() * Math.PI * 2,
          speed: .4 + Math.random() * .6,
        });
      }
    });
  }
  rebuildNodes();
  window.addEventListener("resize", rebuildNodes);

  let t = 0;
  function draw() {
    ctx.clearRect(0, 0, W, H);
    t += 0.008;

    // Draw connections
    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      for (let j = 0; j < nodes.length; j++) {
        const b = nodes[j];
        if (b.li !== a.li + 1) continue;
        const act = (Math.sin(t * a.speed + a.pulse) + 1) * .5;
        const alp = act * 0.14;
        ctx.strokeStyle = `rgba(0,255,213,${alp})`;
        ctx.lineWidth   = 0.8;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();

        // Signal pulse
        if (Math.sin(t * 2 * a.speed + a.pulse) > 0.94) {
          const prog = (t * 2 * a.speed + a.pulse) % 1;
          const px = a.x + (b.x - a.x) * prog;
          const py = a.y + (b.y - a.y) * prog;
          ctx.fillStyle = `rgba(0,255,213,.9)`;
          ctx.beginPath(); ctx.arc(px, py, 1.5, 0, Math.PI * 2); ctx.fill();
        }
      }
    }

    // Draw nodes
    nodes.forEach(n => {
      const act = (Math.sin(t * n.speed + n.pulse) + 1) * .5;
      const alp = .18 + act * .55;
      ctx.strokeStyle = `rgba(0,255,213,${alp})`;
      ctx.fillStyle   = `rgba(0,255,213,${alp * .25})`;
      ctx.lineWidth   = 1;
      ctx.beginPath(); ctx.arc(n.x, n.y, n.r + act * 2, 0, Math.PI * 2);
      ctx.fill(); ctx.stroke();
    });

    ctx.globalAlpha = 1;
    requestAnimationFrame(draw);
  }
  draw();
}

// ── Navigation ─────────────────────────────────────────────────────────────
function bindNavigation() {
  document.querySelectorAll(".tnav").forEach(btn => {
    btn.addEventListener("click", () => showView(btn.dataset.view));
  });
  $("logout-btn").addEventListener("click", doLogout);
}

function showView(name) {
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  document.querySelectorAll(".tnav").forEach(b => b.classList.toggle("active", b.dataset.view === name));
  const el = $("view-" + name);
  if (el) el.classList.add("active");
  if (name !== "recognize") stopLive();
  if (name !== "register")  stopRegCam();
  if (name === "gallery")   renderGallery();
  if (name === "sessions")  loadSessions();
  if (name === "analytics") loadAnalytics();
}

// ── Auth ───────────────────────────────────────────────────────────────────
function bindForms() {
  $("li-btn").addEventListener("click", doLogin);
  [$("li-u"), $("li-p")].forEach(el => el.addEventListener("keydown", e => e.key === "Enter" && doLogin()));

  // Live scan
  $("rec-cam-btn").addEventListener("click", toggleLive);

  // Register
  $("reg-cam-btn").addEventListener("click", startRegCam);
  $("reg-cap-btn").addEventListener("click", captureRegSample);
  $("reg-train-btn").addEventListener("click", trainModel);

  // Gallery add
  $("add-id-btn").addEventListener("click", () => {
    const f = $("add-id-form");
    f.style.display = f.style.display === "none" ? "block" : "none";
  });
  $("ai-save-btn").addEventListener("click", addIdentity);
  $("gal-search").addEventListener("input", renderGallery);

  // Sessions
  $("new-sess-btn").addEventListener("click", () => {
    const f = $("new-sess-form");
    f.style.display = f.style.display === "none" ? "block" : "none";
  });
  $("ss-create-btn").addEventListener("click", createSession);

  // Analytics
  $("rpt-load").addEventListener("click", loadReport);
  $("rpt-csv").addEventListener("click", () => {
    window.open(`${API}/api/report/csv?from=${$("rpt-from").value}&to=${$("rpt-to").value}`, "_blank");
  });
}

async function doLogin() {
  const u = $("li-u").value.trim(), p = $("li-p").value;
  if (!u || !p) { toast("Enter credentials", "err"); return; }
  $("li-btn").textContent = "AUTHENTICATING…";
  try {
    const r = await api("/api/auth/login", "POST", {username:u, password:p});
    token = r.token; username = u;
    localStorage.setItem("nf_tok", token);
    localStorage.setItem("nf_usr", username);
    closeModal("modal-login");
    bootApp();
    toast("ACCESS GRANTED — WELCOME " + u.toUpperCase(), "ok");
  } catch(e) {
    toast(e.message || "Auth failed", "err");
  } finally {
    $("li-btn").textContent = "AUTHENTICATE  →";
  }
}

function doLogout() {
  stopLive(); stopRegCam();
  token = ""; username = "";
  localStorage.removeItem("nf_tok");
  localStorage.removeItem("nf_usr");
  $("app").classList.add("hidden");
  openModal("modal-login");
  toast("LOGGED OUT", "inf");
}

// ── Stats / model status ───────────────────────────────────────────────────
async function loadStats() {
  try {
    const s = await api("/api/stats");
    setText("ka-ids",   s.total_identities);
    setText("ka-rec",   s.today_recognitions);
    setText("ka-uniq",  s.today_unique);
    setText("ka-total", s.total_recognitions);
    setText("ka-sess",  s.active_sessions);
    setText("ka-dim",   s.pca_dims || s.embed_dim || "—");

    const dot = $("model-dot");
    const lbl = $("model-status");
    if (s.trained) {
      dot.className = "ts-dot on";
      lbl.textContent = `TRAINED  ${s.identities}id  ${s.pca_dims}d`;
      setText("cm-model", `MODEL: ${s.pca_dims}D`);
    } else {
      dot.className = "ts-dot off";
      lbl.textContent = "NOT TRAINED";
      setText("cm-model", "MODEL: —");
    }
  } catch {}
}

async function updateModelStatus() { await loadStats(); }

// ── Live Scan ──────────────────────────────────────────────────────────────
function toggleLive() {
  if (liveCam) stopLive(); else startLive();
}

async function startLive() {
  try {
    liveCam = await navigator.mediaDevices.getUserMedia({
      video:{width:{ideal:640},height:{ideal:480},facingMode:"user"}, audio:false
    });
    $("rec-video").srcObject = liveCam;
    await $("rec-video").play();
    $("cam-hud").classList.add("hide");
    $("rec-cam-btn").textContent = "⏹ STOP SCAN";

    let frames = 0, lastT = Date.now();
    liveScan = setInterval(async () => {
      const frm = captureFrame($("rec-video"), $("rec-raw"));
      if (!frm) return;
      const sid = $("rec-session").value;
      try {
        const res = await api("/api/identify", "POST", {image_b64: frm, session_id: sid});
        $("rec-out").src = "data:image/jpeg;base64," + res.annotated_b64;
        frames++;
        const now = Date.now();
        if (now - lastT > 1000) {
          setText("cm-fps", `FPS: ${frames}`);
          frames = 0; lastT = now;
        }
        setText("cm-faces",   `FACES: ${res.face_count}`);
        setText("cm-session", `SESSION: ${sid ? "ON" : "OFF"}`);
        renderLiveDetections(res.faces);
        res.faces.forEach(f => appendStream(f));
      } catch {}
    }, 380);

    toast("Camera started", "ok");
  } catch(e) { toast("Camera error: " + e.message, "err"); }
}

function stopLive() {
  if (liveScan)  { clearInterval(liveScan); liveScan = null; }
  if (liveCam)   { liveCam.getTracks().forEach(t => t.stop()); liveCam = null; }
  const hud = $("cam-hud");
  if (hud) hud.classList.remove("hide");
  const btn = $("rec-cam-btn");
  if (btn) btn.textContent = "▶ START SCAN";
  setText("cm-fps","FPS: —"); setText("cm-faces","FACES: 0");
}

function captureFrame(vid, canvas) {
  if (!vid.videoWidth) return null;
  canvas.width = vid.videoWidth; canvas.height = vid.videoHeight;
  canvas.getContext("2d").drawImage(vid, 0, 0);
  return canvas.toDataURL("image/jpeg", .82).split(",")[1];
}

function renderLiveDetections(faces) {
  const el = $("live-detections");
  if (!faces.length) { el.innerHTML = '<p class="empty">No faces detected</p>'; return; }
  el.innerHTML = faces.map(f => {
    const c = f.confidence, cls = c > .8 ? "hi" : c > .55 ? "mid" : "lo";
    const known = !f.unknown;
    return `<div class="det-item ${known ? "known" : "unk"}">
      <span class="di-name">${esc(f.name)}</span>
      <span class="di-conf ${cls}">${(c*100).toFixed(0)}%</span>
    </div>`;
  }).join("");
}

function appendStream(f) {
  const el  = $("rec-stream");
  const ts  = new Date().toLocaleTimeString();
  const cls = f.unknown ? "unk" : (f.newly_marked ? "mark" : "ok");
  const lbl = f.unknown ? "UNKNOWN" : (f.newly_marked ? `✓ ${f.name} — MARKED` : f.name);
  const conf = `${(f.confidence*100).toFixed(0)}%`;
  const item = document.createElement("div");
  item.className = "rs-item " + cls;
  item.textContent = `[${ts}]  ${lbl}  ${conf}`;
  el.insertBefore(item, el.firstChild);
  while (el.children.length > 60) el.removeChild(el.lastChild);
}
window.clearStream = () => { $("rec-stream").innerHTML = ""; $("live-detections").innerHTML = ""; };

async function loadLiveSessions() {
  try {
    const rows = await api("/api/sessions?active=1");
    const sel  = $("rec-session");
    const cur  = sel.value;
    while (sel.options.length > 1) sel.remove(1);
    rows.forEach(r => {
      const o = document.createElement("option");
      o.value = r.id; o.textContent = r.name;
      sel.appendChild(o);
    });
    if (cur) sel.value = cur;
  } catch {}
}

// ── Register ───────────────────────────────────────────────────────────────
async function startRegCam() {
  try {
    regCam = await navigator.mediaDevices.getUserMedia({
      video:{width:{ideal:480},height:{ideal:360},facingMode:"user"}, audio:false
    });
    $("reg-video").srcObject = regCam;
    await $("reg-video").play();
    $("reg-hud").classList.add("hide");
    $("reg-cap-btn").disabled = false;
    $("reg-cam-btn").textContent = "⏹ Stop";
    $("reg-cam-btn").onclick = stopRegCam;
  } catch(e) { toast("Camera error: " + e.message, "err"); }
}

function stopRegCam() {
  if (regCam) { regCam.getTracks().forEach(t => t.stop()); regCam = null; }
  const hud = $("reg-hud");
  if (hud) hud.classList.remove("hide");
  $("reg-cap-btn").disabled = true;
  $("reg-cam-btn").textContent = "📷 Start Camera";
  $("reg-cam-btn").onclick = startRegCam;
}

async function captureRegSample() {
  const name = $("rn-name").value.trim();
  if (!name) { toast("Enter name first", "err"); return; }

  const rc = document.createElement("canvas");
  rc.width  = $("reg-video").videoWidth || 320;
  rc.height = $("reg-video").videoHeight || 240;
  if (!$("reg-video").videoWidth) { toast("Camera not ready", "err"); return; }
  rc.getContext("2d").drawImage($("reg-video"), 0, 0);
  const b64 = rc.toDataURL("image/jpeg", .85).split(",")[1];

  $("reg-cap-btn").disabled = true;
  $("reg-cap-btn").textContent = "⏳";
  try {
    const r = await api("/api/register", "POST", {
      name, image_b64: b64,
      label: $("rn-label").value.trim(),
      department: $("rn-dept").value.trim()
    }, true);
    regSampleCount = r.sample_count;
    const pct = Math.min(100, (regSampleCount / SAMPLE_TARGET) * 100);
    $("sb-fill").style.width  = pct + "%";
    $("sb-label").textContent = `${regSampleCount} / ${SAMPLE_TARGET} samples`;
    setMsg("reg-msg", r.message, "ok");
    if (regSampleCount >= SAMPLE_TARGET) {
      toast(`${SAMPLE_TARGET} samples captured! Click TRAIN now.`, "ok");
    }
    loadEnrolled();
  } catch(e) {
    setMsg("reg-msg", e.message, "err");
    toast(e.message, "err");
  } finally {
    $("reg-cap-btn").disabled = false;
    $("reg-cap-btn").textContent = "⚡ Capture";
  }
}

async function trainModel() {
  $("reg-train-btn").textContent = "⏳ TRAINING…";
  $("reg-train-btn").disabled = true;
  try {
    const r = await api("/api/train", "POST", null, true);
    if (r.ok) {
      toast(`✅ Model trained! ${r.identities} identities, ${r.pca_dims}D, ${r.elapsed_s}s`, "ok");
      updateModelStatus();
    } else {
      toast("Train failed: " + r.error, "err");
    }
  } catch(e) { toast(e.message, "err"); }
  finally {
    $("reg-train-btn").textContent = "🧠 TRAIN MODEL NOW";
    $("reg-train-btn").disabled = false;
  }
}

async function loadEnrolled() {
  try {
    const rows = await api("/api/enrolled");
    const el   = $("enrolled-grid");
    if (!rows.length) { el.innerHTML = '<p class="empty">NO IDENTITIES ENROLLED</p>'; return; }
    el.innerHTML = rows.map(r => {
      const pct = Math.min(100, (r.sample_count / SAMPLE_TARGET) * 100);
      return `<div class="enr-item">
        <div class="enr-avatar">👤</div>
        <div style="flex:1;min-width:0">
          <div class="enr-name">${esc(r.name)}</div>
          <div class="enr-meta">${r.sample_count} samples · ${r.verified_count} verifications</div>
          <div style="height:2px;background:rgba(255,255,255,.06);margin-top:5px">
            <div style="height:100%;width:${pct}%;background:var(--cyan);transition:width .3s"></div>
          </div>
        </div>
        <button class="enr-del" title="Delete" onclick="deleteIdentity('${esc(r.name)}')">✕</button>
      </div>`;
    }).join("");
  } catch {}
}
window.loadEnrolled = loadEnrolled;

window.deleteIdentity = async function(name) {
  if (!confirm(`Delete "${name}" and all face data?`)) return;
  try {
    await api("/api/identities/" + encodeURIComponent(name), "DELETE", null, true);
    loadEnrolled(); renderGallery(); loadStats();
    toast("Deleted: " + name, "inf");
  } catch(e) { toast(e.message, "err"); }
};

// ── Verify ─────────────────────────────────────────────────────────────────
function bindVerify() {
  ["vfile1","vfile2"].forEach((id, idx) => {
    $(id).addEventListener("change", e => loadVerifyImg(e.target, idx));
  });

  ["vdrop1","vdrop2"].forEach((id, idx) => {
    const el = $(id);
    el.addEventListener("dragover", e => { e.preventDefault(); el.style.borderColor = "var(--cyan)"; });
    el.addEventListener("dragleave", () => { el.style.borderColor = ""; });
    el.addEventListener("drop", e => {
      e.preventDefault(); el.style.borderColor = "";
      const file = e.dataTransfer.files[0];
      if (file) loadVerifyImgFile(file, idx);
    });
  });

  $("verify-btn").addEventListener("click", doVerify);
}

function loadVerifyImg(input, idx) {
  if (!input.files[0]) return;
  loadVerifyImgFile(input.files[0], idx);
}

function loadVerifyImgFile(file, idx) {
  const reader = new FileReader();
  reader.onload = e => {
    const src    = e.target.result;
    const imgId  = "vprev" + (idx + 1);
    const hintId = "vhint" + (idx + 1);
    $(imgId).src   = src;
    $(imgId).style.display = "block";
    $(hintId).style.display = "none";
    verifyB64[idx] = src.split(",")[1];
  };
  reader.readAsDataURL(file);
}

async function doVerify() {
  if (!verifyB64[0] || !verifyB64[1]) { toast("Upload both images", "err"); return; }
  $("verify-btn").textContent = "ANALYSING…";
  $("verify-btn").disabled = true;
  try {
    const r = await api("/api/verify", "POST", {image1_b64: verifyB64[0], image2_b64: verifyB64[1]});
    const el = $("verify-result");
    el.classList.remove("hidden", "vr-same", "vr-diff");
    el.classList.add(r.same ? "vr-same" : "vr-diff");
    $("vr-icon").textContent  = r.same ? "✅" : "❌";
    $("vr-label").textContent = r.same ? "SAME IDENTITY" : "DIFFERENT IDENTITY";
    $("vr-conf").textContent  = (r.confidence * 100).toFixed(1) + "%";
    $("vr-fill").style.width  = (r.confidence * 100) + "%";
    $("vr-dist").textContent  = `Cosine distance: ${r.distance.toFixed(4)}  (threshold: ${r.threshold})`;
    toast(r.same ? "SAME PERSON: " + (r.confidence*100).toFixed(1)+"%" : "DIFFERENT PEOPLE", r.same ? "ok" : "inf");
  } catch(e) { toast(e.message, "err"); }
  finally {
    $("verify-btn").textContent = "VERIFY IDENTITY";
    $("verify-btn").disabled = false;
  }
}

// ── Gallery ────────────────────────────────────────────────────────────────
async function renderGallery() {
  try { allIdentities = await api("/api/enrolled"); } catch { return; }
  const q   = ($("gal-search").value || "").toLowerCase();
  const fil = q ? allIdentities.filter(r => r.name.toLowerCase().includes(q)) : allIdentities;
  const el  = $("identity-gallery");
  if (!fil.length) { el.innerHTML = '<p class="empty">NO IDENTITIES FOUND</p>'; return; }
  el.innerHTML = fil.map(r => `
    <div class="id-card">
      <div style="display:flex;align-items:flex-start;justify-content:space-between">
        <div class="id-avatar">👤</div>
        <button class="id-del" onclick="deleteIdentity('${esc(r.name)}')">✕</button>
      </div>
      <div class="id-name">${esc(r.name)}</div>
      <div class="id-meta">${r.registered_at.slice(0,10)}</div>
      <div class="id-stats">
        <div class="id-stat"><span class="id-sv">${r.sample_count}</span><span class="id-sl">Samples</span></div>
        <div class="id-stat"><span class="id-sv">${r.verified_count}</span><span class="id-sl">Scans</span></div>
      </div>
    </div>`).join("");
}

async function addIdentity() {
  const name = $("ai-name").value.trim();
  if (!name) { toast("Name required", "err"); return; }
  try {
    await api("/api/identities", "POST", {name, label: $("ai-label").value.trim(), department: $("ai-dept").value.trim()}, true);
    $("ai-name").value = $("ai-label").value = $("ai-dept").value = "";
    $("add-id-form").style.display = "none";
    renderGallery(); loadStats();
    toast("Identity added: " + name, "ok");
  } catch(e) { toast(e.message, "err"); }
}

// ── Sessions ───────────────────────────────────────────────────────────────
async function loadSessions() {
  try {
    const rows = await api("/api/sessions");
    const el   = $("sessions-list");
    if (!rows.length) { el.innerHTML = '<p class="empty">NO SESSIONS YET</p>'; return; }
    el.innerHTML = rows.map(r => `
      <div class="sess-card ${r.active ? "active-sess" : ""}">
        <div>
          <div class="sc-title">${esc(r.name)}${r.context ? ` <span style="color:var(--muted);font-size:.78rem">— ${esc(r.context)}</span>` : ""}</div>
          <div class="sc-meta">Started: ${r.started_at.replace("T"," ").slice(0,16)}  ·  <em>${r.present_count || 0} recognised</em></div>
        </div>
        <div class="sc-actions">
          <span class="sc-badge ${r.active ? "" : "ended"}">${r.active ? "ACTIVE" : "ENDED"}</span>
          <button class="sc-btn" onclick="viewSessionAtt('${r.id}','${esc(r.name)}')">DETAILS</button>
          ${r.active ? `<button class="sc-btn red" onclick="endSession('${r.id}')">END</button>` : ""}
        </div>
      </div>`).join("");
  } catch(e) { toast(e.message, "err"); }
}

async function createSession() {
  const nm = $("ss-name").value.trim();
  if (!nm) { toast("Name required", "err"); return; }
  try {
    await api("/api/sessions", "POST", {name: nm, context: $("ss-ctx").value.trim()}, true);
    $("ss-name").value = $("ss-ctx").value = "";
    $("new-sess-form").style.display = "none";
    loadSessions(); loadLiveSessions(); loadStats();
    toast("Session created", "ok");
  } catch(e) { toast(e.message, "err"); }
}

window.endSession = async function(id) {
  if (!confirm("End this session?")) return;
  try {
    await api("/api/sessions/" + id + "/end", "POST", null, true);
    loadSessions(); loadLiveSessions(); loadStats();
    toast("Session ended", "inf");
  } catch(e) { toast(e.message, "err"); }
};

window.viewSessionAtt = async function(id, name) {
  try {
    const rows = await api("/api/sessions/" + id + "/attendance");
    const old  = document.getElementById("sess-detail");
    if (old) old.remove();
    const div  = document.createElement("div");
    div.id = "sess-detail";
    div.className = "panel mb14";
    div.innerHTML = `
      <div class="panel-head">
        ${esc(name)} — ${rows.length} IDENTITIES
        <button class="ph-btn" onclick="this.closest('#sess-detail').remove()">✕ CLOSE</button>
      </div>
      <div class="table-scroll">${rows.length
        ? `<table><thead><tr><th>IDENTITY</th><th>CONFIDENCE</th><th>TIME</th></tr></thead>
           <tbody>${rows.map(r => {
             const c = parseFloat(r.confidence), cls = c>.8?"conf-hi":c>.5?"conf-md":"conf-lo";
             return `<tr><td>${esc(r.identity)}</td><td class="${cls}">${(c*100).toFixed(1)}%</td><td class="td-mono">${r.ts.slice(11,19)}</td></tr>`;
           }).join("")}</tbody></table>`
        : '<p class="empty">No recognitions recorded</p>'
      }</div>`;
    $("sessions-list").parentNode.insertBefore(div, $("sessions-list"));
    div.scrollIntoView({behavior:"smooth"});
  } catch(e) { toast(e.message, "err"); }
};

// ── Analytics ──────────────────────────────────────────────────────────────
async function loadAnalytics() {
  await loadStats();
  await loadReport();
}

async function loadReport() {
  const f = $("rpt-from").value, t = $("rpt-to").value;
  try {
    const rows = await api(`/api/report?from=${f}&to=${t}`);
    const el   = $("history-table");
    if (!rows.length) { el.innerHTML = '<p class="empty">NO RECORDS</p>'; return; }
    el.innerHTML = `<table>
      <thead><tr><th>IDENTITY</th><th>CONFIDENCE</th><th>METHOD</th><th>SESSION</th><th>TIMESTAMP</th></tr></thead>
      <tbody>${rows.map(r => {
        const c = parseFloat(r.confidence), cls = c>.8?"conf-hi":c>.5?"conf-md":"conf-lo";
        return `<tr>
          <td>${esc(r.identity)}</td>
          <td class="${cls}">${(c*100).toFixed(1)}%</td>
          <td class="td-mono">${r.method}</td>
          <td class="td-mono">${(r.session_id||"").slice(0,8) || "—"}</td>
          <td class="td-mono">${r.ts.replace("T"," ").slice(0,16)}</td>
        </tr>`;
      }).join("")}
      </tbody></table>`;
  } catch(e) { toast(e.message, "err"); }
}

// ── API ─────────────────────────────────────────────────────────────────────
async function api(path, method="GET", body=null, auth=false) {
  const opts = {method, headers:{"Content-Type":"application/json"}};
  if (auth || token) opts.headers["Authorization"] = "Bearer " + token;
  if (body) opts.body = JSON.stringify(body);
  const r = await fetch(API + path, opts);
  const d = await r.json().catch(()=>({}));
  if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
  return d;
}

// ── Modals ─────────────────────────────────────────────────────────────────
function openModal(id)  { $(id).classList.remove("hidden"); }
function closeModal(id) { $(id).classList.add("hidden"); }

// ── Toast ──────────────────────────────────────────────────────────────────
function toast(msg, type="inf") {
  const w = $("toasts");
  const el = document.createElement("div");
  el.className = "toast " + type;
  el.textContent = msg;
  w.appendChild(el);
  requestAnimationFrame(() => el.classList.add("show"));
  setTimeout(() => { el.classList.remove("show"); setTimeout(()=>el.remove(),400); }, 3800);
}

// ── Helpers ─────────────────────────────────────────────────────────────────
function $(id)         { return document.getElementById(id); }
function setText(id,v) { const e=$(id); if(e) e.textContent=v; }
function setMsg(id,msg,cls) { const e=$(id); if(e){e.textContent=msg;e.className="reg-msg "+cls;} }
function esc(s) {
  return String(s??"").replace(/&/g,"&amp;").replace(/</g,"&lt;")
    .replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

}());
