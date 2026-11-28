// Quirófano: a recorded life of parasite_world (theatre.record, theatre.serve) or a live session (theatre.live),
// drawn with WebGL2.
"use strict";

const $ = (id) => document.getElementById(id);
const state = { frame: 0, frac: 1, playing: false, zoom: 1, cx: 0, cy: 0, last: performance.now(), fpsT: 0, fpsN: 0, fps: 0, picked: -1, follow: true };

// --- float16 -> float32 ------------------------------------------------------------------------------------------
const HALF = new Float32Array(65536);
for (let h = 0; h < 65536; h++) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  HALF[h] = e === 0 ? s * Math.pow(2, -14) * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024);
}
function halves(buf, offset, n) {
  const u = new Uint16Array(buf, offset, n), out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = HALF[u[i]];
  return out;
}

// --- colours -----------------------------------------------------------------------------------------------------
function hsl(h, s, l) {
  const k = (n) => (n + h * 12) % 12, a = s * Math.min(l, 1 - l);
  const f = (n) => l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1));
  return [f(0), f(8), f(4)];
}
const PALETTE = Array.from({ length: 256 }, (_, i) => hsl((i * 0.618034) % 1, 0.75, 0.6));

// --- data --------------------------------------------------------------------------------------------------------
// A recording is one buffer of fixed-size frames; a live session sends frames one by one, and the viewer keeps the
// most recent KEEP of them (frame numbers stay the server's).
let meta, nodes, LIVE = false;
const KEEP = 1500;
const store = { first: 0, bufs: [], heads: [], replay: null };
const liveTasks = {};
const count = () => (LIVE ? store.first + store.bufs.length : meta.frames);
const firstFrame = () => (LIVE ? store.first : 0);
const tick = (f) => (LIVE ? store.heads[f - store.first] : store.heads[f]);
const frameAt = (f) => (LIVE ? [store.bufs[f - store.first], 0] : [store.replay, f * meta.frame_bytes]);
const taskInfo = (i) => (LIVE ? liveTasks[i] || {} : meta.tasks[i]);

async function load() {
  const live = await fetch("api/meta").catch(() => null);
  if (live && live.ok) {
    LIVE = true;
    meta = await live.json();
    nodes = new Float32Array(await (await fetch("api/nodes.bin")).arrayBuffer());
    return;
  }
  const get = (p) => fetch("data/" + p);
  meta = await (await get("meta.json")).json();
  store.heads = await (await get("ticks.json")).json();
  nodes = new Float32Array(await (await get("nodes.bin")).arrayBuffer());
  store.replay = await (await get("frames.bin")).arrayBuffer();
}

function decode(f) {
  const M = meta.slots, G = meta.nodes, S = meta.shared_slots;
  const [frames, o0] = frameAt(f);
  let o = o0;
  const alive = new Uint8Array(frames, o, M); o += M;
  const species = new Uint8Array(frames, o, M); o += M;
  const node = new Int32Array(frames, o, M); o += 4 * M;
  const energy = halves(frames, o, M); o += 2 * M;
  const action = halves(frames, o, M); o += 2 * M;
  const gate = halves(frames, o, M); o += 2 * M;
  const act = new Int8Array(frames, o, G); o += G;
  const shared = halves(frames, o, S);
  return { alive, species, node, energy, action, gate, act, shared };
}

// --- a live session ----------------------------------------------------------------------------------------------
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function pollFrames() {
  let n = 0;
  for (;;) {
    let r;
    try { r = await fetch("api/frame?n=" + n); } catch { await sleep(1000); continue; }
    if (r.status === 200) {
      const buf = await r.arrayBuffer(), head = JSON.parse(decodeURIComponent(r.headers.get("X-Head")));
      if (!store.bufs.length) store.first = n;
      store.bufs.push(buf); store.heads.push(head);
      if (store.bufs.length > KEEP) { store.bufs.shift(); store.heads.shift(); store.first++; }
      if (head.species) { meta.species = head.species; $("legend").innerHTML = ""; }
      $("timeline").min = store.first; $("timeline").max = count() - 1;
      if (state.follow) { state.frac = 0; go(count() - 1); }
      n++;
    } else if (r.status === 410) n = Number(r.headers.get("X-First"));
    else if (r.status !== 204) await sleep(1000);
  }
}
const post = (path, body) => fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) }).then((r) => r.json());
async function pollState() {
  for (;;) {
    try {
      const st = await (await fetch("api/state")).json();
      for (const h of st.history) liveTasks[h.index] = h;
      if (st.current) liveTasks[st.current.index] = Object.assign(liveTasks[st.current.index] || {}, st.current);
      $("liveStatus").textContent = `${st.paused ? "en pausa" : "en marcha"} · ${st.speed ? st.speed + " ticks/s" : "a toda velocidad"} · ` +
        `aprendizaje ${st.learn ? "sí" : "no"} · cola ${st.queue.length}` + (st.current ? `\nahora: ${st.current.prompt.slice(0, 70)}…` : "");
      $("livePause").textContent = st.paused ? "reanudar" : "pausar";
      $("liveLearn").checked = st.learn;
      $("liveHistory").innerHTML = st.history.slice().reverse().map((h) => {
        const ok = (v) => (v === null || v === undefined ? "" : v ? ' <span class="ok">✓</span>' : ' <span class="bad">✗</span>');
        return `<div>#${h.index} ${h.family}: huésped <b>${h.host || "∅"}</b>${ok(h.host_ok)} · mundo <b>${h.world || "∅"}</b>${ok(h.world_ok)}` +
          (h.answer ? ` · correcta ${h.answer}` : "") + (h.payoff !== null && h.payoff !== undefined ? ` · pago ${h.payoff}` : "") + "</div>";
      }).join("");
    } catch { /* the server may be busy loading */ }
    await sleep(1000);
  }
}
function liveControls() {
  $("live").hidden = false;
  $("liveFamily").innerHTML = meta.families.map((f) => `<option>${f}</option>`).join("");
  $("liveGive").onclick = () => post("api/task", { family: $("liveFamily").value });
  $("liveSend").onclick = () => {
    const prompt = $("livePrompt").value.trim();
    if (prompt) post("api/task", { prompt, answer: $("liveAnswer").value.trim() || null }).then(() => { $("livePrompt").value = ""; });
  };
  $("livePause").onclick = () => post("api/control", { paused: $("livePause").textContent === "pausar" });
  $("liveStep").onclick = () => post("api/control", { paused: true, step: 1 });
  $("liveSpeed").oninput = (e) => { $("liveSpeedV").textContent = e.target.value === "0" ? "máx" : e.target.value; };
  $("liveSpeed").onchange = (e) => post("api/control", { speed: Number(e.target.value) });
  $("liveLearn").onchange = (e) => post("api/control", { learn: e.target.checked });
  $("liveSave").onclick = () => post("api/save").then((r) => { $("liveSaved").textContent = r.path || r.error; });
  $("liveFollow").onclick = () => { state.follow = true; state.frac = 1; go(count() - 1); };
  pollFrames(); pollState();
}

// --- WebGL -------------------------------------------------------------------------------------------------------
const canvas = $("gl");
const gl = canvas.getContext("webgl2", { antialias: true, premultipliedAlpha: false, preserveDrawingBuffer: true });
function program(vs, fs) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}
const VIEW = `uniform vec2 u_center; uniform float u_zoom; uniform vec2 u_aspect;
vec4 place(vec2 p) { return vec4((p - u_center) * u_zoom * u_aspect, 0.0, 1.0); }`;

const fieldProg = program(`#version 300 es
in vec2 a_pos; in float a_act; ${VIEW} uniform float u_px; out float v_act;
void main() { gl_Position = place(a_pos); gl_PointSize = max(1.0, u_px * 1.2); v_act = a_act; }`,
`#version 300 es
precision mediump float; in float v_act; out vec4 o;
void main() { float a = clamp(abs(v_act) / 127.0, 0.0, 1.0);
  vec3 c = v_act > 0.0 ? vec3(1.0, 0.55, 0.2) : vec3(0.25, 0.5, 1.0);
  o = vec4(c * (0.15 + 0.85 * a), 0.08 + 0.5 * a); }`);

const bugProg = program(`#version 300 es
in vec2 a_from; in vec2 a_to; in vec3 a_color; in float a_size; in float a_glow; in float a_alive;
${VIEW} uniform float u_frac; uniform float u_px; out vec3 v_color; out float v_glow;
void main() { float t = smoothstep(0.0, 1.0, u_frac); vec2 p = mix(a_from, a_to, t);
  gl_Position = a_alive > 0.5 ? place(p) : vec4(2.0, 2.0, 0.0, 1.0);
  gl_PointSize = a_size * max(1.0, u_px); v_color = a_color; v_glow = a_glow; }`,
`#version 300 es
precision mediump float; in vec3 v_color; in float v_glow; out vec4 o;
void main() { vec2 d = gl_PointCoord - 0.5; float r = length(d) * 2.0; if (r > 1.0) discard;
  float core = smoothstep(1.0, 0.55, r); float rim = v_glow * smoothstep(0.6, 0.85, r) * smoothstep(1.0, 0.85, r);
  o = vec4(v_color * core + vec3(rim), max(core, rim)); }`);

const fadeProg = program(`#version 300 es
in vec2 a_pos; void main() { gl_Position = vec4(a_pos, 0.0, 1.0); }`,
`#version 300 es
precision mediump float; uniform float u_alpha; out vec4 o; void main() { o = vec4(0.0, 0.0, 0.0, u_alpha); }`);

function buffer(data, usage) { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, usage); return b; }
function attrib(prog, name, buf, size) {
  const loc = gl.getAttribLocation(prog, name);
  if (loc < 0) return;
  gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
}
function uniforms(prog, extra) {
  const set = (n, f) => { const l = gl.getUniformLocation(prog, n); if (l) f(l); };
  const w = canvas.width, h = canvas.height, s = Math.min(w, h);
  set("u_center", (l) => gl.uniform2f(l, state.cx, state.cy));
  set("u_zoom", (l) => gl.uniform1f(l, state.zoom * 0.95));
  set("u_aspect", (l) => gl.uniform2f(l, s / w, s / h));
  set("u_px", (l) => gl.uniform1f(l, Math.sqrt(state.zoom) * devicePixelRatio));
  for (const [n, v] of Object.entries(extra || {})) set(n, (l) => gl.uniform1f(l, v));
}

let buffers, fieldVao, bugVao, fadeVao, cur, prev;
function setup() {
  const M = meta.slots, G = meta.nodes;
  buffers = {
    nodes: buffer(nodes, gl.STATIC_DRAW), act: buffer(new Float32Array(G), gl.DYNAMIC_DRAW),
    from: buffer(new Float32Array(2 * M), gl.DYNAMIC_DRAW), to: buffer(new Float32Array(2 * M), gl.DYNAMIC_DRAW),
    color: buffer(new Float32Array(3 * M), gl.DYNAMIC_DRAW), size: buffer(new Float32Array(M), gl.DYNAMIC_DRAW),
    glow: buffer(new Float32Array(M), gl.DYNAMIC_DRAW), alive: buffer(new Float32Array(M), gl.DYNAMIC_DRAW),
    quad: buffer(new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW),
  };
  fieldVao = gl.createVertexArray(); gl.bindVertexArray(fieldVao);
  attrib(fieldProg, "a_pos", buffers.nodes, 2); attrib(fieldProg, "a_act", buffers.act, 1);
  bugVao = gl.createVertexArray(); gl.bindVertexArray(bugVao);
  for (const [n, b, k] of [["a_from", buffers.from, 2], ["a_to", buffers.to, 2], ["a_color", buffers.color, 3],
    ["a_size", buffers.size, 1], ["a_glow", buffers.glow, 1], ["a_alive", buffers.alive, 1]]) attrib(bugProg, n, b, k);
  fadeVao = gl.createVertexArray(); gl.bindVertexArray(fadeVao); attrib(fadeProg, "a_pos", buffers.quad, 2);
  gl.bindVertexArray(null);
}

function upload(f) {
  const M = meta.slots;
  prev = f > firstFrame() && tick(f - 1).task === tick(f).task ? decode(f - 1) : null;
  cur = decode(f);
  const from = new Float32Array(2 * M), to = new Float32Array(2 * M), color = new Float32Array(3 * M);
  const size = new Float32Array(M), glow = new Float32Array(M), alive = new Float32Array(M);
  const mode = $("color").value;
  for (let i = 0; i < M; i++) {
    if (!cur.alive[i]) continue;
    alive[i] = 1;
    const n = cur.node[i], m = prev && prev.alive[i] ? prev.node[i] : n;
    to[2 * i] = nodes[2 * n]; to[2 * i + 1] = nodes[2 * n + 1];
    from[2 * i] = nodes[2 * m]; from[2 * i + 1] = nodes[2 * m + 1];
    const e = Math.max(0, Math.min(1, cur.energy[i] / 1.5)), a = Math.abs(cur.action[i]), g = cur.gate[i];
    let c;
    if (mode === "species") c = PALETTE[cur.species[i]].map((x) => x * (0.45 + 0.55 * e));
    else if (mode === "energy") c = hsl(0.66 - 0.66 * e, 0.85, 0.55);
    else if (mode === "action") c = cur.action[i] > 0 ? [1, 0.5 + 0.5 * (1 - a), 0.2] : [0.3, 0.5 + 0.5 * (1 - a), 1];
    else c = hsl(0.8 - 0.6 * g, 0.8, 0.3 + 0.4 * g);
    color.set(c, 3 * i);
    size[i] = 2.2 + 5 * a;
    glow[i] = Math.max(0, g - 0.5) * 1.6;
  }
  const act = Float32Array.from(cur.act);
  for (const [b, d] of [[buffers.from, from], [buffers.to, to], [buffers.color, color], [buffers.size, size],
    [buffers.glow, glow], [buffers.alive, alive], [buffers.act, act]]) { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferSubData(gl.ARRAY_BUFFER, 0, d); }
  panel(f);
}

// --- the panel ---------------------------------------------------------------------------------------------------
function panel(f) {
  const tk = tick(f), task = taskInfo(tk.task);
  const own = store.heads.filter((x) => x.task === tk.task);
  const html = own.map((x) => {
    const cls = x.t < tk.t ? "done" : x.t === tk.t ? "now" : "";
    const txt = x.token.replace(/&/g, "&amp;").replace(/</g, "&lt;");
    return `<span class="${cls}">${x.phase === "answer" ? "<b>" + txt + "</b>" : txt}</span>`;
  }).join("");
  $("prompt").innerHTML = html;
  const ok = (v) => (v === null || v === undefined ? "" : `<span class="${v ? "ok" : "bad"}">${v ? "acierta" : "falla"}</span>`);
  const done = task.world !== undefined;
  $("answer").innerHTML = (task.answer ? `correcta <b>${task.answer}</b> · archivada ${task.archived ?? "—"}<br>` : "sin verificador (texto libre)<br>") +
    (done ? `huésped solo: <b>${task.host || "∅"}</b> ${ok(task.host_ok)}<br>mundo: <b>${task.world || "∅"}</b> ${ok(task.world_ok)}` +
      (task.payoff !== null && task.payoff !== undefined ? `<br>pago contra el huésped: ${task.payoff > 0 ? "+" : ""}${task.payoff}` : "<br>sin pago")
      : "respondiendo…");
  const sc = $("shared"), cx = sc.getContext("2d"), w = (sc.width = sc.clientWidth * devicePixelRatio), h = (sc.height = 70 * devicePixelRatio);
  cx.clearRect(0, 0, w, h);
  const vals = cur.shared, max = Math.max(1e-6, ...vals), bw = w / vals.length;
  vals.forEach((v, k) => {
    cx.fillStyle = k < meta.shared_in_use ? "#f0a050" : "#333";
    const bh = (v / max) * (h - 4);
    cx.fillRect(k * bw + 1, h - bh, bw - 2, bh);
  });
  if (!$("legend").childElementCount) {
    $("legend").innerHTML = meta.species.map(([sp, idx]) => {
      const [r, g, b] = PALETTE[idx].map((x) => Math.round(x * 255));
      return `<span style="--c: rgb(${r},${g},${b})">${idx}</span>`;
    }).join("");
  }
  pick();
}

function pick() {
  const i = state.picked;
  if (i < 0 || !cur || !cur.alive[i]) { $("picked").textContent = i < 0 ? "clic sobre un parásito" : "(murió)"; return; }
  const n = cur.node[i], H = meta.nodes / meta.layers.length;
  $("picked").textContent = `hueco ${i}\nespecie ${cur.species[i]}\ncapa ${meta.layers[Math.floor(n / H)]} · neurona ${n % H}\n` +
    `energía ${cur.energy[i].toFixed(3)}\nacción ${cur.action[i].toFixed(3)} (fracción de a_max)\npublicación ${cur.gate[i].toFixed(3)}`;
}

// --- drawing -----------------------------------------------------------------------------------------------------
function resize() {
  const w = Math.floor(canvas.clientWidth * devicePixelRatio), h = Math.floor(canvas.clientHeight * devicePixelRatio);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT); }
}
function draw() {
  resize();
  gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  if ($("trails").checked) {
    gl.useProgram(fadeProg); gl.uniform1f(gl.getUniformLocation(fadeProg, "u_alpha"), 0.18);
    gl.bindVertexArray(fadeVao); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  } else { gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT); }
  if ($("field").checked) {
    gl.useProgram(fieldProg); uniforms(fieldProg); gl.bindVertexArray(fieldVao); gl.drawArrays(gl.POINTS, 0, meta.nodes);
  }
  // normal blending: with trails the frame is not cleared, and adding colour on every frame would saturate to white
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.useProgram(bugProg); uniforms(bugProg, { u_frac: state.frac }); gl.bindVertexArray(bugVao); gl.drawArrays(gl.POINTS, 0, meta.slots);
  gl.bindVertexArray(null);
  if ($("rings").checked) drawRings();
}
const ringCanvas = document.createElement("canvas");
function drawRings() {
  // guides drawn on a 2D overlay layered by the browser over the GL canvas
  if (!ringCanvas.parentNode) { Object.assign(ringCanvas.style, { position: "fixed", inset: "0", width: "100vw", height: "100vh", pointerEvents: "none" }); document.body.insertBefore(ringCanvas, $("hud")); }
  const w = (ringCanvas.width = canvas.width), h = (ringCanvas.height = canvas.height), cx = ringCanvas.getContext("2d"), s = Math.min(w, h);
  cx.clearRect(0, 0, w, h); cx.strokeStyle = "rgba(255,255,255,.08)";
  for (const [r0] of meta.rings) {
    cx.beginPath();
    cx.arc(w / 2 - state.cx * state.zoom * 0.95 * s / 2, h / 2 + state.cy * state.zoom * 0.95 * s / 2, r0 * state.zoom * 0.95 * s / 2, 0, 2 * Math.PI);
    cx.stroke();
  }
}

function hud() {
  const tk = tick(state.frame);
  if (!tk) { $("hud").textContent = LIVE ? "esperando a que el mundo trabaje: dale una tarea" : ""; return; }
  $("hud").textContent = `zoom=${state.zoom.toFixed(1)}x  pop=${tk.alive}  tarea ${tk.task + 1}${LIVE ? "" : "/" + meta.tasks.length}  token ${tk.t}  ` +
    `${tk.phase === "read" ? "leyendo" : "respondiendo"}  frame ${state.frame + 1}/${count()}  ${state.fps.toFixed(0)} fps` +
    `${LIVE ? (state.follow ? "  EN VIVO" : "  (revisando)") : ""}\n` +
    `publicado ${tk.published.toFixed(0)}  leído ${tk.heard.toFixed(0)}  modo ${meta.mode}`;
}

function go(f) {
  if (!count()) return;
  f = Math.max(firstFrame(), Math.min(count() - 1, f));
  if (f !== state.frame || !cur) { state.frame = f; upload(f); $("timeline").value = f; }
}

function loop(now) {
  const dt = (now - state.last) / 1000; state.last = now;
  state.fpsN++; state.fpsT += dt; if (state.fpsT > 0.5) { state.fps = state.fpsN / state.fpsT; state.fpsN = 0; state.fpsT = 0; }
  if (LIVE && state.follow) state.frac = Math.min(1, state.frac + dt * 12);
  else if (state.playing) {
    state.frac += dt * Number($("speed").value);
    while (state.frac >= 1) {
      if (state.frame >= count() - 1) { state.playing = false; state.frac = 1; $("play").textContent = "▶"; break; }
      state.frac -= 1; go(state.frame + 1);
    }
  }
  if (cur) draw();
  hud();
  requestAnimationFrame(loop);
}

// --- controls ----------------------------------------------------------------------------------------------------
function controls() {
  $("timeline").max = Math.max(0, count() - 1);
  $("play").onclick = () => { state.playing = !state.playing; $("play").textContent = state.playing ? "❚❚" : "▶"; };
  $("back").onclick = () => { state.follow = false; state.frac = 1; go(state.frame - 1); };
  $("next").onclick = () => { state.follow = false; state.frac = 1; go(state.frame + 1); };
  $("timeline").oninput = (e) => { state.follow = false; state.frac = 1; go(Number(e.target.value)); };
  $("color").onchange = () => upload(state.frame);
  addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" && e.target.type === "range") return;
    if (e.key === " ") { $("play").click(); e.preventDefault(); }
    if (e.key === "ArrowRight") $("next").click();
    if (e.key === "ArrowLeft") $("back").click();
    if (e.key === "t") $("trails").click();
    if (e.key === "f") $("field").click();
  });
  const toWorld = (x, y) => {
    const s = Math.min(canvas.clientWidth, canvas.clientHeight) / 2;
    return [state.cx + (x - canvas.clientWidth / 2) / (s * state.zoom * 0.95), state.cy - (y - canvas.clientHeight / 2) / (s * state.zoom * 0.95)];
  };
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const [wx, wy] = toWorld(e.clientX, e.clientY), k = Math.exp(-e.deltaY * 0.0015);
    state.zoom = Math.max(0.5, Math.min(400, state.zoom * k));
    const [nx, ny] = toWorld(e.clientX, e.clientY);
    state.cx += wx - nx; state.cy += wy - ny;
  }, { passive: false });
  let drag = null, moved = false;
  canvas.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY, state.cx, state.cy]; moved = false; canvas.classList.add("dragging"); });
  addEventListener("pointerup", (e) => {
    canvas.classList.remove("dragging");
    if (drag && !moved && cur) {
      const [wx, wy] = toWorld(e.clientX, e.clientY);
      let best = -1, bd = Infinity;
      for (let i = 0; i < meta.slots; i++) {
        if (!cur.alive[i]) continue;
        const n = cur.node[i], dx = nodes[2 * n] - wx, dy = nodes[2 * n + 1] - wy, d = dx * dx + dy * dy;
        if (d < bd) { bd = d; best = i; }
      }
      const s = Math.min(canvas.clientWidth, canvas.clientHeight) / 2 * state.zoom * 0.95;
      state.picked = Math.sqrt(bd) * s < 12 ? best : -1; pick();
    }
    drag = null;
  });
  addEventListener("pointermove", (e) => {
    if (!drag) return;
    const s = Math.min(canvas.clientWidth, canvas.clientHeight) / 2 * state.zoom * 0.95;
    if (Math.abs(e.clientX - drag[0]) + Math.abs(e.clientY - drag[1]) > 3) moved = true;
    state.cx = drag[2] - (e.clientX - drag[0]) / s; state.cy = drag[3] + (e.clientY - drag[1]) / s;
  });
}

load().then(() => {
  $("loading").remove();
  setup(); controls();
  if (LIVE) liveControls(); else upload(0);
  requestAnimationFrame(loop);
}).catch((err) => { $("loading").textContent = "no se pudo cargar la grabación: " + err.message; console.error(err); });
