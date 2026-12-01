import { initGPU, GpuSim, Renderer, preparePipeline } from './gpu.js';
import { KERNELS } from './kernels.js';
import { makeScenario } from './scenarios.js';
import { CpuPool, integrate } from './cpu.js';
import { lookAt, perspective, orbitEye, rayToPlane } from './math.js';

const $ = id => document.getElementById(id);
const BACKENDS = [
  { id: 'tiled', gpu: true },
  { id: 'subgroup', gpu: true },
  { id: 'naive', gpu: true },
  { id: 'cpu-ds', label: 'Direct sum · worker threads', short: 'CPU direct', tag: 'O(N²) threads', blurb: 'Equal slices of bodies per Web Worker thread.',
    desc: 'Bodies are split into equal slices across Web Workers (OS threads). Each thread runs the O(N²) loop for its slice — the CPU analogue of a CUDA grid.' },
  { id: 'cpu-bh', label: 'Barnes–Hut · parallel octree', short: 'CPU Barnes–Hut', tag: 'O(N log N)', blurb: 'Replicated octree per thread, walked in parallel.',
    desc: 'Every thread builds a replicated octree (lock-free), then walks it for its own slice; distant clusters collapse to their centre of mass when width/d < θ.' },
];
for (const b of BACKENDS) if (b.gpu) Object.assign(b, KERNELS[b.id]);

const S = {
  scenario: 'spiral', n: 16384, backend: 'tiled', wg: 256, threads: Math.min(8, navigator.hardwareConcurrency || 4), theta: 0.6,
  dt: 0.004, eps: 0.08, sub: 1, color: 0, size: 0.06, exposure: 1.2, trail: 0.75, spin: true,
  running: true, stepOnce: false, hole: false, attractor: [0, 0, 0, 0],
  yaw: 0.6, pitch: 0.85, dist: 22,
};

let gpu, sim, renderer, pool, scen;
let cpuState = null, cpuBusy = false, gen = 0;
let benching = false, wantShot = false;
const stats = { fps: 0, stepMs: 0, ips: 0, src: '—', hist: new Float32Array(120), hi: 0, last: performance.now(), frames: 0, steps: 0, inter: 0 };
const isGpu = id => BACKENDS.find(b => b.id === id).gpu;

// ------------------------------------------------------------------------------- boot
(async function boot() {
  try { gpu = await initGPU(); }
  catch (e) { $('nogpu').classList.remove('hidden'); $('nogpu-reason').textContent = e.message; return; }
  $('chip-adapter').textContent = gpu.name;
  renderer = new Renderer(gpu, $('gpu'));
  pool = new CpuPool();
  $('threads').max = pool.max;
  S.threads = Math.min(S.threads, pool.max);

  // probe optional kernels so the UI only offers what this GPU can run
  for (const b of BACKENDS.filter(b => b.gpu)) {
    if (b.needs && !gpu.features.has(b.needs)) { b.off = `needs "${b.needs}"`; continue; }
    try { await preparePipeline(gpu.device, b.id, S.wg); } catch (e) { b.off = 'compile failed'; console.warn(b.id, e); }
  }
  buildUI();
  reseed();
  requestAnimationFrame(frame);
})();

function reseed() {
  gen++; cpuBusy = false;
  scen = makeScenario(S.scenario, S.n, (Math.random() * 1e9) | 0);
  sim?.destroy();
  sim = new GpuSim(gpu, S.n);
  sim.upload(scen.pos, scen.vel);
  cpuState = isGpu(S.backend) ? null : { pos: scen.pos.slice(), vel: scen.vel.slice() };
  S.dist = scen.dist; setRange('dt', scen.dt);
  renderer.acc = 0;
  updateChips();
}

async function setBackend(id) {
  const prev = S.backend;
  if (id === prev) return;
  if (isGpu(id)) { try { await preparePipeline(gpu.device, id, S.wg); } catch { toast('Kernel failed to compile on this GPU'); return; } }
  S.backend = id;
  if (!isGpu(id) && isGpu(prev)) { gen++; cpuState = await sim.readback(); }
  if (isGpu(id)) cpuState = null;
  cpuBusy = false;
  if (!isGpu(id) && S.n > 32768 && id === 'cpu-ds') toast(`CPU direct sum at N=${S.n.toLocaleString()} is O(N²) — expect slideshow mode`);
  stats.hist.fill(0);
  syncCards(); updateChips(); showKernel();
}

// ------------------------------------------------------------------------------- frame loop
function frame(now) {
  requestAnimationFrame(frame);
  if (benching) return;
  const c = $('gpu'), dpr = Math.min(devicePixelRatio || 1, 2);
  renderer.resize(Math.max(1, (c.clientWidth * dpr) | 0), Math.max(1, (c.clientHeight * dpr) | 0));

  if (S.spin && !drag) S.yaw += 0.0012;
  const eye = orbitEye(S.yaw, S.pitch, S.dist);
  const view = lookAt(eye, [0, 0, 0], [0, 0, 1]);
  const proj = perspective(0.9, renderer.w / renderer.h, 0.05, 500);
  camera = { eye, view };

  const enc = gpu.device.createCommandEncoder();
  let steps = 0;
  const doStep = S.running || S.stepOnce;
  if (doStep && isGpu(S.backend)) {
    steps = S.running ? S.sub : 1;
    sim.setParams({ dt: S.dt, eps: S.eps, attractor: S.attractor });
    sim.encode(enc, S.backend, S.wg, steps);
    stats.inter += S.n * S.n * steps;
  } else if (doStep && !cpuBusy && cpuState) {
    cpuStep();
  }
  S.stepOnce = false;

  renderer.setCamera(view, proj, {
    size: S.size * Math.cbrt(16384 / S.n) ** 0.6, mode: S.color, wg: S.wg, bright: 0.55 * Math.sqrt(16384 / Math.max(S.n, 2048)),
    massRef: scen.massRef, vRef: scen.vRef, trail: S.trail, exposure: S.exposure,
  });
  renderer.encode(enc, sim);
  const t0 = performance.now();
  gpu.device.queue.submit([enc.finish()]);
  if (steps) {
    sim.afterSubmit(steps);
    stats.steps += steps;
    if (!sim.qs && stats.frames % 15 === 0) {   // no timestamp-query: approximate with queue completion
      gpu.device.queue.onSubmittedWorkDone().then(() => { stats.approx = (performance.now() - t0) / steps; });
    }
  }
  if (wantShot) { wantShot = false; c.toBlob(b => download(b, `nbody-${S.scenario}-${S.n}.png`)); }

  stats.frames++;
  const el = now - stats.last;
  if (el > 400) {
    stats.fps = stats.frames * 1000 / el;
    if (isGpu(S.backend)) {
      stats.stepMs = sim.gpuMs ?? stats.approx ?? 0;
      stats.src = sim.gpuMs != null ? 'timing: GPU hardware timestamps (kernel only)' : 'timing: queue completion (approx., incl. render)';
      stats.ips = stats.stepMs > 0 ? S.n * S.n / (stats.stepMs / 1000) : 0;
    }
    stats.frames = 0; stats.last = now;
    paintMetrics();
  }
  drawArch(now / 1000);
}

function cpuStep() {
  cpuBusy = true;
  const my = gen, kind = S.backend === 'cpu-bh' ? 'bh' : 'ds';
  const t0 = performance.now();
  pool.compute(kind, cpuState.pos, S.n, { threads: S.threads, eps: S.eps, theta: S.theta }).then(({ acc, inter }) => {
    if (my !== gen || !cpuState) return;
    integrate(cpuState.pos, cpuState.vel, acc, S.n, { dt: S.dt, eps: S.eps, attractor: S.attractor });
    sim.upload(cpuState.pos, cpuState.vel);
    stats.stepMs = performance.now() - t0;
    stats.ips = inter / (stats.stepMs / 1000);
    stats.src = `timing: wall clock, ${Math.min(S.threads, pool.max)} worker thread(s)` + (kind === 'bh' ? `, ${(inter / S.n).toFixed(0)} interactions/body` : '');
    cpuBusy = false;
  });
}

// ------------------------------------------------------------------------------- telemetry
function fmt(x) {
  if (!isFinite(x) || x <= 0) return '0';
  const u = ['', 'K', 'M', 'G', 'T']; let k = 0;
  while (x >= 1000 && k < u.length - 1) { x /= 1000; k++; }
  return x.toFixed(x < 10 ? 2 : x < 100 ? 1 : 0) + u[k];
}
function paintMetrics() {
  $('m-fps').textContent = stats.fps.toFixed(0);
  $('m-step').textContent = stats.stepMs ? stats.stepMs.toFixed(stats.stepMs < 10 ? 2 : 1) : '–';
  $('m-ips').textContent = fmt(stats.ips);
  $('m-flops').textContent = (stats.ips * 20 / 1e9).toFixed(stats.ips * 20 / 1e9 < 10 ? 2 : 0);
  $('m-src').textContent = stats.src;
  stats.hist[stats.hi++ % stats.hist.length] = stats.stepMs;
  drawSpark();
}
function canvas2d(id) {
  const c = $(id), dpr = devicePixelRatio || 1, w = c.clientWidth * dpr, h = c.clientHeight * dpr;
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [g, c.clientWidth, c.clientHeight];
}
function drawSpark() {
  const [g, w, h] = canvas2d('spark');
  g.clearRect(0, 0, w, h);
  const H = stats.hist, L = H.length, max = Math.max(...H) * 1.2 || 1;
  const grad = g.createLinearGradient(0, 0, w, 0); grad.addColorStop(0, '#b388ff'); grad.addColorStop(1, '#6ee7ff');
  g.beginPath();
  for (let k = 0; k < L; k++) {
    const v = H[(stats.hi + k) % L], x = k / (L - 1) * w, y = h - 6 - v / max * (h - 16);
    k ? g.lineTo(x, y) : g.moveTo(x, y);
  }
  g.strokeStyle = grad; g.lineWidth = 1.5; g.stroke();
  g.lineTo(w, h); g.lineTo(0, h); g.closePath();
  g.fillStyle = 'rgba(110,231,255,0.07)'; g.fill();
  g.fillStyle = '#8a94b8'; g.font = '10px ui-monospace, monospace';
  g.fillText(`step time · peak ${(max / 1.2).toFixed(2)} ms`, 6, 12);
}

// PCG hash identical to the WGSL one so the diagram colours match "workgroup ID" colour mode.
function hash(x) {
  let h = (Math.imul(x >>> 0, 747796405) + 2891336453) >>> 0;
  h = Math.imul(((h >>> ((h >>> 28) + 4)) ^ h) >>> 0, 277803737) >>> 0;
  return (((h >>> 22) ^ h) >>> 0) / 4294967295;
}
const hueCss = (h, l = 60) => `hsl(${h * 360},85%,${l}%)`;

function drawArch(t) {
  const [g, w, h] = canvas2d('arch');
  g.clearRect(0, 0, w, h);
  g.font = '10px ui-monospace, monospace'; g.textBaseline = 'middle';
  const b = S.backend, n = S.n;
  const txt = (s, x, y, c = '#8a94b8', a = 'left') => { g.fillStyle = c; g.textAlign = a; g.fillText(s, x, y); };
  const box = (x, y, bw, bh, fill, stroke) => { g.fillStyle = fill; g.fillRect(x, y, bw, bh); if (stroke) { g.strokeStyle = stroke; g.strokeRect(x + .5, y + .5, bw - 1, bh - 1); } };

  if (!isGpu(b)) {
    const T = Math.min(S.threads, pool.max), sl = pool.lastSlices;
    txt(`HOST RAM · ${n.toLocaleString()} bodies · ${T} threads`, 8, 12);
    const rowH = Math.min(16, (h - 50) / T);
    const maxMs = Math.max(...sl.map(s => s.ms), 1);
    for (let k = 0; k < T; k++) {
      const y = 26 + k * (rowH + 3);
      txt(`T${k}`, 8, y + rowH / 2);
      box(30, y, w - 40, rowH, 'rgba(255,255,255,.04)');
      const s = sl[k], frac = s ? s.ms / maxMs : 0;
      const busyAnim = cpuBusy ? (t * 1.7 + k * 0.13) % 1 : 1;
      box(30, y, (w - 40) * frac * (cpuBusy ? busyAnim : 1), rowH, hueCss(0.08 + k * 0.03, 55));
      if (s) txt(`${s.n} bodies · ${s.ms.toFixed(1)} ms`, 36, y + rowH / 2, '#0a0d18');
    }
    txt(b === 'cpu-bh' ? 'uneven bars = load imbalance (dense core)' : 'static 1-D slicing · O(N²/T) per thread', 8, h - 10);
    return;
  }

  const wg = S.wg, G = Math.ceil(n / wg), T = G;
  const sgs = 32;
  // VRAM strip with tiles
  txt(`VRAM · ${(n * 32 / 1048576).toFixed(1)} MiB (pos×2 + vel)`, 8, 10);
  const tiles = b === 'naive' ? 1 : Math.min(T, 64), tw = (w - 16) / tiles;
  const cur = Math.floor(t * 6) % tiles;
  for (let k = 0; k < tiles; k++) box(8 + k * tw, 18, Math.max(1, tw - 1), 12, k === cur && b !== 'naive' ? '#6ee7ff' : 'rgba(110,160,255,.18)');

  // workgroups (thread blocks)
  const shown = Math.min(G, 48), cols = 24, bw = (w - 16) / cols, bh = 14;
  txt(`GRID · ${G.toLocaleString()} workgroups × ${wg} threads`, 8, 42);
  for (let k = 0; k < shown; k++) {
    const x = 8 + (k % cols) * bw, y = 50 + Math.floor(k / cols) * (bh + 3);
    const live = (Math.floor(t * 2) + k) % 6 < 3;
    box(x, y, bw - 2, bh, hueCss(hash(k), live ? 58 : 30));
    if (b !== 'naive' && live && k % 5 === 0) {
      g.strokeStyle = 'rgba(110,231,255,.25)'; g.beginPath(); g.moveTo(8 + cur * tw + tw / 2, 30); g.lineTo(x + bw / 2, y); g.stroke();
    }
  }
  if (G > shown) txt(`+${G - shown}`, w - 8, 42, '#8a94b8', 'right');

  // zoom into one workgroup
  const y0 = 92;
  if (b === 'tiled') {
    const phase = (t * 0.8) % 1, load = Math.min(1, phase / 0.3), sweep = Math.max(0, (phase - 0.35) / 0.6);
    txt(`WORKGROUP 0 · shared tile[${wg}] · ${(wg * 16 / 1024).toFixed(1)} KiB`, 8, y0);
    const cells = Math.min(wg, 64), cw = (w - 16) / cells;
    for (let k = 0; k < cells; k++) box(8 + k * cw, y0 + 8, Math.max(1, cw - 1), 16, k / cells < load ? hueCss(0.52, 55) : 'rgba(255,255,255,.05)');
    if (sweep > 0) { const x = 8 + Math.min(1, sweep) * (w - 16); box(x - 1, y0 + 4, 2, 24, '#ffb86b'); }
    const stage = phase < 0.3 ? 'coalesced load' : phase < 0.35 ? 'barrier' : phase < 0.95 ? `${wg} interactions from on-chip` : 'barrier';
    txt(`tile ${cur + 1}/${T} → ${stage}`, 8, y0 + 38, '#dfe6ff');
  } else if (b === 'subgroup') {
    const k = Math.floor(t * 8) % sgs, lw = (w - 16) / sgs;
    txt(`SUBGROUP · ${sgs} lanes · registers, no barriers`, 8, y0);
    for (let l = 0; l < sgs; l++) {
      const x = 8 + l * lw + lw / 2;
      g.fillStyle = l === k ? '#ffb86b' : hueCss(hash(l + 17), 55); g.beginPath(); g.arc(x, y0 + 30, Math.min(4, lw / 2.5), 0, 7); g.fill();
      if (l !== k) { g.strokeStyle = 'rgba(255,184,107,.18)'; g.beginPath(); g.moveTo(8 + k * lw + lw / 2, y0 + 30); g.quadraticCurveTo((8 + k * lw + x) / 2 + lw / 2, y0 + 8, x, y0 + 30); g.stroke(); }
    }
    txt(`subgroupShuffle(body, ${k}) → broadcast lane ${k}`, 8, y0 + 46, '#dfe6ff');
  } else {
    txt(`THREAD i · ${n.toLocaleString()} VRAM loads per step`, 8, y0);
    for (let k = 0; k < 40; k++) {
      const x = 8 + ((k * 37 + Math.floor(t * 20)) % 100) / 100 * (w - 16);
      g.strokeStyle = `rgba(255,120,120,${0.1 + 0.2 * Math.random()})`; g.beginPath(); g.moveTo(w / 2, y0 + 40); g.lineTo(x, y0 + 10); g.stroke();
    }
    box(w / 2 - 4, y0 + 36, 8, 8, '#ff7a7a');
  }

  // memory-traffic comparison
  const loads = { naive: n * n, tiled: n * n / wg, subgroup: n * n / sgs }[b];
  const ai = (20 * n * n) / (loads * 16);
  txt(`VRAM loads/step ${fmt(loads)} · ${ai.toFixed(1)} FLOP/byte`, 8, h - 10, '#6ee7ff');
}

// ------------------------------------------------------------------------------- UI
function setRange(id, v) { const el = $(id); el.value = v; el.dispatchEvent(new Event('input')); }
function bindRange(id, out, fn, show = v => v) {
  const el = $(id);
  const upd = () => { const v = +el.value; fn(v); if (out) $(out).textContent = show(v); };
  el.addEventListener('input', upd); upd();
}
function nFromSlider(v) { return Math.max(1024, Math.round(2 ** v / 256) * 256); }

function buildUI() {
  const cards = $('backends');
  for (const b of BACKENDS) {
    const el = document.createElement('button');
    el.className = 'card' + (b.gpu ? '' : ' cpu'); el.dataset.id = b.id;
    el.innerHTML = `<b>${b.gpu ? 'GPU' : 'CPU'} · ${b.label}</b><span class="tag"></span><small></small>`;
    el.querySelector('.tag').textContent = b.tag;
    el.querySelector('small').textContent = b.off ? 'unavailable: ' + b.off : b.blurb;
    if (b.off) el.setAttribute('disabled', '');
    el.onclick = () => setBackend(b.id);
    cards.appendChild(el);
  }
  syncCards(); showKernel();

  $('scenario').onchange = e => { S.scenario = e.target.value; reseed(); };
  $('n').value = Math.log2(S.n);
  bindRange('n', 'o-n', v => { const n = nFromSlider(v); if (n !== S.n && sim) { S.n = n; reseed(); } else S.n = n; }, v => nFromSlider(v).toLocaleString());
  $('reset').onclick = $('btn-reset').onclick = reseed;
  $('wg').onchange = async e => {
    const wg = +e.target.value;
    try { if (isGpu(S.backend)) await preparePipeline(gpu.device, S.backend, wg); S.wg = wg; toast(`Workgroup size → ${wg} threads`); }
    catch { e.target.value = S.wg; toast('Workgroup size not supported'); }
    showKernel();
  };
  $('threads').value = S.threads;
  bindRange('threads', 'o-threads', v => S.threads = v);
  bindRange('theta', 'o-theta', v => S.theta = v, v => v.toFixed(2));
  bindRange('dt', 'o-dt', v => S.dt = v, v => v.toFixed(4));
  bindRange('eps', 'o-eps', v => S.eps = v, v => v.toFixed(2));
  bindRange('sub', 'o-sub', v => S.sub = v);
  $('color').onchange = e => { S.color = +e.target.value; };
  bindRange('size', 'o-size', v => S.size = v, v => v.toFixed(3));
  bindRange('exposure', 'o-exp', v => S.exposure = v, v => v.toFixed(1));
  bindRange('trail', 'o-trail', v => S.trail = v, v => v ? (v * 100).toFixed(0) + '%' : 'off');
  $('spin').onchange = e => S.spin = e.target.checked;

  $('play').onclick = togglePlay;
  $('step').onclick = () => { S.running = false; S.stepOnce = true; syncPlay(); };
  $('hole').onclick = () => { S.hole = !S.hole; $('hole').classList.toggle('on', S.hole); toast(S.hole ? 'Gravity well: drag on the scene' : 'Gravity well off'); };
  $('shot').onclick = () => { wantShot = true; toast('Captured frame'); };
  $('ui').onclick = () => document.body.classList.toggle('noui');
  $('bench').onclick = openBench;
  $('bench-close').onclick = () => $('modal').classList.add('hidden');
  addEventListener('keydown', e => {
    if (e.target.tagName === 'SELECT') return;
    const k = e.key.toLowerCase();
    if (k === ' ') { e.preventDefault(); togglePlay(); }
    else if (k === 's') $('step').click(); else if (k === 'r') reseed();
    else if (k === 'h') $('ui').click(); else if (k === 'p') $('shot').click(); else if (k === 'b') $('hole').click();
    else if (k >= '1' && k <= '5') { const b = BACKENDS[+k - 1]; if (!b.off) setBackend(b.id); }
  });
  setupPointer();
}
function togglePlay() { S.running = !S.running; syncPlay(); }
function syncPlay() { $('play').textContent = S.running ? '❚❚' : '▶'; }
function syncCards() {
  document.querySelectorAll('.card').forEach(c => c.classList.toggle('on', c.dataset.id === S.backend));
  document.body.classList.toggle('cpu', !isGpu(S.backend));
  document.body.classList.toggle('bh', S.backend === 'cpu-bh');
}
function updateChips() {
  const b = BACKENDS.find(b => b.id === S.backend);
  $('chip-backend').textContent = (b.gpu ? 'GPU · ' : 'CPU · ') + b.short;
  $('chip-n').textContent = `N = ${S.n.toLocaleString()} · ${fmt(S.n * S.n)} pairs`;
}
function showKernel() {
  const b = BACKENDS.find(b => b.id === S.backend);
  $('k-name').textContent = b.gpu ? `${b.id}.wgsl · WG=${S.wg}` : 'cpuWorker.js';
  $('k-src').innerHTML = b.gpu ? highlight(b.code) : '<span class="cm">// CPU path runs in js/cpuWorker.js (Web Workers).\n// See the source for the slice decomposition and octree.</span>';
  $('arch-text').innerHTML = b.desc;
}
function highlight(src) {
  const esc = src.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  return esc.replace(/(\/\/.*$)|(@\w+)|\b(fn|let|var|for|if|return|struct|override|enable|switch|case|default|select|workgroupBarrier|subgroupShuffle|inverseSqrt)\b|\b(vec[234][fu]|f32|u32|array|uniform|storage|read_write|read|workgroup)\b|\b(\d+\.?\d*u?)\b/gm,
    (m, cm, at, kw, ty, nu) => cm ? `<span class="cm">${cm}</span>` : at ? `<span class="at">${at}</span>` : kw ? `<span class="kw">${kw}</span>` : ty ? `<span class="ty">${ty}</span>` : `<span class="nu">${nu}</span>`);
}
let toastT;
function toast(msg) { const t = $('toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove('show'), 1800); }
function download(blob, name) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); }

// ------------------------------------------------------------------------------- pointer
let drag = null, camera = null;
function setupPointer() {
  const c = $('gpu');
  const well = document.createElement('div');
  well.style.cssText = 'position:fixed;width:46px;height:46px;margin:-23px 0 0 -23px;border-radius:50%;pointer-events:none;border:1px solid #ffb86b;box-shadow:0 0 30px #ffb86b,inset 0 0 18px #ffb86b;display:none;z-index:3';
  document.body.appendChild(well);
  const setWell = e => {
    const r = c.getBoundingClientRect();
    const nx = (e.clientX - r.left) / r.width * 2 - 1, ny = 1 - (e.clientY - r.top) / r.height * 2;
    const p = rayToPlane(camera.eye, camera.view, nx, ny, 0.9, r.width / r.height);
    if (p) { S.attractor = [p[0], p[1], p[2], 2.5]; well.style.display = 'block'; well.style.left = e.clientX + 'px'; well.style.top = e.clientY + 'px'; }
  };
  c.addEventListener('pointerdown', e => {
    c.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, well: e.shiftKey || S.hole };
    if (drag.well) setWell(e);
  });
  c.addEventListener('pointermove', e => {
    if (!drag) return;
    if (drag.well) return setWell(e);
    S.yaw -= (e.clientX - drag.x) * 0.005;
    S.pitch = Math.min(3.1, Math.max(0.05, S.pitch - (e.clientY - drag.y) * 0.005));
    drag.x = e.clientX; drag.y = e.clientY;
  });
  const up = () => { drag = null; S.attractor = [0, 0, 0, 0]; well.style.display = 'none'; };
  c.addEventListener('pointerup', up); c.addEventListener('pointercancel', up);
  c.addEventListener('wheel', e => { e.preventDefault(); S.dist = Math.min(200, Math.max(2, S.dist * Math.exp(e.deltaY * 0.001))); }, { passive: false });
}

// ------------------------------------------------------------------------------- benchmark
const BENCH = [
  { id: 'tiled', name: 'GPU tiled', color: '#6ee7ff' },
  { id: 'subgroup', name: 'GPU subgroup', color: '#b388ff' },
  { id: 'naive', name: 'GPU naive', color: '#7aa2ff' },
  { id: 'cpu-ds-1', name: 'CPU 1 thread', color: '#ff7a7a' },
  { id: 'cpu-ds', name: 'CPU all threads', color: '#ffb86b' },
  { id: 'cpu-bh', name: 'CPU Barnes–Hut', color: '#c3e88d' },
];
const SIZES = [1024, 2048, 4096, 8192, 16384, 32768, 65536];
let benchRes = null;
function openBench() {
  $('modal').classList.remove('hidden');
  const cfg = $('bench-cfg');
  if (!cfg.childElementCount) {
    for (const b of BENCH) {
      const off = BACKENDS.find(x => b.id.startsWith(x.id))?.off;
      cfg.insertAdjacentHTML('beforeend', `<label class="check"><input type="checkbox" data-b="${b.id}" ${off ? 'disabled' : 'checked'}><span style="color:${b.color}">■</span> ${b.name}</label>`);
    }
    $('bench-run').onclick = runBench;
  }
  drawBench();
}
async function benchOne(id, n) {
  const sc = makeScenario('spiral', n, 42);
  if (id.startsWith('cpu')) {
    const kind = id === 'cpu-bh' ? 'bh' : 'ds', threads = id === 'cpu-ds-1' ? 1 : pool.max;
    const o = { threads, eps: 0.08, theta: 0.6 };
    await pool.compute(kind, sc.pos, n, o);                      // warm-up (JIT)
    const t0 = performance.now(); await pool.compute(kind, sc.pos, n, o);
    return performance.now() - t0;
  }
  await preparePipeline(gpu.device, id, S.wg);
  const s = new GpuSim(gpu, n); s.upload(sc.pos, sc.vel); s.setParams({ dt: 0.001, eps: 0.08 });
  const run = async k => { const e = gpu.device.createCommandEncoder(); s.encode(e, id, S.wg, k, false); const t0 = performance.now(); gpu.device.queue.submit([e.finish()]); await gpu.device.queue.onSubmittedWorkDone(); return (performance.now() - t0) / k; };
  const probe = await run(1);
  const k = Math.max(2, Math.min(40, Math.round(300 / Math.max(probe, 0.1))));
  const ms = await run(k);
  s.destroy();
  return ms;
}
async function runBench() {
  const sel = [...document.querySelectorAll('#bench-cfg input:checked')].map(i => i.dataset.b);
  benching = true; $('bench-run').disabled = true;
  benchRes = Object.fromEntries(sel.map(id => [id, []]));
  try {
    for (const id of sel) {
      for (const n of SIZES) {
        const prev = benchRes[id].at(-1);
        if (prev && prev.ms > 1500) break;
        $('bench-run').textContent = `Running ${BENCH.find(b => b.id === id).name} · N=${n.toLocaleString()}…`;
        benchRes[id].push({ n, ms: await benchOne(id, n) });
        drawBench();
      }
    }
  } catch (e) { toast('Benchmark error: ' + e.message); console.error(e); }
  benching = false; $('bench-run').disabled = false; $('bench-run').textContent = 'Run benchmark';
  drawBench();
}
function drawBench() {
  const [g, w, h] = canvas2d('bench-chart');
  g.clearRect(0, 0, w, h);
  const L = 52, R = 16, T = 14, B = 30;
  const all = benchRes ? Object.values(benchRes).flat() : [];
  const lo = Math.log10(Math.max(1e-3, Math.min(...all.map(r => r.ms), 0.1))), hi = Math.log10(Math.max(...all.map(r => r.ms), 10));
  const X = n => L + (Math.log2(n) - 10) / 6 * (w - L - R), Y = ms => T + (1 - (Math.log10(ms) - lo) / (hi - lo || 1)) * (h - T - B);
  g.font = '10px ui-monospace, monospace'; g.fillStyle = '#8a94b8'; g.strokeStyle = 'rgba(120,160,255,.12)';
  for (const n of SIZES) { g.beginPath(); g.moveTo(X(n), T); g.lineTo(X(n), h - B); g.stroke(); g.textAlign = 'center'; g.fillText(n >= 1024 ? n / 1024 + 'K' : n, X(n), h - 12); }
  for (let e = Math.ceil(lo); e <= hi; e++) { g.beginPath(); g.moveTo(L, Y(10 ** e)); g.lineTo(w - R, Y(10 ** e)); g.stroke(); g.textAlign = 'right'; g.fillText(10 ** e >= 1 ? 10 ** e + ' ms' : (10 ** e) + ' ms', L - 6, Y(10 ** e)); }
  g.textAlign = 'left'; g.fillText('N bodies →  (log–log: slope 2 = O(N²))', L + 4, T + 4);
  if (!benchRes) return;
  for (const [id, rs] of Object.entries(benchRes)) {
    const b = BENCH.find(b => b.id === id);
    g.strokeStyle = g.fillStyle = b.color; g.lineWidth = 2; g.beginPath();
    rs.forEach((r, k) => k ? g.lineTo(X(r.n), Y(r.ms)) : g.moveTo(X(r.n), Y(r.ms))); g.stroke();
    rs.forEach(r => { g.beginPath(); g.arc(X(r.n), Y(r.ms), 3, 0, 7); g.fill(); });
  }
  // table
  const ids = Object.keys(benchRes);
  let html = '<table><tr><th>N</th>' + ids.map(id => `<th>${BENCH.find(b => b.id === id).name}</th>`).join('') + '<th>best GPU vs 1 CPU thread</th></tr>';
  for (const n of SIZES) {
    const row = ids.map(id => benchRes[id].find(r => r.n === n)?.ms);
    if (row.every(v => v == null)) continue;
    const best = Math.min(...row.filter(v => v != null));
    const gpuBest = Math.min(...ids.filter(id => !id.startsWith('cpu')).map(id => benchRes[id].find(r => r.n === n)?.ms ?? Infinity));
    const cpu1 = benchRes['cpu-ds-1']?.find(r => r.n === n)?.ms;
    html += `<tr><td>${n.toLocaleString()}</td>` + row.map(v => v == null ? '<td>–</td>' : `<td class="${v === best ? 'best' : ''}">${v.toFixed(2)} ms</td>`).join('') +
      `<td>${cpu1 && isFinite(gpuBest) ? (cpu1 / gpuBest).toFixed(0) + '×' : '–'}</td></tr>`;
  }
  $('bench-table').innerHTML = html + '</table>';
}
