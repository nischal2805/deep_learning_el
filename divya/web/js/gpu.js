import { KERNELS, PARTICLE_WGSL, POST_WGSL, TREE_WGSL } from './kernels.js';
import { prepareBH, BarnesHutGPU } from './bh.js';

export async function initGPU() {
  if (!navigator.gpu) throw new Error('navigator.gpu is missing (needs a secure context: http://localhost or https).');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No WebGPU adapter found.');
  const want = ['timestamp-query', 'subgroups'].filter(f => adapter.features.has(f));
  const device = await adapter.requestDevice({
    requiredFeatures: want,
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      maxComputeWorkgroupSizeX: Math.min(256, adapter.limits.maxComputeWorkgroupSizeX),
      maxComputeInvocationsPerWorkgroup: Math.min(256, adapter.limits.maxComputeInvocationsPerWorkgroup),
    },
  });
  device.lost.then(i => console.error('GPU device lost:', i.message));
  let info = adapter.info || {};
  const name = [info.vendor, info.architecture, info.description].filter(Boolean).join(' · ') || 'WebGPU adapter';
  return { adapter, device, name, features: new Set(want) };
}

// ------------------------------------------------------------------------------------------
// Compute: one GpuSim owns a set of body buffers. Pipelines are cached per (kernel, WG).
// ------------------------------------------------------------------------------------------
const pipeCache = new Map();
// Async compile surfaces WGSL/validation errors as a rejected promise (used to probe kernels).
export async function preparePipeline(device, kernel, wg) {
  if (kernel === 'bh') { const p = await prepareBH(device); pipeCache.set('bh', p); return p; }
  const key = kernel + ':' + wg;
  if (pipeCache.has(key)) return pipeCache.get(key);
  const module = device.createShaderModule({ code: KERNELS[kernel].code, label: key });
  const p = await device.createComputePipelineAsync({
    layout: 'auto', label: key, compute: { module, entryPoint: 'main', constants: { WG: wg } },
  });
  pipeCache.set(key, p);
  return p;
}
function getPipeline(device, kernel, wg) {
  const key = kernel + ':' + wg;
  if (!pipeCache.has(key)) {
    const module = device.createShaderModule({ code: KERNELS[kernel].code, label: key });
    pipeCache.set(key, device.createComputePipeline({
      layout: 'auto', label: key,
      compute: { module, entryPoint: 'main', constants: { WG: wg } },
    }));
  }
  return pipeCache.get(key);
}

export class GpuSim {
  constructor(gpu, n) {
    this.gpu = gpu; this.device = gpu.device; this.n = n;
    const d = this.device, S = GPUBufferUsage;
    const bytes = n * 16;
    this.pos = [0, 1].map(k => d.createBuffer({ size: bytes, usage: S.STORAGE | S.COPY_DST | S.COPY_SRC, label: 'pos' + k }));
    this.vel = d.createBuffer({ size: bytes, usage: S.STORAGE | S.COPY_DST | S.COPY_SRC, label: 'vel' });
    // acc.w = index of the thread that processed the body (identity until Morton sorting reorders work)
    this.acc = d.createBuffer({ size: bytes, usage: S.STORAGE | S.COPY_DST | S.COPY_SRC, label: 'acc' });
    const lane = new Float32Array(n * 4); for (let i = 0; i < n; i++) lane[i * 4 + 3] = i;
    d.queue.writeBuffer(this.acc, 0, lane);
    this.params = d.createBuffer({ size: 48, usage: S.UNIFORM | S.COPY_DST });
    this.cur = 0;
    this.bindCache = new Map();
    if (gpu.features.has('timestamp-query')) {
      this.qs = d.createQuerySet({ type: 'timestamp', count: 2 });
      this.qResolve = d.createBuffer({ size: 16, usage: S.QUERY_RESOLVE | S.COPY_SRC });
      this.qRead = d.createBuffer({ size: 16, usage: S.MAP_READ | S.COPY_DST });
      this.qBusy = false;
    }
    this.gpuMs = null;
  }
  upload(pos, vel) {
    this.device.queue.writeBuffer(this.pos[this.cur], 0, pos);
    if (vel) this.device.queue.writeBuffer(this.vel, 0, vel);
  }
  setParams({ dt, eps, G = 1, attractor = [0, 0, 0, 0], damping = 1, theta = 0.6, mac = 0 }) {
    const b = new ArrayBuffer(48), u = new Uint32Array(b), f = new Float32Array(b);
    u[0] = this.n; f[1] = dt; f[2] = eps * eps; f[3] = G;
    f.set(attractor, 4); f[8] = damping; f[9] = theta;
    u[10] = Math.max(512, 2 ** Math.ceil(Math.log2(this.n))); u[11] = mac;
    this.device.queue.writeBuffer(this.params, 0, b);
  }
  bindGroup(pipeline, key, src) {
    const k = key + ':' + src;
    if (!this.bindCache.has(k)) {
      this.bindCache.set(k, this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.params } },
          { binding: 1, resource: { buffer: this.pos[src] } },
          { binding: 2, resource: { buffer: this.pos[1 - src] } },
          { binding: 3, resource: { buffer: this.vel } },
          { binding: 4, resource: { buffer: this.acc } },
        ],
      }));
    }
    return this.bindCache.get(k);
  }
  // Encode `steps` dispatches. Each one reads pos[cur] and writes pos[1-cur] (ping-pong).
  encode(encoder, kernel, wg, steps, timed = true) {
    if (kernel === 'bh') {
      this.bh ??= new BarnesHutGPU(this, pipeCache.get('bh'));
      for (let s = 0; s < steps; s++) { this.bh.encode(encoder, this.cur, timed && s === 0); this.cur = 1 - this.cur; }
      this.lastKernel = 'bh';
      return;
    }
    this.lastKernel = kernel;
    const pipe = getPipeline(this.device, kernel, wg);
    const groups = Math.ceil(this.n / wg);
    const useTs = timed && this.qs && !this.qBusy;
    for (let s = 0; s < steps; s++) {
      const desc = {};
      if (useTs && (s === 0 || s === steps - 1)) {
        desc.timestampWrites = { querySet: this.qs };
        if (s === 0) desc.timestampWrites.beginningOfPassWriteIndex = 0;
        if (s === steps - 1) desc.timestampWrites.endOfPassWriteIndex = 1;
      }
      const pass = encoder.beginComputePass(desc);
      pass.setPipeline(pipe);
      pass.setBindGroup(0, this.bindGroup(pipe, kernel + wg, this.cur));
      pass.dispatchWorkgroups(groups);
      pass.end();
      this.cur = 1 - this.cur;
    }
    if (useTs) {
      encoder.resolveQuerySet(this.qs, 0, 2, this.qResolve, 0);
      encoder.copyBufferToBuffer(this.qResolve, 0, this.qRead, 0, 16);
      this.qPending = true;
    }
  }
  afterSubmit(steps) {
    if (this.lastKernel === 'bh') {
      this.bh.afterSubmit();
      if (this.bh.phaseMs) this.gpuMs = this.bh.phaseMs.reduce((a, b) => a + b, 0);
      return;
    }
    if (!this.qPending) return;
    this.qPending = false; this.qBusy = true;
    this.qRead.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigInt64Array(this.qRead.getMappedRange());
      const ms = Number(t[1] - t[0]) / 1e6 / steps;
      this.qRead.unmap();
      if (ms > 0 && ms < 1e5) this.gpuMs = ms;
      this.qBusy = false;
    }).catch(() => { this.qBusy = false; });
  }
  async readAcc() {
    const d = this.device, bytes = this.n * 16;
    const a = d.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.acc, 0, a, 0, bytes);
    d.queue.submit([enc.finish()]);
    await a.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(a.getMappedRange().slice(0));
    a.destroy();
    return out;
  }
  async readback() {
    const d = this.device, bytes = this.n * 16;
    const a = d.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const b = d.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.pos[this.cur], 0, a, 0, bytes);
    enc.copyBufferToBuffer(this.vel, 0, b, 0, bytes);
    d.queue.submit([enc.finish()]);
    await Promise.all([a.mapAsync(GPUMapMode.READ), b.mapAsync(GPUMapMode.READ)]);
    const pos = new Float32Array(a.getMappedRange().slice(0));
    const vel = new Float32Array(b.getMappedRange().slice(0));
    a.destroy(); b.destroy();
    return { pos, vel };
  }
  destroy() { this.pos.forEach(b => b.destroy()); this.vel.destroy(); this.acc.destroy(); this.params.destroy(); this.qs?.destroy(); this.bh?.destroy(); }
}

// ------------------------------------------------------------------------------------------
// Renderer: additive HDR splats -> persistent trail buffer -> glow + tone-map composite.
// ------------------------------------------------------------------------------------------
const HDR = 'rgba16float';
export class Renderer {
  constructor(gpu, canvas) {
    const d = this.device = gpu.device;
    this.canvas = canvas;
    this.ctx = canvas.getContext('webgpu');
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device: d, format: this.format, alphaMode: 'opaque' });

    const pm = d.createShaderModule({ code: PARTICLE_WGSL, label: 'particles' });
    const fm = d.createShaderModule({ code: POST_WGSL, label: 'post' });
    const add = { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } };
    this.pParticles = d.createRenderPipeline({
      layout: 'auto', vertex: { module: pm, entryPoint: 'vs' },
      fragment: { module: pm, entryPoint: 'fs', targets: [{ format: HDR, blend: add }] },
      primitive: { topology: 'triangle-list' },
    });
    this.pFade = d.createRenderPipeline({
      layout: 'auto', vertex: { module: fm, entryPoint: 'fsTri' },
      fragment: { module: fm, entryPoint: 'fade', targets: [{ format: HDR }] },
    });
    this.pComposite = d.createRenderPipeline({
      layout: 'auto', vertex: { module: fm, entryPoint: 'fsTri' },
      fragment: { module: fm, entryPoint: 'composite', targets: [{ format: this.format }] },
    });
    const tm = d.createShaderModule({ code: TREE_WGSL, label: 'tree' });
    this.pTree = d.createRenderPipeline({
      layout: 'auto', vertex: { module: tm, entryPoint: 'vs' },
      fragment: { module: tm, entryPoint: 'fs', targets: [{ format: HDR, blend: add }] },
      primitive: { topology: 'line-list' },
    });
    this.cam = d.createBuffer({ size: 176, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.post = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sampler = d.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.acc = 0;
  }
  resize(w, h) {
    if (this.w === w && this.h === h) return;
    this.w = w; this.h = h;
    this.canvas.width = w; this.canvas.height = h;
    this.tex?.forEach(t => t.destroy());
    this.tex = [0, 1].map(() => this.device.createTexture({
      size: [w, h], format: HDR, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    }));
    this.views = this.tex.map(t => t.createView());
    const bg = (pipe, v) => this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: v }, { binding: 1, resource: this.sampler }, { binding: 2, resource: { buffer: this.post } }],
    });
    this.fadeBG = this.views.map(v => bg(this.pFade, v));
    this.compBG = this.views.map(v => bg(this.pComposite, v));
  }
  particleBG(sim) {
    if (this.bgSim !== sim) {
      this.bgSim = sim;
      this.pBG = sim.pos.map(p => this.device.createBindGroup({
        layout: this.pParticles.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.cam } }, { binding: 1, resource: { buffer: p } },
          { binding: 2, resource: { buffer: sim.vel } }, { binding: 3, resource: { buffer: sim.acc } }],
      }));
      this.tBG = null;
    }
    return this.pBG[sim.cur];
  }
  setCamera(view, proj, o) {
    const b = new ArrayBuffer(176), f = new Float32Array(b), u = new Uint32Array(b);
    f.set(view, 0); f.set(proj, 16);
    f[32] = this.w; f[33] = this.h; f[34] = o.size; u[35] = o.mode; u[36] = o.wg; f[37] = o.bright; f[38] = o.massRef; f[39] = o.vRef;
    f[40] = o.n; f[41] = o.treeMin ?? 0.5; f[42] = o.treeGain ?? 1;
    this.device.queue.writeBuffer(this.cam, 0, b);
    this.device.queue.writeBuffer(this.post, 0, new Float32Array([o.trail, o.exposure, 1 / this.w, 1 / this.h]));
  }
  encode(encoder, sim, tree = false) {
    const src = this.acc, dst = 1 - this.acc;
    const p = encoder.beginRenderPass({ colorAttachments: [{ view: this.views[dst], loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
    p.setPipeline(this.pFade); p.setBindGroup(0, this.fadeBG[src]); p.draw(3);
    if (tree && sim.bh) {
      if (!this.tBG || this.tNodes !== sim.bh.nodes) {
        this.tNodes = sim.bh.nodes;
        this.tBG = this.device.createBindGroup({ layout: this.pTree.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: this.cam } }, { binding: 1, resource: { buffer: sim.bh.nodes } }] });
      }
      p.setPipeline(this.pTree); p.setBindGroup(0, this.tBG); p.draw(24, sim.n - 1);
    }
    p.setPipeline(this.pParticles); p.setBindGroup(0, this.particleBG(sim)); p.draw(6, sim.n);
    p.end();
    const c = encoder.beginRenderPass({ colorAttachments: [{ view: this.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
    c.setPipeline(this.pComposite); c.setBindGroup(0, this.compBG[dst]); c.draw(3);
    c.end();
    this.acc = dst;
  }
}
