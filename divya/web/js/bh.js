// Fully-GPU Barnes–Hut in WebGPU.
//
// The original CUDA version builds its quadtree top-down with dynamic parallelism (kernels that
// launch kernels), which WebGPU does not have. Instead this follows the linear-BVH line of work:
//
//   1. bounds     parallel min/max reduction (workgroup tree + one atomic per workgroup)
//   2. morton     30-bit Morton (Z-order) key per body
//   3. sort       bitonic sort of (key, index) — workgroup-memory stages + global merge stages
//   4. build      Karras (2012) binary radix tree: every internal node is built *independently*,
//                 in parallel, from the sorted keys alone — O(n) work, no recursion, no locks
//   5. aggregate  bottom-up mass / centre-of-mass / bounding box, level-synchronous: a node is
//                 reduced in pass p only if both children finished in an earlier pass, so every
//                 read is of data written by a previous dispatch — race-free under WGSL's memory model
//   6. force      stack traversal, one thread per body *in Morton order*, so neighbouring threads
//                 walk nearly the same tree path (coherent memory + little divergence),
//                 with Barnes' (1994) offset opening criterion  d > l/θ + δ.
import { COMMON } from './kernels.js';

export const BH_WGSL = COMMON + /* wgsl */ `
struct Node { com : vec4f, lo : vec4f, hi : vec4f };   // lo.w / hi.w = bitcast child indices
@group(0) @binding(5)  var<storage, read_write> keys  : array<u32>;
@group(0) @binding(6)  var<storage, read_write> vals  : array<u32>;
@group(0) @binding(7)  var<storage, read_write> nodes : array<Node>;
@group(0) @binding(8)  var<storage, read_write> ready : array<atomic<u32>>;
@group(0) @binding(9)  var<storage, read_write> bbox  : array<atomic<u32>, 8>;
@group(0) @binding(10) var<storage, read_write> stats : array<atomic<u32>, 4>;
@group(1) @binding(0)  var<uniform> pass_ : vec4u;     // per-dispatch constants

const BWG  = 256u;
const NONE = 0xffffffffu;

// float <-> order-preserving uint, so atomicMin/atomicMax work on floats
fn f2u(f : f32) -> u32 { let u = bitcast<u32>(f); return select(u | 0x80000000u, ~u, (u & 0x80000000u) != 0u); }
fn u2f(u : u32) -> f32 { return bitcast<f32>(select(~u, u & 0x7fffffffu, (u & 0x80000000u) != 0u)); }

// ---------------------------------------------------------------- 1. bounds
@compute @workgroup_size(1)
fn clear() {
  for (var k = 0u; k < 3u; k++) { atomicStore(&bbox[k], NONE); atomicStore(&bbox[4u + k], 0u); }
  for (var k = 0u; k < 4u; k++) { atomicStore(&stats[k], 0u); }
}

var<workgroup> smin : array<vec3f, BWG>;
var<workgroup> smax : array<vec3f, BWG>;
@compute @workgroup_size(BWG)
fn bounds(@builtin(global_invocation_id) g : vec3u, @builtin(local_invocation_index) li : u32) {
  let p = posIn[min(g.x, P.n - 1u)].xyz;      // tail threads repeat the last body: harmless for min/max
  smin[li] = p; smax[li] = p;
  workgroupBarrier();
  for (var s = BWG / 2u; s > 0u; s >>= 1u) {
    if (li < s) { smin[li] = min(smin[li], smin[li + s]); smax[li] = max(smax[li], smax[li + s]); }
    workgroupBarrier();
  }
  if (li == 0u) {
    let a = smin[0]; let b = smax[0];
    atomicMin(&bbox[0], f2u(a.x)); atomicMin(&bbox[1], f2u(a.y)); atomicMin(&bbox[2], f2u(a.z));
    atomicMax(&bbox[4], f2u(b.x)); atomicMax(&bbox[5], f2u(b.y)); atomicMax(&bbox[6], f2u(b.z));
  }
}

// ---------------------------------------------------------------- 2. morton
fn spread(v : u32) -> u32 {           // insert two 0 bits between each of 10 bits
  var x = v & 0x3ffu;
  x = (x | (x << 16u)) & 0x030000ffu;
  x = (x | (x << 8u))  & 0x0300f00fu;
  x = (x | (x << 4u))  & 0x030c30c3u;
  x = (x | (x << 2u))  & 0x09249249u;
  return x;
}
@compute @workgroup_size(BWG)
fn morton(@builtin(global_invocation_id) g : vec3u) {
  let i = g.x;
  if (i >= P.nPad) { return; }
  vals[i] = i;
  if (i >= P.n) { keys[i] = NONE; return; }               // padding sorts to the end
  let lo = vec3f(u2f(atomicLoad(&bbox[0])), u2f(atomicLoad(&bbox[1])), u2f(atomicLoad(&bbox[2])));
  let hi = vec3f(u2f(atomicLoad(&bbox[4])), u2f(atomicLoad(&bbox[5])), u2f(atomicLoad(&bbox[6])));
  let q  = clamp((posIn[i].xyz - lo) / max(hi - lo, vec3f(1e-6)), vec3f(0.0), vec3f(0.99999)) * 1024.0;
  let c  = vec3u(q);
  keys[i] = (spread(c.x) << 2u) | (spread(c.y) << 1u) | spread(c.z);
}

// ---------------------------------------------------------------- 3. bitonic sort
var<workgroup> sk : array<u32, 512>;
var<workgroup> sv : array<u32, 512>;
fn cswap(a : u32, b : u32, asc : bool) {
  if ((sk[a] > sk[b]) == asc) {
    let tk = sk[a]; sk[a] = sk[b]; sk[b] = tk;
    let tv = sv[a]; sv[a] = sv[b]; sv[b] = tv;
  }
}
fn loadBlock(base : u32, li : u32) {
  sk[li] = keys[base + li]; sk[li + 256u] = keys[base + li + 256u];
  sv[li] = vals[base + li]; sv[li + 256u] = vals[base + li + 256u];
  workgroupBarrier();
}
fn storeBlock(base : u32, li : u32) {
  keys[base + li] = sk[li]; keys[base + li + 256u] = sk[li + 256u];
  vals[base + li] = sv[li]; vals[base + li + 256u] = sv[li + 256u];
}
// sorts every 512-element block entirely in workgroup memory (stages k = 2..512)
@compute @workgroup_size(BWG)
fn sortLocal(@builtin(workgroup_id) w : vec3u, @builtin(local_invocation_index) li : u32) {
  let base = w.x * 512u;
  loadBlock(base, li);
  for (var k = 2u; k <= 512u; k <<= 1u) {
    for (var j = k >> 1u; j > 0u; j >>= 1u) {
      let i = 2u * j * (li / j) + (li % j);
      cswap(i, i + j, ((base + i) & k) == 0u);
      workgroupBarrier();
    }
  }
  storeBlock(base, li);
}
// finishes stage k for all distances j <= 256 in workgroup memory
@compute @workgroup_size(BWG)
fn sortMerge(@builtin(workgroup_id) w : vec3u, @builtin(local_invocation_index) li : u32) {
  let base = w.x * 512u;
  let k = pass_.x;
  loadBlock(base, li);
  for (var j = 256u; j > 0u; j >>= 1u) {
    let i = 2u * j * (li / j) + (li % j);
    cswap(i, i + j, ((base + i) & k) == 0u);
    workgroupBarrier();
  }
  storeBlock(base, li);
}
// one compare-exchange step with distance j >= 512, straight in VRAM
@compute @workgroup_size(BWG)
fn sortGlobal(@builtin(global_invocation_id) g : vec3u) {
  let k = pass_.x; let j = pass_.y; let t = g.x;
  let i = 2u * j * (t / j) + (t % j);
  let l = i + j;
  let a = keys[i]; let b = keys[l];
  if ((a > b) == ((i & k) == 0u)) {
    keys[i] = b; keys[l] = a;
    let v = vals[i]; vals[i] = vals[l]; vals[l] = v;
  }
}

// ---------------------------------------------------------------- 4. Karras radix tree
// Internal nodes 0..n-2 (root = 0), leaves n-1..2n-2 (leaf k holds sorted body k).
fn delta(i : i32, j : i32) -> i32 {
  if (j < 0 || j >= i32(P.n)) { return -1; }
  let a = keys[i]; let b = keys[j];
  if (a == b) { return 32 + i32(countLeadingZeros(u32(i) ^ u32(j))); }   // duplicate keys: tie-break on index
  return i32(countLeadingZeros(a ^ b));
}
@compute @workgroup_size(BWG)
fn build(@builtin(global_invocation_id) g : vec3u) {
  let i = i32(g.x);
  let n = i32(P.n);
  if (i >= n - 1) { return; }
  // direction of the range covered by node i
  let d = select(-1, 1, delta(i, i + 1) - delta(i, i - 1) > 0);
  let dmin = delta(i, i - d);
  // exponential then binary search for the other end
  var lmax = 2;
  while (delta(i, i + lmax * d) > dmin) { lmax *= 2; }
  var l = 0;
  for (var t = lmax / 2; t >= 1; t /= 2) {
    if (delta(i, i + (l + t) * d) > dmin) { l += t; }
  }
  let j = i + l * d;
  // binary search for the split position
  let dnode = delta(i, j);
  var s = 0;
  var t = l;
  loop {
    t = (t + 1) / 2;
    if (delta(i, i + (s + t) * d) > dnode) { s += t; }
    if (t <= 1) { break; }
  }
  let gamma = i + s * d + min(d, 0);
  let left  = select(gamma,     gamma + n - 1,     min(i, j) == gamma);
  let right = select(gamma + 1, gamma + 1 + n - 1, max(i, j) == gamma + 1);
  nodes[i].lo.w = bitcast<f32>(u32(left));
  nodes[i].hi.w = bitcast<f32>(u32(right));
  atomicStore(&ready[i], NONE);
}
@compute @workgroup_size(BWG)
fn leaves(@builtin(global_invocation_id) g : vec3u) {
  let k = g.x;
  if (k >= P.n) { return; }
  let p = posIn[vals[k]];
  let nd = P.n - 1u + k;
  nodes[nd].com = p;
  nodes[nd].lo  = vec4f(p.xyz, 0.0);
  nodes[nd].hi  = vec4f(p.xyz, 0.0);
  atomicStore(&ready[nd], 0u);
}

// ---------------------------------------------------------------- 5. bottom-up aggregation
@compute @workgroup_size(BWG)
fn aggregate(@builtin(global_invocation_id) g : vec3u) {
  let i = g.x;
  let p = pass_.x;
  if (i >= P.n - 1u || atomicLoad(&ready[i]) != NONE) { return; }
  let L = bitcast<u32>(nodes[i].lo.w);
  let R = bitcast<u32>(nodes[i].hi.w);
  // children must have completed in an EARLIER dispatch -> their data is visible, no race
  if (atomicLoad(&ready[L]) >= p || atomicLoad(&ready[R]) >= p) { return; }
  let a = nodes[L]; let b = nodes[R];
  let m = a.com.w + b.com.w;
  let c = select(0.5 * (a.com.xyz + b.com.xyz), (a.com.xyz * a.com.w + b.com.xyz * b.com.w) / m, m > 0.0);
  nodes[i].com = vec4f(c, m);
  nodes[i].lo  = vec4f(min(a.lo.xyz, b.lo.xyz), nodes[i].lo.w);
  nodes[i].hi  = vec4f(max(a.hi.xyz, b.hi.xyz), nodes[i].hi.w);
  atomicStore(&ready[i], p);
}

// ---------------------------------------------------------------- 6. force traversal
var<workgroup> wcount : atomic<u32>;
@compute @workgroup_size(BWG)
fn force(@builtin(global_invocation_id) g : vec3u, @builtin(local_invocation_index) li : u32) {
  if (li == 0u) { atomicStore(&wcount, 0u); }
  workgroupBarrier();
  let t = g.x;                 // thread t handles the t-th body along the Z-order curve
  var cnt = 0u;
  if (t < P.n) {
    let b = vals[t];
    let p = posIn[b];
    let leaf0 = P.n - 1u;
    let invTh = 1.0 / P.theta;
    var acc = vec3f(0.0);
    var stack : array<u32, 64>;
    var sp = 1u;
    stack[0] = 0u;
    while (sp > 0u) {
      sp -= 1u;
      let nd = stack[sp];
      let N = nodes[nd];
      if (nd >= leaf0) { acc += interact(p.xyz, N.com, P.eps2); cnt += 1u; continue; }
      let ext = N.hi.xyz - N.lo.xyz;
      let size = max(ext.x, max(ext.y, ext.z));
      let off = select(length(N.com.xyz - 0.5 * (N.lo.xyz + N.hi.xyz)), 0.0, P.mac == 1u);   // offset δ (0 in classic-MAC ablation)
      let d = N.com.xyz - p.xyz;
      let r = size * invTh + off;
      let inside = all(p.xyz >= N.lo.xyz) && all(p.xyz <= N.hi.xyz);   // never approximate own cell
      if (!inside && dot(d, d) > r * r) {
        acc += interact(p.xyz, N.com, P.eps2); cnt += 1u;               // far: monopole
      } else if (sp + 2u <= 64u) {
        stack[sp] = bitcast<u32>(N.lo.w); stack[sp + 1u] = bitcast<u32>(N.hi.w); sp += 2u;
      }
    }
    integrate(b, p, acc, t);
  }
  atomicAdd(&wcount, cnt);
  workgroupBarrier();
  if (li == 0u) { atomicAdd(&stats[0], atomicLoad(&wcount)); }
}
`;

export const BH_PHASES = ['bounds', 'morton', 'sort', 'build', 'aggregate', 'force'];
const BIND = {   // group-0 bindings each entry point statically uses ('auto' layouts)
  clear: [9, 10], bounds: [0, 1, 9], morton: [0, 1, 5, 6, 9],
  sortLocal: [5, 6], sortMerge: [5, 6], sortGlobal: [5, 6],
  build: [0, 5, 7, 8], leaves: [0, 1, 6, 7, 8], aggregate: [0, 7, 8],
  force: [0, 1, 2, 3, 4, 6, 7, 10],
};
const USES_PASS = new Set(['sortMerge', 'sortGlobal', 'aggregate']);

const pipeCache = new WeakMap();
export async function prepareBH(device) {
  if (pipeCache.has(device)) return pipeCache.get(device);
  const module = device.createShaderModule({ code: BH_WGSL, label: 'barnes-hut' });
  const entries = Object.keys(BIND);
  const pipes = Object.fromEntries(await Promise.all(entries.map(async e =>
    [e, await device.createComputePipelineAsync({ layout: 'auto', label: 'bh:' + e, compute: { module, entryPoint: e } })])));
  pipeCache.set(device, pipes);
  return pipes;
}

export class BarnesHutGPU {
  constructor(sim, pipes) {
    const d = this.device = sim.device, S = GPUBufferUsage, n = sim.n;
    this.sim = sim; this.pipes = pipes; this.n = n;
    this.nPad = Math.max(512, 2 ** Math.ceil(Math.log2(n)));
    const nodes = 2 * n - 1;
    const buf = (size, usage = S.STORAGE | S.COPY_SRC, label) => d.createBuffer({ size, usage, label });
    this.keys = buf(this.nPad * 4); this.vals = buf(this.nPad * 4, S.STORAGE | S.COPY_SRC | S.COPY_DST);
    this.nodes = buf(nodes * 48, S.STORAGE | S.COPY_SRC, 'nodes'); this.ready = buf(nodes * 4);
    this.bbox = buf(32); this.stats = buf(16);
    this.statsRead = d.createBuffer({ size: 16, usage: S.MAP_READ | S.COPY_DST });

    // per-dispatch constants live in 256-byte slots of one uniform buffer
    this.height = 34 + Math.ceil(Math.log2(n));          // radix-tree height bound: 32 key bits + index bits
    const slots = [[0, 0]];
    this.aggSlots = []; for (let p = 1; p <= this.height; p++) { this.aggSlots.push(slots.length); slots.push([p, 0]); }
    this.sortPlan = [];
    for (let k = 1024; k <= this.nPad; k <<= 1) {
      for (let j = k >> 1; j >= 512; j >>= 1) { this.sortPlan.push(['sortGlobal', slots.length]); slots.push([k, j]); }
      this.sortPlan.push(['sortMerge', slots.length]); slots.push([k, 0]);
    }
    this.passes = d.createBuffer({ size: slots.length * 256, usage: S.UNIFORM | S.COPY_DST });
    const data = new Uint32Array(slots.length * 64);
    slots.forEach(([a, b], k) => { data[k * 64] = a; data[k * 64 + 1] = b; });
    d.queue.writeBuffer(this.passes, 0, data);

    this.bg = new Map(); this.pg = new Map();
    if (sim.gpu.features.has('timestamp-query')) {
      const P = BH_PHASES.length * 2;
      this.qs = d.createQuerySet({ type: 'timestamp', count: P });
      this.qResolve = d.createBuffer({ size: P * 8, usage: S.QUERY_RESOLVE | S.COPY_SRC });
      this.qRead = d.createBuffer({ size: P * 8, usage: S.MAP_READ | S.COPY_DST });
    }
    this.phaseMs = null; this.interactions = 0;
  }
  group0(entry, src) {
    const key = entry + src;
    if (!this.bg.has(key)) {
      const s = this.sim;
      const res = { 0: s.params, 1: s.pos[src], 2: s.pos[1 - src], 3: s.vel, 4: s.acc, 5: this.keys, 6: this.vals,
        7: this.nodes, 8: this.ready, 9: this.bbox, 10: this.stats };
      this.bg.set(key, this.device.createBindGroup({
        layout: this.pipes[entry].getBindGroupLayout(0),
        entries: BIND[entry].map(b => ({ binding: b, resource: { buffer: res[b] } })),
      }));
    }
    return this.bg.get(key);
  }
  group1(entry, slot) {
    const key = entry + ':' + slot;
    if (!this.pg.has(key)) this.pg.set(key, this.device.createBindGroup({
      layout: this.pipes[entry].getBindGroupLayout(1),
      entries: [{ binding: 0, resource: { buffer: this.passes, offset: slot * 256, size: 16 } }],
    }));
    return this.pg.get(key);
  }
  // Encodes one full tree-build + force step reading pos[src], writing pos[1-src].
  encode(encoder, src, timed) {
    const useTs = timed && this.qs && !this.qBusy;
    const n = this.n, G = c => Math.ceil(c / 256);
    let phase = 0;
    const pass = (fn) => {
      const desc = useTs ? { timestampWrites: { querySet: this.qs, beginningOfPassWriteIndex: phase * 2, endOfPassWriteIndex: phase * 2 + 1 } } : {};
      const p = encoder.beginComputePass(desc);
      const run = (entry, groups, slot) => {
        p.setPipeline(this.pipes[entry]);
        p.setBindGroup(0, this.group0(entry, src));
        if (USES_PASS.has(entry)) p.setBindGroup(1, this.group1(entry, slot));
        p.dispatchWorkgroups(groups);
      };
      fn(run); p.end(); phase++;
    };
    pass(run => { run('clear', 1); run('bounds', G(n)); });
    pass(run => run('morton', G(this.nPad)));
    pass(run => { run('sortLocal', this.nPad / 512); for (const [e, slot] of this.sortPlan) run(e, e === 'sortGlobal' ? this.nPad / 512 : this.nPad / 512, slot); });
    pass(run => { run('build', G(n - 1)); run('leaves', G(n)); });
    pass(run => { for (const slot of this.aggSlots) run('aggregate', G(n - 1), slot); });
    // Ablation hook: replace the Morton order of traversal threads by a random permutation.
    if (this.randomOrder) {
      if (!this.perm) {
        const p = new Uint32Array(n).map((_, i) => i);
        for (let i = n - 1; i > 0; i--) { const j = (Math.random() * (i + 1)) | 0; [p[i], p[j]] = [p[j], p[i]]; }
        this.perm = this.device.createBuffer({ size: n * 4, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        this.device.queue.writeBuffer(this.perm, 0, p);
      }
      encoder.copyBufferToBuffer(this.perm, 0, this.vals, 0, n * 4);
    }
    pass(run => run('force', G(n)));
    if (useTs) {
      encoder.resolveQuerySet(this.qs, 0, BH_PHASES.length * 2, this.qResolve, 0);
      encoder.copyBufferToBuffer(this.qResolve, 0, this.qRead, 0, BH_PHASES.length * 16);
      this.qPending = true;
    }
    if (timed && !this.sBusy) { encoder.copyBufferToBuffer(this.stats, 0, this.statsRead, 0, 16); this.sPending = true; }
  }
  afterSubmit() {
    if (this.qPending) {
      this.qPending = false; this.qBusy = true;
      this.qRead.mapAsync(GPUMapMode.READ).then(() => {
        const t = new BigInt64Array(this.qRead.getMappedRange());
        this.phaseMs = BH_PHASES.map((_, k) => Math.max(0, Number(t[k * 2 + 1] - t[k * 2]) / 1e6));
        this.qRead.unmap(); this.qBusy = false;
      }).catch(() => { this.qBusy = false; });
    }
    if (this.sPending) {
      this.sPending = false; this.sBusy = true;
      this.statsRead.mapAsync(GPUMapMode.READ).then(() => {
        this.interactions = new Uint32Array(this.statsRead.getMappedRange())[0];
        this.statsRead.unmap(); this.sBusy = false;
      }).catch(() => { this.sBusy = false; });
    }
  }
  destroy() {
    [this.keys, this.vals, this.nodes, this.ready, this.bbox, this.stats, this.statsRead, this.passes, this.qResolve, this.qRead, this.perm].forEach(b => b?.destroy());
    this.qs?.destroy();
  }
}

export const BH_META = {
  label: 'Barnes–Hut · Karras radix tree', short: 'WebGPU Barnes–Hut', tag: 'O(N log N) GPU',
  blurb: 'Morton sort → parallel tree build → coherent traversal, all on GPU.',
  desc: 'Six-phase GPU pipeline: bounds reduction, 30-bit Morton keys, bitonic sort, Karras (2012) parallel radix-tree ' +
        'construction, race-free bottom-up centre-of-mass, then one thread per body in Z-order walks the tree with Barnes’ offset criterion.',
  code: BH_WGSL,
};
