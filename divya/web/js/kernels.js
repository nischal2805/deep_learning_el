// WGSL compute kernels. Each one is a WebGPU port of a classic CUDA N-body strategy.
// Body layout: pos = vec4(x, y, z, mass), vel = vec4(vx, vy, vz, |a|),
//              acc = vec4(ax, ay, az, thread index that processed the body).
// Positions are ping-ponged (posIn -> posOut) so no thread ever reads a position another
// thread already overwrote in the same step — the original CUDA direct-sum kernel updated
// bodies in place, which is a read-after-write race across blocks.

export const COMMON = /* wgsl */ `
struct Params {
  n        : u32,
  dt       : f32,
  eps2     : f32,
  G        : f32,
  attractor: vec4f,   // xyz = gravity-well position, w = mass (0 = off)
  damping  : f32,
  theta    : f32,     // Barnes–Hut opening angle
  nPad     : u32,     // n rounded up to a power of two (sort size)
  mac      : u32,     // 0 = offset-corrected acceptance (default), 1 = classic l/d < theta (ablation)
};
@group(0) @binding(0) var<uniform>             P      : Params;
@group(0) @binding(1) var<storage, read>       posIn  : array<vec4f>;
@group(0) @binding(2) var<storage, read_write> posOut : array<vec4f>;
@group(0) @binding(3) var<storage, read_write> vel    : array<vec4f>;
@group(0) @binding(4) var<storage, read_write> accOut : array<vec4f>;

override WG : u32 = 256u;

// One body-body interaction: ~20 FLOPs (the GPU Gems 3 convention).
fn interact(p : vec3f, q : vec4f, eps2 : f32) -> vec3f {
  let d    = q.xyz - p;
  let r2   = dot(d, d) + eps2;          // Plummer softening, also kills i == j
  let inv  = inverseSqrt(r2);           // hardware rsqrt, like CUDA rsqrtf()
  return d * (q.w * inv * inv * inv);
}

// Semi-implicit (symplectic) Euler — v first, then x with the new v — same scheme as the original.
// lane = global thread index that computed body i (differs from i once bodies are Morton-sorted).
fn integrate(i : u32, p : vec4f, accIn : vec3f, lane : u32) {
  var a = accIn * P.G;
  if (P.attractor.w > 0.0) {
    a += interact(p.xyz, P.attractor, P.eps2 + 0.05) * P.G;
  }
  let v = (vel[i].xyz + a * P.dt) * P.damping;
  posOut[i] = vec4f(p.xyz + v * P.dt, p.w);
  vel[i]    = vec4f(v, length(a));
  accOut[i] = vec4f(a, f32(lane));
}
`;

export const KERNELS = {
  tiled: {
    label: 'Tiled · shared memory',
    short: 'WebGPU tiled',
    tag: 'var<workgroup>',
    blurb: 'Workgroup stages tiles in on-chip memory: WG× fewer VRAM loads.',
    desc: 'Each workgroup cooperatively stages a tile of WG bodies from VRAM into on-chip workgroup memory, ' +
          'barriers, then every thread reuses the whole tile. Global loads drop by a factor of WG.',
    code: COMMON + /* wgsl */ `
var<workgroup> tile : array<vec4f, WG>;     // == CUDA __shared__ float4 tile[BLOCK]

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid : vec3u,
        @builtin(local_invocation_id)  lid : vec3u) {
  let i     = gid.x;
  let valid = i < P.n;
  let p     = select(vec4f(0.0), posIn[min(i, P.n - 1u)], valid);
  var acc   = vec3f(0.0);

  let tiles = (P.n + WG - 1u) / WG;
  for (var t = 0u; t < tiles; t++) {
    // 1) cooperative coalesced load: thread k fetches body t*WG + k
    let j = t * WG + lid.x;
    tile[lid.x] = select(vec4f(0.0), posIn[min(j, P.n - 1u)], j < P.n);  // pad with mass 0
    workgroupBarrier();                                                   // == __syncthreads()
    // 2) all WG threads sweep the tile from fast on-chip memory
    for (var k = 0u; k < WG; k++) {
      acc += interact(p.xyz, tile[k], P.eps2);
    }
    workgroupBarrier();
  }
  // Barriers above are in uniform control flow (no early return before them) —
  // the original CUDA kernel called __syncthreads() inside "if (i < n)", which is undefined.
  if (valid) { integrate(i, p, acc, i); }
}`,
  },

  subgroup: {
    label: 'Subgroup shuffle · warp registers',
    short: 'WebGPU subgroup',
    tag: 'subgroupShuffle',
    blurb: 'Bodies hop lane-to-lane through registers. Zero barriers.',
    needs: 'subgroups',
    desc: 'Warp-level variant: each lane holds one body in a register and the subgroup broadcasts it lane-to-lane with ' +
          'subgroupShuffle (CUDA __shfl_sync). No shared memory and no barriers — data moves through the register file.',
    code: 'enable subgroups;\n' + COMMON + /* wgsl */ `
@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id)   gid  : vec3u,
        @builtin(subgroup_size)          sgs  : u32,
        @builtin(subgroup_invocation_id) lane : u32) {
  let i     = gid.x;
  let valid = i < P.n;
  let p     = select(vec4f(0.0), posIn[min(i, P.n - 1u)], valid);
  var acc   = vec3f(0.0);

  for (var base = 0u; base < P.n; base += sgs) {
    // every lane loads ONE body into a register...
    let j = base + lane;
    let mine = select(vec4f(0.0), posIn[min(j, P.n - 1u)], j < P.n);
    // ...then the warp passes them around the register file
    for (var k = 0u; k < sgs; k++) {
      acc += interact(p.xyz, subgroupShuffle(mine, k), P.eps2);   // == __shfl_sync
    }
  }
  if (valid) { integrate(i, p, acc, i); }
}`,
  },

  naive: {
    label: 'Naive · global memory',
    short: 'WebGPU naive',
    tag: 'O(N²) VRAM',
    blurb: 'Every thread streams all N bodies from VRAM. The baseline.',
    desc: 'One thread per body, every thread streams all N bodies straight from VRAM. Massively parallel but ' +
          'memory-bound — the baseline the tiled kernels improve on.',
    code: COMMON + /* wgsl */ `
@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid : vec3u) {
  let i = gid.x;
  if (i >= P.n) { return; }
  let p = posIn[i];
  var acc = vec3f(0.0);
  for (var j = 0u; j < P.n; j++) {
    acc += interact(p.xyz, posIn[j], P.eps2);   // N global reads per thread
  }
  integrate(i, p, acc, i);
}`,
  },
};

// Rendering shaders --------------------------------------------------------------------
export const PARTICLE_WGSL = /* wgsl */ `
struct Cam {
  view : mat4x4f,
  proj : mat4x4f,
  viewport : vec2f,
  size : f32,
  mode : u32,
  wg : u32,
  bright : f32,
  massRef : f32,
  vRef : f32,
  n : f32,
  treeMin : f32,
  treeGain : f32,
};
@group(0) @binding(0) var<uniform>       C   : Cam;
@group(0) @binding(1) var<storage, read> pos : array<vec4f>;
@group(0) @binding(2) var<storage, read> vel : array<vec4f>;
@group(0) @binding(3) var<storage, read> acc : array<vec4f>;

struct VO { @builtin(position) p : vec4f, @location(0) uv : vec2f, @location(1) col : vec3f };

fn pal(t : f32, a : vec3f, b : vec3f, c : vec3f, d : vec3f) -> vec3f { return a + b * cos(6.28318 * (c * t + d)); }
fn hash(x : u32) -> f32 {
  var h = x * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  return f32((h >> 22u) ^ h) / 4294967295.0;
}
fn hue(h : f32) -> vec3f { return clamp(abs(fract(h + vec3f(0.0, 2.0/3.0, 1.0/3.0)) * 6.0 - 3.0) - 1.0, vec3f(0.0), vec3f(1.0)); }

@vertex fn vs(@builtin(vertex_index) vi : u32, @builtin(instance_index) ii : u32) -> VO {
  var Q = array<vec2f, 6>(vec2f(-1,-1), vec2f(1,-1), vec2f(-1,1), vec2f(-1,1), vec2f(1,-1), vec2f(1,1));
  let c = Q[vi];
  let P = pos[ii];
  let V = vel[ii];
  let m = clamp(pow(max(P.w, 1e-12) / C.massRef, 0.33333), 0.6, 9.0);
  var v = C.view * vec4f(P.xyz, 1.0);
  v = vec4f(v.xy + c * C.size * m, v.zw);

  var col : vec3f;
  switch C.mode {
    case 0u: { // velocity
      let t = clamp(length(V.xyz) / C.vRef, 0.0, 1.0);
      col = pal(t * 0.75, vec3f(0.5), vec3f(0.5), vec3f(1.0), vec3f(0.62, 0.48, 0.36)) * (0.4 + 0.8 * t);
    }
    // thread that processed this body: == ii for direct sum, Morton rank for GPU Barnes–Hut
    case 1u: { col = hue(hash(u32(acc[ii].w) / C.wg)) * 0.9 + 0.1; }      // workgroup / block ID
    case 2u: { col = hue(hash(u32(acc[ii].w) / 32u + 17u)) * 0.9 + 0.1; } // warp / subgroup ID
    case 5u: { col = hue(acc[ii].w / C.n * 0.85) * 0.9 + 0.1; }            // position along the Z-order curve
    case 3u: { // force heat
      let t = clamp(log2(1.0 + V.w) / 6.0, 0.0, 1.0);
      col = mix(vec3f(0.15, 0.1, 0.6), vec3f(1.0, 0.35, 0.1), t) + vec3f(1.0, 0.9, 0.6) * t * t;
    }
    default: { // starlight: blackbody-ish by hash
      let t = hash(ii);
      col = mix(vec3f(0.65, 0.75, 1.0), vec3f(1.0, 0.8, 0.55), t * t);
    }
  }
  var o : VO;
  o.p = C.proj * v;
  o.uv = c;
  o.col = col * C.bright * select(1.0, 4.0, P.w > C.massRef * 1e4);
  return o;
}

@fragment fn fs(i : VO) -> @location(0) vec4f {
  let r2 = dot(i.uv, i.uv);
  if (r2 > 1.0) { discard; }
  let g = exp(-r2 * 5.0) + 0.6 * exp(-r2 * 28.0);
  return vec4f(i.col * g, 1.0);
}

`;

export const POST_WGSL = /* wgsl */ `
@group(0) @binding(0) var srcTex : texture_2d<f32>;
@group(0) @binding(1) var srcSmp : sampler;
@group(0) @binding(2) var<uniform> post : vec4f;   // x = trail fade, y = exposure

struct FO { @builtin(position) p : vec4f, @location(0) uv : vec2f };
@vertex fn fsTri(@builtin(vertex_index) vi : u32) -> FO {
  let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  var o : FO;
  o.p  = vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(xy.x, 1.0 - xy.y);
  return o;
}
@fragment fn fade(i : FO) -> @location(0) vec4f {
  return vec4f(textureSampleLevel(srcTex, srcSmp, i.uv, 0.0).rgb * post.x, 1.0);
}
@fragment fn composite(i : FO) -> @location(0) vec4f {
  var c = textureSampleLevel(srcTex, srcSmp, i.uv, 0.0).rgb * post.y;
  c = vec3f(1.0) - exp(-c);                                   // filmic tone map
  let v = 1.0 - 0.35 * pow(length(i.uv - 0.5) * 1.3, 2.5);    // vignette
  c = pow(c * v, vec3f(1.0 / 2.2)) + vec3f(0.006, 0.008, 0.02);
  return vec4f(c, 1.0);
}
`;

// Barnes–Hut tree overlay: one instance per internal node, 12 box edges = 24 line vertices.
export const TREE_WGSL = /* wgsl */ `
struct Cam {
  view : mat4x4f, proj : mat4x4f, viewport : vec2f, size : f32, mode : u32, wg : u32,
  bright : f32, massRef : f32, vRef : f32, n : f32, treeMin : f32, treeGain : f32,
};
struct Node { com : vec4f, lo : vec4f, hi : vec4f };
@group(0) @binding(0) var<uniform>       C     : Cam;
@group(0) @binding(1) var<storage, read> nodes : array<Node>;
struct VO { @builtin(position) p : vec4f, @location(0) col : vec3f };
fn hue(h : f32) -> vec3f { return clamp(abs(fract(h + vec3f(0.0, 2.0/3.0, 1.0/3.0)) * 6.0 - 3.0) - 1.0, vec3f(0.0), vec3f(1.0)); }
@vertex fn vs(@builtin(vertex_index) vi : u32, @builtin(instance_index) ii : u32) -> VO {
  var E = array<u32, 24>(0u,1u, 2u,3u, 4u,5u, 6u,7u, 0u,2u, 1u,3u, 4u,6u, 5u,7u, 0u,4u, 1u,5u, 2u,6u, 3u,7u);
  let N = nodes[ii];
  let c = E[vi];
  let w = mix(N.lo.xyz, N.hi.xyz, vec3f(f32(c & 1u), f32((c >> 1u) & 1u), f32((c >> 2u) & 1u)));
  let ext = N.hi.xyz - N.lo.xyz;
  let s = max(ext.x, max(ext.y, ext.z));
  let a = smoothstep(C.treeMin, C.treeMin * 3.0, s) * C.treeGain;
  var o : VO;
  o.p = select(vec4f(2.0, 2.0, 2.0, 1.0), C.proj * C.view * vec4f(w, 1.0), a > 0.001);
  o.col = (hue(0.5 + 0.08 * log2(max(s, 1e-3))) * 0.8 + 0.2) * a * 0.12;
  return o;
}
@fragment fn fs(i : VO) -> @location(0) vec4f { return vec4f(i.col, 1.0); }
`;
