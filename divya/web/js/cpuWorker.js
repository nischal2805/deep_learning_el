// CPU compute worker. Each worker owns a contiguous slice [start, end) of bodies —
// the same 1-D domain decomposition a CUDA grid uses, just with OS threads as "SMs".
//   ds : brute-force O(N^2) direct summation
//   bh : Barnes–Hut O(N log N). Every worker builds the full octree (replicated tree,
//        no locks), then walks it only for its own slice.

self.onmessage = (e) => {
  const { id, kind, pos, n, start, end, eps2, theta } = e.data;
  const t0 = performance.now();
  const acc = new Float32Array((end - start) * 4);
  let inter = 0;
  if (kind === 'ds') {
    for (let i = start; i < end; i++) {
      const px = pos[i * 4], py = pos[i * 4 + 1], pz = pos[i * 4 + 2];
      let ax = 0, ay = 0, az = 0;
      for (let j = 0; j < n; j++) {
        const o = j * 4;
        const dx = pos[o] - px, dy = pos[o + 1] - py, dz = pos[o + 2] - pz;
        const r2 = dx * dx + dy * dy + dz * dz + eps2;
        const inv = 1 / Math.sqrt(r2), s = pos[o + 3] * inv * inv * inv;
        ax += dx * s; ay += dy * s; az += dz * s;
      }
      const k = (i - start) * 4;
      acc[k] = ax; acc[k + 1] = ay; acc[k + 2] = az;
    }
    inter = (end - start) * n;
  } else {
    const tree = buildOctree(pos, n);
    inter = walk(tree, pos, start, end, eps2, theta * theta, acc);
  }
  self.postMessage({ id, start, acc, inter, ms: performance.now() - t0 }, [acc.buffer]);
};

function buildOctree(pos, n) {
  let minx = Infinity, miny = Infinity, minz = Infinity, maxx = -Infinity, maxy = -Infinity, maxz = -Infinity;
  for (let i = 0; i < n; i++) {
    const x = pos[i * 4], y = pos[i * 4 + 1], z = pos[i * 4 + 2];
    if (x < minx) minx = x; if (x > maxx) maxx = x;
    if (y < miny) miny = y; if (y > maxy) maxy = y;
    if (z < minz) minz = z; if (z > maxz) maxz = z;
  }
  const cap = 4 * n + 1024;
  const cx = new Float64Array(cap), cy = new Float64Array(cap), cz = new Float64Array(cap), h = new Float64Array(cap);
  const mass = new Float64Array(cap), mx = new Float64Array(cap), my = new Float64Array(cap), mz = new Float64Array(cap);
  const child = new Int32Array(cap * 8).fill(-1);
  const body = new Int32Array(cap).fill(-1); // -1 empty leaf, >=0 body, -2 internal, -3 merged leaf
  let count = 1;
  cx[0] = (minx + maxx) / 2; cy[0] = (miny + maxy) / 2; cz[0] = (minz + maxz) / 2;
  h[0] = Math.max(maxx - minx, maxy - miny, maxz - minz) / 2 + 1e-3;

  const add = (nd, b) => {
    const m = pos[b * 4 + 3];
    mass[nd] += m; mx[nd] += m * pos[b * 4]; my[nd] += m * pos[b * 4 + 1]; mz[nd] += m * pos[b * 4 + 2];
  };
  const octant = (nd, b) => (pos[b * 4] > cx[nd] ? 1 : 0) | (pos[b * 4 + 1] > cy[nd] ? 2 : 0) | (pos[b * 4 + 2] > cz[nd] ? 4 : 0);
  const childOf = (nd, o) => {
    let c = child[nd * 8 + o];
    if (c < 0) {
      if (count >= cap) return -1;
      c = count++; child[nd * 8 + o] = c;
      const q = h[nd] / 2; h[c] = q;
      cx[c] = cx[nd] + (o & 1 ? q : -q); cy[c] = cy[nd] + (o & 2 ? q : -q); cz[c] = cz[nd] + (o & 4 ? q : -q);
    }
    return c;
  };

  for (let i = 0; i < n; i++) {
    let nd = 0, depth = 0, counted = false;
    for (;;) {
      if (!counted) add(nd, i);
      counted = false;
      const b = body[nd];
      if (b === -1) { body[nd] = i; break; }
      if (b === -3) break;
      if (b >= 0) {
        if (depth > 48) { body[nd] = -3; break; }       // coincident bodies: merge
        body[nd] = -2;
        const c = childOf(nd, octant(nd, b));
        if (c < 0) { body[nd] = -3; break; }
        add(c, b); body[c] = b;
      }
      const c = childOf(nd, octant(nd, i));
      if (c < 0) break;
      nd = c; depth++;
    }
  }
  for (let k = 0; k < count; k++) if (mass[k] > 0) { mx[k] /= mass[k]; my[k] /= mass[k]; mz[k] /= mass[k]; }
  return { mass, mx, my, mz, h, child, body, count };
}

function walk(T, pos, start, end, eps2, th2, acc) {
  const stack = new Int32Array(4096);
  let inter = 0;
  for (let i = start; i < end; i++) {
    const px = pos[i * 4], py = pos[i * 4 + 1], pz = pos[i * 4 + 2];
    let ax = 0, ay = 0, az = 0, sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
      const nd = stack[--sp];
      const m = T.mass[nd];
      if (m === 0) continue;
      const dx = T.mx[nd] - px, dy = T.my[nd] - py, dz = T.mz[nd] - pz;
      const d2 = dx * dx + dy * dy + dz * dz;
      const b = T.body[nd];
      const s4 = 4 * T.h[nd] * T.h[nd];            // (node width)^2
      if (b === i) continue;
      if (b >= 0 || b === -3 || s4 < th2 * d2) {    // leaf, or far enough: monopole
        const r2 = d2 + eps2, inv = 1 / Math.sqrt(r2), s = m * inv * inv * inv;
        ax += dx * s; ay += dy * s; az += dz * s; inter++;
      } else {
        for (let o = 0; o < 8; o++) { const c = T.child[nd * 8 + o]; if (c >= 0 && sp < 4096) stack[sp++] = c; }
      }
    }
    const k = (i - start) * 4;
    acc[k] = ax; acc[k + 1] = ay; acc[k + 2] = az;
  }
  return inter;
}
