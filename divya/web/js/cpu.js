// Worker pool: splits bodies into equal slices across T threads and gathers accelerations.
export class CpuPool {
  constructor(max = navigator.hardwareConcurrency || 4) {
    this.max = Math.max(1, Math.min(max, 16));
    this.workers = Array.from({ length: this.max }, () => new Worker(new URL('./cpuWorker.js', import.meta.url)));
    this.seq = 0;
    this.lastSlices = [];
  }
  compute(kind, pos, n, { threads, eps, theta }) {
    const T = Math.max(1, Math.min(threads, this.max, n));
    const id = ++this.seq, chunk = Math.ceil(n / T);
    const acc = new Float32Array(n * 4);
    const jobs = [];
    for (let t = 0; t < T; t++) {
      const start = t * chunk, end = Math.min(n, start + chunk);
      if (start >= end) break;
      jobs.push(new Promise(res => {
        const w = this.workers[t];
        w.onmessage = e => res(e.data);
        w.postMessage({ id, kind, pos, n, start, end, eps2: eps * eps, theta });
      }));
    }
    return Promise.all(jobs).then(rs => {
      let inter = 0;
      this.lastSlices = rs.map(r => ({ start: r.start, n: r.acc.length / 4, ms: r.ms }));
      for (const r of rs) { acc.set(r.acc, r.start * 4); inter += r.inter; }
      return { acc, inter };
    });
  }
}

// Same symplectic Euler as the GPU kernels, so all backends produce comparable orbits.
export function integrate(pos, vel, acc, n, { dt, eps, attractor }) {
  const [hx, hy, hz, hm] = attractor;
  const e2 = eps * eps + 0.05;
  for (let i = 0; i < n; i++) {
    const k = i * 4;
    let ax = acc[k], ay = acc[k + 1], az = acc[k + 2];
    if (hm > 0) {
      const dx = hx - pos[k], dy = hy - pos[k + 1], dz = hz - pos[k + 2];
      const inv = 1 / Math.sqrt(dx * dx + dy * dy + dz * dz + e2), s = hm * inv * inv * inv;
      ax += dx * s; ay += dy * s; az += dz * s;
    }
    vel[k] += ax * dt; vel[k + 1] += ay * dt; vel[k + 2] += az * dt;
    vel[k + 3] = Math.sqrt(ax * ax + ay * ay + az * az);
    pos[k] += vel[k] * dt; pos[k + 1] += vel[k + 1] * dt; pos[k + 2] += vel[k + 2] * dt;
  }
}
