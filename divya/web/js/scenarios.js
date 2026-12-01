// Initial conditions in N-body units (G = 1). Each returns { pos, vel, dist, dt }.
// pos/vel are Float32Array(n*4): pos.w = mass, vel.w reserved for |a|.

let seed = 1;
const rnd = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

function alloc(n) { return { pos: new Float32Array(n * 4), vel: new Float32Array(n * 4) }; }
function put(s, i, x, y, z, m, vx, vy, vz) {
  s.pos.set([x, y, z, m], i * 4); s.vel.set([vx, vy, vz, 0], i * 4);
}

// Thin rotating disk with log-spiral arms around a central black hole.
// Circular speeds use enclosed mass (rank in radius), so the disk starts close to equilibrium.
function disk(s, start, count, o) {
  const { M0 = 1, Md = 0.6, R = 6, arms = 2, cx = 0, cy = 0, cz = 0, vx0 = 0, vy0 = 0, vz0 = 0, tilt = 0, spin = 1 } = o;
  put(s, start, cx, cy, cz, M0, vx0, vy0, vz0);
  const n = count - 1, m = Md / n;
  const radii = Array.from({ length: n }, () => 0.4 + R * (-Math.log(1 - rnd() * 0.98)) / 2.6).sort((a, b) => a - b);
  const ct = Math.cos(tilt), st = Math.sin(tilt);
  for (let k = 0; k < n; k++) {
    const r = radii[k];
    const arm = Math.floor(rnd() * arms);
    const th = arm * (2 * Math.PI / arms) + Math.log(r) * 2.2 + gauss() * (0.35 + 0.1 * r / R) + (rnd() < 0.25 ? rnd() * 6.28 : 0);
    const menc = M0 + Md * (k / n);
    const v = Math.sqrt(menc / Math.sqrt(r * r + 0.01)) * spin;
    let x = r * Math.cos(th), y = r * Math.sin(th), z = gauss() * 0.04 * r;
    let vx = -v * Math.sin(th) + gauss() * 0.02, vy = v * Math.cos(th) + gauss() * 0.02, vz = 0;
    // tilt about the x axis
    [y, z] = [y * ct - z * st, y * st + z * ct];
    [vy, vz] = [vy * ct - vz * st, vy * st + vz * ct];
    put(s, start + 1 + k, cx + x, cy + y, cz + z, m, vx0 + vx, vy0 + vy, vz0 + vz);
  }
}

export const SCENARIOS = {
  spiral(n) {
    const s = alloc(n); disk(s, 0, n, { M0: 1, Md: 0.5, R: 7, arms: 2 });
    return { ...s, dist: 22, dt: 0.004 };
  },
  collision(n) {
    const s = alloc(n), h = n >> 1;
    disk(s, 0, h, { M0: 1, Md: 0.4, R: 5, arms: 2, cx: -9, cy: -3, vx0: 0.22, vy0: 0.06 });
    disk(s, h, n - h, { M0: 0.8, Md: 0.3, R: 4, arms: 3, cx: 9, cy: 3, vx0: -0.22, vy0: -0.06, tilt: 1.0, spin: -1 });
    return { ...s, dist: 34, dt: 0.005 };
  },
  plummer(n) { // Aarseth, Hénon & Wielen (1974) sampling, scaled to radius a = 3
    const s = alloc(n), a = 3, m = 1 / n;
    for (let i = 0; i < n; i++) {
      const r = 1 / Math.sqrt(Math.pow(rnd() * 0.99 + 0.001, -2 / 3) - 1);
      const [x, y, z] = sphere(r);
      let q, g;
      do { q = rnd(); g = rnd() * 0.1; } while (g > q * q * Math.pow(1 - q * q, 3.5));
      const v = q * Math.SQRT2 * Math.pow(1 + r * r, -0.25);
      const [vx, vy, vz] = sphere(v);
      put(s, i, x * a, y * a, z * a, m, vx / Math.sqrt(a), vy / Math.sqrt(a), vz / Math.sqrt(a));
    }
    return { ...s, dist: 26, dt: 0.01 };
  },
  binary(n) {
    const s = alloc(n), d = 1.2, M = 0.5, vb = Math.sqrt(M / (2 * d)) * 0.98;
    put(s, 0, d, 0, 0, M, 0, vb, 0);
    put(s, 1, -d, 0, 0, M, 0, -vb, 0);
    const m = 1e-6;
    for (let i = 2; i < n; i++) {
      const r = 3.2 + Math.pow(rnd(), 1.6) * 9, th = rnd() * 6.2832, v = Math.sqrt(1 / r);
      put(s, i, r * Math.cos(th), r * Math.sin(th), gauss() * 0.05, m, -v * Math.sin(th), v * Math.cos(th), 0);
    }
    return { ...s, dist: 26, dt: 0.004 };
  },
  collapse(n) {
    const s = alloc(n), m = 1 / n;
    for (let i = 0; i < n; i++) {
      const [x, y, z] = sphere(6 * Math.cbrt(rnd()));
      put(s, i, x, y, z, m * (0.5 + rnd()), gauss() * 0.02 - y * 0.03, gauss() * 0.02 + x * 0.03, gauss() * 0.02);
    }
    return { ...s, dist: 24, dt: 0.006 };
  },
  solar(n) {
    const s = alloc(n);
    put(s, 0, 0, 0, 0, 1, 0, 0, 0);
    const planets = [[1.6, 3e-6], [2.4, 2e-5], [3.3, 3e-5], [4.4, 1e-5], [8.5, 2e-3], [12, 8e-4]];
    planets.forEach(([r, m], k) => { const v = Math.sqrt(1 / r); put(s, 1 + k, r, 0, 0, m, 0, v, 0); });
    for (let i = 1 + planets.length; i < n; i++) {
      const belt = rnd() < 0.7;
      const r = belt ? 5.5 + gauss() * 0.45 : 14 + rnd() * 4, th = rnd() * 6.2832, v = Math.sqrt(1 / r);
      put(s, i, r * Math.cos(th), r * Math.sin(th), gauss() * 0.06, 1e-11, -v * Math.sin(th), v * Math.cos(th), 0);
    }
    return { ...s, dist: 30, dt: 0.004 };
  },
};

function sphere(r) {
  const z = rnd() * 2 - 1, t = rnd() * 6.2832, q = Math.sqrt(1 - z * z);
  return [r * q * Math.cos(t), r * q * Math.sin(t), r * z];
}

export function makeScenario(name, n, s = 1234) {
  seed = s;
  const out = SCENARIOS[name](n);
  // reference mass (median) for sprite sizing, reference speed for colouring
  const ms = []; for (let i = 0; i < n; i += Math.max(1, n >> 10)) ms.push(out.pos[i * 4 + 3]);
  ms.sort((a, b) => a - b);
  let v2 = 0, c = 0; for (let i = 0; i < n; i += Math.max(1, n >> 10)) { const j = i * 4; v2 += out.vel[j] ** 2 + out.vel[j + 1] ** 2 + out.vel[j + 2] ** 2; c++; }
  out.massRef = ms[ms.length >> 1];
  out.vRef = Math.sqrt(v2 / c) * 1.6;
  return out;
}
