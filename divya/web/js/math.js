// Minimal column-major matrix helpers (WebGPU clip space: z in [0, 1]).
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = a => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

export function orbitEye(yaw, pitch, dist) {
  return [dist * Math.sin(pitch) * Math.cos(yaw), dist * Math.sin(pitch) * Math.sin(yaw), dist * Math.cos(pitch)];
}
export function lookAt(eye, target, up) {
  const z = norm(sub(eye, target)), x = norm(cross(up, z)), y = cross(z, x);
  return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
}
export function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), m = new Float32Array(16);
  m[0] = f / aspect; m[5] = f; m[10] = far / (near - far); m[11] = -1; m[14] = near * far / (near - far);
  return m;
}
// Cast a ray through normalized device coords and intersect the z = 0 (galactic) plane.
export function rayToPlane(eye, view, nx, ny, fovy, aspect) {
  const t = Math.tan(fovy / 2), dx = nx * t * aspect, dy = ny * t;
  // rows of the view rotation are the camera basis vectors
  const X = [view[0], view[4], view[8]], Y = [view[1], view[5], view[9]], Z = [view[2], view[6], view[10]];
  const d = [X[0] * dx + Y[0] * dy - Z[0], X[1] * dx + Y[1] * dy - Z[1], X[2] * dx + Y[2] * dy - Z[2]];
  if (Math.abs(d[2]) < 1e-6) return null;
  const s = -eye[2] / d[2];
  if (s < 0) return null;
  return [eye[0] + d[0] * s, eye[1] + d[1] * s, 0];
}
