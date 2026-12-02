// Splash it on the graphics processor (WebGPU): the same two-phase solver as splash-sim.js, step
// for step, run as compute passes in single precision. All fields live in one storage buffer. The page
// talks to it as it talks to the worker (postMessage / onmessage), and falls back to the worker without
// WebGPU. One time step, as in TwoPhase.step: the time step from the fastest face; old face densities;
// geometric VOF transport (band mask, nodes traced back, each face's flux polygon cut against the
// cells' PLIC planes); PLIC reconstruction, half-cell fractions and the parabola-fit curvature; then
// twice: midpoint velocities, conservative momentum, and the projection, with the surface-tension
// jump on the pressure-gradient stencil, solved by PCG preconditioned with the same aggregation
// multigrid as on the CPU: red-black Gauss-Seidel on tiles in workgroup memory for the big levels,
// the small ones cycled inside one workgroup. No cell is pinned: the right-hand side has zero mean
// and PCG keeps the constant out. Dot products are reduced on the GPU, so the CPU never waits on it.
'use strict';
(() => {
const FIELDS = ['VF', 'D', 'PNX', 'PNY', 'PD', 'KAP', 'SLEN', 'SX0', 'SY0', 'SX1', 'SY1', 'HL', 'HR', 'HB', 'HT',
  'U', 'V', 'UO', 'VO', 'UM', 'VM', 'RU', 'RV', 'RUO', 'RVO', 'FLX', 'FTX', 'FDX', 'FLY', 'FTY', 'FDY', 'TX', 'TY',
  'CMU', 'CFU', 'KMU', 'KFU', 'CMV', 'CFV', 'KMV', 'KFV', 'AD', 'AE', 'AN', 'BB', 'PHI', 'R', 'Z', 'SS', 'Q',
  'PJX', 'PJY', 'CLS', 'ORIG', 'NEAR', 'ID0'];
const FI = Object.fromEntries(FIELDS.map((f, i) => [f, i]));
const NWG = 64;         // workgroups of the grid-stride reductions (each writes one partial)
const ITERS = [2, 1];   // PCG iterations in each step's two projections (warm-started, they need about two and one); after convergence they step by zero
const NU = 4;           // smoothing sweeps (red and black) before and after each coarse correction
const NREAD = 6;        // frames whose readback may be out at once: a browser slow to report back is not taken for a GPU that is behind
const DEBUG = /[?&]debug\b/.test(location.search);
const SMALL = 1024;     // multigrid levels of at most this many cells are cycled inside one workgroup
const OMEGA = '2.0';    // the coarse correction's weight, doubled as on the CPU

const WGSL = /* wgsl */`
struct Params {
  nx: u32, ny: u32, NX: u32, NC: u32,
  h: f32, ih: f32, rhoL: f32, rhoG: f32,
  muL: f32, muG: f32, sigma: f32, gx: f32,
  gy: f32, dtmax: f32, fadeT: f32, tol: f32,
  nlev: u32, s0: u32, npart0: u32, pad: u32,   // multigrid levels, the first small one, level 0's tiles
};
struct Q {          // per dispatch: the multigrid level, the PCG iteration, or a drop
  lev: u32, it: u32, p0: u32, p1: u32,
  disc: vec4f,      // centre x, y and radius [cells], mode (0 a drop, 1 a bubble)
  dv: vec4f,        // the drop's velocity [m/s]
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> F: array<f32>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;   // scalars, then partial sums
@group(0) @binding(3) var<uniform> QQ: Q;
@group(0) @binding(4) var<storage, read_write> A: array<u32>;   // the multigrid levels

${FIELDS.map((f, i) => `const F_${f} = ${i}u;`).join('\n')}
const EPS = 1e-6;
const PI = 3.14159265;
const S_DT = 0u; const S_T = 1u; const S_FADE = 2u; const S_TOL = 3u; const S_DONE = 4u; const S_ITS = 5u; const S_UMAX = 6u; const S_PROJ = 7u; const S_FILL = 8u;
const S_SIG = 16u;                     // r.z of each PCG iteration
const PA = 256u; const PB = 1280u; const PC = 1344u; const PD = 1408u; const PE = 1472u; const PU = 1536u; const PF = 2048u; const PG = 3072u;   // partials
const NWG = ${NWG}u; const NU = ${NU}u; const OMEGA = ${OMEGA};

fn cc(I: i32, J: i32) -> u32 { return u32((J + 2) * i32(P.NX) + I + 2); }
fn f(k: u32, c: u32) -> f32 { return F[k * P.NC + c]; }
fn fs(k: u32, c: u32, v: f32) { F[k * P.NC + c] = v; }
fn rhoOf(v: f32) -> f32 { return P.rhoG + (P.rhoL - P.rhoG) * v; }
fn muOf(v: f32) -> f32 { return P.muG * P.muL / (P.muL * (1.0 - v) + P.muG * v); }
fn clsOf(v: f32) -> u32 { if (v <= EPS) { return 0u; } if (v >= 1.0 - EPS) { return 1u; } return 2u; }

// ---------- polygons (at most 16 vertices) ----------
fn clipP(src: ptr<function, array<vec2f, 16>>, n: u32, a: f32, b: f32, k: f32, dst: ptr<function, array<vec2f, 16>>) -> u32 {
  var m = 0u;
  for (var i = 0u; i < n; i++) {
    let j = select(i + 1u, 0u, i + 1u == n);
    let pi = (*src)[i]; let pj = (*src)[j];
    let si = a * pi.x + b * pi.y - k; let sj = a * pj.x + b * pj.y - k;
    if (si <= 0.0 && m < 16u) { (*dst)[m] = pi; m++; }
    if (((si < 0.0 && sj > 0.0) || (si > 0.0 && sj < 0.0)) && m < 16u) { let t = si / (si - sj); (*dst)[m] = pi + t * (pj - pi); m++; }
  }
  return m;
}
fn areaP(p: ptr<function, array<vec2f, 16>>, n: u32) -> f32 {
  var s = 0.0;
  for (var i = 0u; i < n; i++) { let j = select(i + 1u, 0u, i + 1u == n); s += (*p)[i].x * (*p)[j].y - (*p)[j].x * (*p)[i].y; }
  return 0.5 * s;
}
// fraction of the unit square below the plane n.xi <= d, and its inverse
fn dOf(nx: f32, ny: f32, vf: f32) -> f32 {
  let a = abs(nx); let b = abs(ny); let s = a + b; let m1 = min(a, b) / s; let m2 = 1.0 - m1;
  var al = vf;
  if (m1 >= 1e-7) {
    let v1 = m1 / (2.0 * m2);
    if (vf < v1) { al = sqrt(2.0 * m1 * m2 * vf); } else if (vf <= 1.0 - v1) { al = vf * m2 + 0.5 * m1; } else { al = 1.0 - sqrt(2.0 * m1 * m2 * (1.0 - vf)); }
  }
  return al * s - 0.5 * s;
}
// liquid area of cell c inside [x0,x1]x[y0,y1], cell-local coordinates (centre at 0)
fn liqRect(c: u32, x0: f32, x1: f32, y0: f32, y1: f32) -> f32 {
  let v = f(F_VF, c); let A = (x1 - x0) * (y1 - y0);
  if (v <= EPS) { return 0.0; } if (v >= 1.0 - EPS) { return A; }
  var p: array<vec2f, 16>; var q: array<vec2f, 16>;
  p[0] = vec2f(x0, y0); p[1] = vec2f(x1, y0); p[2] = vec2f(x1, y1); p[3] = vec2f(x0, y1);
  let n = clipP(&p, 4u, f(F_PNX, c), f(F_PNY, c), f(F_PD, c), &q);
  if (n < 3u) { return 0.0; }
  return areaP(&q, n);
}

var<workgroup> red: array<f32, 256>;
fn wsum(t: u32, v: f32) -> f32 {   // (the first barrier lets a reduction follow another)
  workgroupBarrier(); red[t] = v; workgroupBarrier();
  for (var w = 128u; w > 0u; w >>= 1u) { if (t < w) { red[t] += red[t + w]; } workgroupBarrier(); }
  return red[0];
}
fn wmax(t: u32, v: f32) -> f32 {
  workgroupBarrier(); red[t] = v; workgroupBarrier();
  for (var w = 128u; w > 0u; w >>= 1u) { if (t < w) { red[t] = max(red[t], red[t + w]); } workgroupBarrier(); }
  return red[0];
}
// a range of partials, added up (or their maximum) by a 256-thread workgroup
fn psum(base: u32, n: u32, t: u32) -> f32 { var s = 0.0; for (var k = t; k < n; k += 256u) { s += S[base + k]; } return wsum(t, s); }
fn pmax(base: u32, n: u32, t: u32) -> f32 { var s = 0.0; for (var k = t; k < n; k += 256u) { s = max(s, S[base + k]); } return wmax(t, s); }

// ---------- the time step, from the fastest face ----------
@compute @workgroup_size(256) fn dtk(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  let nx = P.nx; let ny = P.ny; var um = 1e-9;
  for (var k = wg.x * 256u + t; k < (nx + 1u) * ny; k += NWG * 256u) { um = max(um, abs(f(F_U, cc(i32(k % (nx + 1u)), i32(k / (nx + 1u)))))); }
  for (var k = wg.x * 256u + t; k < nx * (ny + 1u); k += NWG * 256u) { um = max(um, abs(f(F_V, cc(i32(k % nx), i32(k / nx))))); }
  var vol = 0.0;   // and the liquid's volume, for the page
  for (var k = wg.x * 256u + t; k < nx * ny; k += NWG * 256u) { vol += f(F_VF, cc(i32(k % nx), i32(k / nx))); }
  let m = wmax(t, um); let v = wsum(t, vol); if (t == 0u) { S[PU + wg.x] = m; S[PG + wg.x] = v; }
}
// old velocities and face densities; the first workgroup also sets the step (and the tank's fill)
@compute @workgroup_size(256) fn save(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  if (wg.x == 0u) {
    let m = pmax(PU, NWG, t); let vol = psum(PG, NWG, t);
    if (t == 0u) {
      S[S_FILL] = vol / f32(P.nx * P.ny);
      let h = P.h; let dtc = 0.7 * h / m;
      var dts = 1.0; if (P.sigma > 0.0) { dts = 0.9 * sqrt((P.rhoL + P.rhoG) * h * h * h / (4.0 * PI * P.sigma)); }
      let dtv = 0.2 * h * h * min(P.rhoL / P.muL, P.rhoG / P.muG);
      let dt = min(min(dtc, dts), min(dtv, P.dtmax));
      S[S_DT] = dt; S[S_T] = S[S_T] + dt; S[S_FADE] = exp(-dt / P.fadeT); S[S_UMAX] = m;
    }
  }
  let nx = i32(P.nx); let ny = i32(P.ny); let k = i32(id.x); if (k >= (nx + 1) * (ny + 1)) { return; }
  let I = k % (nx + 1); let J = k / (nx + 1); let c = cc(I, J); let NX = P.NX;
  if (J < ny) { fs(F_UO, c, f(F_U, c)); fs(F_RUO, c, rhoOf(0.5 * (f(F_HR, c - 1u) + f(F_HL, c)))); }
  if (I < nx) { fs(F_VO, c, f(F_V, c)); fs(F_RVO, c, rhoOf(0.5 * (f(F_HT, c - NX) + f(F_HB, c)))); }
}

// ---------- VOF transport ----------
// band: mixed cells and cells whose phase differs from the next one up or right ...
@compute @workgroup_size(64) fn band1(@builtin(global_invocation_id) id: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); let k = i32(id.x); if (k >= nx * ny) { return; }
  let I = k % nx; let J = k / nx; let c = cc(I, J); let K = clsOf(f(F_VF, c));
  var o = K == 2u;
  if (!o && I < nx - 1 && clsOf(f(F_VF, c + 1u)) != K) { o = true; }
  if (!o && J < ny - 1 && clsOf(f(F_VF, c + P.NX)) != K) { o = true; }
  fs(F_CLS, c, f32(K)); fs(F_ORIG, c, select(0.0, 1.0, o));
}
// ... with their left and lower neighbours, dilated by two cells
fn orig1(I: i32, J: i32) -> bool {
  let c = cc(I, J);
  return f(F_ORIG, c) > 0.5 || (I > 0 && f(F_ORIG, c - 1u) > 0.5) || (J > 0 && f(F_ORIG, c - P.NX) > 0.5);
}
@compute @workgroup_size(64) fn band2(@builtin(global_invocation_id) id: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); let k = i32(id.x); if (k >= nx * ny) { return; }
  let I = k % nx; let J = k / nx; var o = false;
  for (var dj = -2; dj <= 2; dj++) { for (var di = -2; di <= 2; di++) {
    let II = I + di; let JJ = J + dj;
    if (!o && II >= 0 && II < nx && JJ >= 0 && JJ < ny && orig1(II, JJ)) { o = true; }
  } }
  fs(F_NEAR, cc(I, J), select(0.0, 1.0, o));
}
// velocity at (x, y) in cell units, in cells per second
fn velAt(x: f32, y: f32) -> vec2f {
  let nx = i32(P.nx); let ny = i32(P.ny); let NX = P.NX;
  var fx = clamp(x, 0.0, f32(nx)); var fy = clamp(y - 0.5, 0.0, f32(ny - 1));
  var i0 = min(i32(floor(fx)), nx - 1); var j0 = max(min(i32(floor(fy)), ny - 2), 0); let ax = fx - f32(i0); let ay = fy - f32(j0);
  var c = cc(i0, j0);
  let u = P.ih * ((1.0 - ax) * (1.0 - ay) * f(F_U, c) + ax * (1.0 - ay) * f(F_U, c + 1u) + (1.0 - ax) * ay * f(F_U, c + NX) + ax * ay * f(F_U, c + 1u + NX));
  fx = clamp(x - 0.5, 0.0, f32(nx - 1)); fy = clamp(y, 0.0, f32(ny));
  i0 = max(min(i32(floor(fx)), nx - 2), 0); j0 = min(i32(floor(fy)), ny - 1); let bx = fx - f32(i0); let by = fy - f32(j0);
  c = cc(i0, j0);
  let v = P.ih * ((1.0 - bx) * (1.0 - by) * f(F_V, c) + bx * (1.0 - by) * f(F_V, c + 1u) + (1.0 - bx) * by * f(F_V, c + NX) + bx * by * f(F_V, c + 1u + NX));
  return vec2f(u, v);
}
// the nodes of band cells, traced back over the step (midpoint rule)
@compute @workgroup_size(64) fn trace(@builtin(global_invocation_id) id: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); let k = i32(id.x); if (k >= (nx + 1) * (ny + 1)) { return; }
  let I = k % (nx + 1); let J = k / (nx + 1); let kn = u32(J * (nx + 1) + I);
  var need = false;
  for (var dj = -1; dj <= 0; dj++) { for (var di = -1; di <= 0; di++) {
    let II = I + di; let JJ = J + dj;
    if (II >= 0 && II < nx && JJ >= 0 && JJ < ny && f(F_NEAR, cc(II, JJ)) > 0.5) { need = true; }
  } }
  var p = vec2f(f32(I), f32(J));
  if (need) {
    let dt = S[S_DT]; let v1 = velAt(p.x, p.y); let q = p - 0.5 * dt * v1; let v2 = velAt(q.x, q.y);
    p = clamp(p - dt * v2, vec2f(0.0), vec2f(f32(nx), f32(ny)));
  }
  fs(F_TX, kn, p.x); fs(F_TY, kn, p.y);
}
// liquid and dye areas of a polygon (local coordinates around o), split cell by cell and cut by the planes
fn accPoly(poly: ptr<function, array<vec2f, 16>>, n: u32, o: vec2f) -> vec2f {
  let nx = i32(P.nx); let ny = i32(P.ny);
  var lo = vec2f(1e9); var hi = vec2f(-1e9);
  for (var k = 0u; k < n; k++) { lo = min(lo, (*poly)[k]); hi = max(hi, (*poly)[k]); }
  lo += o; hi += o;
  let i0 = max(0, i32(floor(lo.x))); let i1 = min(nx - 1, i32(ceil(hi.x)) - 1);
  let j0 = max(0, i32(floor(lo.y))); let j1 = min(ny - 1, i32(ceil(hi.y)) - 1);
  var r: array<vec2f, 16>; var t: array<vec2f, 16>; var col: array<vec2f, 16>; var e: array<vec2f, 16>; var pc: array<vec2f, 16>; var q: array<vec2f, 16>;
  for (var k = 0u; k < n; k++) { r[k] = (*poly)[k]; }
  var m = n; var acc = vec2f(0.0);
  for (var I = i0; I <= i1 && m >= 3u; I++) {
    var mc = 0u; let xl = f32(I + 1) - o.x;
    if (I < i1) { mc = clipP(&r, m, 1.0, 0.0, xl, &col); m = clipP(&r, m, -1.0, 0.0, -xl, &t); r = t; }
    else { mc = m; col = r; m = 0u; }
    if (mc < 3u) { continue; }
    e = col; var me = mc;
    for (var J = j0; J <= j1 && me >= 3u; J++) {
      var mp = 0u; let yl = f32(J + 1) - o.y;
      if (J < j1) { mp = clipP(&e, me, 0.0, 1.0, yl, &pc); me = clipP(&e, me, 0.0, -1.0, -yl, &t); e = t; }
      else { mp = me; pc = e; me = 0u; }
      if (mp < 3u) { continue; }
      let c = cc(I, J); let v = f(F_VF, c); if (v <= EPS) { continue; }
      var Lq = areaP(&pc, mp);
      if (v < 1.0 - EPS) {
        let nX = f(F_PNX, c); let nY = f(F_PNY, c);
        let kk = f(F_PD, c) + nX * (f32(I) + 0.5 - o.x) + nY * (f32(J) + 0.5 - o.y);
        let mq = clipP(&pc, mp, nX, nY, kk, &q);
        Lq = select(0.0, areaP(&q, mq), mq >= 3u);
      }
      acc += vec2f(Lq, Lq * f(F_D, c));
    }
  }
  return acc;
}
// the liquid (and dye) through a face with nodes a, b: the polygon of the face and the two traced
// nodes, with one more vertex that makes its area dt*u_f/h exactly
fn faceFlux(ax: i32, ay: i32, bx: i32, by: i32, ex: f32, ey: f32, goal: f32) -> vec2f {
  let n1 = P.nx + 1u; let ka = u32(ay) * n1 + u32(ax); let kb = u32(by) * n1 + u32(bx);
  let o = vec2f(f32(ax), f32(ay));
  let A = vec2f(f(F_TX, ka), f(F_TY, ka)) - o; let B = vec2f(f(F_TX, kb), f(F_TY, kb)) - o;
  var X: array<vec2f, 16>;
  X[0] = vec2f(0.0); X[1] = vec2f(f32(bx), f32(by)) - o; X[2] = B; X[4] = A;
  let mid = 0.5 * (A + B);
  X[3] = mid; let a0 = areaP(&X, 5u);
  X[3] = mid + vec2f(ex, ey); let kk = areaP(&X, 5u) - a0;
  var s = 0.0; if (abs(kk) > 1e-12) { s = (goal - a0) / kk; }
  X[3] = mid + s * vec2f(ex, ey);
  return accPoly(&X, 5u, o);
}
// dye on a pure-liquid face: second-order upwind, van Leer limited
fn dyeFace(cu: u32, cd: u32, cuu: u32) -> f32 {
  let du = f(F_D, cu); let dd = f(F_D, cd); let g = dd - du;
  if (f(F_VF, cuu) >= 1.0 - EPS && abs(g) > 1e-12) { let r = (du - f(F_D, cuu)) / g; let psi = (r + abs(r)) / (1.0 + abs(r)); return du + 0.5 * psi * g; }
  return du;
}
@compute @workgroup_size(64) fn flux(@builtin(global_invocation_id) id: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); let k = i32(id.x); if (k >= (nx + 1) * (ny + 1)) { return; }
  let I = k % (nx + 1); let J = k / (nx + 1); let c = cc(I, J); let NX = P.NX; let dt = S[S_DT];
  if (I >= 1 && I <= nx - 1 && J < ny) {
    let T = dt * f(F_U, c) * P.ih; fs(F_FTX, c, T);
    if (T == 0.0) { fs(F_FLX, c, 0.0); fs(F_FDX, c, 0.0); }
    else if (f(F_NEAR, c) > 0.5 || f(F_NEAR, c - 1u) > 0.5) { let a = faceFlux(I, J, I, J + 1, 1.0, 0.0, T); fs(F_FLX, c, a.x); fs(F_FDX, c, a.y); }
    else {
      let p = f(F_CLS, c); fs(F_FLX, c, p * T);
      var d = 0.0; if (p > 0.5) { d = T * select(dyeFace(c, c - 1u, c + 1u), dyeFace(c - 1u, c, c - 2u), T > 0.0); }
      fs(F_FDX, c, d);
    }
  }
  if (J >= 1 && J <= ny - 1 && I < nx) {
    let T = dt * f(F_V, c) * P.ih; fs(F_FTY, c, T);
    if (T == 0.0) { fs(F_FLY, c, 0.0); fs(F_FDY, c, 0.0); }
    else if (f(F_NEAR, c) > 0.5 || f(F_NEAR, c - NX) > 0.5) { let a = faceFlux(I + 1, J, I, J, 0.0, 1.0, T); fs(F_FLY, c, a.x); fs(F_FDY, c, a.y); }
    else {
      let p = f(F_CLS, c); fs(F_FLY, c, p * T);
      var d = 0.0; if (p > 0.5) { d = T * select(dyeFace(c, c - NX, c + NX), dyeFace(c - NX, c, c - 2u * NX), T > 0.0); }
      fs(F_FDY, c, d);
    }
  }
}
// new volume fractions and dye; the dye fades a little every step
@compute @workgroup_size(64) fn vofu(@builtin(global_invocation_id) id: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); let k = i32(id.x); if (k >= nx * ny) { return; }
  let I = k % nx; let J = k / nx; let c = cc(I, J); let NX = P.NX;
  var Lq = f(F_VF, c); var T = 1.0; var M = f(F_VF, c) * f(F_D, c);
  if (I > 0) { Lq += f(F_FLX, c); T += f(F_FTX, c); M += f(F_FDX, c); }
  if (I < nx - 1) { Lq -= f(F_FLX, c + 1u); T -= f(F_FTX, c + 1u); M -= f(F_FDX, c + 1u); }
  if (J > 0) { Lq += f(F_FLY, c); T += f(F_FTY, c); M += f(F_FDY, c); }
  if (J < ny - 1) { Lq -= f(F_FLY, c + NX); T -= f(F_FTY, c + NX); M -= f(F_FDY, c + NX); }
  var v = Lq / T; if (v < EPS) { v = 0.0; } else if (v > 1.0 - EPS) { v = 1.0; }
  fs(F_VF, c, v);
  fs(F_D, c, select(0.0, clamp(M / Lq, 0.0, 1.0), Lq > 1e-12) * S[S_FADE]);
}

// ---------- reconstruction ----------
fn ghostSrc(I: i32, J: i32) -> vec2i {
  let nx = i32(P.nx); let ny = i32(P.ny);
  var a = I; if (I < 0) { a = -1 - I; } else if (I >= nx) { a = 2 * nx - 1 - I; }
  var b = J; if (J < 0) { b = -1 - J; } else if (J >= ny) { b = 2 * ny - 1 - J; }
  return vec2i(a, b);
}
// the two rings of ghost cells mirror the tank
@compute @workgroup_size(64) fn ghostvf(@builtin(global_invocation_id) id: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); let k = i32(id.x); if (k >= (nx + 4) * (ny + 4)) { return; }
  let I = k % (nx + 4) - 2; let J = k / (nx + 4) - 2;
  if (I >= 0 && I < nx && J >= 0 && J < ny) { return; }
  let s = ghostSrc(I, J); let c = cc(I, J); let q = cc(s.x, s.y);
  fs(F_VF, c, f(F_VF, q)); fs(F_D, c, f(F_D, q));
}
// Youngs normals, the plane, its segment in the cell, the liquid in each half of the cell
@compute @workgroup_size(64) fn plic(@builtin(global_invocation_id) id: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); let k = i32(id.x); if (k >= nx * ny) { return; }
  let I = k % nx; let J = k / nx; let c = cc(I, J); let NX = P.NX; let v = f(F_VF, c);
  fs(F_SLEN, c, 0.0);
  if (v <= EPS || v >= 1.0 - EPS) {
    fs(F_PNX, c, 0.0); fs(F_PNY, c, 0.0); fs(F_PD, c, select(-1.0, 1.0, v > 0.5));
    let h = select(0.0, 1.0, v > 0.5); fs(F_HL, c, h); fs(F_HR, c, h); fs(F_HB, c, h); fs(F_HT, c, h);
    return;
  }
  let gx = (f(F_VF, c + 1u + NX) + 2.0 * f(F_VF, c + 1u) + f(F_VF, c + 1u - NX) - f(F_VF, c - 1u + NX) - 2.0 * f(F_VF, c - 1u) - f(F_VF, c - 1u - NX)) / 8.0;
  let gy = (f(F_VF, c + NX + 1u) + 2.0 * f(F_VF, c + NX) + f(F_VF, c + NX - 1u) - f(F_VF, c - NX + 1u) - 2.0 * f(F_VF, c - NX) - f(F_VF, c - NX - 1u)) / 8.0;
  let m = sqrt(gx * gx + gy * gy); var nX = 0.0; var nY = 1.0; if (m > 1e-12) { nX = -gx / m; nY = -gy / m; }
  let d = dOf(nX, nY, v); fs(F_PNX, c, nX); fs(F_PNY, c, nY); fs(F_PD, c, d);
  let p0 = vec2f(nX * d, nY * d); let tx = -nY; let ty = nX; var t0 = -2.0; var t1 = 2.0;
  if (abs(tx) > 1e-12) { var a = (-0.5 - p0.x) / tx; var b = (0.5 - p0.x) / tx; if (a > b) { let s = a; a = b; b = s; } t0 = max(t0, a); t1 = min(t1, b); }
  if (abs(ty) > 1e-12) { var a = (-0.5 - p0.y) / ty; var b = (0.5 - p0.y) / ty; if (a > b) { let s = a; a = b; b = s; } t0 = max(t0, a); t1 = min(t1, b); }
  if (t1 > t0) {
    let ccx = f32(I) + 0.5; let ccy = f32(J) + 0.5;
    fs(F_SX0, c, ccx + p0.x + t0 * tx); fs(F_SY0, c, ccy + p0.y + t0 * ty); fs(F_SX1, c, ccx + p0.x + t1 * tx); fs(F_SY1, c, ccy + p0.y + t1 * ty); fs(F_SLEN, c, t1 - t0);
  }
  fs(F_HL, c, 2.0 * liqRect(c, -0.5, 0.0, -0.5, 0.5)); fs(F_HR, c, 2.0 * liqRect(c, 0.0, 0.5, -0.5, 0.5));
  fs(F_HB, c, 2.0 * liqRect(c, -0.5, 0.5, -0.5, 0.0)); fs(F_HT, c, 2.0 * liqRect(c, -0.5, 0.5, 0.0, 0.5));
}
@compute @workgroup_size(64) fn ghostplic(@builtin(global_invocation_id) id: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); let k = i32(id.x); if (k >= (nx + 4) * (ny + 4)) { return; }
  let I = k % (nx + 4) - 2; let J = k / (nx + 4) - 2;
  if (I >= 0 && I < nx && J >= 0 && J < ny) { return; }
  let s = ghostSrc(I, J); let c = cc(I, J); let q = cc(s.x, s.y);
  let fx = select(1.0, -1.0, s.x != I); let fy = select(1.0, -1.0, s.y != J);
  fs(F_PNX, c, fx * f(F_PNX, q)); fs(F_PNY, c, fy * f(F_PNY, q)); fs(F_PD, c, f(F_PD, q)); fs(F_SLEN, c, f(F_SLEN, q));
  let sc = vec2f(f32(s.x) + 0.5, f32(s.y) + 0.5); let dc = vec2f(f32(I) + 0.5, f32(J) + 0.5);
  fs(F_SX0, c, dc.x + fx * (f(F_SX0, q) - sc.x)); fs(F_SX1, c, dc.x + fx * (f(F_SX1, q) - sc.x));
  fs(F_SY0, c, dc.y + fy * (f(F_SY0, q) - sc.y)); fs(F_SY1, c, dc.y + fy * (f(F_SY1, q) - sc.y));
  if (I >= -1 && I <= nx && J >= -1 && J <= ny) {
    let v = f(F_VF, c); var h = v; if (v <= EPS || v >= 1.0 - EPS) { h = select(0.0, 1.0, v > 0.5); }
    fs(F_HL, c, h); fs(F_HR, c, h); fs(F_HB, c, h); fs(F_HT, c, h);
  }
}
// curvature: a parabola fitted (in the integral sense) to the plane segments within 2.5 cells
@compute @workgroup_size(64) fn curv(@builtin(global_invocation_id) id: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); let k = i32(id.x); if (k >= nx * ny) { return; }
  let I = k % nx; let J = k / nx; let c = cc(I, J); let NX = i32(P.NX);
  fs(F_KAP, c, 0.0); if (f(F_SLEN, c) <= 0.0) { return; }
  let nX = f(F_PNX, c); let nY = f(F_PNY, c); let tX = -nY; let tY = nX;
  let mx = 0.5 * (f(F_SX0, c) + f(F_SX1, c)); let my = 0.5 * (f(F_SY0, c) + f(F_SY1, c));
  var m00 = 0.0; var m01 = 0.0; var m02 = 0.0; var m11 = 0.0; var m12 = 0.0; var m22 = 0.0; var b0 = 0.0; var b1 = 0.0; var b2 = 0.0; var cnt = 0;
  for (var dj = -2; dj <= 2; dj++) { for (var di = -2; di <= 2; di++) {
    let q = u32(i32(c) + di + dj * NX); if (f(F_SLEN, q) <= 0.0) { continue; }
    if (f(F_PNX, q) * nX + f(F_PNY, q) * nY < 0.25) { continue; }
    let qx = 0.5 * (f(F_SX0, q) + f(F_SX1, q)) - mx; let qy = 0.5 * (f(F_SY0, q) + f(F_SY1, q)) - my;
    let dist = sqrt(qx * qx + qy * qy) / 2.5; if (dist >= 1.0) { continue; }
    let w = (1.0 + 4.0 * dist) * pow(1.0 - dist, 4.0);
    var ta = (f(F_SX0, q) - mx) * tX + (f(F_SY0, q) - my) * tY; var ea = (f(F_SX0, q) - mx) * nX + (f(F_SY0, q) - my) * nY;
    var tb = (f(F_SX1, q) - mx) * tX + (f(F_SY1, q) - my) * tY; var eb = (f(F_SX1, q) - mx) * nX + (f(F_SY1, q) - my) * nY;
    if (tb < ta) { var s = ta; ta = tb; tb = s; s = ea; ea = eb; eb = s; }
    let Lq = tb - ta; if (Lq < 1e-6) { continue; }
    let r0 = Lq; let r1 = 0.5 * (tb * tb - ta * ta); let r2 = (tb * tb * tb - ta * ta * ta) / 3.0; let rh = 0.5 * Lq * (ea + eb);
    m00 += w * r0 * r0; m01 += w * r0 * r1; m02 += w * r0 * r2; m11 += w * r1 * r1; m12 += w * r1 * r2; m22 += w * r2 * r2;
    b0 += w * r0 * rh; b1 += w * r1 * rh; b2 += w * r2 * rh; cnt++;
  } }
  if (cnt < 3) { return; }
  let det = m00 * (m11 * m22 - m12 * m12) - m01 * (m01 * m22 - m12 * m02) + m02 * (m01 * m12 - m11 * m02);
  if (!(abs(det) > 1e-7 * (m00 * m11 * m22) + 1e-30)) { return; }
  let c1 = (m00 * (b1 * m22 - m12 * b2) - b0 * (m01 * m22 - m12 * m02) + m02 * (m01 * b2 - b1 * m02)) / det;
  let c2 = (m00 * (m11 * b2 - b1 * m12) - m01 * (m01 * b2 - b1 * m02) + b0 * (m01 * m12 - m11 * m02)) / det;
  let kp = clamp(-2.0 * c2 / pow(1.0 + c1 * c1, 1.5), -1.0, 1.0);
  fs(F_KAP, c, kp * P.ih);
}

// ---------- momentum: the NGA2 tpns upwind path, explicit viscosity ----------
// midpoint velocities, (U + Uo) / 2, read where the fluxes need them
fn um(c: u32) -> f32 { return 0.5 * (f(F_U, c) + f(F_UO, c)); }
fn vm(c: u32) -> f32 { return 0.5 * (f(F_V, c) + f(F_VO, c)); }
@compute @workgroup_size(64) fn mflux(@builtin(global_invocation_id) id: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); let k = i32(id.x); if (k >= (nx + 1) * (ny + 1)) { return; }
  let I = k % (nx + 1); let J = k / (nx + 1); let c = cc(I, J); let NX = P.NX; let ih = P.ih;
  let reps = 1e-3 * min(P.rhoL, P.rhoG);
  // shear stress at the node
  var tau = 0.0;
  if (!((I == 0 || I == nx) && (J == 0 || J == ny))) {
    let fv = 0.25 * (f(F_VF, c) + f(F_VF, c - 1u) + f(F_VF, c - NX) + f(F_VF, c - 1u - NX));
    var dudy = 0.0; var dvdx = 0.0;
    if (J == 0) { dudy = 2.0 * um(c) * ih; } else if (J == ny) { dudy = -2.0 * um(c - NX) * ih; } else { dudy = (um(c) - um(c - NX)) * ih; }
    if (I == 0) { dvdx = 2.0 * vm(c) * ih; } else if (I == nx) { dvdx = -2.0 * vm(c - 1u) * ih; } else { dvdx = (vm(c) - vm(c - 1u)) * ih; }
    if (I == 0 || I == nx) { dudy = 0.0; } if (J == 0 || J == ny) { dvdx = 0.0; }
    tau = muOf(fv) * (dudy + dvdx);
  }
  // fluxes at the cell centre
  if (I < nx && J < ny) {
    let mu = muOf(f(F_VF, c));
    let ul = um(c); let ur = um(c + 1u); let uc = 0.5 * (ul + ur);
    var wl = 0.5; var wr = 0.5; if (abs(f(F_RUO, c + 1u) - f(F_RUO, c)) > reps) { if (uc >= 0.0) { wl = 1.0; wr = 0.0; } else { wl = 0.0; wr = 1.0; } }
    let rh = wl * f(F_RUO, c) + wr * f(F_RUO, c + 1u); let uh = wl * ul + wr * ur;
    fs(F_CMU, c, rh * uc); fs(F_CFU, c, -rh * uh * uc + 2.0 * mu * (ur - ul) * ih);
    let vb = vm(c); let vt = vm(c + NX); let vc = 0.5 * (vb + vt);
    var wb = 0.5; var wt = 0.5; if (abs(f(F_RVO, c + NX) - f(F_RVO, c)) > reps) { if (vc >= 0.0) { wb = 1.0; wt = 0.0; } else { wb = 0.0; wt = 1.0; } }
    let rv = wb * f(F_RVO, c) + wt * f(F_RVO, c + NX); let vh = wb * vb + wt * vt;
    fs(F_CMV, c, rv * vc); fs(F_CFV, c, -rv * vh * vc + 2.0 * mu * (vt - vb) * ih);
  }
  // y-fluxes of U momentum at the node
  if (I >= 1 && I <= nx - 1) {
    if (J == 0 || J == ny) { fs(F_KMU, c, 0.0); fs(F_KFU, c, tau); }
    else {
      let vt = 0.5 * (vm(c - 1u) + vm(c)); let ub = um(c - NX); let ut = um(c); let rb = f(F_RUO, c - NX); let rt = f(F_RUO, c);
      var wb = 0.5; var wt = 0.5; if (abs(rt - rb) > reps) { if (vt >= 0.0) { wb = 1.0; wt = 0.0; } else { wb = 0.0; wt = 1.0; } }
      let rh = wb * rb + wt * rt; let uh = wb * ub + wt * ut;
      fs(F_KMU, c, rh * vt); fs(F_KFU, c, -rh * uh * vt + tau);
    }
  }
  // x-fluxes of V momentum at the node
  if (J >= 1 && J <= ny - 1) {
    if (I == 0 || I == nx) { fs(F_KMV, c, 0.0); fs(F_KFV, c, tau); }
    else {
      let ut = 0.5 * (um(c - NX) + um(c)); let vl = vm(c - 1u); let vr = vm(c); let rl = f(F_RVO, c - 1u); let rr = f(F_RVO, c);
      var wl = 0.5; var wr = 0.5; if (abs(rr - rl) > reps) { if (ut >= 0.0) { wl = 1.0; wr = 0.0; } else { wl = 0.0; wr = 1.0; } }
      let rh = wl * rl + wr * rr; let vh = wl * vl + wr * vr;
      fs(F_KMV, c, rh * ut); fs(F_KFV, c, -rh * vh * ut + tau);
    }
  }
}
@compute @workgroup_size(64) fn mupd(@builtin(global_invocation_id) id: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); let k = i32(id.x); if (k >= (nx + 1) * (ny + 1)) { return; }
  let I = k % (nx + 1); let J = k / (nx + 1); let c = cc(I, J); let NX = P.NX; let ih = P.ih; let dt = S[S_DT];
  let rmin = 0.5 * min(P.rhoL, P.rhoG);
  if (I >= 1 && I <= nx - 1 && J < ny) {
    let r = max(rmin, f(F_RUO, c) - dt * ih * (f(F_CMU, c) - f(F_CMU, c - 1u) + f(F_KMU, c + NX) - f(F_KMU, c)));
    fs(F_RU, c, r);
    let R = ih * (f(F_CFU, c) - f(F_CFU, c - 1u) + f(F_KFU, c + NX) - f(F_KFU, c)) + r * P.gx;
    fs(F_U, c, (f(F_RUO, c) * f(F_UO, c) + dt * R) / r);
  }
  if (J >= 1 && J <= ny - 1 && I < nx) {
    let r = max(rmin, f(F_RVO, c) - dt * ih * (f(F_CMV, c) - f(F_CMV, c - NX) + f(F_KMV, c + 1u) - f(F_KMV, c)));
    fs(F_RV, c, r);
    let R = ih * (f(F_CFV, c) - f(F_CFV, c - NX) + f(F_KFV, c + 1u) - f(F_KFV, c)) + r * P.gy;
    fs(F_V, c, (f(F_RVO, c) * f(F_VO, c) + dt * R) / r);
  }
}

// ---------- the projection, with the surface-tension jump ----------
fn pjx(c: u32) -> f32 {   // on the face between c - 1 and c
  let sl = f(F_SLEN, c - 1u) + f(F_SLEN, c); var k = 0.0;
  if (sl > 0.0) { k = (f(F_SLEN, c - 1u) * f(F_KAP, c - 1u) + f(F_SLEN, c) * f(F_KAP, c)) / sl; }
  return P.sigma * k * (f(F_VF, c) - f(F_VF, c - 1u)) * P.ih;
}
fn pjy(c: u32) -> f32 {   // on the face between c - NX and c
  let NX = P.NX; let sl = f(F_SLEN, c - NX) + f(F_SLEN, c); var k = 0.0;
  if (sl > 0.0) { k = (f(F_SLEN, c - NX) * f(F_KAP, c - NX) + f(F_SLEN, c) * f(F_KAP, c)) / sl; }
  return P.sigma * k * (f(F_VF, c) - f(F_VF, c - NX)) * P.ih;
}
// the operator and the right-hand side (whose mean is removed next)
@compute @workgroup_size(256) fn rhs(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); let NX = P.NX; let dt = S[S_DT]; let h = P.h; var sum = 0.0;
  for (var k = i32(wg.x * 256u + t); k < nx * ny; k += i32(NWG * 256u)) {
    let I = k % nx; let J = k / nx; let c = cc(I, J);
    var be = 0.0; var bw = 0.0; var bn = 0.0; var bs = 0.0; var div = 0.0; var pj = 0.0;
    if (I < nx - 1) { be = 1.0 / f(F_RU, c + 1u); div += f(F_U, c + 1u); pj += be * pjx(c + 1u); }
    if (I > 0) { bw = 1.0 / f(F_RU, c); div -= f(F_U, c); let p = pjx(c); pj -= bw * p; fs(F_PJX, c, p); }
    if (J < ny - 1) { bn = 1.0 / f(F_RV, c + NX); div += f(F_V, c + NX); pj += bn * pjy(c + NX); }
    if (J > 0) { bs = 1.0 / f(F_RV, c); div -= f(F_V, c); let p = pjy(c); pj -= bs * p; fs(F_PJY, c, p); }
    let ad = be + bw + bn + bs;   // singular (no cell pinned): b has zero mean, and PCG keeps the constant out
    fs(F_AD, c, ad); fs(F_AE, c, -be); fs(F_AN, c, -bn); fs(F_ID0, c, select(0.0, 1.0 / ad, ad > 0.0));
    let b = -(h / dt) * div - h * pj; fs(F_BB, c, b); sum += b;
  }
  let s = wsum(t, sum); if (t == 0u) { S[PD + wg.x] = s; }
}
fn Ax(k: u32, c: u32) -> f32 {   // the operator on field k, at cell c
  let NX = P.NX;
  return f(F_AD, c) * f(k, c) + f(F_AE, c) * f(k, c + 1u) + f(F_AE, c - 1u) * f(k, c - 1u) + f(F_AN, c) * f(k, c + NX) + f(F_AN, c - NX) * f(k, c - NX);
}
// PCG, from the previous pressure: the right-hand side without its mean, the first residual, and the
// largest of each (the tolerance is relative to the first)
@compute @workgroup_size(256) fn pinit(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  let mean = psum(PD, NWG, t) / f32(P.nx * P.ny);
  if (wg.x == 0u && t == 0u) { S[S_PROJ] = S[S_PROJ] + 1.0; }
  let nx = i32(P.nx); let ny = i32(P.ny); var mx = 0.0; var mb = 0.0;
  for (var k = i32(wg.x * 256u + t); k < nx * ny; k += i32(NWG * 256u)) {
    let c = cc(k % nx, k / nx); let b = f(F_BB, c) - mean; let r = b - Ax(F_PHI, c); fs(F_R, c, r); mx = max(mx, abs(r)); mb = max(mb, abs(b));
  }
  let m = wmax(t, mx); let n = wmax(t, mb); if (t == 0u) { S[PC + wg.x] = m; S[PE + wg.x] = n; }
}
// after the preconditioner: converged yet? (then this and the next iterations step by zero); the new
// direction, from the preconditioned residual (level 0's y, Q) without its mean (the constant is not
// part of the solution)
@compute @workgroup_size(256) fn upds(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  let rmax = pmax(PC, NWG, t); let tol = pmax(PE, NWG, t) * P.tol; let sn = psum(PA, P.npart0, t); let zbar = psum(PF, P.npart0, t) / f32(P.nx * P.ny); let it = QQ.it;
  let done = rmax < tol;
  var be = 0.0; if (it > 0u && abs(S[S_SIG + it - 1u]) > 1e-30) { be = sn / S[S_SIG + it - 1u]; } if (!(abs(be) < 1e20)) { be = 0.0; }
  if (wg.x == 0u && t == 0u) { S[S_SIG + it] = sn; S[S_DONE] = select(0.0, 1.0, done); if (!done) { S[S_ITS] = S[S_ITS] + 1.0; } }
  let nx = i32(P.nx); let ny = i32(P.ny);
  for (var k = i32(wg.x * 256u + t); k < nx * ny; k += i32(NWG * 256u)) { let c = cc(k % nx, k / nx); fs(F_SS, c, f(F_Q, c) - zbar + be * f(F_SS, c)); }
}
@compute @workgroup_size(256) fn matvec(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); var s = 0.0;
  for (var k = i32(wg.x * 256u + t); k < nx * ny; k += i32(NWG * 256u)) { let c = cc(k % nx, k / nx); let q = Ax(F_SS, c); fs(F_Q, c, q); s += q * f(F_SS, c); }
  let r = wsum(t, s); if (t == 0u) { S[PB + wg.x] = r; }
}
@compute @workgroup_size(256) fn updxr(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  let sq = psum(PB, NWG, t);
  // no step once converged, and none that single precision cannot take (no positive curvature, or not finite)
  var al = 0.0; if (S[S_DONE] < 0.5 && sq > 1e-30) { al = S[S_SIG + QQ.it] / sq; } if (!(abs(al) < 1e20)) { al = 0.0; }
  let nx = i32(P.nx); let ny = i32(P.ny); var mx = 0.0;
  for (var k = i32(wg.x * 256u + t); k < nx * ny; k += i32(NWG * 256u)) {
    let c = cc(k % nx, k / nx); fs(F_PHI, c, f(F_PHI, c) + al * f(F_SS, c)); let r = f(F_R, c) - al * f(F_Q, c); fs(F_R, c, r); mx = max(mx, abs(r));
  }
  let m = wmax(t, mx); if (t == 0u) { S[PC + wg.x] = m; }
}
@compute @workgroup_size(64) fn correct(@builtin(global_invocation_id) id: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); let k = i32(id.x); if (k >= (nx + 1) * (ny + 1)) { return; }
  let I = k % (nx + 1); let J = k / (nx + 1); let c = cc(I, J); let NX = P.NX; let dt = S[S_DT]; let ih = P.ih;
  if (I >= 1 && I <= nx - 1 && J < ny) { fs(F_U, c, f(F_U, c) - dt / f(F_RU, c) * ((f(F_PHI, c) - f(F_PHI, c - 1u)) * ih - f(F_PJX, c))); }
  if (J >= 1 && J <= ny - 1 && I < nx) { fs(F_V, c, f(F_V, c) - dt / f(F_RV, c) * ((f(F_PHI, c) - f(F_PHI, c - NX)) * ih - f(F_PJY, c))); }
}

// ---------- the multigrid preconditioner: aggregation of 2x2 cells, as on the CPU ----------
// y receives the post-smoothing; cx is where the next finer level reads this level's correction (y for
// the tiled levels, x for the small ones)
struct Lv { n: u32, m: u32, P: u32, o: u32, d: u32, id: u32, e: u32, u: u32, x: u32, b: u32, tx: u32, y: u32, cx: u32 };
fn lv(l: u32) -> Lv { let q = 16u * l; return Lv(A[q], A[q + 1u], A[q + 2u], A[q + 3u], A[q + 4u], A[q + 5u], A[q + 6u], A[q + 7u], A[q + 8u], A[q + 9u], A[q + 10u], A[q + 11u], A[q + 12u]); }
fn lk(v: Lv, i: u32, j: u32) -> u32 { return v.o + i + j * v.P; }
fn gsAt(v: Lv, k: u32) -> f32 {
  return (F[v.b + k] - F[v.e + k - 1u] * F[v.x + k - 1u] - F[v.e + k] * F[v.x + k + 1u] - F[v.u + k - v.P] * F[v.x + k - v.P] - F[v.u + k] * F[v.x + k + v.P]) * F[v.id + k];
}
fn resAt(v: Lv, k: u32) -> f32 {
  return F[v.b + k] - F[v.d + k] * F[v.x + k] - F[v.e + k - 1u] * F[v.x + k - 1u] - F[v.e + k] * F[v.x + k + 1u] - F[v.u + k - v.P] * F[v.x + k - v.P] - F[v.u + k] * F[v.x + k + v.P];
}
// the coarse operator from the fine one
@compute @workgroup_size(64) fn setupc(@builtin(global_invocation_id) id: vec3u) {
  let v = lv(QQ.lev); let w = lv(QQ.lev + 1u); let t = id.x; if (t >= w.n * w.m) { return; }
  let I = t % w.n; let J = t / w.n; var d = 0.0; var e = 0.0; var u = 0.0;
  for (var b = 0u; b < 2u; b++) { for (var a = 0u; a < 2u; a++) {
    let i = 2u * I + a; let j = 2u * J + b; if (i >= v.n || j >= v.m) { continue; }
    let k = lk(v, i, j); d += F[v.d + k];
    if (a == 0u) { d += 2.0 * F[v.e + k]; } else { e += F[v.e + k]; }
    if (b == 0u) { d += 2.0 * F[v.u + k]; } else { u += F[v.u + k]; }
  } }
  let K = lk(w, I, J); F[w.d + K] = d; F[w.e + K] = e; F[w.u + K] = u; F[w.id + K] = select(0.0, 1.0 / d, d > 0.0);
}
// the fine residual, summed over each 2x2 block: the coarse right-hand side
@compute @workgroup_size(64) fn restr(@builtin(global_invocation_id) id: vec3u) {
  let v = lv(QQ.lev); let w = lv(QQ.lev + 1u); let t = id.x; if (t >= w.n * w.m) { return; }
  let I = t % w.n; let J = t / w.n; var s = 0.0;
  for (var b = 0u; b < 2u; b++) { for (var a = 0u; a < 2u; a++) {
    let i = 2u * I + a; let j = 2u * J + b; if (i < v.n && j < v.m) { s += resAt(v, lk(v, i, j)); }
  } }
  F[w.b + lk(w, I, J)] = s;
}
// smoothing on 16x16 tiles in workgroup memory, all the red-black sweeps in one pass. Each tile also
// sweeps a border two cells wide per sweep (as far as a sweep carries) inside a frozen ring, so its
// own cells come out exactly as global red-black Gauss-Seidel would leave them. Before the coarse
// correction from zero, red first, into x; after it, from x with the doubled correction added as the
// tile loads, black first, into y (a tile writing x would hand its neighbours, still loading, cells
// already corrected and smoothed): the two are adjoint, so the preconditioner stays symmetric
const TW = ${16 + 4 * NU}u; const EW = ${18 + 4 * NU}u; const OFF = ${2 * NU + 1}; const RQ = ${Math.ceil((16 + 4 * NU) ** 2 / 256)}u;   // swept width, with the ring, offset, cells per thread
var<workgroup> tx: array<f32, ${(18 + 4 * NU) ** 2}>;   // the tile, its border (two cells per sweep) and the frozen ring
fn tileSmooth(v: Lv, w: Lv, t: u32, wg: vec3u, post: bool) -> vec2f {
  let i0 = i32(wg.x * 16u) - OFF; let j0 = i32(wg.y * 16u) - OFF;
  for (var q = t; q < EW * EW; q += 256u) {
    let i = i0 + i32(q % EW); let j = j0 + i32(q / EW); var x = 0.0;
    if (post && i >= 0 && j >= 0 && u32(i) < v.n && u32(j) < v.m) { x = F[v.x + lk(v, u32(i), u32(j))] + OMEGA * F[w.cx + lk(w, u32(i) / 2u, u32(j) / 2u)]; }
    tx[q] = x;
  }
  workgroupBarrier();
  // this thread's cells of those swept, with their coefficients
  var sq: array<u32, RQ>; var on: array<bool, RQ>; var red: array<bool, RQ>;
  var bq: array<f32, RQ>; var iq: array<f32, RQ>; var ew: array<f32, RQ>; var ee: array<f32, RQ>; var us: array<f32, RQ>; var un: array<f32, RQ>;
  for (var r = 0u; r < RQ; r++) {
    let q = t + 256u * r; on[r] = false;
    if (q < TW * TW) {
      let li = q % TW; let lj = q / TW; let i = i0 + 1 + i32(li); let j = j0 + 1 + i32(lj); sq[r] = (lj + 1u) * EW + li + 1u;
      if (i >= 0 && j >= 0 && u32(i) < v.n && u32(j) < v.m) {
        let k = lk(v, u32(i), u32(j)); on[r] = true; red[r] = (i + j) % 2 == 0;
        bq[r] = F[v.b + k]; iq[r] = F[v.id + k]; ee[r] = F[v.e + k]; ew[r] = F[v.e + k - 1u]; un[r] = F[v.u + k]; us[r] = F[v.u + k - v.P];
      }
    }
  }
  for (var sw = 0u; sw < 2u * NU; sw++) {
    let redNow = (sw % 2u == 0u) != post;
    for (var r = 0u; r < RQ; r++) {
      if (on[r] && red[r] == redNow) { let s = sq[r]; tx[s] = (bq[r] - ew[r] * tx[s - 1u] - ee[r] * tx[s + 1u] - us[r] * tx[s - EW] - un[r] * tx[s + EW]) * iq[r]; }
    }
    workgroupBarrier();
  }
  // the tile's own cells back to the level
  let li = t % 16u; let lj = t / 16u; let i = wg.x * 16u + li; let j = wg.y * 16u + lj;
  if (i < v.n && j < v.m) { let k = lk(v, i, j); let x = tx[(lj + u32(OFF)) * EW + li + u32(OFF)]; F[select(v.x, v.y, post) + k] = x; return vec2f(x * F[v.b + k], x); }
  return vec2f(0.0);
}
@compute @workgroup_size(256) fn tpre(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  let v = lv(QQ.lev); _ = tileSmooth(v, v, t, wg, false);
}
@compute @workgroup_size(256) fn tpost(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  let v = lv(QQ.lev); let w = lv(QQ.lev + 1u);
  let zr = tileSmooth(v, w, t, wg, true);
  if (QQ.lev == 0u) {   // r.z and the sum of z, for PCG
    let a = wsum(t, zr.x); let b = wsum(t, zr.y); if (t == 0u) { S[PA + wg.y * v.tx + wg.x] = a; S[PF + wg.y * v.tx + wg.x] = b; }
  }
}
// the small levels, cycled in one workgroup: down with three sweeps and restriction, twenty symmetric
// sweeps on the coarsest, up with the doubled correction and three sweeps
fn sweepAll(v: Lv, t: u32, color: u32) {
  for (var q = t; q < v.n * v.m; q += 256u) { let i = q % v.n; let j = q / v.n; if ((i + j) % 2u == color) { let k = lk(v, i, j); F[v.x + k] = gsAt(v, k); } }
  storageBarrier();
}
@compute @workgroup_size(256) fn small(@builtin(local_invocation_index) t: u32) {
  let nl = P.nlev;
  for (var l = P.s0; l < nl; l++) {
    let v = lv(l);
    for (var q = t; q < v.n * v.m; q += 256u) { F[v.x + lk(v, q % v.n, q / v.n)] = 0.0; }
    storageBarrier();
    if (l == nl - 1u) {
      for (var s = 0u; s < 20u; s++) { sweepAll(v, t, 0u); sweepAll(v, t, 1u); sweepAll(v, t, 1u); sweepAll(v, t, 0u); }
    } else {
      for (var s = 0u; s < NU; s++) { sweepAll(v, t, 0u); sweepAll(v, t, 1u); }
      let w = lv(l + 1u);
      for (var q = t; q < w.n * w.m; q += 256u) {
        let I = q % w.n; let J = q / w.n; var r = 0.0;
        for (var b = 0u; b < 2u; b++) { for (var a = 0u; a < 2u; a++) { let i = 2u * I + a; let j = 2u * J + b; if (i < v.n && j < v.m) { r += resAt(v, lk(v, i, j)); } } }
        F[w.b + lk(w, I, J)] = r;
      }
      storageBarrier();
    }
  }
  for (var l = nl - 1u; l > P.s0; l--) {
    let v = lv(l - 1u); let w = lv(l);
    for (var q = t; q < v.n * v.m; q += 256u) { let i = q % v.n; let j = q / v.n; let k = lk(v, i, j); F[v.x + k] = F[v.x + k] + OMEGA * F[w.x + lk(w, i / 2u, j / 2u)]; }
    storageBarrier();
    for (var s = 0u; s < NU; s++) { sweepAll(v, t, 1u); sweepAll(v, t, 0u); }
  }
}

// ---------- a drop (or a bubble) at the pointer ----------
@compute @workgroup_size(64) fn disc(@builtin(global_invocation_id) id: vec3u) {
  let nx = i32(P.nx); let ny = i32(P.ny); let k = i32(id.x); if (k >= (nx + 1) * (ny + 1)) { return; }
  let I = k % (nx + 1); let J = k / (nx + 1); let c = cc(I, J);
  let cx = QQ.disc.x; let cy = QQ.disc.y; let R = QQ.disc.z; let bubble = QQ.disc.w > 0.5;
  if (I < nx && J < ny && abs(f32(I) + 0.5 - cx) < R + 1.0 && abs(f32(J) + 0.5 - cy) < R + 1.0) {
    var n = 0.0;
    for (var b = 0; b < 8; b++) { for (var a = 0; a < 8; a++) {
      let x = f32(I) + (f32(a) + 0.5) / 8.0 - cx; let y = f32(J) + (f32(b) + 0.5) / 8.0 - cy;
      if (x * x + y * y <= R * R) { n += 1.0; }
    } }
    if (n > 0.0) {
      let v0 = f(F_VF, c);
      if (bubble) { let v = v0 * (1.0 - n / 64.0); fs(F_VF, c, select(v, 0.0, v < 1e-6)); }
      else { let v = min(1.0, v0 + n / 64.0); fs(F_D, c, (v0 * f(F_D, c) + (v - v0)) / v); fs(F_VF, c, v); }
    }
  }
  if (!bubble) {
    if (I >= 1 && I <= nx - 1 && J < ny) { let x = f32(I) - cx; let y = f32(J) + 0.5 - cy; if (x * x + y * y < R * R) { fs(F_U, c, QQ.dv.x); } }
    if (J >= 1 && J <= ny - 1 && I < nx) { let x = f32(I) + 0.5 - cx; let y = f32(J) - cy; if (x * x + y * y < R * R) { fs(F_V, c, QQ.dv.y); } }
  }
}
`;
// drawing, straight from the fields, as the worker's page draws them: each cell's liquid polygon (its
// PLIC plane, or the whole cell) painted into a texture at TS texels per cell, antialiased; blurred with
// a Gaussian of 0.3 cells (two passes, mirrored at the walls); then each pixel samples it and the liquid
// is where the blurred coverage passes one half, dark, with the dye of the liquid nearby in red
const TS = 4;
const WGSL_DRAW = /* wgsl */`
struct View { w: f32, h: f32, nx: f32, ny: f32, NX: u32, NC: u32, tw: u32, th: u32, bg: vec4f };
@group(0) @binding(0) var<uniform> Vw: View;
@group(0) @binding(1) var<storage, read> F: array<f32>;
@group(0) @binding(2) var T: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var Ts: texture_2d<f32>;
@group(0) @binding(4) var Sm: sampler;
const TS = ${TS}.0;
// the liquid in each texel: 2x2 samples of the cell's plane; and the cell's dye
@compute @workgroup_size(64) fn raster(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= Vw.tw * Vw.th) { return; }
  let tx = id.x % Vw.tw; let ty = id.x / Vw.tw;
  let I = tx / ${TS}u; let J = ty / ${TS}u; let c = (J + 2u) * Vw.NX + I + 2u;
  let v = F[c]; var cov = select(0.0, 1.0, v > 0.5);
  if (v > 1e-6 && v < 1.0 - 1e-6) {
    let n = vec2f(F[2u * Vw.NC + c], F[3u * Vw.NC + c]); let d = F[4u * Vw.NC + c]; cov = 0.0;
    for (var b = 0u; b < 2u; b++) { for (var a = 0u; a < 2u; a++) {
      let p = (vec2f(f32(tx % ${TS}u) + 0.25 + 0.5 * f32(a), f32(ty % ${TS}u) + 0.25 + 0.5 * f32(b))) / TS - 0.5;
      if (dot(n, p) <= d) { cov += 0.25; }
    } }
  }
  textureStore(T, vec2u(tx, ty), vec4f(cov, cov * F[Vw.NC + c], 0.0, 1.0));
}
// the Gaussian, along x then y, the texels mirrored at the walls (as the page mirrored the tank)
fn mirror(i: i32, n: i32) -> i32 { if (i < 0) { return -1 - i; } if (i >= n) { return 2 * n - 1 - i; } return i; }
fn blur(id: u32, dir: vec2i) {
  if (id >= Vw.tw * Vw.th) { return; }
  let p = vec2i(i32(id % Vw.tw), i32(id / Vw.tw)); let sg = 0.3 * TS; var s = vec4f(0.0); var wt = 0.0;
  for (var k = -4; k <= 4; k++) {
    let w = exp(-f32(k * k) / (2.0 * sg * sg)); let q = p + k * dir;
    s += w * textureLoad(Ts, vec2i(mirror(q.x, i32(Vw.tw)), mirror(q.y, i32(Vw.th))), 0); wt += w;
  }
  textureStore(T, vec2u(p), s / wt);
}
@compute @workgroup_size(64) fn blurx(@builtin(global_invocation_id) id: vec3u) { blur(id.x, vec2i(1, 0)); }
@compute @workgroup_size(64) fn blury(@builtin(global_invocation_id) id: vec3u) { blur(id.x, vec2i(0, 1)); }
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0)); return vec4f(p[i], 0.0, 1.0);
}
@fragment fn fs(@builtin(position) q: vec4f) -> @location(0) vec4f {
  let s = textureSample(Ts, Sm, vec2f(q.x / Vw.w, 1.0 - q.y / Vw.h));
  let cov = s.r; let t = select(0.0, clamp(s.g / cov, 0.0, 1.0), cov > 1e-3);
  let aa = max(fwidth(cov), 1e-4);
  let L = smoothstep(0.5 - aa, 0.5 + aa, cov);
  let liq = vec3f(22.0 + 178.0 * t, 22.0, 22.0 + 24.0 * t) / 255.0;
  return vec4f(mix(Vw.bg.rgb, liq, L), 1.0);
}
`;
const ENTRIES = ['dtk', 'save', 'band1', 'band2', 'trace', 'flux', 'vofu', 'ghostvf', 'plic', 'ghostplic', 'curv', 'mflux', 'mupd',
  'rhs', 'pinit', 'upds', 'matvec', 'updxr', 'correct', 'setupc', 'restr', 'tpre', 'tpost', 'small', 'disc'];

// Start the solver on the graphics processor: resolves to an object that behaves like the worker,
// or to null when there is no WebGPU or a shader does not compile (the page then uses the worker)
window.SplashGPU = async function (canvas) {
  if (!navigator.gpu) return null;
  let dev;
  try {
    const ad = await navigator.gpu.requestAdapter({powerPreference: 'high-performance'}); if (!ad) return null;
    dev = await ad.requestDevice();
    const mod = dev.createShaderModule({code: WGSL});
    const err = (await mod.getCompilationInfo()).messages.find(m => m.type === 'error');
    if (err) { console.error('Splash it: shader line', err.lineNum, err.message); return null; }
    var bgl = dev.createBindGroupLayout({entries: [0, 1, 2, 3, 4].map(b => ({binding: b, visibility: GPUShaderStage.COMPUTE, buffer: {type: b === 0 || b === 3 ? 'uniform' : 'storage'}}))});
    const layout = dev.createPipelineLayout({bindGroupLayouts: [bgl]});
    var pipes = {};
    for (const e of ENTRIES) pipes[e] = await dev.createComputePipelineAsync({layout, compute: {module: mod, entryPoint: e}});
    var ctx = canvas.getContext('webgpu'), fmtTex = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({device: dev, format: fmtTex, alphaMode: 'opaque'});
    const dm = dev.createShaderModule({code: WGSL_DRAW});
    const derr = (await dm.getCompilationInfo()).messages.find(m => m.type === 'error');
    if (derr) { console.error('Splash it: drawing shader line', derr.lineNum, derr.message); return null; }
    var drawPipe = await dev.createRenderPipelineAsync({layout: 'auto', vertex: {module: dm, entryPoint: 'vs'}, fragment: {module: dm, entryPoint: 'fs', targets: [{format: fmtTex}]}});
    var rpipe = {}; for (const e of ['raster', 'blurx', 'blury']) rpipe[e] = await dev.createComputePipelineAsync({layout: 'auto', compute: {module: dm, entryPoint: e}});
    var sampler = dev.createSampler({magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge'});
  } catch (e) { console.error('Splash it: no GPU solver,', e.message || e); return null; }

  const api = {onmessage: null, failed: false};
  const emit = m => { if (api.onmessage) api.onmessage({data: m}); };
  dev.addEventListener('uncapturederror', e => { console.error('Splash it:', e.error.message); if (!api.failed) { api.failed = true; emit({t: 'failed'}); } });
  dev.lost.then(i => { if (i.reason !== 'destroyed' && !api.failed) { api.failed = true; emit({t: 'failed'}); } });

  const H = 0.1, POOL = 0.013, TARGET = 4, FADE = 1.5;
  let G = null;            // the grid and its buffers
  let gen = 0, visc = 1, sten = 1, gx = 0, gy = -9.81, running = true, raf = 0;
  let pending = [];        // drops and bubbles waiting for the next frame
  const U32 = GPUBufferUsage;

  function build(nx, ny) {   // the grid and its buffers, with the pool at rest
    if (G) for (const b of G.bufs) b.destroy();
    const NX = nx + 4, NY = ny + 4, NC = NX * NY, h = H / ny;
    // the multigrid levels: level 0 is the pressure system itself, in place (x = Z, b = R, and y = Q, free
    // during the V-cycle); levels from s0 on are small. The tiled levels post-smooth from x into y, and the
    // next finer level reads the correction from cx: y on a tiled level, x on a small one
    const lv = [{n: nx, m: ny}]; for (let n = nx, m = ny; !(n * m <= 64 || (n < 4 && m < 4));) { n = Math.ceil(n / 2); m = Math.ceil(m / 2); lv.push({n, m}); }
    let s0 = lv.findIndex(q => q.n * q.m <= SMALL); if (s0 < 1) s0 = 1;
    let top = FIELDS.length * NC;
    lv.forEach((q, l) => {
      q.tx = Math.ceil(q.n / 16); q.ty = Math.ceil(q.m / 16);
      if (l === 0) Object.assign(q, {P: NX, o: 2 * NX + 2, d: FI.AD * NC, id: FI.ID0 * NC, e: FI.AE * NC, u: FI.AN * NC, x: FI.Z * NC, b: FI.R * NC, y: FI.Q * NC});
      else { const Pp = q.n + 2, sz = Pp * (q.m + 2); Object.assign(q, {P: Pp, o: Pp + 1}); for (const a of ['d', 'id', 'e', 'u', 'x', 'b', 'y']) { q[a] = top; top += sz; } }
      q.cx = l < s0 ? q.y : q.x;
    });
    const bufs = [], mk = (size, usage) => { const b = dev.createBuffer({size, usage}); bufs.push(b); return b; };
    const Fb = mk(4 * top, U32.STORAGE | U32.COPY_SRC | U32.COPY_DST), Sb = mk(4 * 4096, U32.STORAGE | U32.COPY_SRC | U32.COPY_DST);
    const Pb = mk(80, U32.UNIFORM | U32.COPY_DST);
    const table = new Uint32Array(16 * lv.length); lv.forEach((q, l) => table.set([q.n, q.m, q.P, q.o, q.d, q.id, q.e, q.u, q.x, q.b, q.tx, q.y, q.cx], 16 * l));
    const Ab = mk(table.byteLength, U32.STORAGE | U32.COPY_DST); dev.queue.writeBuffer(Ab, 0, table);
    // the per-dispatch uniforms: slice 0 for the drops, 1 + l for level l, 1 + levels + k for PCG iteration k
    const NIT = Math.max(...ITERS), nsl = 1 + lv.length + NIT, Qd = new Uint32Array(64 * nsl);
    lv.forEach((q, l) => { Qd[64 * (1 + l)] = l; });
    for (let k = 0; k < NIT; k++) Qd[64 * (1 + lv.length + k) + 1] = k;
    const Qb = mk(256 * nsl, U32.UNIFORM | U32.COPY_DST); dev.queue.writeBuffer(Qb, 0, Qd);
    const bg = slice => dev.createBindGroup({layout: bgl, entries: [
      {binding: 0, resource: {buffer: Pb}}, {binding: 1, resource: {buffer: Fb}}, {binding: 2, resource: {buffer: Sb}},
      {binding: 3, resource: {buffer: Qb, offset: 256 * slice, size: 256}}, {binding: 4, resource: {buffer: Ab}}]});
    const BG = {def: bg(0), lv: lv.map((q, l) => bg(1 + l)), it: Array.from({length: NIT}, (_, k) => bg(1 + lv.length + k))};
    // what comes back: the scalars every frame, the volume fractions now and then (for presses in the water)
    const reads = Array.from({length: NREAD}, () => ({buf: mk(64 * 4, U32.MAP_READ | U32.COPY_DST), busy: false}));
    const vfRead = {buf: mk(4 * NC, U32.MAP_READ | U32.COPY_DST), busy: false, last: -1e9};
    const Vb = mk(48, U32.UNIFORM | U32.COPY_DST);
    // the drawing's two textures (the painted liquid, and the blur's half-way)
    const tw = nx * TS, th = ny * TS, tusage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
    const TA = dev.createTexture({size: [tw, th], format: 'rgba16float', usage: tusage}), TB = dev.createTexture({size: [tw, th], format: 'rgba16float', usage: tusage}); bufs.push(TA, TB);
    const rbg = (e, ents) => dev.createBindGroup({layout: rpipe[e].getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: Vb}}, ...ents]});
    const drawBGs = {raster: rbg('raster', [{binding: 1, resource: {buffer: Fb, size: 20 * NC}}, {binding: 2, resource: TA.createView()}]),
      blurx: rbg('blurx', [{binding: 2, resource: TB.createView()}, {binding: 3, resource: TA.createView()}]),
      blury: rbg('blury', [{binding: 2, resource: TA.createView()}, {binding: 3, resource: TB.createView()}])};
    const drawBG = dev.createBindGroup({layout: drawPipe.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: Vb}}, {binding: 3, resource: TA.createView()}, {binding: 4, resource: sampler}]});
    G = {nx, ny, NX, NC, h, W: nx * h, lv, s0, Fb, Sb, Pb, Qb, Ab, BG, bufs, reads, vfRead, Vb, drawBG, drawBGs, tw, th, cw: 0, chh: 0, dtEst: 1e-3, ahead: 0, cap: 4, adj: 1, ivals: [], disp: 1 / 60, nf: 0, bench: 2,
      last: 0, frames: 0, waits: 0, gpuMs: 0, winReal: 0, winSim: 0, winFrames: 0, winSteps: 0, ratio: TARGET, dbg: ''};
    params();
    // the pool, at rest
    const VF = new Float32Array(NC);
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) VF[(J + 2) * NX + I + 2] = Math.min(1, Math.max(0, (POOL - J * h) / h));
    dev.queue.writeBuffer(Fb, 0, VF);
    const enc = dev.createCommandEncoder(), pass = enc.beginComputePass(); reconstruct(pass); pass.end(); dev.queue.submit([enc.finish()]);
  }
  // The grid: what the page asks for, unless this GPU is too slow for it. Each new grid first times its
  // step (forty in one batch, less an empty submission's turnaround); if a big splash would then play
  // more than about six times slower than real time, the grid steps down (by a sixth, to half at most)
  let scale = 1;   // the share of the rows the page asks for, kept for later grids
  async function make(nx0, ny0) {
    const myGen = gen; let ny = Math.max(Math.round(ny0 * scale), Math.ceil(ny0 / 2));
    for (;;) {
      build(Math.max(16, Math.round(nx0 * ny / ny0)), ny); G.benching = true;
      const b = await bench(); if (myGen !== gen || api.failed) return;
      G.bench = b;
      // a big splash: steps of about 0.3 ms at 96 rows (the CFL limit), proportionally shorter on finer grids;
      // 80% of the GPU's time in steps
      const slow = 1 / (0.8 / (b / 1000) * 0.3e-3 * 96 / ny), next = Math.round(ny * 5 / 6);
      if (slow <= 6 || next < ny0 / 2) break;
      ny = next; scale = ny / ny0;
    }
    G.benching = false; G.last = 0;
    emit({t: 'init', gen, nx: G.nx, ny: G.ny, h: G.h, W: G.W, NX: G.NX, G: 2});
    kick();
  }
  async function bench() {
    const run = async n => { await dev.queue.onSubmittedWorkDone(); const t0 = performance.now();
      const e = dev.createCommandEncoder(); if (n) { const p = e.beginComputePass(); for (let k = 0; k < n; k++) step(p); p.end(); }
      dev.queue.submit([e.finish()]); await dev.queue.onSubmittedWorkDone(); return performance.now() - t0; };
    await run(5); const t0 = await run(0), t = await run(40);
    // and back to the pool at rest
    const VF = new Float32Array(G.NC);
    for (let J = 0; J < G.ny; J++) for (let I = 0; I < G.nx; I++) VF[(J + 2) * G.NX + I + 2] = Math.min(1, Math.max(0, (POOL - J * G.h) / G.h));
    dev.queue.writeBuffer(G.Fb, 0, new Float32Array(FIELDS.length * G.NC)); dev.queue.writeBuffer(G.Fb, 0, VF); dev.queue.writeBuffer(G.Sb, 0, new Float32Array(4096));
    const e = dev.createCommandEncoder(), p = e.beginComputePass(); reconstruct(p); p.end(); dev.queue.submit([e.finish()]);
    return Math.max(0.05, (t - t0) / 40);
  }
  function params() {
    if (!G) return;
    const p = new ArrayBuffer(80), u = new Uint32Array(p), f = new Float32Array(p);
    u[0] = G.nx; u[1] = G.ny; u[2] = G.NX; u[3] = G.NC;
    f[4] = G.h; f[5] = 1 / G.h; f[6] = 1000; f[7] = 1.2; f[8] = 1e-3 * visc; f[9] = 1.8e-5; f[10] = 0.072 * sten; f[11] = gx;
    f[12] = gy; f[13] = 0.004; f[14] = FADE; f[15] = 1e-3;
    u[16] = G.lv.length; u[17] = G.s0; u[18] = G.lv[0].tx * G.lv[0].ty;
    dev.queue.writeBuffer(G.Pb, 0, p);
  }
  // ---------- encoding ----------
  const wg = n => Math.ceil(n / 64);
  function D(pass, e, n, g, ny = 1) {   // (a pipeline or bind group already set is not set again)
    const p = pipes[e], b = g || G.BG.def;
    if (pass._p !== p) { pass.setPipeline(p); pass._p = p; } if (pass._b !== b) { pass.setBindGroup(0, b); pass._b = b; }
    pass.dispatchWorkgroups(n, ny);
  }
  function reconstruct(pass) {
    const all = wg((G.nx + 4) * (G.ny + 4)), cells = wg(G.nx * G.ny);
    D(pass, 'ghostvf', all); D(pass, 'plic', cells); D(pass, 'ghostplic', all); D(pass, 'curv', cells);
  }
  function vcycle(pass) {
    const lv = G.lv;
    for (let l = 0; l < G.s0; l++) { D(pass, 'tpre', lv[l].tx, G.BG.lv[l], lv[l].ty); D(pass, 'restr', wg(lv[l + 1].n * lv[l + 1].m), G.BG.lv[l]); }
    D(pass, 'small', 1);
    for (let l = G.s0 - 1; l >= 0; l--) D(pass, 'tpost', lv[l].tx, G.BG.lv[l], lv[l].ty);
  }
  function project(pass, iters) {
    D(pass, 'rhs', NWG);
    for (let l = 0; l < G.lv.length - 1; l++) D(pass, 'setupc', wg(G.lv[l + 1].n * G.lv[l + 1].m), G.BG.lv[l]);
    D(pass, 'pinit', NWG);
    for (let k = 0; k < iters; k++) { vcycle(pass); D(pass, 'upds', NWG, G.BG.it[k]); D(pass, 'matvec', NWG); D(pass, 'updxr', NWG, G.BG.it[k]); }
    D(pass, 'correct', wg((G.nx + 1) * (G.ny + 1)));
  }
  function step(pass) {
    const nodes = wg((G.nx + 1) * (G.ny + 1)), cells = wg(G.nx * G.ny);
    D(pass, 'dtk', NWG); D(pass, 'save', Math.ceil((G.nx + 1) * (G.ny + 1) / 256));
    D(pass, 'band1', cells); D(pass, 'band2', cells); D(pass, 'trace', nodes); D(pass, 'flux', nodes); D(pass, 'vofu', cells);
    reconstruct(pass);
    for (let it = 0; it < 2; it++) { D(pass, 'mflux', nodes); D(pass, 'mupd', nodes); project(pass, ITERS[it]); }
  }
  function draw(enc) {   // the tank, into the canvas, at its size on screen
    const dpr = Math.min(devicePixelRatio || 1, 2), w = Math.max(1, Math.round(canvas.clientWidth * dpr)), hh = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (w !== G.cw || hh !== G.chh) {
      G.cw = canvas.width = w; G.chh = canvas.height = hh;
      const bg = (getComputedStyle(canvas.parentNode).backgroundColor.match(/[\d.]+/g) || [237, 237, 237]).map(Number);
      const v = new ArrayBuffer(48), f = new Float32Array(v), u = new Uint32Array(v);
      f[0] = w; f[1] = hh; f[2] = G.nx; f[3] = G.ny; u[4] = G.NX; u[5] = G.NC; u[6] = G.tw; u[7] = G.th; f[8] = bg[0] / 255; f[9] = bg[1] / 255; f[10] = bg[2] / 255; f[11] = 1;
      dev.queue.writeBuffer(G.Vb, 0, v);
    }
    const cp = enc.beginComputePass(), nt = wg(G.tw * G.th);
    for (const e of ['raster', 'blurx', 'blury']) { cp.setPipeline(rpipe[e]); cp.setBindGroup(0, G.drawBGs[e]); cp.dispatchWorkgroups(nt); }
    cp.end();
    const pass = enc.beginRenderPass({colorAttachments: [{view: ctx.getCurrentTexture().createView(), clearValue: {r: 0.93, g: 0.93, b: 0.93, a: 1}, loadOp: 'clear', storeOp: 'store'}]});
    pass.setPipeline(drawPipe); pass.setBindGroup(0, G.drawBG); pass.draw(3); pass.end();
  }
  function addDisc(m, bubble) {   // into the level uniform's slice 0, then the reconstruction
    const d = new Float32Array([m.x / G.h, m.y / G.h, m.R / G.h, bubble ? 1 : 0, m.vx || 0, m.vy || 0, 0, 0]);
    dev.queue.writeBuffer(G.Qb, 16, d);
    const enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
    D(pass, 'disc', wg((G.nx + 1) * (G.ny + 1))); reconstruct(pass); pass.end(); dev.queue.submit([enc.finish()]);
  }

  // ---------- each frame: as many steps as keep the pace, then the tank back to the page ----------
  // The pace: the steps the clock asks for, counted off when they are queued (and corrected when they
  // come back), capped at what the GPU can do in a frame: the steps that fit in 80% of the display's
  // frame interval at the benchmarked cost, less while readbacks pile up (a GPU slower than measured).
  function frame(now) {
    raf = 0; if (!G || !running || api.failed) return;
    if (G.benching) { kick(); return; }
    const first = !G.last, real = first ? 1 / 60 : Math.min(0.1, (now - G.last) / 1000); G.last = now;
    G.ahead = Math.min(G.ahead + real / TARGET, 0.02); G.winReal += real; G.frames++; G.winFrames++;
    const rb = G.reads.find(r => !r.busy);
    // the median frame interval; the steps that fit in 80% of it, less if the readbacks pile up
    if (!first) { G.ivals.push(real); if (G.ivals.length > 61) G.ivals.shift(); if (++G.nf % 10 === 0) G.disp = [...G.ivals].sort((a, b) => a - b)[G.ivals.length >> 1]; }
    const out = G.reads.filter(r => r.busy).length;
    G.adj = out >= 4 ? Math.max(0.2, G.adj * 0.85) : Math.min(1, G.adj * 1.02);
    G.cap = Math.max(1, Math.floor(0.8 * G.disp * 1000 / G.bench * G.adj));
    if (!rb) { G.waits++; stats(); kick(); return; }
    if (pending.length) { const m = pending.shift(); addDisc(m, m.t === 'bubble'); }
    const n = Math.min(Math.max(0, Math.floor(G.ahead / G.dtEst)), G.cap), plan = n * G.dtEst; G.ahead -= plan; G.winSteps += n;
    dev.queue.writeBuffer(G.Sb, 4, new Float32Array([0]));   // the simulated time of this frame's steps
    const enc = dev.createCommandEncoder();
    if (n) { const pass = enc.beginComputePass(); for (let k = 0; k < n; k++) step(pass); pass.end(); }
    draw(enc);
    enc.copyBufferToBuffer(G.Sb, 0, rb.buf, 0, 64 * 4);
    const vr = G.vfRead, snap = !vr.busy && now - vr.last > 150;
    if (snap) enc.copyBufferToBuffer(G.Fb, 0, vr.buf, 0, 4 * G.NC);
    dev.queue.submit([enc.finish()]); rb.busy = true;
    const g = G, myGen = gen, t0 = performance.now();
    if (snap) { vr.busy = true; vr.last = now;
      vr.buf.mapAsync(GPUMapMode.READ).then(() => { const VF = new Float32Array(vr.buf.getMappedRange()).slice(); vr.buf.unmap(); vr.busy = false; if (g === G && myGen === gen) g.VF = VF; }).catch(() => { vr.busy = false; }); }
    rb.buf.mapAsync(GPUMapMode.READ).then(() => {
      g.gpuMs = 0.9 * g.gpuMs + 0.1 * (performance.now() - t0);
      const S = new Float32Array(rb.buf.getMappedRange()).slice(); rb.buf.unmap(); rb.busy = false;
      const sim = S[1], dt = S[0]; if (n && dt > 0) g.dtEst = dt;
      g.ahead = Math.max(-0.01, g.ahead + plan - sim); g.winSim += sim;
      if (g !== G || myGen !== gen) return;
      if (!Number.isFinite(S[8]) || !Number.isFinite(dt)) { console.error('Splash it: the solution broke down; starting over'); make(g.nx, g.ny); return; }
      emit({t: 'frame', gen: myGen, ratio: g.ratio, its: S[5] / Math.max(1, S[7]), dbg: g.dbg, fill: S[8], VF: g.VF});
    }).catch(() => { rb.busy = false; });
    stats(); kick();
  }
  function stats() {   // over half a second: the pace, and what ?debug shows
    if (G.winReal < 0.5) return;
    if (G.winSim > 0) G.ratio = G.winReal / G.winSim;
    G.dbg = `${Math.round(G.winFrames / G.winReal)} fps · ${(G.winSteps / G.winFrames).toFixed(1)} steps/frame (cap ${G.cap}) · GPU back ${G.gpuMs.toFixed(0)} ms after each frame${G.bench ? ` · bench ${G.bench.toFixed(2)} ms/step` : ''} · ${G.waits} frames waited`;
    G.winReal = G.winSim = 0; G.winFrames = G.winSteps = 0;
  }
  function kick() { if (!raf && running && !api.failed) raf = requestAnimationFrame(frame); }

  api.postMessage = m => {
    if (api.failed) return;
    if (m.t === 'make') { gen = m.gen; visc = m.visc; sten = m.sten; gx = m.gx; gy = m.gy; pending = []; make(m.nx, m.ny); }
    else if (!G) return;
    else if (m.t === 'drop' || m.t === 'bubble') pending.push(m);
    else if (m.t === 'props') { visc = m.visc; sten = m.sten; params(); }
    else if (m.t === 'g') { gx = m.gx; gy = m.gy; params(); }
    else if (m.t === 'run') { const was = running; running = m.on; if (running && !was) { G.last = 0; G.ahead = 0; kick(); } }
  };
  api.terminate = () => { running = false; if (G) for (const b of G.bufs) b.destroy(); dev.destroy(); };
  api.debug = () => ({G, dev, pipes, step, reconstruct, project, addDisc, FI});
  return api;
};
})();
