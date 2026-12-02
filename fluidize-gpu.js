// Fluidize it on the graphics processor (WebGPU): the same physics as fluidize-sim.js (soft-sphere
// beads with friction; the air from mass conservation and Gidaspow drag on a coarse grid), in single
// precision, with a bigger bed: a column 30 cm tall and as wide as the screen suits (up to 45 cm), about
// twelve to twenty-five thousand 1.5 mm beads. The page talks to it as it talks to the worker
// (postMessage / onmessage) and falls back to the worker without WebGPU.
// A bead step is two passes: the beads into cells one diameter wide (atomic counters, two sets
// that alternate), then one thread per bead gathers its contacts from the 3x3 cells around it, the
// walls, the air and gravity, and moves it into the other copy of the beads (and empties the cell it
// had a step earlier). Every twelfth step the air: the beads onto the grid (fixed-point integer
// atomics), then the drag, the conductances and conjugate gradients in one workgroup (the grid is
// small), then each bead's share of the air force, held until the next solve. The beads are drawn
// straight from the GPU, under the page's canvas, which keeps the arrows, the outline and the nozzle.
'use strict';
(() => {
const D = 1.5e-3, R = D / 2;
const RHO_P = 2500, RHO_G = 1.2, MU = 1.8e-5, G = 9.81;
const DX = 0.05 / 14;
// contact stiffness [N/m]: twice the worker's, for a bed twice as deep, so the beads at the bottom overlap no more
const KN = 24, REST = 0.8, FRIC = 0.3;
const VP = Math.PI * D ** 3 / 6, MP = RHO_P * VP;
const LNE = Math.log(REST), ZETA = -LNE / Math.sqrt(Math.PI ** 2 + LNE ** 2);
const ETA = 2 * ZETA * Math.sqrt(MP / 2 * KN), ETAW = 2 * ZETA * Math.sqrt(MP * KN);
const DT = Math.PI * Math.sqrt(MP / 2 / KN) / 6;
// the air every 17 steps: as often in time as the worker's every 12, the steps being shorter here
const GAS_EVERY = 17, BETA0 = 12 * MU / (D * D);
const HT0 = 0.30, ROWS = 80;                  // the column's height [m]; rows of beads in the loose stack
const KS = 4;                                 // beads a cell can list
const NU = 4;                                 // multigrid smoothing sweeps (red and black)
const CG_ITS = 4;                             // conjugate-gradient iterations each air solve (from the last pressure; about six reach the worker's tolerance, four come within a thousandth)
const FIX = 1048576;                          // fixed point for the beads' share of the grid (2^-20)
const AIRF = ['AP', 'SW', 'UPX', 'UPY', 'B', 'K', 'M', 'PP', 'GPX', 'GPY', 'UFX', 'UFY', 'SLIP', 'RHS', 'R', 'Z', 'DD', 'QQ', 'DIAG', 'CE', 'CN', 'S', 'E0', 'U0', 'ID0'];

const WGSL = /* wgsl */`
struct Prm {
  n: u32, cx: u32, cy: u32, nx: u32,
  ny: u32, nc: u32, nb: u32, sb: u32,     // air cells; bead cells; where the beads' cells are kept in ix
  W: f32, HT: f32, D: f32, R: f32,
  dt: f32, kn: f32, eta: f32, etaw: f32,
  fric: f32, mp: f32, gx: f32, gy: f32,
  dx: f32, vp: f32, u0: f32, jet: f32,
  jx: f32, jy: f32, jon: f32, beta0: f32,
  mu: f32, rhog: f32, vol: f32, pad: f32,
};
struct Qp { par: u32, it: u32, lev: u32, p3: u32 };   // per dispatch: the beads' copy, the CG iteration, the multigrid level
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<uniform> Q: Qp;
@group(0) @binding(2) var<storage, read_write> st: array<vec4f>;          // two copies of the beads: x, y, u, v
@group(0) @binding(3) var<storage, read_write> cnt: array<atomic<u32>>;   // two sets of cell counts
@group(0) @binding(4) var<storage, read_write> ix: array<u32>;            // two sets of cell lists, then each bead's cell (two)
@group(0) @binding(5) var<storage, read_write> ba: array<vec4f>;          // each bead's air force: ab, agx, agy
@group(0) @binding(6) var<storage, read_write> af: array<f32>;            // the air's fields
@group(0) @binding(7) var<storage, read_write> acc: array<atomic<i32>>;   // the beads' share of the grid, in fixed point
@group(0) @binding(8) var<storage, read_write> L: array<u32>;             // the multigrid levels
const KS = ${KS}u;
const FIX = ${FIX}.0;
${AIRF.map((f, i) => `const A_${f} = ${i}u;`).join('\n')}
fn a(k: u32, c: u32) -> f32 { return af[k * P.nc + c]; }
fn as_(k: u32, c: u32, v: f32) { af[k * P.nc + c] = v; }

// ---------- the beads ----------
fn cellOf(p: vec2f) -> u32 {
  let bx = u32(clamp(floor(p.x / P.D), 0.0, f32(P.cx - 1u))); let by = u32(clamp(floor(p.y / P.D), 0.0, f32(P.cy - 1u)));
  return by * P.cx + bx;
}
@compute @workgroup_size(64) fn bin(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= P.n) { return; }
  let p = Q.par; let b = cellOf(st[p * P.n + i].xy);
  let k = atomicAdd(&cnt[p * P.nb + b], 1u);
  if (k < KS) { ix[(p * P.nb + b) * KS + k] = i; }
  ix[P.sb + p * P.n + i] = b;
}
fn slide(fn_: f32, v: f32) -> f32 { let m = min(P.etaw * abs(v), P.fric * fn_); return select(-m, m, v > 0.0); }
@compute @workgroup_size(64) fn force(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= P.n) { return; }
  let p = Q.par; let o = 1u - p; let s = st[p * P.n + i]; let xi = s.xy; let vi = s.zw;
  let air = ba[i];
  var f = P.mp * vec2f(P.gx, P.gy) + vec2f(air.y, air.z) - air.x * vi;
  // contacts: spring and dashpot along the line of centres, friction across it (Coulomb, made smooth)
  let b = ix[P.sb + p * P.n + i]; let bx = i32(b % P.cx); let by = i32(b / P.cx); let D2 = P.D * P.D;
  for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
    let cx = bx + dx; let cy = by + dy;
    if (cx < 0 || cy < 0 || cx >= i32(P.cx) || cy >= i32(P.cy)) { continue; }
    let nb = p * P.nb + u32(cy) * P.cx + u32(cx); let m = min(atomicLoad(&cnt[nb]), KS);
    for (var k = 0u; k < m; k++) {
      let j = ix[nb * KS + k]; if (j == i) { continue; }
      let sj = st[p * P.n + j]; let d = sj.xy - xi; let d2 = dot(d, d);
      if (d2 >= D2 || d2 == 0.0) { continue; }
      let dl = sqrt(d2); let n = d / dl; let rv = sj.zw - vi; let vn = dot(rv, n);
      let fn_ = max(P.kn * (P.D - dl) - P.eta * vn, 0.0);
      let t = rv - vn * n; let vt = length(t);
      var ft = 0.0; if (vt > 1e-9) { ft = min(P.fric * fn_, P.eta * vt) / vt; }
      f += -fn_ * n + ft * t;
    }
  } }
  // the walls: the column's sides, the distributor, the lid
  let xr = P.W - P.R; let yt = P.HT - P.R; let k = P.kn; let e = P.etaw;
  if (xi.x < P.R) { let g = k * (P.R - xi.x) - e * vi.x; if (g > 0.0) { f.x += g; f.y -= slide(g, vi.y); } }
  else if (xi.x > xr) { let g = k * (xi.x - xr) + e * vi.x; if (g > 0.0) { f.x -= g; f.y -= slide(g, vi.y); } }
  if (xi.y < P.R) { let g = k * (P.R - xi.y) - e * vi.y; if (g > 0.0) { f.y += g; f.x -= slide(g, vi.x); } }
  else if (xi.y > yt) { let g = k * (xi.y - yt) + e * vi.y; if (g > 0.0) { f.y -= g; f.x -= slide(g, vi.x); } }
  let v = vi + P.dt * f / P.mp;
  st[o * P.n + i] = vec4f(xi + P.dt * v, v);
  atomicStore(&cnt[o * P.nb + ix[P.sb + o * P.n + i]], 0u);   // the cell this bead had a step ago, emptied for the next step
}
@compute @workgroup_size(64) fn zerov(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= P.n) { return; }
  let k = Q.par * P.n + i; st[k] = vec4f(st[k].xy, 0.0, 0.0);
}

// ---------- the air ----------
// bilinear weights of a point on the cell centres, clamped at the walls: (cell, w00, w10, w01, w11)
struct Wt { c: u32, w: vec4f };
fn weights(px: f32, py: f32) -> Wt {
  let fx = px / P.dx - 0.5; let fy = py / P.dx - 0.5;
  var i = i32(floor(fx)); var j = i32(floor(fy)); var ax = fx - f32(i); var ay = fy - f32(j);
  if (i < 0) { i = 0; ax = 0.0; } if (i > i32(P.nx) - 2) { i = i32(P.nx) - 2; ax = 1.0; }
  if (j < 0) { j = 0; ay = 0.0; } if (j > i32(P.ny) - 2) { j = i32(P.ny) - 2; ay = 1.0; }
  return Wt(u32(j) * P.nx + u32(i), vec4f((1.0 - ax) * (1.0 - ay), ax * (1.0 - ay), (1.0 - ax) * ay, ax * ay));
}
fn corner(w: Wt, k: u32) -> u32 { return w.c + (k & 1u) + (k >> 1u) * P.nx; }
fn interp(f: u32, w: Wt) -> f32 { return w.w.x * a(f, w.c) + w.w.y * a(f, w.c + 1u) + w.w.z * a(f, w.c + P.nx) + w.w.w * a(f, w.c + P.nx + 1u); }
fn addFix(k: u32, v: f32) { atomicAdd(&acc[k], i32(round(clamp(v, -2000.0, 2000.0) * FIX))); }
// the beads' fraction and mean velocity on the grid
@compute @workgroup_size(64) fn deposit(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= P.n) { return; }
  let s = st[Q.par * P.n + i]; let w = weights(s.x, s.y);
  for (var k = 0u; k < 4u; k++) {
    let c = corner(w, k); let wk = w.w[k];
    addFix(c, wk * P.vol); addFix(P.nc + c, wk); addFix(2u * P.nc + c, wk * s.z); addFix(3u * P.nc + c, wk * s.w);
  }
}
// drag per unit bead volume, Gidaspow: Ergun below 80% air, Wen and Yu above
fn drag(al: f32, w: f32) -> f32 {
  let af_ = 1.0 - al;
  if (af_ < 0.8) { return 150.0 * al * P.mu / (af_ * P.D * P.D) + 1.75 * P.rhog * w / P.D; }
  let re = af_ * P.rhog * w * P.D / P.mu;
  var cd = 0.44; if (re < 1000.0) { cd = 24.0 / max(re, 1e-6) * (1.0 + 0.15 * pow(re, 0.687)); }
  return 0.75 * cd * P.rhog * w / P.D * pow(af_, -1.65);
}
var<workgroup> red: array<f32, 256>;
fn wsum(t: u32, v: f32) -> f32 {
  workgroupBarrier(); red[t] = v; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (t < s) { red[t] += red[t + s]; } workgroupBarrier(); }
  return red[0];
}
fn Aop(f: u32, c: u32) -> f32 {   // the pressure operator on field f, at cell c
  let nx = P.nx; let i = c % nx; let j = c / nx; let vc = a(f, c);
  var s = a(A_CE, c) * (vc - select(0.0, a(f, c + 1u), i < nx - 1u)) + a(A_CN, c) * (vc - select(0.0, a(f, c + nx), j < P.ny - 1u));
  if (i > 0u) { s += a(A_CE, c - 1u) * (vc - a(f, c - 1u)); }
  if (j > 0u) { s += a(A_CN, c - nx) * (vc - a(f, c - nx)); }
  return s;
}
// the air's pressure: div(M u_p - K grad p) = S, the air coming in at the bottom, leaving at the top
// (p = 0), not through the side walls. One thread per cell, over the whole GPU:
// 1. the beads' fraction, velocity and drag in each cell (and the deposit emptied for next time)
@compute @workgroup_size(64) fn airprep(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x; let nc = P.nc; if (c >= nc) { return; }
  let ap = f32(atomicExchange(&acc[c], 0)) / FIX; let sw = f32(atomicExchange(&acc[nc + c], 0)) / FIX;
  var ux = f32(atomicExchange(&acc[2u * nc + c], 0)) / FIX; var uy = f32(atomicExchange(&acc[3u * nc + c], 0)) / FIX;
  if (sw > 1e-9) { ux /= sw; uy /= sw; }
  let al = min(ap, 0.62); let Bc = drag(al, a(A_SLIP, c)); let beta = al * Bc;
  as_(A_AP, c, al); as_(A_SW, c, sw); as_(A_UPX, c, ux); as_(A_UPY, c, uy); as_(A_B, c, Bc);
  as_(A_K, c, (1.0 - al) * (1.0 - al) / (beta + P.beta0)); as_(A_M, c, (1.0 - al) * beta / (beta + P.beta0) + al);
  // the finger's air
  var s = 0.0;
  if (P.jon > 0.5) { let jw = weights(P.jx, P.jy); for (var k = 0u; k < 4u; k++) { if (corner(jw, k) == c) { s += jw.w[k] * P.jet / (P.dx * P.dx); } } }
  as_(A_S, c, s);
}
// 2. the conductance of each cell's east and north faces (harmonic means)
@compute @workgroup_size(64) fn aircoef(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x; if (c >= P.nc) { return; }
  let nx = P.nx; let i = c % nx; let j = c / nx; let i2 = 1.0 / (P.dx * P.dx); let Kc = a(A_K, c);
  var ce = 0.0; if (i < nx - 1u) { let Ke = a(A_K, c + 1u); ce = 2.0 * Kc * Ke / (Kc + Ke) * i2; }
  var cn = 2.0 * Kc * i2; if (j < P.ny - 1u) { let Kn = a(A_K, c + nx); cn = 2.0 * Kc * Kn / (Kc + Kn) * i2; }   // top row: the outlet, p = 0
  as_(A_CE, c, ce); as_(A_CN, c, cn);
}
// 3. the diagonal and the right-hand side
@compute @workgroup_size(64) fn airrhs(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x; if (c >= P.nc) { return; }
  let nx = P.nx; let ny = P.ny; let i = c % nx; let j = c / nx; let mu = a(A_M, c) * a(A_UPX, c); let mv = a(A_M, c) * a(A_UPY, c);
  var aE = 0.0; if (i < nx - 1u) { aE = 0.5 * (mu + a(A_M, c + 1u) * a(A_UPX, c + 1u)); }
  var aW = 0.0; if (i > 0u) { aW = 0.5 * (mu + a(A_M, c - 1u) * a(A_UPX, c - 1u)); }
  var aN = mv; if (j < ny - 1u) { aN = 0.5 * (mv + a(A_M, c + nx) * a(A_UPY, c + nx)); }
  var aS = 0.0; if (j > 0u) { aS = 0.5 * (mv + a(A_M, c - nx) * a(A_UPY, c - nx)); }
  var dg = a(A_CE, c) + a(A_CN, c); if (i > 0u) { dg += a(A_CE, c - 1u); } if (j > 0u) { dg += a(A_CN, c - nx); }
  as_(A_DIAG, c, dg);
  as_(A_RHS, c, a(A_S, c) - (aE - aW + aN - aS) / P.dx + select(0.0, P.u0 / P.dx, j == 0u));
}
// 4. conjugate gradients from the last pressure, preconditioned by the same aggregation multigrid as Make
// a splash (red-black Gauss-Seidel on tiles in workgroup memory for the big levels, the small ones in
// one workgroup), to the worker's tolerance: the Jacobi-weighted residual a 10^-8 of the right-hand
// side's. A few iterations each solve; once converged they step by zero. Dot products: each workgroup
// adds up the partial sums it needs (kept in the air buffer, after the fields)
const NWG = 64u; const NU = ${NU}u; const OMEGA = 2.0;
fn part(k: u32) -> u32 { return ${AIRF.length}u * P.nc + k * NWG; }   // 0 b.b/d, 1 + it r.r/d, 20 z.r, 21 s.q, 28 r.z of each iteration
fn psum(k: u32, n: u32, t: u32) -> f32 { return wsum(t, select(0.0, af[part(k) + t], t < n)); }
fn converged(it: u32, t: u32) -> bool { return !(psum(1u + it, NWG, t) > 1e-8 * psum(0u, NWG, t)); }
@compute @workgroup_size(64) fn mgsetup0(@builtin(global_invocation_id) id: vec3u) {   // level 0's operator, from the conductances
  let c = id.x; if (c >= P.nc) { return; }
  let i = c % P.nx; let j = c / P.nx;
  as_(A_E0, c, select(0.0, -a(A_CE, c), i + 1u < P.nx)); as_(A_U0, c, select(0.0, -a(A_CN, c), j + 1u < P.ny)); as_(A_ID0, c, 1.0 / a(A_DIAG, c));
}
@compute @workgroup_size(256) fn pcinit(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  var rr = 0.0; var bb = 0.0;
  for (var c = wg.x * 256u + t; c < P.nc; c += NWG * 256u) {
    let r = a(A_RHS, c) - Aop(A_PP, c); let dg = a(A_DIAG, c); as_(A_R, c, r); rr += r * r / dg; bb += a(A_RHS, c) * a(A_RHS, c) / dg;
  }
  rr = wsum(t, rr); bb = wsum(t, bb); if (t == 0u) { af[part(1u) + wg.x] = rr; af[part(0u) + wg.x] = bb; }
}
// after the preconditioner (z, in level 0's y: QQ): the new direction
@compute @workgroup_size(256) fn upds(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  let it = Q.it; let done = converged(it, t); let rz = psum(20u, Q.p3, t);
  let sc = part(28u);
  var be = 0.0; if (it > 0u && af[sc + it - 1u] != 0.0) { be = rz / af[sc + it - 1u]; }
  if (wg.x == 0u && t == 0u) { af[sc + it] = rz; if (!done) { af[arrayLength(&af) - 1u] += 1.0; } }
  if (!done) { for (var c = wg.x * 256u + t; c < P.nc; c += NWG * 256u) { as_(A_DD, c, a(A_QQ, c) + be * a(A_DD, c)); } }
}
@compute @workgroup_size(256) fn matvec(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  let done = converged(Q.it, t); var sq = 0.0;
  if (!done) { for (var c = wg.x * 256u + t; c < P.nc; c += NWG * 256u) { let q = Aop(A_DD, c); as_(A_QQ, c, q); sq += q * a(A_DD, c); } }
  sq = wsum(t, sq); if (t == 0u) { af[part(21u) + wg.x] = sq; }
}
@compute @workgroup_size(256) fn updxr(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  let it = Q.it; let done = converged(it, t); let sq = psum(21u, NWG, t);
  var al = 0.0; if (!done && sq > 0.0) { al = af[part(28u) + it] / sq; } if (!(abs(al) < 1e30)) { al = 0.0; }
  var rr = 0.0;
  for (var c = wg.x * 256u + t; c < P.nc; c += NWG * 256u) {
    if (al != 0.0) { as_(A_PP, c, a(A_PP, c) + al * a(A_DD, c)); as_(A_R, c, a(A_R, c) - al * a(A_QQ, c)); }
    let r = a(A_R, c); rr += r * r / a(A_DIAG, c);
  }
  rr = wsum(t, rr); if (t == 0u) { af[part(2u + it) + wg.x] = rr; }
}
// the multigrid: levels in L (16 words each), unpadded, the edges handled explicitly. y receives the
// post-smoothing; cx is where the next finer level reads this level's correction (y for the tiled
// levels, x for the small ones)
struct Lv { n: u32, m: u32, d: u32, id: u32, e: u32, u: u32, x: u32, b: u32, tx: u32, y: u32, cx: u32 };
fn lv(l: u32) -> Lv { let q = 16u * l; return Lv(L[q], L[q + 1u], L[q + 2u], L[q + 3u], L[q + 4u], L[q + 5u], L[q + 6u], L[q + 7u], L[q + 8u], L[q + 9u], L[q + 10u]); }
fn nbr(v: Lv, i: u32, j: u32, k: u32) -> f32 {   // the neighbours' part: e x_e + e_w x_w + u x_n + u_s x_s
  var s = 0.0;
  if (i > 0u) { s += af[v.e + k - 1u] * af[v.x + k - 1u]; }
  if (i + 1u < v.n) { s += af[v.e + k] * af[v.x + k + 1u]; }
  if (j > 0u) { s += af[v.u + k - v.n] * af[v.x + k - v.n]; }
  if (j + 1u < v.m) { s += af[v.u + k] * af[v.x + k + v.n]; }
  return s;
}
fn gsAt(v: Lv, i: u32, j: u32) -> f32 { let k = j * v.n + i; return (af[v.b + k] - nbr(v, i, j, k)) * af[v.id + k]; }
fn resAt(v: Lv, i: u32, j: u32) -> f32 { let k = j * v.n + i; return af[v.b + k] - af[v.d + k] * af[v.x + k] - nbr(v, i, j, k); }
@compute @workgroup_size(64) fn setupc(@builtin(global_invocation_id) id: vec3u) {   // the coarse operator from the fine one
  let v = lv(Q.lev); let w = lv(Q.lev + 1u); let t = id.x; if (t >= w.n * w.m) { return; }
  let I = t % w.n; let J = t / w.n; var d = 0.0; var e = 0.0; var u = 0.0;
  for (var b = 0u; b < 2u; b++) { for (var q = 0u; q < 2u; q++) {
    let i = 2u * I + q; let j = 2u * J + b; if (i >= v.n || j >= v.m) { continue; }
    let k = j * v.n + i; d += af[v.d + k];
    if (q == 0u) { d += 2.0 * af[v.e + k]; } else { e += af[v.e + k]; }
    if (b == 0u) { d += 2.0 * af[v.u + k]; } else { u += af[v.u + k]; }
  } }
  af[w.d + t] = d; af[w.e + t] = e; af[w.u + t] = u; af[w.id + t] = select(0.0, 1.0 / d, d > 0.0);
}
@compute @workgroup_size(64) fn restr(@builtin(global_invocation_id) id: vec3u) {   // the fine residual, summed over 2x2 blocks
  let v = lv(Q.lev); let w = lv(Q.lev + 1u); let t = id.x; if (t >= w.n * w.m) { return; }
  let I = t % w.n; let J = t / w.n; var r = 0.0;
  for (var b = 0u; b < 2u; b++) { for (var q = 0u; q < 2u; q++) { let i = 2u * I + q; let j = 2u * J + b; if (i < v.n && j < v.m) { r += resAt(v, i, j); } } }
  af[w.b + t] = r;
}
// tiles of 16x16 with a border two cells wide per sweep and a frozen ring: exactly global red-black sweeps.
// Before the coarse correction from zero, into x; after it, from x with the correction added as the tile
// loads, into y (a tile writing x would hand its neighbours, still loading, cells already corrected and smoothed)
const TW = ${16 + 4 * NU}u; const EW = ${18 + 4 * NU}u; const OFF = ${2 * NU + 1}; const RQ = ${Math.ceil((16 + 4 * NU) ** 2 / 256)}u;
var<workgroup> tx: array<f32, ${(18 + 4 * NU) ** 2}>;
fn tileSmooth(v: Lv, w: Lv, t: u32, wg: vec3u, post: bool) -> f32 {
  let i0 = i32(wg.x * 16u) - OFF; let j0 = i32(wg.y * 16u) - OFF;
  for (var q = t; q < EW * EW; q += 256u) {
    let i = i0 + i32(q % EW); let j = j0 + i32(q / EW); var x = 0.0;
    if (post && i >= 0 && j >= 0 && u32(i) < v.n && u32(j) < v.m) { x = af[v.x + u32(j) * v.n + u32(i)] + OMEGA * af[w.cx + (u32(j) / 2u) * w.n + u32(i) / 2u]; }
    tx[q] = x;
  }
  workgroupBarrier();
  var sq: array<u32, RQ>; var on: array<bool, RQ>; var red_: array<bool, RQ>;
  var bq: array<f32, RQ>; var iq: array<f32, RQ>; var ew: array<f32, RQ>; var ee: array<f32, RQ>; var us: array<f32, RQ>; var un: array<f32, RQ>;
  for (var r = 0u; r < RQ; r++) {
    let q = t + 256u * r; on[r] = false;
    if (q < TW * TW) {
      let li = q % TW; let lj = q / TW; let i = i0 + 1 + i32(li); let j = j0 + 1 + i32(lj); sq[r] = (lj + 1u) * EW + li + 1u;
      if (i >= 0 && j >= 0 && u32(i) < v.n && u32(j) < v.m) {
        let ui = u32(i); let uj = u32(j); let k = uj * v.n + ui; on[r] = true; red_[r] = (ui + uj) % 2u == 0u;
        bq[r] = af[v.b + k]; iq[r] = af[v.id + k];
        ee[r] = select(0.0, af[v.e + k], ui + 1u < v.n); ew[r] = select(0.0, af[v.e + k - 1u], ui > 0u);
        un[r] = select(0.0, af[v.u + k], uj + 1u < v.m); us[r] = select(0.0, af[v.u + k - v.n], uj > 0u);
      }
    }
  }
  for (var sw = 0u; sw < 2u * NU; sw++) {
    let redNow = (sw % 2u == 0u) != post;
    for (var r = 0u; r < RQ; r++) {
      if (on[r] && red_[r] == redNow) { let s = sq[r]; tx[s] = (bq[r] - ew[r] * tx[s - 1u] - ee[r] * tx[s + 1u] - us[r] * tx[s - EW] - un[r] * tx[s + EW]) * iq[r]; }
    }
    workgroupBarrier();
  }
  let li = t % 16u; let lj = t / 16u; let i = wg.x * 16u + li; let j = wg.y * 16u + lj;
  if (i < v.n && j < v.m) { let k = j * v.n + i; let x = tx[(lj + u32(OFF)) * EW + li + u32(OFF)]; af[select(v.x, v.y, post) + k] = x; return x * af[v.b + k]; }
  return 0.0;
}
@compute @workgroup_size(256) fn tpre(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  let v = lv(Q.lev); _ = tileSmooth(v, v, t, wg, false);
}
@compute @workgroup_size(256) fn tpost(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3u) {
  let v = lv(Q.lev); let w = lv(Q.lev + 1u); let zr = tileSmooth(v, w, t, wg, true);
  if (Q.lev == 0u) { let s = wsum(t, zr); if (t == 0u) { af[part(20u) + wg.y * v.tx + wg.x] = s; } }   // z.r, for CG
}
fn sweepAll(v: Lv, t: u32, color: u32) {
  for (var q = t; q < v.n * v.m; q += 256u) { let i = q % v.n; let j = q / v.n; if ((i + j) % 2u == color) { af[v.x + q] = gsAt(v, i, j); } }
  storageBarrier();
}
@compute @workgroup_size(256) fn small(@builtin(local_invocation_index) t: u32) {   // the small levels, in one workgroup
  let nl = Q.p3; let s0 = Q.lev;
  for (var l = s0; l < nl; l++) {
    let v = lv(l);
    for (var q = t; q < v.n * v.m; q += 256u) { af[v.x + q] = 0.0; }
    storageBarrier();
    if (l == nl - 1u) {
      for (var s = 0u; s < 20u; s++) { sweepAll(v, t, 0u); sweepAll(v, t, 1u); sweepAll(v, t, 1u); sweepAll(v, t, 0u); }
    } else {
      for (var s = 0u; s < NU; s++) { sweepAll(v, t, 0u); sweepAll(v, t, 1u); }
      let w = lv(l + 1u);
      for (var q = t; q < w.n * w.m; q += 256u) {
        let I = q % w.n; let J = q / w.n; var r = 0.0;
        for (var b = 0u; b < 2u; b++) { for (var c = 0u; c < 2u; c++) { let i = 2u * I + c; let j = 2u * J + b; if (i < v.n && j < v.m) { r += resAt(v, i, j); } } }
        af[w.b + q] = r;
      }
      storageBarrier();
    }
  }
  for (var l = nl - 1u; l > s0; l--) {
    let v = lv(l - 1u); let w = lv(l);
    for (var q = t; q < v.n * v.m; q += 256u) { let i = q % v.n; let j = q / v.n; af[v.x + q] = af[v.x + q] + OMEGA * af[w.x + (j / 2u) * w.n + i / 2u]; }
    storageBarrier();
    for (var s = 0u; s < NU; s++) { sweepAll(v, t, 1u); sweepAll(v, t, 0u); }
  }
}
// 5. the pressure gradient, the air's velocity in each cell, and its slip past the beads
@compute @workgroup_size(64) fn airfin(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x; if (c >= P.nc) { return; }
  let nx = P.nx; let ny = P.ny; let dx = P.dx; let i = c % nx; let j = c / nx; let pc = a(A_PP, c);
  let pe = select(pc, a(A_PP, c + 1u), i < nx - 1u); let pw = select(pc, a(A_PP, c - 1u), i > 0u);
  let pn = select(-pc, a(A_PP, c + nx), j < ny - 1u); let ps = select(pc, a(A_PP, c - nx), j > 0u);
  let gx = (pe - pw) / (select(1.0, 2.0, i > 0u && i < nx - 1u) * dx);
  var gy = (pn - pc) / dx; if (j > 0u) { gy = (pn - ps) / (2.0 * dx); }
  as_(A_GPX, c, gx); as_(A_GPY, c, gy);
  let al = a(A_AP, c); let beta = al * a(A_B, c);
  let ux = (beta * a(A_UPX, c) - (1.0 - al) * gx) / (beta + P.beta0); let uy = (beta * a(A_UPY, c) - (1.0 - al) * gy) / (beta + P.beta0);
  as_(A_UFX, c, ux); as_(A_UFY, c, uy);
  let sx = ux - a(A_UPX, c); let sy = uy - a(A_UPY, c); as_(A_SLIP, c, max(1e-4, sqrt(sx * sx + sy * sy)));
}
// each bead's share, held until the next solve: force = (agx, agy) - ab v
@compute @workgroup_size(64) fn beadair(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= P.n) { return; }
  let s = st[Q.par * P.n + i]; let w = weights(s.x, s.y);
  let b = interp(A_B, w) * P.vp;
  ba[i] = vec4f(b, -P.vp * interp(A_GPX, w) + b * interp(A_UFX, w), -P.vp * interp(A_GPY, w) + b * interp(A_UFY, w), 0.0);
}
`;
// drawing: the column's inside, then each bead a disc in its colour, straight from the GPU
const WGSL_DRAW = /* wgsl */`
struct View { sc: f32, ox: f32, oy: f32, r: f32, w: f32, h: f32, n: u32, par: u32, W: f32, HT: f32, p0: f32, p1: f32 };
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> st: array<vec4f>;
@group(0) @binding(2) var<storage, read> colr: array<u32>;
struct Out { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) col: vec3f, @location(2) rpx: f32 };
var<private> QD: array<vec2f, 6> = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
fn ndc(px: vec2f) -> vec4f { return vec4f(px.x / V.w * 2.0 - 1.0, 1.0 - px.y / V.h * 2.0, 0.0, 1.0); }
@vertex fn column(@builtin(vertex_index) k: u32) -> Out {
  var o: Out; let q = 0.5 * (QD[k] + 1.0);
  o.pos = ndc(vec2f(V.ox + q.x * V.W * V.sc, V.oy - q.y * V.HT * V.sc)); o.uv = vec2f(0.0); o.col = vec3f(0.969, 0.969, 0.961); o.rpx = 0.0; return o;
}
@vertex fn beads(@builtin(vertex_index) k: u32, @builtin(instance_index) i: u32) -> Out {
  var o: Out; let s = st[V.par * V.n + i]; let r = max(V.r * V.sc, 1.0) + 0.5;
  o.pos = ndc(vec2f(V.ox + s.x * V.sc, V.oy - s.y * V.sc) + r * QD[k]); o.uv = QD[k] * r; o.rpx = r - 0.5;
  o.col = select(vec3f(0.788, 0.698, 0.486), vec3f(0.184, 0.365, 0.416), colr[i] == 1u); return o;
}
@fragment fn frag(i: Out) -> @location(0) vec4f {
  var a = 1.0;
  if (i.rpx > 0.0) { a = clamp(i.rpx + 0.5 - length(i.uv), 0.0, 1.0); if (a <= 0.0) { discard; } }
  return vec4f(i.col * a, a);
}
`;
const ENTRIES = ['bin', 'force', 'zerov', 'deposit', 'airprep', 'aircoef', 'airrhs', 'mgsetup0', 'pcinit', 'upds', 'matvec', 'updxr', 'setupc', 'restr', 'tpre', 'tpost', 'small', 'airfin', 'beadair'];

// Start the solver on the graphics processor, drawing into canvas: resolves to an object that behaves
// like the worker, or to null (no WebGPU, or a shader that does not compile)
window.FluidizeGPU = async function (canvas) {
  if (!navigator.gpu) return null;
  let dev, pipes = {}, layout, bgl, ctx, fmtTex, dpipe = {};
  try {
    const ad = await navigator.gpu.requestAdapter({powerPreference: 'high-performance'}); if (!ad) return null;
    dev = await ad.requestDevice();
    const mod = dev.createShaderModule({code: WGSL}), dm = dev.createShaderModule({code: WGSL_DRAW});
    for (const [name, m] of [['solver', mod], ['drawing', dm]]) {
      const err = (await m.getCompilationInfo()).messages.find(x => x.type === 'error');
      if (err) { console.error(`Fluidize it: ${name} shader line`, err.lineNum, err.message); return null; }
    }
    bgl = dev.createBindGroupLayout({entries: [0, 1, 2, 3, 4, 5, 6, 7, 8].map(b => ({binding: b, visibility: GPUShaderStage.COMPUTE, buffer: {type: b < 2 ? 'uniform' : 'storage'}}))});
    layout = dev.createPipelineLayout({bindGroupLayouts: [bgl]});
    for (const e of ENTRIES) pipes[e] = await dev.createComputePipelineAsync({layout, compute: {module: mod, entryPoint: e}});
    ctx = canvas.getContext('webgpu'); fmtTex = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({device: dev, format: fmtTex, alphaMode: 'premultiplied'});
    const blend = {color: {srcFactor: 'one', dstFactor: 'one-minus-src-alpha'}, alpha: {srcFactor: 'one', dstFactor: 'one-minus-src-alpha'}};
    for (const e of ['column', 'beads']) dpipe[e] = await dev.createRenderPipelineAsync({layout: 'auto', vertex: {module: dm, entryPoint: e}, fragment: {module: dm, entryPoint: 'frag', targets: [{format: fmtTex, blend}]}});
  } catch (e) { console.error('Fluidize it: no GPU solver,', e.message || e); return null; }

  const api = {onmessage: null, failed: false};
  const emit = m => { if (api.onmessage) api.onmessage({data: m}); };
  const fail = msg => { console.error('Fluidize it:', msg); if (!api.failed) { api.failed = true; emit({t: 'failed'}); } };
  dev.addEventListener('uncapturederror', e => fail(e.error.message));
  dev.lost.then(i => { if (i.reason !== 'destroyed') fail('the graphics processor was reset'); });

  let B = null;                // the bed: its sizes and buffers
  let U0 = 0, JET = 0, jet = null, gx = 0, gy = -G, running = true, raf = 0, view = null, busy = false;
  const U = GPUBufferUsage;

  function build(aspect) {
    if (B) for (const b of B.bufs) b.destroy();
    const NY = Math.round(HT0 / DX), HT = NY * DX;
    const NX = Math.round(Math.min(0.45, Math.max(0.10, HT * 0.978 * (aspect || 1))) / DX), W = NX * DX, NC = NX * NY;
    const CX = Math.ceil(W / D), CY = Math.ceil(HT / D), NB = CX * CY;
    const COLS = Math.round((W - 2 * R) / (1.02 * D) + 0.5), N = COLS * ROWS, s = (W - 2 * R) / (COLS - 0.5);
    const bufs = [], mk = (size, usage) => { const b = dev.createBuffer({size, usage}); bufs.push(b); return b; };
    const ST = mk(32 * N, U.STORAGE | U.COPY_DST | U.COPY_SRC), CNT = mk(8 * NB, U.STORAGE | U.COPY_DST);
    const SB = 2 * NB * KS, IX = mk(4 * (SB + 2 * N), U.STORAGE | U.COPY_DST), BA = mk(16 * N, U.STORAGE | U.COPY_DST);
    // the air's multigrid: level 0 is the pressure system itself (x = Z, b = R, and y = QQ, free during
    // the V-cycle); the coarser levels after the fields and the partial sums; levels from s0 on are cycled
    // inside one workgroup. The tiled levels post-smooth from x into y, and the next finer level reads
    // the correction from cx: y on a tiled level, x on a small one
    const FI = n => AIRF.indexOf(n) * NC;
    const lv = [{n: NX, m: NY}]; for (let n = NX, m = NY; !(n * m <= 64 || (n < 4 && m < 4));) { n = Math.ceil(n / 2); m = Math.ceil(m / 2); lv.push({n, m}); }
    let s0 = lv.findIndex(q => q.n * q.m <= 1024); if (s0 < 1) s0 = 1;
    let top = AIRF.length * NC + 30 * 64;
    lv.forEach((q, l) => {
      q.tx = Math.ceil(q.n / 16); q.ty = Math.ceil(q.m / 16);
      if (l === 0) Object.assign(q, {d: FI('DIAG'), id: FI('ID0'), e: FI('E0'), u: FI('U0'), x: FI('Z'), b: FI('R'), y: FI('QQ')});
      else for (const k of ['d', 'id', 'e', 'u', 'x', 'b', 'y']) { q[k] = top; top += q.n * q.m; }
      q.cx = l < s0 ? q.y : q.x;
    });
    const AFN = top + 4, AF = mk(4 * AFN, U.STORAGE | U.COPY_DST | U.COPY_SRC), ACC = mk(16 * NC, U.STORAGE | U.COPY_DST);
    const table = new Uint32Array(16 * lv.length); lv.forEach((q, l) => table.set([q.n, q.m, q.d, q.id, q.e, q.u, q.x, q.b, q.tx, q.y, q.cx], 16 * l));
    const LB = mk(table.byteLength, U.STORAGE | U.COPY_DST); dev.queue.writeBuffer(LB, 0, table);
    // the per-dispatch uniforms: the beads' copy (0, 1), the CG iteration (2 + k), the level (2 + CG_ITS + l), the small levels
    const nsl = 3 + CG_ITS + lv.length, PB = mk(128, U.UNIFORM | U.COPY_DST), QB = mk(256 * nsl, U.UNIFORM | U.COPY_DST);
    const qd = new Uint32Array(64 * nsl); qd[64] = 1;
    for (let k = 0; k < CG_ITS; k++) qd.set([0, k, 0, lv[0].tx * lv[0].ty], 64 * (2 + k));
    lv.forEach((q, l) => qd.set([0, 0, l, 0], 64 * (2 + CG_ITS + l)));
    qd.set([0, 0, s0, lv.length], 64 * (nsl - 1)); dev.queue.writeBuffer(QB, 0, qd);
    const COL = mk(4 * N, U.STORAGE | U.COPY_DST), VB = mk(48, U.UNIFORM | U.COPY_DST);
    const RB = mk(Math.max(32 * N, 4 * NC), U.MAP_READ | U.COPY_DST);
    // the beads: a loose hexagonal stack that settles under gravity
    const st = new Float32Array(8 * N);
    for (let j = 0, k = 0; j < ROWS; j++) for (let i = 0; i < COLS; i++, k++) {
      st[4 * k] = R + i * s + (j % 2) * s / 2 + (Math.random() - 0.5) * 0.05 * D; st[4 * k + 1] = R + j * s * 0.95;
    }
    dev.queue.writeBuffer(ST, 0, st);
    const af = new Float32Array(AFN); af.fill(0.5, AIRF.indexOf('SLIP') * NC, (AIRF.indexOf('SLIP') + 1) * NC); dev.queue.writeBuffer(AF, 0, af);
    const bg = sl => dev.createBindGroup({layout: bgl, entries: [PB, QB, ST, CNT, IX, BA, AF, ACC, LB].map((b, i) => ({binding: i, resource: i === 1 ? {buffer: b, offset: 256 * sl, size: 16} : {buffer: b}}))});
    const dbg = par => dev.createBindGroup({layout: dpipe.beads.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: VB}}, {binding: 1, resource: {buffer: ST}}, {binding: 2, resource: {buffer: COL}}]});
    B = {W, HT, NX, NY, NC, N, NB, SB, CX, CY, ST, AF, COL, VB, PB, RB, bufs, bg: [bg(0), bg(1)], bgIt: Array.from({length: CG_ITS}, (_, k) => bg(2 + k)), bgLv: lv.map((q, l) => bg(2 + CG_ITS + l)), bgSmall: bg(nsl - 1), lv, s0, dbg: dbg(), cbg: dev.createBindGroup({layout: dpipe.column.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: VB}}]}),
      par: 0, clock: 0, bench: 0.05, ahead: 0, last: 0, cap: 50, adj: 1, ivals: [], disp: 1 / 60, nf: 0, inflight: 0, winReal: 0, winSteps: 0, ratio: 1, steps: 0};
    params();
  }
  function params() {
    if (!B) return;
    const p = new ArrayBuffer(128), u = new Uint32Array(p), f = new Float32Array(p);
    u.set([B.N, B.CX, B.CY, B.NX, B.NY, B.NC, B.NB, B.SB]);
    const on = !busy && jet;   // while the bed settles: no air, no finger
    f.set([B.W, B.HT, D, R, DT, KN, ETA, ETAW, FRIC, MP, gx, gy, DX, VP, busy ? 0 : U0, JET, on ? jet.x : 0, on ? jet.y : 0, on ? 1 : 0, BETA0, MU, RHO_G, VP / (DX * DX * D), 0], 8);
    dev.queue.writeBuffer(B.PB, 0, p);
  }
  // ---------- encoding ----------
  const wg = n => Math.ceil(n / 64);
  function D_(pass, e, n) { pass.setPipeline(pipes[e]); pass.setBindGroup(0, B.bg[B.par]); pass.dispatchWorkgroups(n); }
  function G_(pass, e, g, n, ny = 1) { pass.setPipeline(pipes[e]); pass.setBindGroup(0, g); pass.dispatchWorkgroups(n, ny); }
  function vcycle(pass) {
    const lv = B.lv;
    for (let l = 0; l < B.s0; l++) { G_(pass, 'tpre', B.bgLv[l], lv[l].tx, lv[l].ty); G_(pass, 'restr', B.bgLv[l], wg(lv[l + 1].n * lv[l + 1].m)); }
    G_(pass, 'small', B.bgSmall, 1);
    for (let l = B.s0 - 1; l >= 0; l--) G_(pass, 'tpost', B.bgLv[l], lv[l].tx, lv[l].ty);
  }
  function air(pass) {
    const cells = wg(B.NC);
    D_(pass, 'deposit', wg(B.N)); D_(pass, 'airprep', cells); D_(pass, 'aircoef', cells); D_(pass, 'airrhs', cells); D_(pass, 'mgsetup0', cells);
    for (let l = 0; l < B.lv.length - 1; l++) G_(pass, 'setupc', B.bgLv[l], wg(B.lv[l + 1].n * B.lv[l + 1].m));
    D_(pass, 'pcinit', 64);
    for (let k = 0; k < CG_ITS; k++) { vcycle(pass); G_(pass, 'upds', B.bgIt[k], 64); G_(pass, 'matvec', B.bgIt[k], 64); G_(pass, 'updxr', B.bgIt[k], 64); }
    D_(pass, 'airfin', cells); D_(pass, 'beadair', wg(B.N));
  }
  function step(pass) {
    if (B.clock++ % GAS_EVERY === 0) air(pass);
    D_(pass, 'bin', wg(B.N)); D_(pass, 'force', wg(B.N)); B.par ^= 1;
  }
  function steps(n) { const e = dev.createCommandEncoder(), p = e.beginComputePass(); for (let k = 0; k < n; k++) step(p); p.end(); dev.queue.submit([e.finish()]); }
  async function readback(src, bytes) {   // a one-off look at the GPU's data (settling, the colours)
    const e = dev.createCommandEncoder(); e.copyBufferToBuffer(src, 0, B.RB, 0, bytes); dev.queue.submit([e.finish()]);
    await B.RB.mapAsync(GPUMapMode.READ); const a = new Float32Array(B.RB.getMappedRange(0, bytes)).slice(); B.RB.unmap(); return a;
  }
  async function layers() {   // two colours, in bands by height, to watch the bed mix
    const g = B, st = await readback(B.ST, 32 * B.N); if (g !== B) return;
    const o = B.par * B.N, col = new Uint32Array(B.N); let top = 0;
    for (let i = 0; i < B.N; i++) top = Math.max(top, st[4 * (o + i) + 1]);
    for (let i = 0; i < B.N; i++) col[i] = Math.floor(4 * st[4 * (o + i) + 1] / (top + R)) % 2;
    dev.queue.writeBuffer(B.COL, 0, col);
  }
  // the air speed at which the pressure drop first carries the bed's weight (Ergun at the packed fraction)
  function dragC(a, w) {
    const af = 1 - a;
    if (af < 0.8) return 150 * a * MU / (af * D * D) + 1.75 * RHO_G * w / D;
    const re = af * RHO_G * w * D / MU, cd = re < 1000 ? 24 / Math.max(re, 1e-6) * (1 + 0.15 * re ** 0.687) : 0.44;
    return 0.75 * cd * RHO_G * w / D * af ** -1.65;
  }
  async function reset(aspect) {
    busy = true; build(aspect); const g = B;
    // settle at rest, no air
    for (let k = 0; k < 1500; k += 250) steps(250);
    { const e = dev.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(pipes.zerov); p.setBindGroup(0, B.bg[B.par]); p.dispatchWorkgroups(wg(B.N)); air(p); p.end(); dev.queue.submit([e.finish()]); }
    const ap = await readback(B.AF, 4 * B.NC); if (g !== B) return;
    let s = 0, n = 0; for (let c = 0; c < B.NC; c++) if (ap[c] > 0.4) { s += ap[c]; n++; }
    const a = n ? s / n : 0.58; let lo = 0.01, hi = 5;
    for (let k = 0; k < 50; k++) { const u = (lo + hi) / 2; if (a * dragC(a, u / (1 - a)) * u / (1 - a) ** 2 > a * (RHO_P - RHO_G) * G) hi = u; else lo = u; }
    B.UMF = (lo + hi) / 2;
    await layers(); if (g !== B) return;
    // what a step costs here (with the air's share), for the pace
    await dev.queue.onSubmittedWorkDone(); let t0 = performance.now(); steps(0); await dev.queue.onSubmittedWorkDone(); const t00 = performance.now() - t0;
    t0 = performance.now(); steps(120); await dev.queue.onSubmittedWorkDone();
    B.bench = Math.max(0.002, (performance.now() - t0 - t00) / 120);
    busy = false; params(); B.last = 0; B.ahead = 0;
    emit({t: 'init', W: B.W, HT: B.HT, N: B.N, R, DX, UMF: B.UMF});
    kick();
  }

  // ---------- each frame: real time, as far as the GPU keeps up ----------
  function frame(now) {
    raf = 0; if (!B || !running || api.failed) return;
    if (busy) { kick(); return; }
    const first = !B.last, real = first ? 1 / 60 : Math.min(0.1, (now - B.last) / 1000); B.last = now;
    B.ahead = Math.min(B.ahead + real, 0.05); B.winReal += real;
    if (!first) { B.ivals.push(real); if (B.ivals.length > 61) B.ivals.shift(); if (++B.nf % 10 === 0) B.disp = [...B.ivals].sort((x, y) => x - y)[B.ivals.length >> 1]; }
    B.adj = B.inflight >= 4 ? Math.max(0.2, B.adj * 0.85) : Math.min(1, B.adj * 1.02);
    B.cap = Math.max(1, Math.floor(0.8 * B.disp * 1000 / B.bench * B.adj));
    let n = 0;
    if (B.inflight < 6) { n = Math.min(Math.floor(B.ahead / DT), B.cap); B.ahead -= n * DT; }
    B.winSteps += n;
    const e = dev.createCommandEncoder();
    if (n) { const p = e.beginComputePass(); for (let k = 0; k < n; k++) step(p); p.end(); }
    draw(e);
    dev.queue.submit([e.finish()]); B.inflight++;
    const g = B; dev.queue.onSubmittedWorkDone().then(() => { g.inflight--; });
    if (B.winReal > 0.5) { if (B.winSteps) B.ratio = B.winReal / (B.winSteps * DT); B.winReal = 0; B.winSteps = 0; emit({t: 'state', ratio: B.ratio, perStep: B.bench, n: B.N}); }
    kick();
  }
  function draw(e) {
    if (!view) return;
    const w = Math.max(1, view.w), h = Math.max(1, view.h);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const v = new ArrayBuffer(48), f = new Float32Array(v), u = new Uint32Array(v);
    f.set([view.sc, view.ox, view.oy, R, w, h]); u[6] = B.N; u[7] = B.par; f[8] = B.W; f[9] = B.HT;
    dev.queue.writeBuffer(B.VB, 0, v);
    const pass = e.beginRenderPass({colorAttachments: [{view: ctx.getCurrentTexture().createView(), clearValue: {r: 0, g: 0, b: 0, a: 0}, loadOp: 'clear', storeOp: 'store'}]});
    pass.setPipeline(dpipe.column); pass.setBindGroup(0, B.cbg); pass.draw(6);
    pass.setPipeline(dpipe.beads); pass.setBindGroup(0, B.dbg); pass.draw(6, B.N);
    pass.end();
  }
  function kick() { if (!raf && running && !api.failed) raf = requestAnimationFrame(frame); }

  api.postMessage = m => {
    if (api.failed) return;
    if (m.t === 'reset') reset(m.aspect);
    else if (m.t === 'view') { view = m; }
    else if (m.t === 'air') { U0 = m.u; params(); }
    else if (m.t === 'finger') { JET = m.J; params(); }
    else if (m.t === 'jet') { jet = m.jet; params(); }
    else if (m.t === 'g') { gx = m.gx; gy = m.gy; params(); }
    else if (m.t === 'layers') { if (B && !busy) layers(); }
    else if (m.t === 'run') { const was = running; running = m.on; if (running && !was && B) { B.last = 0; kick(); } }
  };
  api.terminate = () => { running = false; if (B) for (const b of B.bufs) b.destroy(); dev.destroy(); };
  api.debug = () => ({B, dev, pipes, steps, readback});
  return api;
};
})();
