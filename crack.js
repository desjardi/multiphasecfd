// Crack it, computed on the graphics processor (WebGPU). A steel ball from a little slingshot strikes
// a disk hanging from a clamp on two wires. The disk is a peridynamic solid computed live: every
// point under gravity, every piece colliding with the others, the clamp swinging on its wires, all at
// one pace, a few times slower than real time. The materials are stand-ins: glass-like is brittle and
// stiff enough not to sag, but its waves travel at about 10 m/s instead of glass's 5 km/s, so the
// whole event fits one clock.
// The solid follows a model similar to the lab's peridynamics solver: an ordinary state-based linear
// solid in plane strain on a square lattice of spacing h, a horizon of 3h with a tapered influence
// function, bonds that break for good past a critical stretch (with 15% scatter), a light dashpot on
// each bond, soft-sphere contact, velocity-Verlet steps. Inside, lengths are in h, densities in the
// material's, stresses in its Young's modulus.
{
const H = 0.3e-3;                  // lattice spacing [m]
const RD = 50;                     // disk radius [h]: 3 cm across
const CLAMP = 10;                  // rows of points held by the clamp
const RB = 6;                      // ball radius [h]: a 3.6 mm steel ball
const RHO_BALL = 7850, G = 9.81;
const V_MIN = 0.1, V_MAX = 4, PULL = 110;  // slingshot speeds [m/s], finer at the low end; band stretch for the top [css px]
const speed = l => V_MIN + (V_MAX - V_MIN) * Math.min(l / PULL, 1) ** 2;
const SLOW = 4;                    // the pace: this many times slower than real time, when the GPU keeps up
const WIRE = 133;                  // wire length [h]: 4 cm
const DRAG = 0.3;                  // air drag on the swinging clamp [1/s]
const SPREAD = 0.15;               // scatter of the bonds' strength
const NB = 4;                      // balls in flight at most
const GRIP = {rows: 25, boost: 2}; // the band under the clamp, 7.5 mm: up to 1 + boost times stronger, fading out over rows
// Materials: Young's modulus [Pa], Poisson ratio, density [kg/m3], breaking stretch, damping ratio of
// the fastest lattice vibrations, color
const MAT = {
  glass: {E: 3e5, nu: 0.22, rho: 2500, s0: 0.025, damp: 0.05, rgb: [160, 196, 206]},
  tough: {E: 1e5, nu: 0.3, rho: 1200, s0: 0.12, damp: 0.1, rgb: [186, 212, 228]},
  jelly: {E: 2e3, nu: 0.4, rho: 1050, s0: 0.6, damp: 0.3, rgb: [150, 205, 120]},
};

// ---------- the bond stencil: every lattice offset within the horizon, tapered influence ----------
const HOR = 3.0125, R = Math.floor(HOR);
const taper = s => s < 0.5 ? 1 : s < 1 ? 4 * s * (1 - s) : 0;
const ST = [];
for (let oy = -R; oy <= R; oy++) for (let ox = -R; ox <= R; ox++) {
  const l2 = ox * ox + oy * oy; if (l2 === 0 || l2 > HOR * HOR + 1e-12) continue;
  const l = Math.sqrt(l2); ST.push({ox, oy, l, w: taper(l / HOR)});
}
const NQ = ST.length;  // 28
const tmoment = p => { let s = 0; const n = 4000, dz = HOR / n; for (let i = 0; i < n; i++) { const z = (i + 0.5) * dz; s += taper(z / HOR) * z ** p * dz; } return s; };

// ---------- the material in lattice units ----------
function constants(m) {
  const K = 1 / (3 * (1 - 2 * m.nu)), mu = 1 / (2 * (1 + m.nu)), kap = K + mu / 3;  // plane strain
  const cvol = 2 * kap, cdev = 8 * mu;
  const c0 = 4 * kap / (Math.PI * tmoment(2)); let ss = 0; for (const b of ST) ss += c0 * b.w / b.l;
  const bound = Math.sqrt(2 / ss);  // the stiffness-sum bound on the step; the damping lowers it
  const dt = Math.min(0.85, 0.9 * (Math.sqrt(1 + m.damp * m.damp) - m.damp)) * bound;
  const vunit = Math.sqrt(m.E / m.rho), tunit = H / vunit;
  const tau = 5 * dt, le = Math.log(0.7);  // contact: 5 steps long, restitution 0.7
  return {cpr: cvol - cdev / 2, cdev, dt, td: cdev * m.damp * bound, kn: (Math.PI ** 2 + le * le) / tau ** 2, en: -2 * le / tau,
    vunit, tunit, g: G * tunit * tunit / H, s0: m.s0, ballM: RHO_BALL / m.rho * Math.PI * RB * RB};
}

// ---------- the shaders ----------
// the body buffer: the clamp's center (0, 1), angle 2, velocity (3, 4), spin 5, mass 6, inertia 7; its
// wires' attachment offsets and anchors (8-11, 12-15); the wires' rest length 16; the clamp's rest
// center (20, 21) and its bar's mass 22; then each ball, 8 slots from 24 (x, y, vx, vy, radius, mass,
// active); the balls' contact-force sums, 2 each from 24 + 8 NB; the bar's corners from 24 + 10 NB
const WGSL_COMMON = /* wgsl */`
struct Params {
  n: u32, gw: u32, ncl: u32, seed: u32,
  dt: f32, cpr: f32, cdev: f32, td: f32,
  s0: f32, spread: f32, kn: f32, en: f32,
  gx: f32, gy: f32, cw: f32, bx0: f32,
  by0: f32, nbx: u32, nby: u32, cullB: f32,
  cullX: f32, kw: f32, cwd: f32, drag: f32,
  vdamp: f32, crow: f32, rw: f32, rboost: f32,
};
const NQ = ${NQ}u;
const NBALL = ${NB}u;
const K = 4u;                         // slots per contact bin
var<private> OX: array<i32, ${NQ}> = array<i32, ${NQ}>(${ST.map(b => b.ox).join(', ')});
var<private> OY: array<i32, ${NQ}> = array<i32, ${NQ}>(${ST.map(b => b.oy).join(', ')});
var<private> LEN: array<f32, ${NQ}> = array<f32, ${NQ}>(${ST.map(b => b.l.toFixed(9)).join(', ')});
var<private> WT: array<f32, ${NQ}> = array<f32, ${NQ}>(${ST.map(b => b.w.toFixed(9)).join(', ')});
fn hash(a: u32, b: u32, s: u32) -> f32 {
  var h = ((a ^ 0x9e3779b9u) * 0x85ebca6bu) ^ ((b + s) * 0xc2b2ae35u);
  h ^= h >> 16u; h *= 0x7feb352du; h ^= h >> 15u; h *= 0x846ca68bu; h ^= h >> 16u;
  return f32(h) / 4294967296.0;
}
// a bond's breaking extension: s0 |xi| with scatter, the same seen from both ends, and stronger in
// the band just below the clamp, fading out over rw rows
fn crit(i: u32, j: u32, q: u32) -> f32 {
  let a = min(i, j); let b = max(i, j);
  let g = (hash(a, b, P.seed) + hash(a, b, P.seed + 1u) + hash(a, b, P.seed + 2u) - 1.5) * 2.0;
  let below = P.crow - f32(a / P.gw);  // rows from the bond's lower end up to the clamp
  let grip = 1.0 + P.rboost * clamp(1.0 - (below - 1.0) / P.rw, 0.0, 1.0);
  return P.s0 * LEN[q] * max(0.5, 1.0 + P.spread * g) * grip;
}
fn bget(k: u32) -> f32 { return bitcast<f32>(atomicLoad(&body[k])); }
fn bset(k: u32, v: f32) { atomicStore(&body[k], bitcast<u32>(v)); }
// forces on a ball, added up from many points at once: in fixed point (2^-19), with integer atomics,
// which every browser's shader compiler handles
const FIX = 524288.0;
fn badd(k: u32, v: f32) { atomicAdd(&body[k], bitcast<u32>(i32(round(clamp(v, -2000.0, 2000.0) * FIX)))); }
fn bsum(k: u32) -> f32 { return f32(bitcast<i32>(atomicLoad(&body[k]))) / FIX; }
`;
// sA/sB: u.xy, v.zw per lattice slot; stat: x0.xy, 1/m, info (bits 0-7 bond count, bit 8 clamped,
// bit 9 present); dyn: alive-bond mask, live, theta, A (as bits)
const WGSL_SIM = /* wgsl */`
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> sA: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> sB: array<vec4f>;
@group(0) @binding(3) var<storage, read> stat: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> dyn: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> bcount: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> bslot: array<u32>;
@group(0) @binding(7) var<storage, read_write> body: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> clist: array<u32>;
${WGSL_COMMON}
const CLAMPED = 256u;

// 1. drift: free points drift; clamped points follow the clamp; every point goes into a contact bin;
//    points that fell out of view are dropped
@compute @workgroup_size(64) fn drift(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= P.n) { return; }
  var d = dyn[i]; if (d.y == 0u) { return; }
  let st = stat[i]; let info = bitcast<u32>(st.w);
  var s = sA[i];
  if ((info & CLAMPED) != 0u) {
    let c = vec2f(bget(0u), bget(1u)); let a = bget(2u); let cv = vec2f(bget(3u), bget(4u)); let w = bget(5u);
    let r0 = st.xy - vec2f(bget(20u), bget(21u));
    let r = vec2f(cos(a) * r0.x - sin(a) * r0.y, sin(a) * r0.x + cos(a) * r0.y);
    s = vec4f(c + r - st.xy, cv + w * vec2f(-r.y, r.x));
  } else {
    s = vec4f(s.xy + P.dt * s.zw, s.zw);
  }
  sA[i] = s;
  let p = st.xy + s.xy;
  if (p.y < P.cullB || abs(p.x) > P.cullX) { d.y = 0u; dyn[i] = d; return; }
  let bx = i32(floor((p.x - P.bx0) / P.cw)); let by = i32(floor((p.y - P.by0) / P.cw));
  if (bx >= 0 && by >= 0 && bx < i32(P.nbx) && by < i32(P.nby)) {
    let b = u32(by) * P.nbx + u32(bx); let k = atomicAdd(&bcount[b], 1u);
    if (k < K) { bslot[b * K + k] = i; }
  }
}

// 2. bonds: the break test, the dilatation theta and the factor A = (cvol - cdev/2) theta / m
@compute @workgroup_size(64) fn bonds(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= P.n) { return; }
  let d = dyn[i]; if (d.y == 0u) { return; }
  let st = stat[i]; let ui = sA[i].xy; var m = d.x; var th = 0.0;
  for (var q = 0u; q < NQ; q++) {
    if (((m >> q) & 1u) == 0u) { continue; }
    let j = u32(i32(i) + OY[q] * i32(P.gw) + OX[q]);
    if (dyn[j].y == 0u) { m &= ~(1u << q); continue; }
    let du = sA[j].xy - ui; let xi = vec2f(f32(OX[q]), f32(OY[q])); let L = LEN[q];
    let y = xi + du; let e = (2.0 * dot(xi, du) + dot(du, du)) / (length(y) + L);
    if (e > crit(i, j, q)) { m &= ~(1u << q); continue; }
    th += WT[q] * L * e;
  }
  let theta = 2.0 * st.z * th;
  dyn[i] = vec4u(m, d.y, bitcast<u32>(theta), bitcast<u32>(P.cpr * theta * st.z));
}

// 3. forces: bonds (with a dashpot), contacts with other points and with the balls, gravity; free
//    points are kicked into sB; a clamped point leaves its force in sB.zw for the clamp
@compute @workgroup_size(64) fn force(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= P.n) { return; }
  let d = dyn[i]; if (d.y == 0u) { return; }
  let st = stat[i]; let si = sA[i]; let ui = si.xy; let vi = si.zw; let Ai = bitcast<f32>(d.w); let mi = st.z;
  var f = vec2f(P.gx, P.gy);
  for (var q = 0u; q < NQ; q++) {
    if (((d.x >> q) & 1u) == 0u) { continue; }
    let j = u32(i32(i) + OY[q] * i32(P.gw) + OX[q]);
    let sj = sA[j]; let dj = dyn[j];
    let du = sj.xy - ui; let xi = vec2f(f32(OX[q]), f32(OY[q])); let L = LEN[q];
    let y = xi + du; let yl = length(y); let n = y / yl;
    let e = (2.0 * dot(xi, du) + dot(du, du)) / (yl + L);
    let rate = dot(sj.zw - vi, n);
    let T = WT[q] * ((Ai + bitcast<f32>(dj.w)) * L + (P.cdev * e + P.td * rate) * (mi + stat[j].z));
    f += T * n;
  }
  // contacts with every point close by, bonded or not: spring and damper on the overlap, engaged a
  // little early when closing fast
  let p = st.xy + ui;
  let bx = i32(floor((p.x - P.bx0) / P.cw)); let by = i32(floor((p.y - P.by0) / P.cw));
  let dc = 0.9; let clip = 0.2 * dc; let kk = 0.5 * P.kn; let ee = 0.5 * P.en;
  for (var oy = -1; oy <= 1; oy++) { for (var ox = -1; ox <= 1; ox++) {
    let cx = bx + ox; let cy = by + oy;
    if (cx < 0 || cy < 0 || cx >= i32(P.nbx) || cy >= i32(P.nby)) { continue; }
    let b = u32(cy) * P.nbx + u32(cx); let cnt = min(atomicLoad(&bcount[b]), K);
    for (var k = 0u; k < cnt; k++) {
      let j = bslot[b * K + k]; if (j == i) { continue; }
      let sj = sA[j]; let dd = stat[j].xy + sj.xy - p; let d2 = dot(dd, dd);
      if (d2 >= 1.1664 || d2 == 0.0) { continue; }
      let dist = sqrt(d2); let n = dd / dist; let vn = dot(vi - sj.zw, n);
      let del = min(dc + min(abs(vn) * P.dt, clip) - dist, clip);
      if (del > 0.0) { f += -(kk * del + ee * vn) * n; }
    }
  } }
  for (var bb = 0u; bb < NBALL; bb++) {
    let o = 24u + 8u * bb; if (bget(o + 6u) == 0.0) { continue; }
    let r = bget(o + 4u); let M = bget(o + 5u);
    let dd = vec2f(bget(o), bget(o + 1u)) - p; let d2 = dot(dd, dd); let de = r + 0.45; let cl = 0.2 * de;
    if (d2 >= (de + cl) * (de + cl)) { continue; }
    let dist = sqrt(d2); let n = dd / dist; let vn = dot(vi - vec2f(bget(o + 2u), bget(o + 3u)), n);
    let del = min(de + min(abs(vn) * P.dt, cl) - dist, cl);
    if (del <= 0.0) { continue; }
    let me = M / (1.0 + M); let s = -(me * P.kn * del + me * P.en * vn);
    f += s * n;
    let a = 24u + 8u * NBALL + 2u * bb; badd(a, -s * n.x); badd(a + 1u, -s * n.y);
  }
  if ((bitcast<u32>(st.w) & CLAMPED) != 0u) { sB[i] = vec4f(ui, f); }
  else { sB[i] = vec4f(ui, (vi + P.dt * f) * (1.0 - P.vdamp)); }  // vdamp: only while settling
}

// 4. the clamp and the balls: 256 threads add up the forces on the clamp's points (and their torque),
//    then one thread moves the clamp (gravity on its bar, its two wires, a little drag) and the balls
//    (their contact forces and gravity)
var<workgroup> RX: array<f32, 256>;
var<workgroup> RY: array<f32, 256>;
var<workgroup> RT: array<f32, 256>;
@compute @workgroup_size(256) fn rigid(@builtin(local_invocation_index) t: u32) {
  let c = vec2f(bget(0u), bget(1u));
  var fx = 0.0; var fy = 0.0; var tq = 0.0;
  for (var k = t; k < P.ncl; k += 256u) {
    let i = clist[k]; if (dyn[i].y == 0u) { continue; }
    let s = sB[i]; let r = stat[i].xy + s.xy - c;
    fx += s.z; fy += s.w; tq += r.x * s.w - r.y * s.z;
  }
  RX[t] = fx; RY[t] = fy; RT[t] = tq;
  workgroupBarrier();
  for (var w2 = 128u; w2 > 0u; w2 >>= 1u) {
    if (t < w2) { RX[t] += RX[t + w2]; RY[t] += RY[t + w2]; RT[t] += RT[t + w2]; }
    workgroupBarrier();
  }
  if (t != 0u) { return; }
  let h = P.dt;
  var F = vec2f(RX[0], RY[0]); var Tq = RT[0];
  let a = bget(2u); var v = vec2f(bget(3u), bget(4u)); var w = bget(5u);
  let M = bget(6u); let I = bget(7u); let mbar = bget(22u);
  F += mbar * vec2f(P.gx, P.gy) - P.drag * M * v; Tq -= P.drag * I * w;
  for (var k = 0u; k < 2u; k++) {
    let o = 8u + 4u * k; let ro = vec2f(bget(o), bget(o + 1u));
    let r = vec2f(cos(a) * ro.x - sin(a) * ro.y, sin(a) * ro.x + cos(a) * ro.y);
    let dd = vec2f(bget(o + 2u), bget(o + 3u)) - c - r; let l = length(dd); let n = dd / l;
    let L0 = bget(16u);
    if (l > L0) {  // a wire pulls along itself when stretched, never pushes
      let rate = -dot(v + w * vec2f(-r.y, r.x), n);
      let T = max(0.0, M * (P.kw * (l - L0) + P.cwd * rate));
      F += T * n; Tq += r.x * T * n.y - r.y * T * n.x;
    }
  }
  v += h * F / M; w += h * Tq / I;
  bset(0u, c.x + h * v.x); bset(1u, c.y + h * v.y); bset(2u, a + h * w); bset(3u, v.x); bset(4u, v.y); bset(5u, w);
  for (var bb = 0u; bb < NBALL; bb++) {
    let o = 24u + 8u * bb; let ac = 24u + 8u * NBALL + 2u * bb;
    if (bget(o + 6u) != 0.0) {
      let Mb = bget(o + 5u);
      let vb = vec2f(bget(o + 2u), bget(o + 3u)) + h * (vec2f(bsum(ac), bsum(ac + 1u)) / Mb + vec2f(P.gx, P.gy));
      let pb = vec2f(bget(o), bget(o + 1u)) + h * vb;
      bset(o, pb.x); bset(o + 1u, pb.y); bset(o + 2u, vb.x); bset(o + 3u, vb.y);
      if (pb.y < P.cullB || abs(pb.x) > P.cullX) { bset(o + 6u, 0.0); }
    }
    bset(ac, 0.0); bset(ac + 1u, 0.0);
  }
}

// 5. empty the contact bins for the next step: each point empties the bin it went into, so the cost
//    goes with the points, not with the bins
@compute @workgroup_size(64) fn clear(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= P.n) { return; }
  if (dyn[i].y == 0u) { return; }
  let p = stat[i].xy + sB[i].xy;
  let bx = i32(floor((p.x - P.bx0) / P.cw)); let by = i32(floor((p.y - P.by0) / P.cw));
  if (bx >= 0 && by >= 0 && bx < i32(P.nbx) && by < i32(P.nby)) { atomicStore(&bcount[u32(by) * P.nbx + u32(bx)], 0u); }
}
`;
// drawing: the points as squares colored by stress and damage, the balls, the clamp and its wires
const WGSL_DRAW = /* wgsl */`
struct View { sx: f32, sy: f32, ox: f32, oy: f32, r: f32, g: f32, b: f32, sc: f32, px: f32, n: u32, gw: u32, pad: f32 };
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> s: array<vec4f>;
@group(0) @binding(2) var<storage, read> stat: array<vec4f>;
@group(0) @binding(3) var<storage, read> dyn: array<vec4u>;
@group(0) @binding(4) var<storage, read> body: array<u32>;
fn bf(k: u32) -> f32 { return bitcast<f32>(body[k]); }
fn ndc(p: vec2f) -> vec4f { return vec4f(p.x * V.sx + V.ox, p.y * V.sy + V.oy, 0.0, 1.0); }
var<private> QUAD: array<vec2f, 6> = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1));
var<private> CORNER: array<u32, 6> = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u);
struct Out { @builtin(position) pos: vec4f, @location(0) col: vec4f, @location(1) uv: vec2f };

@vertex fn points(@builtin(vertex_index) k: u32, @builtin(instance_index) i: u32) -> Out {
  var o: Out; let d = dyn[i]; let st = stat[i]; let info = bitcast<u32>(st.w);
  if (d.y == 0u || (info & 512u) == 0u) { o.pos = vec4f(2.0, 2.0, 0.0, 1.0); return o; }
  let nb0 = f32(info & 255u); let left = f32(countOneBits(d.x));
  let loose = left == 0.0;
  let half = select(0.6, 0.35, loose);
  o.pos = ndc(st.xy + s[i].xy + half * QUAD[k]);
  var c = vec3f(V.r, V.g, V.b);
  let sg = clamp(bitcast<f32>(d.z) * V.sc, -1.0, 1.0); let w = 0.85 * sqrt(abs(sg));
  c = mix(c, select(vec3f(36.0, 96.0, 196.0), vec3f(226.0, 110.0, 40.0), sg > 0.0) / 255.0, w);   // squeezed blue, stretched orange
  let dmg = clamp(((nb0 - left) / max(nb0, 1.0) - 0.15) / 0.3, 0.0, 1.0);
  c = mix(c, vec3f(28.0, 30.0, 34.0) / 255.0, dmg);                                              // broken bonds: dark
  if (loose) { c = vec3f(0.42); }
  o.col = vec4f(c, 1.0); o.uv = QUAD[k]; return o;
}
@vertex fn balls(@builtin(vertex_index) k: u32, @builtin(instance_index) b: u32) -> Out {
  var o: Out; let ob = 24u + 8u * b;
  if (bf(ob + 6u) == 0.0) { o.pos = vec4f(2.0, 2.0, 0.0, 1.0); return o; }
  let r = max(bf(ob + 4u), 2.5 / V.px);
  o.pos = ndc(vec2f(bf(ob), bf(ob + 1u)) + r * QUAD[k]); o.uv = QUAD[k]; o.col = vec4f(0.0, 0.0, 0.0, 2.0); return o;
}
@vertex fn bar(@builtin(vertex_index) k: u32) -> Out {
  var o: Out; let c = vec2f(bf(0u), bf(1u)); let a = bf(2u);
  let rot = mat2x2f(cos(a), sin(a), -sin(a), cos(a));
  let base = 24u + 10u * ${NB}u;
  if (k < 6u) {   // the bar
    let idx = CORNER[k];
    o.pos = ndc(c + rot * vec2f(bf(base + 2u * idx), bf(base + 2u * idx + 1u))); o.col = vec4f(0.173, 0.192, 0.212, 1.0);
  } else {        // the wires, as thin quads
    let wi = (k - 6u) / 6u; let kk = (k - 6u) % 6u; let o8 = 8u + 4u * wi;
    let p0 = c + rot * vec2f(bf(o8), bf(o8 + 1u)); let p1 = vec2f(bf(o8 + 2u), bf(o8 + 3u));
    let t = normalize(p1 - p0); let n = vec2f(-t.y, t.x) * (0.7 / V.px);
    let q = QUAD[kk]; let p = select(p0, p1, q.y > 0.0) + n * q.x;
    o.pos = ndc(p); o.col = vec4f(0.55, 0.55, 0.53, 1.0);
  }
  o.uv = vec2f(0.0); return o;
}
@fragment fn frag(i: Out) -> @location(0) vec4f {
  if (i.col.a > 1.5) {  // a ball: a shaded steel disc
    let r2 = dot(i.uv, i.uv); if (r2 > 1.0) { discard; }
    let hl = length(i.uv - vec2f(-0.35, 0.35));
    let c = mix(vec3f(0.85, 0.87, 0.88), mix(vec3f(0.49, 0.52, 0.55), vec3f(0.17, 0.19, 0.21), smoothstep(0.45, 1.0, hl)), smoothstep(0.1, 0.45, hl));
    return vec4f(c, 1.0);
  }
  return i.col;
}
`;

// ---------- the page ----------
const gpuC = document.getElementById('gpu'), ov = document.getElementById('ov'), octx = ov.getContext('2d');
const hint = document.getElementById('hint'), slowEl = document.getElementById('slow'), stat = document.getElementById('stat');
const sent = new Set(), track = (path, title) => { const g = window.goatcounter; if (sent.has(path) || !g || !g.count) return; sent.add(path); g.count({path, title, event: true}); };
const fmt = x => Math.round(x).toLocaleString('en-US');
let dev, ctx, fmtTex, pipes = {}, buf = {}, groups = [], drawGroups = [], cur = 0, matKey = 'glass', C, N = 0, GW = 0, NCL = 0;
let Wpx = 0, Hpx = 0, dpr = 1, S = 1, OXp = 0, OYp = 0, last = 0, simAhead = 0, cap = 40, ratio = SLOW, raf = 0, aim = null, vlast = 0;
let occ = new Set(), broken = 0, nb0sum = 0, reading = false, frameNo = 0, ballSlot = 0;
const VIEW = {x0: -160, x1: 160, y0: -170, y1: 110};     // the world the canvas shows at least [h]
let vis = {l: VIEW.x0, r: VIEW.x1, b: VIEW.y0, t: VIEW.y1};  // and all it shows
const BINS = {x0: -400, y0: -400, w: 1.1};                // contact bins over more than the widest or tallest canvas shows
const NBX = Math.ceil(800 / BINS.w), NBY = Math.ceil(650 / BINS.w), KSLOT = 4;
const CULL = 20;                                          // points and balls this far past the canvas's edges are dropped [h]

async function start() {
  if (!navigator.gpu) return unsupported();
  try {
    const ad = await navigator.gpu.requestAdapter({powerPreference: 'high-performance'}).catch(() => null);
    if (!ad) return unsupported();
    dev = await ad.requestDevice();
    dev.lost.then(i => { if (i.reason !== 'destroyed') fail(`the graphics processor was reset (${i.message}): reload the page`); });
    dev.addEventListener('uncapturederror', e => fail(e.error.message));
    ctx = gpuC.getContext('webgpu'); fmtTex = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({device: dev, format: fmtTex, alphaMode: 'opaque'});
    const sim = dev.createShaderModule({code: WGSL_SIM}), dm = dev.createShaderModule({code: WGSL_DRAW});
    for (const [name, m] of [['simulation', sim], ['drawing', dm]]) {  // say what a browser's shader compiler did not accept
      const e = (await m.getCompilationInfo()).messages.find(x => x.type === 'error');
      if (e) return fail(`the ${name} shader, line ${e.lineNum}: ${e.message}`);
    }
    for (const e of ['drift', 'bonds', 'force', 'rigid', 'clear']) { step = `the ${e} pass`; pipes[e] = await dev.createComputePipelineAsync({layout: 'auto', compute: {module: sim, entryPoint: e}}); }
    const target = [{format: fmtTex}];
    for (const e of ['points', 'balls', 'bar']) { step = `drawing the ${e}`; pipes[e] = await dev.createRenderPipelineAsync({layout: 'auto', vertex: {module: dm, entryPoint: e}, fragment: {module: dm, entryPoint: 'frag', targets: target}}); }
    step = 'running'; reset(); kick();
  } catch (e) { fail(e.message || String(e)); }
}
// anything the graphics processor refused, said on the page rather than left as a blank tank
let failed = false, step = 'starting';
function fail(msg, where = step) {
  if (failed) return; failed = true;
  cancelAnimationFrame(raf); raf = -1;  // and no more frames
  const s = String(msg); console.error('Crack it:', where, s);
  // a shader compiler's message can start with the whole translated source: show its errors
  const k = s.search(/program_source:\d+:\d+: error|Compilation failed/), tail = k >= 0 ? s.slice(k) : s;
  hint.textContent = `This demo could not start on this graphics processor (${where}): ${tail.slice(0, 600)}`;
  hint.classList.add('err'); hint.style.opacity = 1;
}
function unsupported() {
  hint.textContent = 'This demo needs WebGPU: Chrome or Edge, or Safari 26 or later';
  hint.classList.add('full');
}

// ---------- building a disk ----------
function reset() {
  const m = MAT[matKey]; C = constants(m);
  GW = 2 * RD + 1; const n = GW * GW, top = 2 * RD; N = n;
  const present = new Uint8Array(n);
  for (let j = 0; j < GW; j++) for (let i = 0; i < GW; i++) if ((i - RD) ** 2 + (j - RD) ** 2 <= (RD + 0.3) ** 2) present[j * GW + i] = 1;
  const stv = new Float32Array(4 * n), stu = new Uint32Array(stv.buffer), dyn = new Uint32Array(4 * n), s = new Float32Array(4 * n);
  const cl = []; let xmin = 1e9, xmax = -1e9, ymin = 1e9, npts = 0; nb0sum = 0;
  for (let j = 0; j < GW; j++) for (let i = 0; i < GW; i++) {
    const k = j * GW + i; if (!present[k]) continue;
    let mask = 0, mm = 0, nb = 0;
    ST.forEach((b, q) => { const ii = i + b.ox, jj = j + b.oy; if (ii >= 0 && jj >= 0 && ii < GW && jj < GW && present[jj * GW + ii]) { mask |= 1 << q; mm += b.w * b.l * b.l; nb++; } });
    const x = i - RD, y = j - RD, isC = j > top - CLAMP;
    stv[4 * k] = x; stv[4 * k + 1] = y; stv[4 * k + 2] = 1 / mm; stu[4 * k + 3] = nb | (isC ? 256 : 0) | 512;
    dyn[4 * k] = mask >>> 0; dyn[4 * k + 1] = 1; nb0sum += nb; npts++;
    if (isC) { cl.push(k); xmin = Math.min(xmin, x); xmax = Math.max(xmax, x); ymin = Math.min(ymin, y); }
  }
  NCL = cl.length;
  // the clamp: a steel bar around the top rows, 2.5 times the disk's mass, with the points it holds
  const bar = {x0: xmin - 3, x1: xmax + 3, y0: ymin - 0.6, y1: top - RD + 3.5};
  const wb = bar.x1 - bar.x0, hb = bar.y1 - bar.y0, mbar = 2.5 * npts, Ibar = mbar * (wb * wb + hb * hb) / 12;
  const cb = [(bar.x0 + bar.x1) / 2, (bar.y0 + bar.y1) / 2];
  let M = mbar, cx = mbar * cb[0], cy = mbar * cb[1];
  for (const k of cl) { M++; cx += stv[4 * k]; cy += stv[4 * k + 1]; }
  cx /= M; cy /= M;
  let I = Ibar + mbar * ((cb[0] - cx) ** 2 + (cb[1] - cy) ** 2);
  for (const k of cl) I += (stv[4 * k] - cx) ** 2 + (stv[4 * k + 1] - cy) ** 2;
  const body = new Float32Array(24 + 10 * NB + 8);
  body.set([cx, cy, 0, 0, 0, 0, M, I], 0);
  const kw = (0.05 / C.dt) ** 2, cwd = 2 * 0.7 * (0.05 / C.dt);  // stiff wires, well damped
  const L0 = WIRE - (mbar + npts) * C.g / (2 * kw * M);           // stretched just enough to carry everything at rest
  [[bar.x0 + 3, bar.y1], [bar.x1 - 3, bar.y1]].forEach((p, w) => body.set([p[0] - cx, p[1] - cy, p[0], p[1] + WIRE], 8 + 4 * w));
  body[16] = L0; body[20] = cx; body[21] = cy; body[22] = mbar;
  [[bar.x0, bar.y0], [bar.x1, bar.y0], [bar.x1, bar.y1], [bar.x0, bar.y1]].forEach((p, q) => body.set([p[0] - cx, p[1] - cy], 24 + 10 * NB + 2 * q));
  // the buffers
  for (const b of Object.values(buf)) if (b.destroy) b.destroy();
  buf = {};
  const mk = (data, usage) => { const b = dev.createBuffer({size: Math.max(16, data.byteLength), usage: usage | GPUBufferUsage.COPY_DST}); dev.queue.writeBuffer(b, 0, data); return b; };
  const SU = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
  buf.sA = mk(s, SU); buf.sB = mk(s, SU); buf.stat = mk(stv, GPUBufferUsage.STORAGE); buf.dyn = mk(dyn, SU);
  buf.bcount = mk(new Uint32Array(NBX * NBY), GPUBufferUsage.STORAGE); buf.bslot = mk(new Uint32Array(NBX * NBY * KSLOT), GPUBufferUsage.STORAGE);
  buf.body = mk(body, SU); buf.clist = mk(new Uint32Array(cl), GPUBufferUsage.STORAGE);
  const P = new ArrayBuffer(112), Pf = new Float32Array(P), Pu = new Uint32Array(P);
  Pu[0] = n; Pu[1] = GW; Pu[2] = NCL; Pu[3] = Math.floor(Math.random() * 1e9);
  Pf[4] = C.dt; Pf[5] = C.cpr; Pf[6] = C.cdev; Pf[7] = C.td; Pf[8] = C.s0; Pf[9] = SPREAD; Pf[10] = C.kn; Pf[11] = C.en;
  Pf[12] = 0; Pf[13] = -C.g; Pf[14] = BINS.w; Pf[15] = BINS.x0; Pf[16] = BINS.y0; Pu[17] = NBX; Pu[18] = NBY; Pf[19] = vis.b - CULL;
  Pf[20] = Math.max(-vis.l, vis.r) + CULL; Pf[21] = kw; Pf[22] = cwd; Pf[23] = DRAG * C.tunit; Pf[25] = top - CLAMP + 1; Pf[26] = GRIP.rows; Pf[27] = GRIP.boost;
  buf.P = mk(P, GPUBufferUsage.UNIFORM);
  buf.view = dev.createBuffer({size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
  buf.read = dev.createBuffer({size: 32 * n, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
  const group = (pipe, list) => dev.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: list.map(([binding, buffer]) => ({binding, resource: {buffer}}))});
  // both directions of the ping-pong: sA -> sB, then sB -> sA
  groups = [0, 1].map(dir => {
    const a = dir ? buf.sB : buf.sA, b = dir ? buf.sA : buf.sB;
    return {
      drift: group(pipes.drift, [[0, buf.P], [1, a], [3, buf.stat], [4, buf.dyn], [5, buf.bcount], [6, buf.bslot], [7, buf.body]]),
      bonds: group(pipes.bonds, [[0, buf.P], [1, a], [3, buf.stat], [4, buf.dyn]]),
      force: group(pipes.force, [[0, buf.P], [1, a], [2, b], [3, buf.stat], [4, buf.dyn], [5, buf.bcount], [6, buf.bslot], [7, buf.body]]),
      rigid: group(pipes.rigid, [[0, buf.P], [2, b], [3, buf.stat], [4, buf.dyn], [7, buf.body], [8, buf.clist]]),
      clear: group(pipes.clear, [[0, buf.P], [2, b], [3, buf.stat], [4, buf.dyn], [5, buf.bcount]]),
    };
  });
  drawGroups = [buf.sA, buf.sB].map(sb => ({
    points: group(pipes.points, [[0, buf.view], [1, sb], [2, buf.stat], [3, buf.dyn]]),
    balls: group(pipes.balls, [[0, buf.view], [4, buf.body]]),
    bar: group(pipes.bar, [[0, buf.view], [4, buf.body]]),
  }));
  cur = 0; simAhead = 0; ratio = SLOW; vlast = 0; broken = 0; occ = new Set(); ballSlot = 0; aim = null; reading = false;
  // let the disk settle under its weight before showing it: gravity ramped in, with heavy damping,
  // so no jolt can break it at the clamp
  buf.Pdata = P;
  for (let stage = 1; stage <= 14; stage++) {
    const ramp = Math.min(1, stage / 10);
    Pf[13] = -C.g * ramp; Pf[24] = stage <= 12 ? 0.02 : 0.005; dev.queue.writeBuffer(buf.P, 0, P);
    const enc = dev.createCommandEncoder(); for (let k = 0; k < 60; k++) encodeStep(enc); dev.queue.submit([enc.finish()]);
  }
  Pf[13] = -C.g; Pf[24] = 0; dev.queue.writeBuffer(buf.P, 0, P);
  layout(); status();
}

function encodeStep(enc) {
  const g = groups[cur], wg = Math.ceil(N / 64);
  const pass = enc.beginComputePass();
  pass.setPipeline(pipes.drift); pass.setBindGroup(0, g.drift); pass.dispatchWorkgroups(wg);
  pass.setPipeline(pipes.bonds); pass.setBindGroup(0, g.bonds); pass.dispatchWorkgroups(wg);
  pass.setPipeline(pipes.force); pass.setBindGroup(0, g.force); pass.dispatchWorkgroups(wg);
  pass.setPipeline(pipes.rigid); pass.setBindGroup(0, g.rigid); pass.dispatchWorkgroups(1);
  pass.setPipeline(pipes.clear); pass.setBindGroup(0, g.clear); pass.dispatchWorkgroups(wg);
  pass.end();
  cur ^= 1;
}

// ---------- view ----------
function layout() {
  const r = gpuC.getBoundingClientRect(); dpr = Math.min(devicePixelRatio || 1, 2);
  Wpx = Math.max(1, Math.round(r.width * dpr)); Hpx = Math.max(1, Math.round(r.height * dpr));
  gpuC.width = ov.width = Wpx; gpuC.height = ov.height = Hpx;
  S = Math.min(Wpx / (VIEW.x1 - VIEW.x0), Hpx / (VIEW.y1 - VIEW.y0));  // px per h
  OXp = Wpx / 2 - S * (VIEW.x0 + VIEW.x1) / 2; OYp = Hpx / 2 + S * (VIEW.y0 + VIEW.y1) / 2;
  // all the canvas shows, which on a wide or tall screen is more than VIEW: balls and pieces live
  // until they leave it
  vis = {l: -OXp / S, r: (Wpx - OXp) / S, b: (OYp - Hpx) / S, t: OYp / S};
  if (buf.Pdata) { const Pf = new Float32Array(buf.Pdata); Pf[19] = vis.b - CULL; Pf[20] = Math.max(-vis.l, vis.r) + CULL; dev.queue.writeBuffer(buf.P, 0, buf.Pdata); }
}
const X = x => OXp + x * S, Y = y => OYp - y * S;
const toWorld = e => { const r = ov.getBoundingClientRect(); return {x: ((e.clientX - r.left) * dpr - OXp) / S, y: (OYp - (e.clientY - r.top) * dpr) / S}; };
function writeView() {
  const m = MAT[matKey], v = new Float32Array(12), vu = new Uint32Array(v.buffer);
  v[0] = 2 * S / Wpx; v[1] = 2 * S / Hpx; v[2] = 2 * OXp / Wpx - 1; v[3] = 1 - 2 * OYp / Hpx;
  v[4] = m.rgb[0] / 255; v[5] = m.rgb[1] / 255; v[6] = m.rgb[2] / 255; v[7] = 1 / (3 * C.s0); v[8] = S; vu[9] = N; vu[10] = GW;
  dev.queue.writeBuffer(buf.view, 0, v);
}

// ---------- each frame: as many steps as keep the pace, then draw ----------
const debug = /[?&]debug\b/.test(location.search);  // with ?debug, the frame rate and the steps per frame too
let fps = 60, inflight = 0, winReal = 0, winSim = 0, skipped = 0, gpuMs = 0, disp = 1 / 60, nframes = 0;
const ivals = [];
// a frame's work is queued: count it until the GPU is done, and time how long that takes (for ?debug)
const queued = () => { inflight++; const d = dev, t0 = performance.now(); d.queue.onSubmittedWorkDone().then(() => { if (dev !== d) return; inflight--; gpuMs = 0.9 * gpuMs + 0.1 * (performance.now() - t0); }); };
function frame(now) {
  raf = 0;
  const first = !last, real = first ? 1 / 60 : Math.min(0.1, (now - last) / 1000); last = now;
  simAhead += real / SLOW / C.tunit; winReal += real;
  // at most two frames of work queued on the GPU: a browser that does not hold frames back while the
  // GPU is behind would otherwise let the queue, and the lag, grow
  if (inflight >= 2) { skipped++; cap = Math.max(20, Math.floor(cap * 0.9)); overlay(); kick(); return; }
  const n = Math.min(Math.floor(simAhead / C.dt), cap); simAhead -= n * C.dt; winSim += n * C.dt * C.tunit;
  if (simAhead > 4 * cap * C.dt) simAhead = 0;  // the GPU cannot keep up: drop the backlog, run slower
  const enc = dev.createCommandEncoder();
  for (let k = 0; k < n; k++) encodeStep(enc);
  writeView();
  const pass = enc.beginRenderPass({colorAttachments: [{view: ctx.getCurrentTexture().createView(), clearValue: {r: 0.929, g: 0.929, b: 0.929, a: 1}, loadOp: 'clear', storeOp: 'store'}]});
  const dg = drawGroups[cur];
  pass.setPipeline(pipes.bar); pass.setBindGroup(0, dg.bar); pass.draw(18);
  pass.setPipeline(pipes.points); pass.setBindGroup(0, dg.points); pass.draw(6, N);
  pass.setPipeline(pipes.balls); pass.setBindGroup(0, dg.balls); pass.draw(6, NB);
  pass.end();
  // now and then, read the points back: for the aiming line and the count of broken bonds
  if (!reading && frameNo++ % 12 === 0) {
    enc.copyBufferToBuffer(cur ? buf.sB : buf.sA, 0, buf.read, 0, 16 * N); enc.copyBufferToBuffer(buf.dyn, 0, buf.read, 16 * N, 16 * N);
    dev.queue.submit([enc.finish()]); reading = true; queued();
    const rb = buf.read;
    rb.mapAsync(GPUMapMode.READ).then(() => {
      const f = new Float32Array(rb.getMappedRange().slice(0)), u = new Uint32Array(f.buffer), o = new Set(); let left = 0;
      for (let i = 0; i < N; i++) {
        if (!u[4 * N + 4 * i + 1]) continue;
        const x = (i % GW) - RD + f[4 * i], y = Math.floor(i / GW) - RD + f[4 * i + 1];
        o.add(Math.round(x) * 4099 + Math.round(y)); left += popcount(u[4 * N + 4 * i]);
      }
      rb.unmap(); if (rb !== buf.read) return;
      occ = o; broken = Math.max(broken, Math.round((nb0sum - left) / 2)); reading = false; status();
    }).catch(() => { if (rb === buf.read) reading = false; });
  } else { dev.queue.submit([enc.finish()]); queued(); }
  // the display's own frame interval, whatever its rate: the median of the last second's, which a few
  // odd frames do not sway. If frames come late while the steps are capped, the GPU is the bottleneck:
  // take fewer steps; if they come on time, more
  if (!first) { ivals.push(real); if (ivals.length > 61) ivals.shift(); if (++nframes % 10 === 0 && ivals.length > 10) disp = [...ivals].sort((a, b) => a - b)[ivals.length >> 1]; }
  if (n >= cap && real > 1.4 * disp) cap = Math.max(20, Math.floor(cap * 0.9)); else if (n >= cap && real < 1.2 * disp) cap = Math.min(800, Math.ceil(cap * 1.05));
  if (winReal > 0.5) { if (winSim) ratio = winReal / winSim; winReal = winSim = 0; }  // the pace, over half a second
  fps = 0.95 * fps + 0.05 / Math.max(real, 1e-3);
  slowEl.textContent = `${ratio < 10 ? ratio.toFixed(1) : Math.round(ratio)}× slower than real time` + (debug ? ` · ${Math.round(fps)} fps · ${n} steps/frame (cap ${cap}) · GPU done ${gpuMs.toFixed(1)} ms after each frame · ${skipped} frames waited for it` : '');
  overlay();
  kick();
}
function kick() { if (!raf) raf = requestAnimationFrame(frame); }
const popcount = v => { v = v - ((v >>> 1) & 0x55555555); v = (v & 0x33333333) + ((v >>> 2) & 0x33333333); return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24; };

function status() {
  if (failed) return;
  hint.textContent = vlast ? '' : 'Press anywhere to place the slingshot, pull back and let go';
  const bits = [];
  if (vlast) bits.push(`ball ${vlast < 10 ? vlast.toFixed(1) : fmt(vlast)} m/s`);
  if (broken) bits.push(`${fmt(broken)} bonds broken`);
  stat.textContent = bits.join(' · ');
}

// ---------- the slingshot ----------
function fire(a, dx, dy, v) {
  const u = v / C.vunit;  // the ball's speed in the solver's units
  let x = a.x, y = a.y;
  for (let n = 0; n < 400 && near(x, y); n++) { x -= 0.5 * dx; y -= 0.5 * dy; }  // start clear of the disk
  const o = 24 + 8 * (ballSlot++ % NB);
  dev.queue.writeBuffer(buf.body, 4 * o, new Float32Array([x, y, u * dx, u * dy, RB, C.ballM, 1, 0]));
  vlast = v; status(); track('crack-fire', 'Fired the slingshot');
}
function near(x, y) {
  const r = Math.ceil(RB + 2), cx = Math.round(x), cy = Math.round(y);
  for (let i = -r; i <= r; i++) for (let j = -r; j <= r; j++) if (i * i + j * j <= r * r && occ.has((cx + i) * 4099 + cy + j)) return true;
  return false;
}
// the ball's path under gravity, from the slingshot until it reaches the disk or leaves the view
function path(a, dx, dy, v) {
  const u = v / H, gh = G / H, out = [];
  let x = a.x, y = a.y, wx = u * dx, wy = u * dy;
  for (let n = 0; n < 3000; n++) {
    const tau = 1 / Math.hypot(wx, wy); x += wx * tau; y += wy * tau; wy -= gh * tau;
    if (near(x, y) || x < vis.l || x > vis.r || y < vis.b || y > vis.t) break;
    if (n % 5 === 4) out.push({x, y});
  }
  return out;
}
function overlay() {  // the slingshot, its bands, the ball in it and the ball's path
  octx.clearRect(0, 0, Wpx, Hpx);
  if (!aim) return;
  const u = dpr, ax = X(aim.a.x), ay = Y(aim.a.y);
  if (aim.l > 4) { octx.fillStyle = 'rgba(22,22,22,.45)'; for (const q of aim.path) { octx.beginPath(); octx.arc(X(q.x), Y(q.y), 1.6 * u, 0, 2 * Math.PI); octx.fill(); } }
  octx.lineCap = 'round'; octx.strokeStyle = '#5b4636'; octx.lineWidth = 3 * u; octx.beginPath();
  octx.moveTo(ax, ay + 26 * u); octx.lineTo(ax, ay + 10 * u); octx.lineTo(ax - 8 * u, ay - 3 * u); octx.moveTo(ax, ay + 10 * u); octx.lineTo(ax + 8 * u, ay - 3 * u); octx.stroke();
  const px = X(aim.p.x), py = Y(aim.p.y);
  octx.strokeStyle = '#8a5a2b'; octx.lineWidth = 1.5 * u; octx.beginPath(); octx.moveTo(ax - 8 * u, ay - 3 * u); octx.lineTo(px, py); octx.lineTo(ax + 8 * u, ay - 3 * u); octx.stroke();
  const r = Math.max(RB * S, 2.5 * u), gr = octx.createRadialGradient(px - r * 0.35, py - r * 0.35, r * 0.1, px, py, r);
  gr.addColorStop(0, '#d9dde0'); gr.addColorStop(0.45, '#7d858c'); gr.addColorStop(1, '#2c3136');
  octx.fillStyle = gr; octx.beginPath(); octx.arc(px, py, r, 0, 2 * Math.PI); octx.fill();
  if (aim.l > 4) {
    octx.font = `600 ${13 * u}px Barlow, sans-serif`; octx.fillStyle = '#161616';
    const v = speed(aim.l), txt = `${v < 10 ? v.toFixed(1) : Math.round(v)} m/s`, w = octx.measureText(txt).width;
    octx.fillText(txt, px - aim.d.x * 26 * u - w / 2, py + aim.d.y * 26 * u + 4 * u);
  }
}
function pull(e) {
  const dx = e.clientX - aim.cx, dy = e.clientY - aim.cy, l = Math.hypot(dx, dy), m = Math.min(l, 1.1 * PULL), k = l ? m / l : 0;
  aim.l = m; aim.p = toWorld({clientX: aim.cx + dx * k, clientY: aim.cy + dy * k});
  const wx = aim.a.x - aim.p.x, wy = aim.a.y - aim.p.y, wl = Math.hypot(wx, wy) || 1;
  aim.d = {x: wx / wl, y: wy / wl}; aim.path = m > 4 ? path(aim.a, aim.d.x, aim.d.y, speed(m)) : [];
}
ov.addEventListener('pointerdown', e => { if (!dev) return; ov.setPointerCapture(e.pointerId); const a = toWorld(e); aim = {a, p: a, cx: e.clientX, cy: e.clientY, l: 0, d: {x: 1, y: 0}, path: []}; });
ov.addEventListener('pointermove', e => { if (aim) pull(e); });
ov.addEventListener('pointerup', e => { if (!aim) return; pull(e); const {a, d, l} = aim; aim = null; if (l > 4) fire(a, d.x, d.y, speed(l)); });
ov.addEventListener('pointercancel', () => { aim = null; });
ov.addEventListener('contextmenu', e => e.preventDefault());
for (const t of ['touchstart', 'touchmove']) ov.addEventListener(t, e => e.preventDefault(), {passive: false});
for (const b of document.querySelectorAll('.crackbar .seg .btn')) b.addEventListener('click', () => {
  for (const o of b.parentNode.querySelectorAll('.btn')) o.setAttribute('aria-pressed', o === b);
  matKey = b.dataset.mat; if (dev) reset(); track('crack-material', 'Changed the material');
});
document.getElementById('reset').addEventListener('click', () => { if (dev) reset(); });
new ResizeObserver(() => { if (dev) layout(); }).observe(gpuC);
start();
}
