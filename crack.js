// Crack it: a little slingshot fires a steel ball at a brittle pane hanging on two wires.
// Two clocks. What moves at the scale of the eye (the ball's flight under gravity, its bounces, the
// pane swinging on its wires, the pieces falling) is computed for rigid bodies and plays 15 times
// slower than real time. When the ball strikes fast enough to break the pane, time drops into bullet
// time: the impact is computed with the peridynamic solid for the tens of microseconds the cracks
// take, about 100,000 times slower than real time; then everything carries on with the momentum the
// impact gave it.
// The solid follows a model similar to the lab's peridynamics solver: an ordinary state-based linear solid in plane
// strain on a square lattice of spacing h, a horizon of 3h with a tapered influence function, bonds
// that break for good past a critical stretch set by the fracture energy, clamped points that move
// with the clamp, soft-sphere contact between points and with the ball, and velocity-Verlet steps.
// In the solver, lengths are in h, densities in the pane's and stresses in its Young's modulus; in
// the rigid-body world, lengths are in h, times in seconds and masses in the pane's points.
{
const H = 0.5e-3;                  // lattice spacing [m]
const RHO_BALL = 7850;             // steel, the ball and the clamp [kg/m3]
const RB = 2;                      // ball radius [h]: a 2 mm ball
const V_MIN = 0.5, V_MAX = 60;     // slingshot speeds [m/s], finer at the low end
const PULL = 110;                  // band stretch for the top speed [css px]
const speed = l => V_MIN + (V_MAX - V_MIN) * Math.min(l / PULL, 1) ** 2;
const G = 9.81;                    // gravity [m/s2]
const SLOW = 15;                   // the rigid-body clock plays this many times slower than real time
const PACE = 2;                    // bullet time: solver steps per frame
const WIRE = 80;                   // wire length [h]
const BOUNCE = 0.7;                // restitution of the ball on the pane when nothing breaks
const DRAG = 0.3;                  // air drag on the swinging pane [1/s]
const CLAMP = 5;                   // rows of points held by the clamp
// Materials: Young's modulus, Poisson ratio, density, toughness K_IC (fracture energy Gc = K_IC^2 / E),
// damping ratio of the fastest lattice vibrations, and vb, about the slowest ball that breaks bonds
// [m/s]. Jelly's waves travel at about 2 m/s, slow enough to compute it all the time
const MAT = {
  glass:   {E: 70e9,  nu: 0.22, rho: 2500, KIC: 0.75e6, damp: 0.1, vb: 5,  rgb: [160, 196, 206]},
  acrylic: {E: 3.2e9, nu: 0.35, rho: 1190, KIC: 1.2e6,  damp: 0.1, vb: 18, rgb: [186, 212, 228]},
  jelly:   {E: 2e3,   nu: 0.4,  rho: 1050, KIC: 100,    damp: 0.3, vb: 0,  rgb: [150, 205, 120]},
};

// ---------- the bond stencil: every lattice offset within the horizon ----------
const HOR = 3.0125, R = Math.floor(HOR);
const taper = s => s < 0.5 ? 1 : s < 1 ? 4 * s * (1 - s) : 0;
const sx = [], sy = [], sl = [], sw = [];
for (let oy = -R; oy <= R; oy++) for (let ox = -R; ox <= R; ox++) {
  const l2 = ox * ox + oy * oy;
  if (l2 === 0 || l2 > HOR * HOR + 1e-12) continue;
  const l = Math.sqrt(l2); sx.push(ox); sy.push(oy); sl.push(l); sw.push(taper(l / HOR));
}
const NQ = sx.length, SX = Float64Array.from(sx), SY = Float64Array.from(sy), SL = Float64Array.from(sl), SW = Float64Array.from(sw);
let M0 = 0; for (let q = 0; q < NQ; q++) M0 += SW[q] * SL[q] * SL[q];
function tmoment(p) {  // int_0^HOR taper(z/HOR) z^p dz
  let s = 0; const n = 4000, dz = HOR / n;
  for (let i = 0; i < n; i++) { const z = (i + 0.5) * dz; s += taper(z / HOR) * z ** p * dz; }
  return s;
}

// ---------- the material in lattice units ----------
let mat, cvol, cdev, cpr, s0, dt, cp, vunit, tunit, kn, en;
function setMaterial(key) {
  const m = MAT[key], nu = m.nu;
  const K = 1 / (3 * (1 - 2 * nu)), mu = 1 / (2 * (1 + nu)), kap = K + mu / 3;  // plane strain
  cvol = 2 * kap; cdev = 8 * mu; cpr = cvol - cdev / 2; cp = Math.sqrt(kap + mu);
  // critical stretch: Gc = W' s0^2, W' the energy released per unit length when every bond
  // across a lattice line is cut at unit stretch
  let g = 0;
  for (let k = 1; k <= R; k++) {
    let c = 0; for (let q = 0; q < NQ; q++) if (SX[q] >= k) c += SW[q] * SL[q] * SL[q];
    const f = c / M0; g += (2 * cvol - cdev / 2) * f - (2 * cvol - cdev) * f * f / 2;
  }
  s0 = Math.sqrt(m.KIC * m.KIC / m.E / (m.E * H) / (2 * g));
  // step: the stiffness-sum bound of the bond-based solid with the same bulk modulus
  const c0 = 4 * kap / (Math.PI * tmoment(2));
  let ss = 0; for (let q = 0; q < NQ; q++) ss += c0 * SW[q] / SL[q];
  // the damping lowers the stable step; the damping time gives ratio damp to the fastest vibrations
  const bound = Math.sqrt(2 / ss);
  dt = Math.min(0.85, 0.9 * (Math.sqrt(1 + m.damp * m.damp) - m.damp)) * bound; tdamp = m.damp * bound;
  vunit = Math.sqrt(m.E / m.rho); tunit = H / vunit;
  const tau = 5 * dt, le = Math.log(0.7);     // contact: 5 steps long, restitution 0.7
  kn = (Math.PI * Math.PI + le * le) / (tau * tau); en = -2 * le / tau;
  mat = m;
  live = 1 / 60 / SLOW / (dt * tunit) < 40;  // few enough steps per frame to compute it all the time
}
let live = false;

// ---------- the body ----------
let N = 0, BW = 0, BH = 0, X0, Y0, ux, uy, vx, vy, fx, fy, TH, AA, im, nb0, nbr, PX, PY, fixed, fixedList, gone, left = 0;
let clampBox = null;
let bi, bj, bq, sc, SS, alive, ee, enx, eny, nbonds = 0, broken = 0;
const SPREAD = 0.15;               // scatter of the bonds' strength
function hash(a, b, s) {           // uniform in [0, 1) from two integers and a seed
  let h = Math.imul(a ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(b + s, 0xc2b2ae35);
  h ^= h >>> 16; h = Math.imul(h, 0x7feb352d); h ^= h >>> 15; h = Math.imul(h, 0x846ca68b); h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}
let NBX, NBY, BX0, BY0, head, nxt, binOf; const CW = 1.1;
function build() {  // a disk 2.8 cm across
  const W = 57, Hh = 57, inside = (x, y) => x * x + y * y <= 28.3 * 28.3;
  BW = W; BH = Hh;
  const idx = new Int32Array(W * Hh).fill(-1), gi = [], gj = [];
  N = 0;
  for (let j = 0; j < Hh; j++) for (let i = 0; i < W; i++)
    if (inside(i - (W - 1) / 2, j - (Hh - 1) / 2)) { idx[j * W + i] = N++; gi.push(i); gj.push(j); }
  X0 = new Float64Array(N); Y0 = new Float64Array(N);
  for (let n = 0; n < N; n++) { X0[n] = gi[n] - (W - 1) / 2; Y0[n] = gj[n] - (Hh - 1) / 2; }
  ux = new Float64Array(N); uy = new Float64Array(N); vx = new Float64Array(N); vy = new Float64Array(N);
  fx = new Float64Array(N); fy = new Float64Array(N); TH = new Float64Array(N); AA = new Float64Array(N);
  im = new Float64Array(N); nb0 = new Uint16Array(N); nbr = new Uint16Array(N);
  PX = new Float64Array(N); PY = new Float64Array(N); gone = new Uint8Array(N); left = N;
  // the clamp holds the top rows
  fixed = new Uint8Array(N); const top = Math.max(...gj), held = [];
  for (let n = 0; n < N; n++) if (gj[n] > top - CLAMP) { fixed[n] = 1; held.push(n); }
  fixedList = Int32Array.from(held);
  const hx = held.map(n => X0[n]), hy = held.map(n => Y0[n]);
  clampBox = {x0: Math.min(...hx) - 3, x1: Math.max(...hx) + 3, y0: Math.min(...hy) - 0.6, y1: Math.max(...hy) + 3.5};
  // each bond once, from its lower-numbered end: bi < bj
  const li = [], lj = [], lq = [];
  for (let n = 0; n < N; n++) {
    let m = 0, c = 0;
    for (let q = 0; q < NQ; q++) {
      const i = gi[n] + SX[q], j = gj[n] + SY[q];
      if (i < 0 || j < 0 || i >= W || j >= Hh) continue;
      const o = idx[j * W + i]; if (o < 0) continue;
      m += SW[q] * SL[q] * SL[q]; c++;
      if (o > n) { li.push(n); lj.push(o); lq.push(q); }
    }
    nb0[n] = c; im[n] = 1 / m;
  }
  nbonds = lj.length; bi = Int32Array.from(li); bj = Int32Array.from(lj); bq = Uint8Array.from(lq);
  // each bond's breaking extension: s0 |xi| with a few percent of scatter
  const seed = Math.floor(Math.random() * 1e9); sc = new Float32Array(nbonds);
  for (let k = 0; k < nbonds; k++) {
    const a = bi[k], b = bj[k];
    const g = (hash(a, b, seed) + hash(a, b, seed + 1) + hash(a, b, seed + 2) - 1.5) * 2;  // about normal, unit spread
    sc[k] = s0 * SL[bq[k]] * Math.max(0.5, 1 + SPREAD * g);
  }
  alive = new Uint8Array(nbonds).fill(1); ee = new Float32Array(nbonds);
  enx = new Float32Array(nbonds); eny = new Float32Array(nbonds); broken = 0; SS = new Float64Array(N);
  // contact bins over twice the body's box, centered on the pane when bullet time starts
  BX0 = -W; BY0 = -Hh; NBX = Math.ceil(2 * W / CW); NBY = Math.ceil(2 * Hh / CW);
  head = new Int32Array(NBX * NBY).fill(-1); nxt = new Int32Array(N); binOf = new Int32Array(N).fill(-1);
  for (let n = 0; n < N; n++) { PX[n] = X0[n]; PY[n] = Y0[n]; }
}

// ---------- one velocity-Verlet step ----------
let balls = [], J = {x: 0, y: 0, l: 0, rx: 0, ry: 0}, pvx = new Float64Array(0), pvy = new Float64Array(0), tdamp = 0;
// The hot loops read every array through a local constant: V8 optimizes those far better than
// the outer variables, which build() reassigns
function step(h) {
  const n = N, nb = nbonds, ux_ = ux, uy_ = uy, vx_ = vx, vy_ = vy, fx_ = fx, fy_ = fy;
  const bi_ = bi, bj_ = bj, bq_ = bq, al = alive, sc_ = sc, ee_ = ee, ex = enx, ey = eny, nbr_ = nbr;
  const SS_ = SS, im_ = im, TH_ = TH, AA_ = AA, cpr_ = cpr, cdev_ = cdev, td = cdev * tdamp;
  for (let i = 0; i < n; i++) { ux_[i] += h * vx_[i]; uy_[i] += h * vy_[i]; }
  for (const b of balls) if (b.hit) { b.x += h * b.vx; b.y += h * b.vy; b.fx = 0; b.fy = 0; }
  // break test and dilatation, each bond once
  let broke = 0; SS_.fill(0);
  for (let k = 0; k < nb; k++) {
    if (al[k] === 0) continue;
    const i = bi_[k], j = bj_[k], q = bq_[k], dx = ux_[j] - ux_[i], dy = uy_[j] - uy_[i], xx = SX[q], xy = SY[q], L = SL[q];
    const yx = xx + dx, yy = xy + dy, yl = Math.sqrt(yx * yx + yy * yy);
    const e = (2 * (xx * dx + xy * dy) + dx * dx + dy * dy) / (yl + L);  // |xi + du| - |xi|
    if (e > sc_[k]) { al[k] = 0; nbr_[i]++; nbr_[j]++; broke++; continue; }
    ee_[k] = e; ex[k] = yx / yl; ey[k] = yy / yl;
    const w = SW[q] * L * e; SS_[i] += w; SS_[j] += w;
  }
  for (let i = 0; i < n; i++) { const t = 2 * im_[i] * SS_[i]; TH_[i] = t; AA_[i] = cpr_ * t * im_[i]; }
  // bond forces, equal and opposite at the two ends
  fx_.fill(0); fy_.fill(0);
  for (let k = 0; k < nb; k++) {
    if (al[k] === 0) continue;
    const i = bi_[k], j = bj_[k], q = bq_[k], rate = (vx_[j] - vx_[i]) * ex[k] + (vy_[j] - vy_[i]) * ey[k];
    const T = SW[q] * ((AA_[i] + AA_[j]) * SL[q] + (cdev_ * ee_[k] + td * rate) * (im_[i] + im_[j]));
    const gx = T * ex[k], gy = T * ey[k];
    fx_[i] += gx; fy_[i] += gy; fx_[j] -= gx; fy_[j] -= gy;
  }
  contacts(h);
  for (let i = 0; i < n; i++) { vx_[i] += h * fx_[i]; vy_[i] += h * fy_[i]; }
  if (live) { const g = h * G * tunit * tunit / H; for (let i = 0; i < n; i++) vy_[i] -= g; for (const b of balls) b.vy -= g; }
  // clamped points move with the clamp; what pushes on them goes to the clamp as an impulse
  for (let m = 0, fl = fixedList; m < fl.length; m++) {
    const i = fl[m]; if (gone[i]) continue;
    const gx = h * fx_[i], gy = h * fy_[i];
    J.x += gx; J.y += gy; J.l += (X0[i] + ux_[i] - J.rx) * gy - (Y0[i] + uy_[i] - J.ry) * gx;
    if (!live) { vx_[i] = pvx[m]; vy_[i] = pvy[m]; }  // live, they follow the clamp after the step
  }
  for (const b of balls) if (b.hit) { b.vx += h * b.fx / b.M; b.vy += h * b.fy / b.M; }
  broken += broke;
  return broke;
}

// soft-sphere contact: spring and damper on the overlap, engaged a little early when closing fast
function contacts(h) {
  const n = N, X0_ = X0, Y0_ = Y0, ux_ = ux, uy_ = uy, vx_ = vx, vy_ = vy, fx_ = fx, fy_ = fy;
  const PX_ = PX, PY_ = PY, hd = head, nx_ = nxt, bo = binOf, nbx = NBX, nby = NBY, bx0 = BX0, by0 = BY0;
  for (let i = 0; i < n; i++) { const b = bo[i]; if (b >= 0) hd[b] = -1; }
  for (let i = 0; i < n; i++) {
    const px = X0_[i] + ux_[i], py = Y0_[i] + uy_[i]; PX_[i] = px; PY_[i] = py;
    const bx = Math.floor((px - bx0) / CW), by = Math.floor((py - by0) / CW);
    if (bx < 0 || by < 0 || bx >= nbx || by >= nby) { bo[i] = -1; continue; }
    const b = by * nbx + bx; bo[i] = b; nx_[i] = hd[b]; hd[b] = i;
  }
  const dc = 0.9, reach = 1.2 * dc, r2 = reach * reach, k = 0.5 * kn, eta = 0.5 * en, clip = 0.2 * dc;
  // the ball's contact lasts about 5 steps: a shorter step (a fast ball in jelly) makes it stiffer.
  // The step only shortens as a ball closes in and lengthens as it slows, so this never adds energy
  const q = Math.max(1, dt / h), kq = kn * q * q, eq = en * q;
  for (let i = 0; i < n; i++) {
    const b = bo[i]; if (b < 0) continue;
    const bx = b % nbx, by = (b - bx) / nbx, px = PX_[i], py = PY_[i];
    const ya = Math.max(by - 1, 0), yb = Math.min(by + 1, nby - 1), xa = Math.max(bx - 1, 0), xb = Math.min(bx + 1, nbx - 1);
    for (let yy = ya; yy <= yb; yy++)
      for (let xx = xa; xx <= xb; xx++)
        for (let j = hd[yy * nbx + xx]; j >= 0; j = nx_[j]) {
          if (j <= i) continue;
          const dx = PX_[j] - px, dy = PY_[j] - py, d2 = dx * dx + dy * dy;
          if (d2 >= r2 || d2 === 0) continue;
          const d = Math.sqrt(d2), nx = dx / d, ny = dy / d;
          const vn = (vx_[i] - vx_[j]) * nx + (vy_[i] - vy_[j]) * ny;
          const del = Math.min(dc + Math.min(Math.abs(vn) * h, clip) - d, clip);
          if (del <= 0) continue;
          const s = -(k * del + eta * vn);
          fx_[i] += s * nx; fy_[i] += s * ny; fx_[j] -= s * nx; fy_[j] -= s * ny;
        }
  }
  for (const B of balls) {
    if (!B.hit) continue;
    const de = B.r + 0.45, cl = 0.2 * de, rr = de + cl, me = B.M / (1 + B.M), kb = me * kq, eb = me * eq;
    const x0 = Math.max(0, Math.floor((B.x - rr - bx0) / CW)), x1 = Math.min(nbx - 1, Math.floor((B.x + rr - bx0) / CW));
    const y0 = Math.max(0, Math.floor((B.y - rr - by0) / CW)), y1 = Math.min(nby - 1, Math.floor((B.y + rr - by0) / CW));
    for (let yy = y0; yy <= y1; yy++) for (let xx = x0; xx <= x1; xx++)
      for (let j = hd[yy * nbx + xx]; j >= 0; j = nx_[j]) {
        const dx = B.x - PX_[j], dy = B.y - PY_[j], d2 = dx * dx + dy * dy;
        if (d2 >= rr * rr) continue;
        const d = Math.sqrt(d2), nx = dx / d, ny = dy / d;
        const vn = (vx_[j] - B.vx) * nx + (vy_[j] - B.vy) * ny;
        const del = Math.min(de + Math.min(Math.abs(vn) * h, cl) - d, cl);
        if (del <= 0) continue;
        const s = -(kb * del + eb * vn);
        fx_[j] += s * nx; fy_[j] += s * ny; B.fx -= s * nx; B.fy -= s * ny; B.touch = true;
      }
  }
}

// ---------- the rigid-body world ----------
// Body 0 is the hanging pane with its clamp; the others are pieces that broke free. Each point
// belongs to one body (body[i]) at a fixed offset (ox[i], oy[i]) from the body's center.
let body = new Int32Array(0), ox = new Float64Array(0), oy = new Float64Array(0), B = [], hang = null, fell = 0;
const GH = G / H;                    // gravity [h/s2]
const toHs = v => v * vunit / H;     // solver velocity to h/s
const toLat = v => v * H / vunit;    // h/s to solver velocity
const KW = 800 * 800, CWD = 2 * 0.7 * 800;  // the wires: stiffness and damping per unit mass [1/s2, 1/s]
const world = (b, q) => { const c = Math.cos(b.a), s = Math.sin(b.a); return [b.x + c * q[0] - s * q[1], b.y + s * q[0] + c * q[1]]; };

// Splits what is left into pieces and makes each a rigid body, with the momentum of the solver's
// points (after bullet time) or at rest (a new pane). Everything still held by the clamp, with the
// clamp, is the hanging body; it also takes the impulse the clamp received during bullet time.
// Returns the number of large pieces that broke free.
function rigidify(moving) {
  const par = new Int32Array(N); for (let i = 0; i < N; i++) par[i] = i;
  const root = i => { while (par[i] !== i) { par[i] = par[par[i]]; i = par[i]; } return i; };
  // a crack is a band of points that lost many bonds; a few long bonds may still cross it, so
  // pieces are linked only through points that kept most of theirs. Each point on a crack then
  // goes with one of the pieces it is still bonded to
  const cracked = new Uint8Array(N); for (let i = 0; i < N; i++) cracked[i] = nbr[i] >= 0.4 * nb0[i];
  for (let k = 0; k < nbonds; k++) if (alive[k] && !cracked[bi[k]] && !cracked[bj[k]]) { const a = root(bi[k]), b = root(bj[k]); if (a !== b) par[a] = b; }
  const joined = new Uint8Array(N);
  for (let k = 0; k < nbonds; k++) {
    if (!alive[k] || cracked[bi[k]] === cracked[bj[k]]) continue;
    const c = cracked[bi[k]] ? bi[k] : bj[k], o = c === bi[k] ? bj[k] : bi[k];
    if (!joined[c]) { joined[c] = 1; par[c] = root(o); }
  }
  const held = new Set(); for (const i of fixedList) if (!gone[i]) held.add(root(i));
  const id = new Map(); body = new Int32Array(N).fill(-1); ox = new Float64Array(N); oy = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (gone[i]) continue;
    const r = root(i);
    if (held.has(r)) body[i] = 0; else { if (!id.has(r)) id.set(r, id.size + 1); body[i] = id.get(r); }
  }
  const nb = id.size + 1, F = () => new Float64Array(nb);
  const m = F(), cx = F(), cy = F(), px = F(), py = F(), L = F(), I = F(), rr = F();
  const pos = i => [X0[i] + ux[i], Y0[i] + uy[i]], vel = i => moving ? [toHs(vx[i]), toHs(vy[i])] : [0, 0];
  // the clamp: its bar and the wires' ends, from the hanging body's pose before
  const P0 = B[0], k = clampBox, wb = k.x1 - k.x0, hb = k.y1 - k.y0;
  let bar, att;
  if (P0) { bar = hang.bar.map(q => world(P0, q)); att = hang.att.map(w => ({a: w.a, L0: w.L0, p: world(P0, w.o)})); }
  else {
    bar = [[k.x0, k.y0], [k.x1, k.y0], [k.x1, k.y1], [k.x0, k.y1]];
    // the wires' rest length leaves them stretched just enough to carry the pane: it starts at rest
    att = [[k.x0 + 4, k.y1], [k.x1 - 4, k.y1]].map(p => ({p, a: [p[0], p[1] + WIRE], L0: WIRE - GH / (2 * KW)}));
  }
  const mbar = 2.5 * N, Ibar = mbar * (wb * wb + hb * hb) / 12;  // a metal clamp, 2.5 times the pane
  const cb = [(bar[0][0] + bar[2][0]) / 2, (bar[0][1] + bar[2][1]) / 2];
  const vb = P0 ? [P0.vx - P0.w * (cb[1] - P0.y), P0.vy + P0.w * (cb[0] - P0.x)] : [0, 0];
  m[0] = mbar; cx[0] = mbar * cb[0]; cy[0] = mbar * cb[1];
  for (let i = 0; i < N; i++) { const b = body[i]; if (b < 0) continue; const p = pos(i); m[b]++; cx[b] += p[0]; cy[b] += p[1]; }
  for (let b = 0; b < nb; b++) { cx[b] /= m[b]; cy[b] /= m[b]; }
  // momentum and angular momentum about each body's center, and its moment of inertia
  const jx = moving ? toHs(J.x) : 0, jy = moving ? toHs(J.y) : 0;
  px[0] = mbar * vb[0] + jx; py[0] = mbar * vb[1] + jy;
  L[0] = mbar * ((cb[0] - cx[0]) * vb[1] - (cb[1] - cy[0]) * vb[0]) + Ibar * (P0 ? P0.w : 0);
  if (moving) L[0] += toHs(J.l) - ((cx[0] - J.rx) * jy - (cy[0] - J.ry) * jx);
  I[0] = mbar * ((cb[0] - cx[0]) ** 2 + (cb[1] - cy[0]) ** 2) + Ibar;
  for (let i = 0; i < N; i++) {
    const b = body[i]; if (b < 0) continue;
    const p = pos(i), v = vel(i), rx = p[0] - cx[b], ry = p[1] - cy[b];
    ox[i] = rx; oy[i] = ry; px[b] += v[0]; py[b] += v[1]; L[b] += rx * v[1] - ry * v[0]; I[b] += rx * rx + ry * ry;
    rr[b] = Math.max(rr[b], Math.hypot(rx, ry) + 1);
  }
  B = [];
  for (let b = 0; b < nb; b++) B.push({x: cx[b], y: cy[b], a: 0, vx: px[b] / m[b], vy: py[b] / m[b], w: I[b] > 0 ? L[b] / I[b] : 0, m: m[b], I: Math.max(I[b], 1e-9), r: rr[b], out: false});
  // the hanging body's clamp, wires, and the cells it covers, for the ball to bounce off
  const off = p => [p[0] - cx[0], p[1] - cy[0]];
  hang = {bar: bar.map(off), att: att.map(w => ({o: off(w.p), a: w.a, L0: w.L0})), occ: new Map()};
  for (let i = 0; i < N; i++) if (body[i] === 0) hang.occ.set(Math.round(ox[i]) * 4099 + Math.round(oy[i]), [ox[i], oy[i]]);
  const q = hang.bar, xs = q.map(p => p[0]), ys = q.map(p => p[1]);
  const inBar = (x, y) => q.every((p, n) => { const r = q[(n + 1) % 4]; return (r[0] - p[0]) * (y - p[1]) - (r[1] - p[1]) * (x - p[0]) >= 0; });
  for (let x = Math.floor(Math.min(...xs)); x <= Math.ceil(Math.max(...xs)); x++)
    for (let y = Math.floor(Math.min(...ys)); y <= Math.ceil(Math.max(...ys)); y++)
      if (inBar(x, y)) hang.occ.set(x * 4099 + y, [x, y]);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [x, y] of hang.occ.values()) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  hang.box = {x0, x1, y0, y1};
  let n = 0; const big = Math.max(20, 0.005 * N);
  for (let b = 1; b < nb; b++) if (m[b] >= big) n++;
  return n;
}

// the points where their bodies are; in bullet time also their velocities, in solver units
function place(withVelocity) {
  const ca = B.map(b => Math.cos(b.a)), sa = B.map(b => Math.sin(b.a));
  for (let i = 0; i < N; i++) {
    const k = body[i]; if (k < 0) continue;
    const b = B[k], rx = ca[k] * ox[i] - sa[k] * oy[i], ry = sa[k] * ox[i] + ca[k] * oy[i];
    ux[i] = b.x + rx - X0[i]; uy[i] = b.y + ry - Y0[i];
    if (withVelocity) { vx[i] = toLat(b.vx - b.w * ry); vy[i] = toLat(b.vy + b.w * rx); }
  }
}

// one step of h seconds for the hanging body: gravity, its two wires, a little air drag
function swing(h) {
  const P = B[0], c = Math.cos(P.a), s = Math.sin(P.a);
  let fx = -DRAG * P.m * P.vx, fy = -P.m * GH - DRAG * P.m * P.vy, tq = -DRAG * P.I * P.w;
  for (const w of hang.att) {  // a wire pulls along itself when stretched, never pushes
    const rx = c * w.o[0] - s * w.o[1], ry = s * w.o[0] + c * w.o[1];
    const dx = w.a[0] - P.x - rx, dy = w.a[1] - P.y - ry, l = Math.hypot(dx, dy), nx = dx / l, ny = dy / l;
    if (l <= w.L0) continue;
    const rate = -((P.vx - P.w * ry) * nx + (P.vy + P.w * rx) * ny);
    const T = Math.max(0, P.m * (KW * (l - w.L0) + CWD * rate));
    fx += T * nx; fy += T * ny; tq += rx * T * ny - ry * T * nx;
  }
  P.vx += h * fx / P.m; P.vy += h * fy / P.m; P.w += h * tq / P.I;
  P.x += h * P.vx; P.y += h * P.vy; P.a += h * P.w;
}
// one rigid-body step of h seconds; true if a ball struck hard enough for bullet time
function advance(h) {
  swing(h);
  for (let k = 1; k < B.length; k++) { const b = B[k]; if (b.out) continue; b.vy -= h * GH; b.x += h * b.vx; b.y += h * b.vy; b.a += h * b.w; }
  for (const b of balls) { b.vy -= h * GH; b.x += h * b.vx; b.y += h * b.vy; if (strikes(b)) return true; }
  return false;
}

// the ball against the hanging body: a bounce, or the start of bullet time if it can break bonds
function strikes(b) {
  const P = B[0], c = Math.cos(P.a), s = Math.sin(P.a), dx = b.x - P.x, dy = b.y - P.y;
  const qx = c * dx + s * dy, qy = -s * dx + c * dy, k = hang.box, reach = RB + 0.5;
  if (qx < k.x0 - reach - 1 || qx > k.x1 + reach + 1 || qy < k.y0 - reach - 1 || qy > k.y1 + reach + 1) { b.cool = false; return false; }
  let best = null, d2 = Infinity; const r = Math.ceil(reach), kx = Math.round(qx), ky = Math.round(qy);
  for (let i = -r; i <= r; i++) for (let j = -r; j <= r; j++) {
    const p = hang.occ.get((kx + i) * 4099 + ky + j); if (!p) continue;
    const ex = qx - p[0], ey = qy - p[1], e2 = ex * ex + ey * ey; if (e2 < d2) { d2 = e2; best = p; }
  }
  const d = Math.sqrt(d2);
  if (!best || d >= reach) { if (d > reach + 1) b.cool = false; return false; }
  if (b.cool) return false;  // still leaving the pane after bullet time
  const nbx = (qx - best[0]) / d, nby = (qy - best[1]) / d, nx = c * nbx - s * nby, ny = s * nbx + c * nby;
  const rx = c * best[0] - s * best[1], ry = s * best[0] + c * best[1];
  const vn = (b.vx - P.vx + P.w * ry) * nx + (b.vy - P.vy - P.w * rx) * ny;
  if (vn >= 0) return false;
  if (-vn * H > mat.vb) { strike(b); return true; }
  const rn = rx * ny - ry * nx, j = -(1 + BOUNCE) * vn / (1 / b.M + 1 / P.m + rn * rn / P.I);
  b.vx += j * nx / b.M; b.vy += j * ny / b.M; P.vx -= j * nx / P.m; P.vy -= j * ny / P.m; P.w -= j * rn / P.I;
  b.x += nx * (reach - d); b.y += ny * (reach - d);
  return false;
}

// bullet time: every point takes its body's position and velocity, the clamped ones keep theirs
function strike(b) {
  place(true);
  // the rigid steps may have carried the ball a little into the pane: back it up to just outside
  // contact, or the solver would start with the overlap's spring energy
  const u = Math.hypot(b.vx, b.vy);
  for (let n = 0; n < 50; n++) { const d = near(b); if (d >= RB + 0.46) break; const s = RB + 0.47 - d; b.x -= b.vx / u * s; b.y -= b.vy / u * s; }
  const P = B[0];
  pvx = new Float64Array(fixedList.length); pvy = new Float64Array(fixedList.length);
  for (let m = 0; m < fixedList.length; m++) { pvx[m] = vx[fixedList[m]]; pvy[m] = vy[fixedList[m]]; }
  J = {x: 0, y: 0, l: 0, rx: P.x, ry: P.y};
  BX0 = P.x - BW; BY0 = P.y - BH;
  for (const o of balls) { o.hit = o === b; if (o.hit) { o.vx = toLat(o.vx); o.vy = toLat(o.vy); o.fx = o.fy = 0; } }
  phase = 'bullet'; tHit = t; hist = []; hist0 = broken; free = 0; acc = 0; ratio = 0;
}

// ---------- live: a material soft enough to compute all the time (jelly) ----------
// Body 0 is the clamp with the points it holds; every other point is the solver's, under gravity.
// Each step the clamp takes the impulse its points received, moves on its wires, and they follow.
function liveSetup() {
  const k = clampBox, wb = k.x1 - k.x0, hb = k.y1 - k.y0, mbar = 2.5 * N, Ibar = mbar * (wb * wb + hb * hb) / 12;
  const cb = [(k.x0 + k.x1) / 2, (k.y0 + k.y1) / 2];
  let m = mbar, cx = mbar * cb[0], cy = mbar * cb[1];
  for (const i of fixedList) { m++; cx += X0[i]; cy += Y0[i]; }
  cx /= m; cy /= m;
  let I = Ibar + mbar * ((cb[0] - cx) ** 2 + (cb[1] - cy) ** 2);
  body = new Int32Array(N).fill(-2); ox = new Float64Array(N); oy = new Float64Array(N);
  for (const i of fixedList) { body[i] = 0; ox[i] = X0[i] - cx; oy[i] = Y0[i] - cy; I += ox[i] ** 2 + oy[i] ** 2; }
  B = [{x: cx, y: cy, a: 0, vx: 0, vy: 0, w: 0, m, I, r: 0, out: false}];
  // the wires carry the clamp and the whole disk: stretched that much at rest
  const L0 = WIRE - (mbar + N) * GH / (2 * KW * m);
  hang = {bar: [[k.x0, k.y0], [k.x1, k.y0], [k.x1, k.y1], [k.x0, k.y1]].map(p => [p[0] - cx, p[1] - cy]),
    att: [[k.x0 + 4, k.y1], [k.x1 - 4, k.y1]].map(p => ({o: [p[0] - cx, p[1] - cy], a: [p[0], p[1] + WIRE], L0})), occ: new Map(), box: {x0: 0, x1: 0, y0: 0, y1: 0}};
  // contact bins over the whole view, so falling pieces still collide
  const v = bounds(); BX0 = v.l; BY0 = v.b; NBX = Math.ceil((v.r - v.l) / CW); NBY = Math.ceil((v.t - v.b) / CW);
  head = new Int32Array(NBX * NBY).fill(-1); binOf.fill(-1);
  // let the disk sag under its weight, with heavy damping, so it starts at rest
  for (let n = 0; n < 400; n++) { step(dt); follow(); for (let i = 0; i < N; i++) { vx[i] *= 0.97; vy[i] *= 0.97; } }
  vx.fill(0); vy.fill(0); TH.fill(0); left = N;
}
function follow() {  // the clamp's points where the clamp is, at its velocity
  const P = B[0], c = Math.cos(P.a), s = Math.sin(P.a);
  for (const i of fixedList) {
    if (gone[i]) continue;
    const rx = c * ox[i] - s * oy[i], ry = s * ox[i] + c * oy[i];
    ux[i] = P.x + rx - X0[i]; uy[i] = P.y + ry - Y0[i]; vx[i] = toLat(P.vx - P.w * ry); vy[i] = toLat(P.vy + P.w * rx);
  }
}
function liveFrame(now) {
  const target = 1 / 60 / SLOW / tunit;  // this frame, in solver time
  // a ball about to touch the jelly shortens the step, so the contact is resolved: the clock slows
  let hmax = dt;
  for (const b of balls) { const v = Math.hypot(b.vx, b.vy); if (v > 0 && near(b) - RB - 1 < v * target) hmax = Math.min(hmax, 0.2 / v); }
  // equal steps through the frame, so the step changes only from frame to frame
  let n = Math.ceil(target / hmax), h = target / n; if (n > cap) { n = cap; h = hmax; }
  let sim = 0, k = 0; const t0 = performance.now();
  for (; k < n; k++) {
    const P = B[0];
    J = {x: 0, y: 0, l: 0, rx: P.x, ry: P.y};
    step(h);
    P.vx += toHs(J.x) / P.m; P.vy += toHs(J.y) / P.m; P.w += toHs(J.l) / P.I;
    swing(h * tunit); follow();
    sim += h; t += h;
  }
  if (k) cap = Math.max(4, Math.min(80, Math.floor(12 / Math.max((performance.now() - t0) / k, 0.05))));
  slowdown(now, sim * tunit, '');
  // points and balls out of the view are gone for good
  const v = bounds(); let any = false;
  for (let i = 0; i < N; i++) {
    if (gone[i] || fixed[i]) continue;
    const x = X0[i] + ux[i], y = Y0[i] + uy[i];
    if (y < v.b - 2 || x < v.l - 2 || x > v.r + 2) { gone[i] = 1; any = true; ux[i] = uy[i] = 1e6; vx[i] = vy[i] = 0; }
  }
  if (any) { for (let k = 0; k < nbonds; k++) if (alive[k] && (gone[bi[k]] || gone[bj[k]])) alive[k] = 0; left = 0; for (let i = 0; i < N; i++) if (!gone[i]) left++; }
  balls = balls.filter(b => b.y > v.b - b.r && b.x > v.l - b.r && b.x < v.r + b.r && b.y < v.t + 400);
}

// pieces and balls that left the view are gone for good
function cull() {
  const v = bounds(); let any = false;
  for (let k = 1; k < B.length; k++) {
    const b = B[k]; if (b.out) continue;
    if (b.y + b.r < v.b || b.x - b.r > v.r || b.x + b.r < v.l) { b.out = true; any = true; }
  }
  if (any) {
    for (let i = 0; i < N; i++) if (body[i] > 0 && B[body[i]].out) { gone[i] = 1; body[i] = -1; }
    for (let k = 0; k < nbonds; k++) if (alive[k] && (gone[bi[k]] || gone[bj[k]])) alive[k] = 0;
    left = 0; for (let i = 0; i < N; i++) if (body[i] === 0) left++;
  }
  balls = balls.filter(b => b.y > v.b - b.r && b.x > v.l - b.r && b.x < v.r + b.r && b.y < v.t + 400);
}

// ---------- page ----------
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const hint = document.getElementById('hint'), slow = document.getElementById('slow'), stat = document.getElementById('stat');
let Wpx = 0, Hpx = 0, S = 1, OX = 0, OY = 0, img, buf, dpr = 1;
let matKey = 'glass', phase = 'macro';
let hist = [], hist0 = 0, t = 0, acc = 0, cap = 8, free = 0, tHit = 0, vlast = 0, raf = 0, aim = null, pending = null, ratio = 0, last = 0;
const sent = new Set(), track = (path, title) => { const g = window.goatcounter; if (sent.has(path) || !g || !g.count) return; sent.add(path); g.count({path, title, event: true}); };
const fmt = x => Math.round(x).toLocaleString('en-US');

function layout() {
  const r = cv.getBoundingClientRect(); dpr = Math.min(devicePixelRatio || 1, 1.5);
  Wpx = Math.max(1, Math.round(r.width * dpr)); Hpx = Math.max(1, Math.round(r.height * dpr));
  cv.width = Wpx; cv.height = Hpx; img = ctx.createImageData(Wpx, Hpx); buf = new Uint32Array(img.data.buffer);
  S = Math.min(0.42 * Wpx / 80, 0.36 * Hpx / 50); OX = Wpx / 2; OY = 0.4 * Hpx;
}
const bounds = () => ({l: -OX / S, r: (Wpx - OX) / S, t: OY / S, b: (OY - Hpx) / S});
const toWorld = e => { const r = cv.getBoundingClientRect(); return {x: ((e.clientX - r.left) * dpr - OX) / S, y: (OY - (e.clientY - r.top) * dpr) / S}; };
function reset() {
  setMaterial(matKey); build(); layout();
  balls = []; B = []; hang = null; fell = 0; vlast = 0; aim = pending = null; phase = 'macro'; t = 0; ratio = 0;
  if (live) liveSetup(); else { rigidify(false); place(false); }
  status(); kick();
}
function status() {
  hint.textContent = !left ? 'Nothing left: press Reset for a new disk' : vlast ? '' : 'Press anywhere to place the slingshot, pull back and let go';
  const bits = [];
  if (vlast) bits.push(`ball ${vlast < 10 ? vlast.toFixed(1) : fmt(vlast)} m/s`);
  if (broken) bits.push(`${fmt(broken)} bonds broken`);
  if (fell) bits.push(`${fell} piece${fell > 1 ? 's' : ''} broke off`);
  stat.textContent = bits.join(' · ');
}
function slowdown(now, sec, label) {  // how much slower than real time, smoothed over frames
  if (!last || now <= last || !(sec > 0)) return;
  const r = (now - last) / 1000 / sec; ratio = ratio ? 0.85 * ratio + 0.15 * r : r;
  const p = 10 ** Math.max(0, Math.floor(Math.log10(ratio)) - 1);
  slow.textContent = `${label}${fmt(Math.round(ratio / p) * p)}× slower than real time`;
}

function fire(x, y, dx, dy, v) {
  const u = v / H;  // h/s
  const b = {x, y, vx: u * dx, vy: u * dy, r: RB, M: RHO_BALL / mat.rho * Math.PI * RB * RB, hit: false, cool: false};
  for (let n = 0; n < 400 && near(b) < RB + 1.5; n++) { b.x -= 0.5 * dx; b.y -= 0.5 * dy; }  // start clear of the disk
  if (live) { b.hit = true; b.vx = toLat(b.vx); b.vy = toLat(b.vy); b.fx = b.fy = 0; }  // the solver moves it
  balls = balls.slice(-3); balls.push(b); vlast = v; track('crack-fire', 'Fired the slingshot');
}
function near(b) {
  let m = Infinity;
  for (let i = 0; i < N; i++) { if (gone[i]) continue; const dx = X0[i] + ux[i] - b.x, dy = Y0[i] + uy[i] - b.y, d = dx * dx + dy * dy; if (d < m) m = d; }
  return Math.sqrt(m);
}

// the rigid-body clock: 15 times slower than real time, and slower still while a ball that will
// break the pane closes in, so the strike shows: then each frame it covers at most a sixth of the
// distance left, and at least 1.5 point spacings
function macro(now) {
  const P = B[0], c = Math.cos(P.a), s = Math.sin(P.a), k = hang.box;
  let T = 1 / 60 / SLOW, vmax = 0;
  for (const b of balls) {
    const v = Math.hypot(b.vx, b.vy); vmax = Math.max(vmax, v);
    if (v * H < mat.vb) continue;
    const dx = b.x - P.x, dy = b.y - P.y, qx = c * dx + s * dy, qy = -s * dx + c * dy;
    const ex = Math.max(k.x0 - qx, 0, qx - k.x1), ey = Math.max(k.y0 - qy, 0, qy - k.y1);
    T = Math.min(T, Math.max(1.5, Math.hypot(ex, ey) / 6) / v);
  }
  const n = Math.max(1, Math.ceil(T / 1e-4), Math.ceil(vmax * T / 0.4));
  for (let i = 0; i < n; i++) if (advance(T / n)) return;  // bullet time starts
  place(false); cull();
  for (let i = 0; i < N; i++) TH[i] *= 0.9;
  slowdown(now, T, '');
}
// bullet time: the solver, at a fixed pace so the breakage plays out over a few seconds; a device
// too slow for it runs as many steps as fit in about 12 ms per frame
function bullet(now) {
  acc += PACE; const n = Math.min(Math.floor(acc), cap); acc -= Math.floor(acc);
  const t0 = performance.now();
  for (let k = 0; k < n; k++) {
    for (const b of balls) b.touch = false;
    step(dt); free = balls.some(b => b.hit && b.touch) ? 0 : free + 1; t += dt;
  }
  if (n) cap = Math.max(1, Math.floor(12 / Math.max((performance.now() - t0) / n, 0.05)));
  slowdown(now, Math.max(n, 1) * dt * tunit, 'bullet time: ');
  // over once the ball has let go and the breaking has nearly stopped: over the time a wave takes
  // to cross the pane, fewer than 2% more bonds broke
  const cross = Math.max(BW, BH) / cp / dt;
  hist.push([t, broken]); while (hist.length > 1 && t - hist[0][0] > cross * dt) hist.shift();
  const recent = broken - hist[0][1], fresh = broken - hist0;
  if ((recent < Math.max(15, 0.02 * fresh) && free > cross / 2 && t - tHit > 2 * cross * dt) || t - tHit > 10 * cross * dt) {
    for (const b of balls) if (b.hit) { b.vx = toHs(b.vx); b.vy = toHs(b.vy); b.hit = false; b.cool = true; }
    const n = rigidify(true);
    if (n) { fell += n; track('crack-break', 'Broke off a piece'); }
    phase = 'macro'; ratio = 0;
    if (pending) { const p = pending; pending = null; fire(p.x, p.y, p.dx, p.dy, p.v); }
  }
}

// ---------- drawing ----------
function draw() {
  buf.fill(0xffededed);
  const [br, bg, bb] = mat.rgb, sc = 1 / (3 * s0);
  // a point is a square of one spacing; on a turned body it grows by |cos| + |sin| so no gaps open
  const grow = B.map(b => Math.abs(Math.cos(b.a)) + Math.abs(Math.sin(b.a)));
  for (let i = 0; i < N; i++) {
    if (gone[i]) continue;
    const sz = Math.max(1, Math.ceil(S * (phase === 'bullet' || body[i] < 0 ? 1 : grow[body[i]]))), hs = sz / 2;
    const px = Math.round(OX + (X0[i] + ux[i]) * S - hs), py = Math.round(OY - (Y0[i] + uy[i]) * S - hs);
    if (px <= -sz || py <= -sz || px >= Wpx || py >= Hpx) continue;
    let r = br, g = bg, b = bb;
    const s = Math.max(-1, Math.min(1, TH[i] * sc)), w = 0.85 * Math.sqrt(Math.abs(s));
    if (s > 0) { r += (226 - r) * w; g += (110 - g) * w; b += (40 - b) * w; }      // stretched: orange
    else { r += (36 - r) * w; g += (96 - g) * w; b += (196 - b) * w; }               // squeezed: blue
    const d = Math.max(0, Math.min(1, (nbr[i] / nb0[i] - 0.15) / 0.3));               // broken bonds: dark
    r += (28 - r) * d; g += (30 - g) * d; b += (34 - b) * d;
    let c = 0xff000000 | (b << 16) | (g << 8) | r, x0 = px, y0 = py, q = sz;
    if (nbr[i] === nb0[i]) { q = Math.max(1, Math.round(sz * 0.6)); x0 += (sz - q) >> 1; y0 += (sz - q) >> 1; c = 0xff6b6b6b; }  // loose debris
    const x1 = Math.min(x0 + q, Wpx), y1 = Math.min(y0 + q, Hpx); x0 = Math.max(x0, 0); y0 = Math.max(y0, 0);
    for (let y = y0; y < y1; y++) buf.fill(c, y * Wpx + x0, y * Wpx + x1);
  }
  ctx.putImageData(img, 0, 0);
  const X = x => OX + x * S, Y = y => OY - y * S, P = B[0];
  // the clamp on its two wires
  ctx.strokeStyle = '#8c8c86'; ctx.lineWidth = Math.max(1, dpr); ctx.beginPath();
  for (const w of hang.att) { const p = world(P, w.o); ctx.moveTo(X(p[0]), Y(p[1])); ctx.lineTo(X(w.a[0]), Y(w.a[1])); }
  ctx.stroke();
  ctx.fillStyle = '#2c3136'; ctx.beginPath();
  hang.bar.forEach((q, n) => { const p = world(P, q); n ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])); });
  ctx.closePath(); ctx.fill();
  if (aim) slingshot();
  for (const b of balls) ball(b.x, b.y);
  function slingshot() {  // a little fork at the anchor, its bands to the ball, and the ball's path
    const ax = X(aim.a.x), ay = Y(aim.a.y), u = dpr;
    if (aim.l > 4) {
      ctx.fillStyle = 'rgba(22,22,22,.45)';
      for (const q of aim.path) { ctx.beginPath(); ctx.arc(X(q.x), Y(q.y), 1.6 * u, 0, 2 * Math.PI); ctx.fill(); }
    }
    ctx.lineCap = 'round'; ctx.strokeStyle = '#5b4636'; ctx.lineWidth = 3 * u; ctx.beginPath();
    ctx.moveTo(ax, ay + 26 * u); ctx.lineTo(ax, ay + 10 * u); ctx.lineTo(ax - 8 * u, ay - 3 * u);
    ctx.moveTo(ax, ay + 10 * u); ctx.lineTo(ax + 8 * u, ay - 3 * u); ctx.stroke();
    const px = X(aim.p.x), py = Y(aim.p.y);
    ctx.strokeStyle = '#8a5a2b'; ctx.lineWidth = 1.5 * u; ctx.beginPath();
    ctx.moveTo(ax - 8 * u, ay - 3 * u); ctx.lineTo(px, py); ctx.lineTo(ax + 8 * u, ay - 3 * u); ctx.stroke();
    ball(aim.p.x, aim.p.y);
    if (aim.l > 4) {
      ctx.font = `600 ${13 * u}px Barlow, sans-serif`; ctx.fillStyle = '#161616';
      const v = speed(aim.l), txt = `${v < 10 ? v.toFixed(1) : Math.round(v)} m/s`, w = ctx.measureText(txt).width;
      ctx.fillText(txt, px - aim.d.x * 26 * u - w / 2, py + aim.d.y * 26 * u + 4 * u);  // behind the ball
    }
  }
  function ball(x, y) {
    const cx = X(x), cy = Y(y), r = Math.max(RB * S, 2.5 * dpr), g = ctx.createRadialGradient(cx - r * 0.35, cy - r * 0.35, r * 0.1, cx, cy, r);
    g.addColorStop(0, '#d9dde0'); g.addColorStop(0.45, '#7d858c'); g.addColorStop(1, '#2c3136');
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI); ctx.fill();
  }
}

function loop(now) {
  raf = 0;
  if (live) liveFrame(now); else if (phase === 'bullet') bullet(now); else macro(now);
  last = now;
  draw(); status();
  kick();  // never paused: gravity keeps acting
}
function kick() { if (!raf) raf = requestAnimationFrame(loop); }

// ---------- input: press to place the slingshot, pull back, let go ----------
// The ball's path under gravity, from the slingshot until it reaches the pane or leaves the view
function path(a, dx, dy, v) {
  const occ = new Set(); for (let i = 0; i < N; i++) if (!gone[i]) occ.add(Math.round(X0[i] + ux[i]) * 4099 + Math.round(Y0[i] + uy[i]));
  const hit = (x, y) => { const r = Math.ceil(RB + 1), cx = Math.round(x), cy = Math.round(y);
    for (let i = -r; i <= r; i++) for (let j = -r; j <= r; j++) if (i * i + j * j <= r * r && occ.has((cx + i) * 4099 + cy + j)) return true;
    return false; };
  const u = v / H, out = [], vb = bounds();
  let x = a.x, y = a.y, wx = u * dx, wy = u * dy;
  for (let n = 0; n < 2000; n++) {
    const tau = 1 / Math.hypot(wx, wy); x += wx * tau; y += wy * tau; wy -= GH * tau;
    if (hit(x, y) || x < vb.l || x > vb.r || y < vb.b || y > vb.t) break;
    if (n % 4 === 3) out.push({x, y});
  }
  return out;
}
function pull(e) {  // the band's stretch in css pixels, capped, and the aim it gives
  const dx = e.clientX - aim.cx, dy = e.clientY - aim.cy, l = Math.hypot(dx, dy), m = Math.min(l, 1.1 * PULL), k = l ? m / l : 0;
  aim.l = m; aim.p = toWorld({clientX: aim.cx + dx * k, clientY: aim.cy + dy * k});
  const wx = aim.a.x - aim.p.x, wy = aim.a.y - aim.p.y, wl = Math.hypot(wx, wy) || 1;
  aim.d = {x: wx / wl, y: wy / wl}; aim.path = m > 4 ? path(aim.a, aim.d.x, aim.d.y, speed(m)) : [];
}
cv.addEventListener('pointerdown', e => {
  cv.setPointerCapture(e.pointerId); const a = toWorld(e);
  aim = {a, p: a, cx: e.clientX, cy: e.clientY, l: 0, d: {x: 1, y: 0}, path: []}; kick();
});
cv.addEventListener('pointermove', e => { if (!aim) return; pull(e); kick(); });
cv.addEventListener('pointerup', e => {
  if (!aim) return; pull(e);
  const {a, d, l} = aim; aim = null;
  if (l > 4) {
    const shot = {x: a.x, y: a.y, dx: d.x, dy: d.y, v: speed(l)};
    if (phase === 'bullet' && !live) pending = shot;  // fired once the bullet time is over
    else fire(shot.x, shot.y, shot.dx, shot.dy, shot.v);
  }
  kick();
});
cv.addEventListener('pointercancel', () => { aim = null; kick(); });
cv.addEventListener('contextmenu', e => e.preventDefault());
for (const g of document.querySelectorAll('.crackbar .seg')) for (const b of g.querySelectorAll('.btn')) b.addEventListener('click', () => {
  for (const o of g.querySelectorAll('.btn')) o.setAttribute('aria-pressed', o === b);
  if (b.dataset.mat) { matKey = b.dataset.mat; reset(); track('crack-material', 'Changed the material'); }
});
document.getElementById('reset').addEventListener('click', reset);
new ResizeObserver(() => { layout(); kick(); }).observe(cv);
reset();
}
