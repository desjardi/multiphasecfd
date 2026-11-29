// Fluidize it: air blown up through a bed of glass beads, in two dimensions.
// The beads are soft spheres that collide with friction (a discrete element method). The air is
// computed on a coarse grid with a simplified version of the volume-filtered Euler-Lagrange approach
// our lab uses for particle-laden flows: the air's own inertia is neglected, so its pressure follows
// from mass conservation and the drag on the beads (Gidaspow: Ergun where they are packed, Wen and Yu
// where they are dilute), and each bead feels that pressure gradient and the drag. The bed is a thin
// slab one bead thick, so the bead fraction counts each bead as a sphere in a cell one bead deep,
// and the walls of the slab add a little friction on the air.
{
const D = 1.5e-3, R = D / 2;                  // bead diameter and radius [m]
const RHO_P = 2500, RHO_G = 1.2, MU = 1.8e-5, G = 9.81;
const DX = 0.05 / 14;                         // the air's grid: 3.6 mm cells
// the column [m] and the beads at the start: about 2,600
const SIZES = {large: {w: 0.10, ht: 0.18, cols: 65, rows: 40}};
let W = 0, HT = 0, NX = 0, NY = 0, COLS = 0, ROWS = 0, CX = 0, CY = 0, NC = 0, head = new Int32Array(0);
const KN = 12, REST = 0.8, FRIC = 0.3;        // contact stiffness [N/m], restitution, friction coefficient
const VP = Math.PI * D ** 3 / 6, MP = RHO_P * VP;
const LNE = Math.log(REST), ZETA = -LNE / Math.sqrt(Math.PI ** 2 + LNE ** 2);
const ETA = 2 * ZETA * Math.sqrt(MP / 2 * KN), ETAW = 2 * ZETA * Math.sqrt(MP * KN);
const DT = Math.PI * Math.sqrt(MP / 2 / KN) / 6;   // a sixth of a contact
const GAS_EVERY = 12;                         // bead steps between air solves
const BETA0 = 12 * MU / (D * D);              // friction of the slab's walls on the air
const SLOW = 1;                               // real time, when the device keeps up
// a finger blows through a 1 cm opening, at up to 10 m/s (its slider): as much air as the whole
// distributor passes at 1 m/s, about the bubbling speed, enough to spout through a packed bed
const JET_W = 0.01, JET_MAX = 10;
let JET = 0;                                  // the air it adds [m2/s]
const U_MAX = 1.6;                            // the slider's top air speed [m/s], about twice minimum fluidization

// ---------- beads ----------
let N = 0, x, y, vx, vy, fx, fy, col, ab, agx, agy;  // ab, agx, agy: each bead's air force terms
let nxt = new Int32Array(0), cell = new Int32Array(0);
let gx = 0, gy = -G;                          // gravity, steered by tilting a phone
function seed() {
  const n = COLS * ROWS; x = new Float64Array(n); y = new Float64Array(n); vx = new Float64Array(n); vy = new Float64Array(n);
  fx = new Float64Array(n); fy = new Float64Array(n); col = new Uint8Array(n); nxt = new Int32Array(n); cell = new Int32Array(n); N = n;
  ab = new Float64Array(n); agx = new Float64Array(n); agy = new Float64Array(n);
  const s = (W - 2 * R) / (COLS - 0.5);       // a loose hexagonal stack that settles under gravity
  for (let j = 0, k = 0; j < ROWS; j++) for (let i = 0; i < COLS; i++, k++) {
    x[k] = R + i * s + (j % 2) * s / 2 + (Math.random() - 0.5) * 0.05 * D;
    y[k] = R + j * s * 0.95;
  }
  layers();
}
function layers() {  // two colors, in bands by height, to watch the bed mix
  let top = 0; for (let i = 0; i < N; i++) top = Math.max(top, y[i]);
  for (let i = 0; i < N; i++) col[i] = Math.floor(4 * y[i] / (top + R)) % 2;
}

// ---------- the air ----------
let ap, sw, upx, upy, B, K, M, p, gpx, gpy, ufx, ufy, slip, S, rhs, r_, z_, d_, q_, diag, cE, cN;
function configure(size) {  // the column, the beads' cells and the air's grid for one size
  const z = SIZES[size];
  NX = Math.round(z.w / DX); W = NX * DX; NY = Math.round(z.ht / DX); HT = NY * DX; COLS = z.cols; ROWS = z.rows;
  CX = Math.ceil(W / D); CY = Math.ceil(HT / D); head = new Int32Array(CX * CY); NC = NX * NY;
  const F = () => new Float64Array(NC);
  ap = F(); sw = F(); upx = F(); upy = F(); B = F(); K = F(); M = F(); p = F(); gpx = F(); gpy = F(); ufx = F(); ufy = F(); slip = F().fill(0.5);
  S = F(); rhs = F(); r_ = F(); z_ = F(); d_ = F(); q_ = F(); diag = F(); cE = F(); cN = F();
}
let U0 = 0.9;                                  // air speed through the distributor [m/s]
let jet = null;                                // {x, y} while a finger blows

// bilinear weights of a point on the cell centers, clamped at the walls
function weights(px, py, out) {
  const fx_ = px / DX - 0.5, fy_ = py / DX - 0.5;
  let i = Math.floor(fx_), j = Math.floor(fy_), a = fx_ - i, b = fy_ - j;
  if (i < 0) { i = 0; a = 0; } if (i > NX - 2) { i = NX - 2; a = 1; }
  if (j < 0) { j = 0; b = 0; } if (j > NY - 2) { j = NY - 2; b = 1; }
  const c = j * NX + i;
  out[0] = c; out[1] = (1 - a) * (1 - b); out[2] = a * (1 - b); out[3] = (1 - a) * b; out[4] = a * b;
}
const wb = new Float64Array(5);
const interp = (f, w) => { const c = w[0]; return w[1] * f[c] + w[2] * f[c + 1] + w[3] * f[c + NX] + w[4] * f[c + NX + 1]; };

// drag per unit bead volume, Gidaspow: Ergun below 80% air, Wen and Yu above
function drag(a, w) {
  const af = 1 - a;
  if (af < 0.8) return 150 * a * MU / (af * D * D) + 1.75 * RHO_G * w / D;
  const re = af * RHO_G * w * D / MU, cd = re < 1000 ? 24 / Math.max(re, 1e-6) * (1 + 0.15 * re ** 0.687) : 0.44;
  return 0.75 * cd * RHO_G * w / D * af ** -1.65;
}

function air() {
  // bead fraction and mean bead velocity on the grid
  ap.fill(0); sw.fill(0); upx.fill(0); upy.fill(0);
  const vol = VP / (DX * DX * D);
  for (let i = 0; i < N; i++) {
    weights(x[i], y[i], wb); const u = vx[i], v = vy[i];
    for (let k = 0; k < 4; k++) {
      const c = wb[0] + (k & 1) + (k >> 1) * NX, w = wb[k + 1];
      ap[c] += w * vol; sw[c] += w; upx[c] += w * u; upy[c] += w * v;
    }
  }
  for (let c = 0; c < NC; c++) {
    if (sw[c] > 1e-9) { upx[c] /= sw[c]; upy[c] /= sw[c]; }
    const a = Math.min(ap[c], 0.62); ap[c] = a;
    const beta = a * drag(a, slip[c]); B[c] = drag(a, slip[c]);
    K[c] = (1 - a) ** 2 / (beta + BETA0); M[c] = (1 - a) * beta / (beta + BETA0) + a;
  }
  // the air's pressure: div(M u_p - K grad p) = S, the air coming in at the bottom, leaving at the
  // top (p = 0), not through the side walls. Conjugate gradients, from the last pressure
  S.fill(0);
  if (jet) { weights(jet.x, jet.y, wb); const c = wb[0]; S[c] += wb[1] * JET / (DX * DX); S[c + 1] += wb[2] * JET / (DX * DX); S[c + NX] += wb[3] * JET / (DX * DX); S[c + NX + 1] += wb[4] * JET / (DX * DX); }
  // the conductance of each cell's east and north faces (harmonic means), once per solve
  const hk = (a, b) => 2 * a * b / (a + b), i2 = 1 / (DX * DX);
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    const c = j * NX + i;
    cE[c] = i < NX - 1 ? hk(K[c], K[c + 1]) * i2 : 0;
    cN[c] = j < NY - 1 ? hk(K[c], K[c + NX]) * i2 : 2 * K[c] * i2;  // top row: the outlet, p = 0
  }
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    const c = j * NX + i;
    const aE = i < NX - 1 ? 0.5 * (M[c] * upx[c] + M[c + 1] * upx[c + 1]) : 0;
    const aW = i > 0 ? 0.5 * (M[c] * upx[c] + M[c - 1] * upx[c - 1]) : 0;
    const aN = j < NY - 1 ? 0.5 * (M[c] * upy[c] + M[c + NX] * upy[c + NX]) : M[c] * upy[c];
    const aS = j > 0 ? 0.5 * (M[c] * upy[c] + M[c - NX] * upy[c - NX]) : 0;
    diag[c] = cE[c] + cN[c] + (i > 0 ? cE[c - 1] : 0) + (j > 0 ? cN[c - NX] : 0);
    rhs[c] = S[c] - (aE - aW + aN - aS) / DX + (j === 0 ? U0 / DX : 0);
  }
  const nx = NX, ny = NY, ce = cE, cn = cN;
  const A = (v, out) => {
    for (let j = 0, c = 0; j < ny; j++) for (let i = 0; i < nx; i++, c++) {
      const vc = v[c]; let s = ce[c] * (vc - (i < nx - 1 ? v[c + 1] : 0)) + cn[c] * (vc - (j < ny - 1 ? v[c + nx] : 0));
      if (i > 0) s += ce[c - 1] * (vc - v[c - 1]);
      if (j > 0) s += cn[c - nx] * (vc - v[c - nx]);
      out[c] = s;
    }
  };
  // conjugate gradients, from the last pressure, to a residual well below what shows
  A(p, q_); let rr = 0, bb = 0;
  for (let c = 0; c < NC; c++) { r_[c] = rhs[c] - q_[c]; z_[c] = r_[c] / diag[c]; d_[c] = z_[c]; rr += r_[c] * z_[c]; bb += rhs[c] * rhs[c] / diag[c]; }
  for (let it = 0; it < 50 && rr > 1e-8 * bb; it++) {
    A(d_, q_); let dq = 0; for (let c = 0; c < NC; c++) dq += d_[c] * q_[c];
    const al = rr / dq; let rn = 0;
    for (let c = 0; c < NC; c++) { p[c] += al * d_[c]; r_[c] -= al * q_[c]; z_[c] = r_[c] / diag[c]; rn += r_[c] * z_[c]; }
    const be = rn / rr; rr = rn; for (let c = 0; c < NC; c++) d_[c] = z_[c] + be * d_[c];
  }
  // pressure gradient and the air's velocity in each cell
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    const c = j * NX + i;
    const pe = i < NX - 1 ? p[c + 1] : p[c], pw = i > 0 ? p[c - 1] : p[c];
    const pn = j < NY - 1 ? p[c + NX] : -p[c], ps = j > 0 ? p[c - NX] : p[c];
    gpx[c] = (pe - pw) / ((i > 0 && i < NX - 1 ? 2 : 1) * DX);
    gpy[c] = j > 0 ? (pn - ps) / (2 * DX) : (pn - p[c]) / DX;
    const a = ap[c], beta = a * B[c];
    ufx[c] = (beta * upx[c] - (1 - a) * gpx[c]) / (beta + BETA0);
    ufy[c] = (beta * upy[c] - (1 - a) * gpy[c]) / (beta + BETA0);
    const sx = ufx[c] - upx[c], sy = ufy[c] - upy[c]; slip[c] = Math.max(1e-4, Math.sqrt(sx * sx + sy * sy));
  }
  // each bead's share, held until the next solve: force = (agx, agy) - ab v
  for (let i = 0; i < N; i++) {
    weights(x[i], y[i], wb);
    const b = interp(B, wb) * VP; ab[i] = b;
    agx[i] = -VP * interp(gpx, wb) + b * interp(ufx, wb); agy[i] = -VP * interp(gpy, wb) + b * interp(ufy, wb);
  }
}

// ---------- one step of the beads ----------
function step(h) {
  // the arrays through local constants, which JavaScript engines optimize far better than the
  // outer variables, and no Math.hypot (slow in some browsers)
  const X = x, Y = y, VX = vx, VY = vy, FX = fx, FY = fy, NXT = nxt, HD = head, CL = cell, AB = ab, AGX = agx, AGY = agy, D2 = D * D, NCX = CX, NCY = CY;
  // forces: gravity and the air (pressure gradient and drag)
  const wx = MP * gx, wy = MP * gy;
  for (let i = 0; i < N; i++) { FX[i] = wx + AGX[i] - AB[i] * VX[i]; FY[i] = wy + AGY[i] - AB[i] * VY[i]; }
  // collisions: beads sorted into cells one diameter wide; each bead meets the others in its own
  // cell after it in the list, and those in four of its neighbors (east, and the three above), so
  // every pair is met once
  HD.fill(-1);
  for (let i = 0; i < N; i++) {
    let cx = Math.floor(X[i] / D), cy = Math.floor(Y[i] / D);
    cx = cx < 0 ? 0 : cx >= NCX ? NCX - 1 : cx; cy = cy < 0 ? 0 : cy >= NCY ? NCY - 1 : cy;
    const c = cy * NCX + cx; CL[i] = c; NXT[i] = HD[c]; HD[c] = i;
  }
  for (let i = 0; i < N; i++) {
    const c = CL[i], cx = c % NCX, cy = (c - cx) / NCX, xi = X[i], yi = Y[i], vxi = VX[i], vyi = VY[i];
    let gxi = 0, gyi = 0;
    for (let o = 0; o < 5; o++) {
      let j;
      if (o === 0) j = NXT[i];
      else if (o === 1) j = cx + 1 < NCX ? HD[c + 1] : -1;
      else if (cy + 1 >= NCY) break;
      else if (o === 2) j = cx > 0 ? HD[c + NCX - 1] : -1;
      else if (o === 3) j = HD[c + NCX];
      else j = cx + 1 < NCX ? HD[c + NCX + 1] : -1;
      for (; j >= 0; j = NXT[j]) {
        const dx = X[j] - xi, dy = Y[j] - yi, d2 = dx * dx + dy * dy;
        if (d2 >= D2 || d2 === 0) continue;
        const d = Math.sqrt(d2), nx = dx / d, ny = dy / d;
        const rvx = VX[j] - vxi, rvy = VY[j] - vyi, vn = rvx * nx + rvy * ny;
        const f = KN * (D - d) - ETA * vn, fn = f > 0 ? f : 0;
        const tx = rvx - vn * nx, ty = rvy - vn * ny, vt = Math.sqrt(tx * tx + ty * ty);
        const ft = vt > 1e-9 ? Math.min(FRIC * fn, ETA * vt) / vt : 0;
        const ex = -fn * nx + ft * tx, ey = -fn * ny + ft * ty;
        gxi += ex; gyi += ey; FX[j] -= ex; FY[j] -= ey;
      }
    }
    FX[i] += gxi; FY[i] += gyi;
  }
  // the walls (the column's sides, the distributor, the lid), then the move
  const xr = W - R, yt = HT - R, k = KN, e = ETAW;
  const slide = (fn, v) => { const a = e * (v < 0 ? -v : v), b = FRIC * fn, m = a < b ? a : b; return v > 0 ? m : -m; };
  for (let i = 0; i < N; i++) {
    const xi = X[i], yi = Y[i];
    if (xi < R) { const f = k * (R - xi) - e * VX[i]; if (f > 0) { FX[i] += f; FY[i] -= slide(f, VY[i]); } }
    else if (xi > xr) { const f = k * (xi - xr) + e * VX[i]; if (f > 0) { FX[i] -= f; FY[i] -= slide(f, VY[i]); } }
    if (yi < R) { const f = k * (R - yi) - e * VY[i]; if (f > 0) { FY[i] += f; FX[i] -= slide(f, VX[i]); } }
    else if (yi > yt) { const f = k * (yi - yt) + e * VY[i]; if (f > 0) { FY[i] -= f; FX[i] -= slide(f, VX[i]); } }
    const u = VX[i] + h * FX[i] / MP, v = VY[i] + h * FY[i] / MP;
    VX[i] = u; VY[i] = v; X[i] = xi + h * u; Y[i] = yi + h * v;
  }
}

// the air speed at which the pressure drop first carries the bed's weight: the drag per volume over
// the air fraction (Ergun, at the packed fraction) equals the beads' weight per volume
let UMF = 0.5;
function minimumFluidization() {
  let a = 0, n = 0; for (let c = 0; c < NC; c++) if (ap[c] > 0.4) { a += ap[c]; n++; }
  a = n ? a / n : 0.58;
  let lo = 0.01, hi = 5;
  for (let k = 0; k < 50; k++) { const u = (lo + hi) / 2; if (a * drag(a, u / (1 - a)) * u / (1 - a) ** 2 > a * (RHO_P - RHO_G) * G) hi = u; else lo = u; }
  UMF = (lo + hi) / 2;
}

// ---------- page ----------
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const slow = document.getElementById('slow'), hint = document.getElementById('hint');
const us = document.getElementById('air'), uo = document.getElementById('airv');
const js = document.getElementById('finger'), jo = document.getElementById('fingerv');
const narrow = matchMedia('(max-width: 560px)');
const size = 'large';
let Wpx = 0, Hpx = 0, Sc = 1, OX = 0, OY = 0, dpr = 1, raf = 0, last = 0, ratio = 0, acc = 0, touched = false;
const sent = new Set(), track = (path, title) => { const g = window.goatcounter; if (sent.has(path) || !g || !g.count) return; sent.add(path); g.count({path, title, event: true}); };
function layout() {
  const r = cv.getBoundingClientRect(); dpr = Math.min(devicePixelRatio || 1, 2);
  Wpx = Math.max(1, Math.round(r.width * dpr)); Hpx = Math.max(1, Math.round(r.height * dpr)); cv.width = Wpx; cv.height = Hpx;
  Sc = Math.min(0.92 * Hpx / HT, 0.9 * Wpx / W); OX = (Wpx - W * Sc) / 2; OY = (Hpx + HT * Sc) / 2;
}
const X = v => OX + v * Sc, Y = v => OY - v * Sc;
function reset() {
  configure(size); layout(); seed(); U0 = 0; p.fill(0); slip.fill(0.5);
  for (let n = 0; n < 1500; n++) { if (n % GAS_EVERY === 0) air(); step(DT); }  // settle at rest, no air
  for (let i = 0; i < N; i++) { vx[i] = vy[i] = 0; }
  air(); minimumFluidization(); layers(); setAir(); setFinger(); kick();
}
function setFinger() {
  const u = +js.value / 100 * JET_MAX; JET = u * JET_W;
  jo.textContent = u === 0 ? 'off' : `${u.toFixed(1)} m/s through 1 cm`;
}
function setAir() {
  U0 = +us.value / 100 * U_MAX;
  const r = U0 / UMF, regime = U0 === 0 ? 'no air' : r < 1 ? 'packed: the air seeps through' : r < 2.5 ? 'bubbling' : 'slugging';
  uo.textContent = `${U0.toFixed(2)} m/s · ${r.toFixed(1)}× minimum fluidization · ${regime}`;
}
// the pace: the real time since the last frame, however often the screen refreshes (30, 60 or 120
// times a second), computed in steps, at most as many as fit in 75% of that time; a device too slow
// for real time runs slower, and the corner says how much. With ?debug, the frame rate and costs too
const debug = /[?&]debug\b/.test(location.search);
let clock = 0, perStep = 0.15, fps = 60, drawMs = 0;
function frame(now) {
  raf = 0;
  const real = last ? Math.min(0.05, (now - last) / 1000) : 1 / 60; last = now;
  fps = 0.95 * fps + 0.05 / Math.max(real, 1e-3);
  acc += real / SLOW / DT;
  const most = Math.max(4, Math.floor(0.75 * real * 1000 / perStep)), n = Math.min(Math.floor(acc), most);
  acc = n < Math.floor(acc) ? 0 : acc - n;
  const t0 = performance.now();
  for (let k = 0; k < n; k++) { if (clock++ % GAS_EVERY === 0) air(); step(DT); }
  if (n) perStep = 0.9 * perStep + 0.1 * (performance.now() - t0) / n;
  const r = real / Math.max(n * DT, 1e-9); ratio = ratio ? 0.95 * ratio + 0.05 * r : r;
  let txt = ratio < 1.15 ? 'real time' : `${ratio < 10 ? ratio.toFixed(1) : Math.round(ratio)}× slower${narrow.matches ? '' : ' than real time'}`;
  if (debug) txt += ` · ${Math.round(fps)} fps · ${n} steps/frame · ${perStep.toFixed(3)} ms/step · draw ${drawMs.toFixed(1)} ms`;
  slow.textContent = txt;
  const t1 = performance.now(); draw(); drawMs = 0.9 * drawMs + 0.1 * (performance.now() - t1);
  kick();
}
function kick() { if (!raf) raf = requestAnimationFrame(frame); }
const COLORS = ['#c9b27c', '#2f5d6a'];  // sand, dark teal
function draw() {
  ctx.clearRect(0, 0, Wpx, Hpx);
  // the column, its distributor and the air coming in
  ctx.fillStyle = '#f7f7f5'; ctx.fillRect(X(0), Y(HT), W * Sc, HT * Sc);
  ctx.strokeStyle = 'rgba(22,22,22,.35)'; ctx.lineWidth = Math.max(1, dpr);
  const ar = Math.min(1, U0 / U_MAX);
  if (ar > 0) {
    ctx.beginPath();
    for (let i = 1; i < 8; i++) { const ax = X(W * i / 8), ay = Y(0) + 6 * dpr, l = (4 + 22 * ar) * dpr; ctx.moveTo(ax, ay + l); ctx.lineTo(ax, ay); ctx.moveTo(ax - 3 * dpr, ay + 4 * dpr); ctx.lineTo(ax, ay); ctx.lineTo(ax + 3 * dpr, ay + 4 * dpr); }
    ctx.stroke();
  }
  const r = Math.max(1, R * Sc);
  for (let k = 0; k < 2; k++) {
    ctx.fillStyle = COLORS[k]; ctx.beginPath();
    for (let i = 0; i < N; i++) if (col[i] === k) { const px = X(x[i]), py = Y(y[i]); ctx.moveTo(px + r, py); ctx.arc(px, py, r, 0, 2 * Math.PI); }
    ctx.fill();
  }
  ctx.strokeStyle = '#161616'; ctx.lineWidth = 2 * dpr; ctx.strokeRect(X(0), Y(HT), W * Sc, HT * Sc);
  ctx.setLineDash([3 * dpr, 3 * dpr]); ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(W), Y(0)); ctx.strokeStyle = '#8c8c86'; ctx.stroke(); ctx.setLineDash([]);
  if (jet) {  // the finger's nozzle
    ctx.strokeStyle = 'rgba(200,16,46,.8)'; ctx.lineWidth = 2 * dpr; ctx.beginPath(); ctx.arc(X(jet.x), Y(jet.y), Math.max(5 * dpr, JET_W / 2 * Sc), 0, 2 * Math.PI); ctx.stroke();
  }
}

// ---------- input: press and hold to blow air in; the slider sets the air through the bottom ----------
const toWorld = e => { const r = cv.getBoundingClientRect(); return {x: Math.min(W - DX / 2, Math.max(DX / 2, ((e.clientX - r.left) * dpr - OX) / Sc)), y: Math.min(HT - DX / 2, Math.max(DX / 2, (OY - (e.clientY - r.top) * dpr) / Sc))}; };
cv.addEventListener('pointerdown', e => { cv.setPointerCapture(e.pointerId); jet = toWorld(e); if (!touched) { touched = true; hint.style.opacity = 0; } track('fluidize-jet', 'Blew air in'); });
cv.addEventListener('pointermove', e => { if (jet) jet = toWorld(e); });
const off = () => { jet = null; };
cv.addEventListener('pointerup', off); cv.addEventListener('pointercancel', off);
cv.addEventListener('contextmenu', e => e.preventDefault());
cv.addEventListener('touchstart', e => e.preventDefault(), {passive: false});
us.addEventListener('input', () => { setAir(); track('fluidize-air', 'Changed the air speed'); });
js.addEventListener('input', () => { setFinger(); track('fluidize-finger', 'Changed the finger'); });
document.getElementById('layers').addEventListener('click', () => { layers(); track('fluidize-layers', 'Recolored the layers'); });
document.getElementById('reset').addEventListener('click', reset);
new ResizeObserver(() => { if (W) { layout(); draw(); } }).observe(cv);

// Tilt (phones and tablets, opt-in): gravity follows the way the device is held, as in Make a splash
const tb = document.getElementById('tilt');
if (window.DeviceOrientationEvent && matchMedia('(pointer: coarse)').matches) {
  tb.hidden = false; let on = false, seen = false;
  const label = (t, p) => { tb.textContent = t; tb.setAttribute('aria-pressed', p); };
  const onTilt = e => {
    if (e.beta == null || e.gamma == null) return; seen = true;
    const b = e.beta * Math.PI / 180, g = e.gamma * Math.PI / 180;
    let dx = Math.cos(b) * Math.sin(g), dy = -Math.sin(b);
    const a = (typeof window.orientation === 'number' ? window.orientation : (screen.orientation && screen.orientation.angle) || 0) * Math.PI / 180;
    const rx = dx * Math.cos(a) + dy * Math.sin(a), ry = -dx * Math.sin(a) + dy * Math.cos(a);
    const l = Math.hypot(rx, ry) || 1, k = 0.25;
    gx += (G * rx / l - gx) * k; gy += (G * ry / l - gy) * k;
  };
  const stop = () => { on = false; removeEventListener('deviceorientation', onTilt); gx = 0; gy = -G; label('Tilt to steer gravity', 'false'); };
  tb.addEventListener('click', async () => {
    if (on) return stop();
    try { if (typeof DeviceOrientationEvent.requestPermission === 'function' && await DeviceOrientationEvent.requestPermission() !== 'granted') return label('Motion access was not allowed', 'false'); }
    catch (err) { return label('Motion access was not allowed', 'false'); }
    on = true; seen = false; addEventListener('deviceorientation', onTilt); label('Tilt is on: tap to stop', 'true'); track('fluidize-tilt', 'Turned on tilt');
    setTimeout(() => { if (on && !seen) { stop(); label('No tilt sensor found', 'false'); } }, 1500);
  });
}
reset();
}
