// Splash demonstrator: a 2D two-phase VOF solver (multigrid-preconditioned pressure,
// NGA2 tpns-style momentum) and the page that drives it.
// Aggregation multigrid (Galerkin coarse operators, piecewise-constant transfers, scaled coarse
// correction) used as a symmetric preconditioner for CG on the 5-point pressure operator.
// Each level is stored with a one-cell zero border so the sweeps carry no bounds tests.
'use strict';
class MG {
  constructor(nx, ny) {
    this.L = [];
    let n = nx, m = ny;
    while (true) {
      const P = n + 2, N = P * (m + 2), F = () => new (MG.f32 ? Float32Array : Float64Array)(N);
      this.L.push({ n, m, P, d: F(), id: F(), e: F(), u: F(), x: F(), b: F(), r: F() });
      if (n * m <= 64 || (n < 4 && m < 4)) break;
      n = Math.ceil(n / 2); m = Math.ceil(m / 2);
    }
  }
  setup(Ad, Ae, An, c0, NX) {
    const f = this.L[0], P = f.P;
    for (let j = 0; j < f.m; j++) for (let i = 0; i < f.n; i++) { const k = (j + 1) * P + i + 1, c = c0 + i + NX * j;
      f.d[k] = Ad[c]; f.e[k] = i < f.n - 1 ? Ae[c] : 0; f.u[k] = j < f.m - 1 ? An[c] : 0; }
    for (let l = 1; l < this.L.length; l++) {
      const F = this.L[l - 1], C = this.L[l]; C.d.fill(0); C.e.fill(0); C.u.fill(0);
      for (let j = 0; j < F.m; j++) for (let i = 0; i < F.n; i++) {
        const k = (j + 1) * F.P + i + 1, K = ((j >> 1) + 1) * C.P + (i >> 1) + 1;
        C.d[K] += F.d[k];
        if ((i & 1) === 0) C.d[K] += 2 * F.e[k]; else C.e[K] += F.e[k];
        if ((j & 1) === 0) C.d[K] += 2 * F.u[k]; else C.u[K] += F.u[k];
      }
    }
    for (const Lv of this.L) for (let k = 0; k < Lv.d.length; k++) Lv.id[k] = Lv.d[k] > 0 ? 1 / Lv.d[k] : 0;
  }
  smooth(Lv, forward) {
    const { n, m, P, id, e, u, x, b } = Lv;
    if (forward) { for (let j = 1; j <= m; j++) for (let k = j * P + 1, end = k + n; k < end; k++)
        x[k] = (b[k] - e[k - 1] * x[k - 1] - e[k] * x[k + 1] - u[k - P] * x[k - P] - u[k] * x[k + P]) * id[k]; }
    else { for (let j = m; j >= 1; j--) for (let k = j * P + n; k > j * P; k--)
        x[k] = (b[k] - e[k - 1] * x[k - 1] - e[k] * x[k + 1] - u[k - P] * x[k - P] - u[k] * x[k + P]) * id[k]; }
  }
  cycle(l) {
    const Lv = this.L[l]; Lv.x.fill(0);
    if (l === this.L.length - 1) { for (let s = 0; s < 20; s++) { this.smooth(Lv, true); this.smooth(Lv, false); } return; }
    const { n, m, P, d, e, u, x, b, r } = Lv, nu = this.nu;
    for (let s = 0; s < nu; s++) this.smooth(Lv, true);
    const C = this.L[l + 1], CP = C.P; C.b.fill(0);
    for (let j = 1; j <= m; j++) for (let i = 1; i <= n; i++) { const k = j * P + i;
      C.b[((j - 1) >> 1) * CP + CP + ((i - 1) >> 1) + 1] += b[k] - d[k] * x[k] - e[k - 1] * x[k - 1] - e[k] * x[k + 1] - u[k - P] * x[k - P] - u[k] * x[k + P]; }
    this.cycle(l + 1);
    const w = this.omega, cx = C.x;
    for (let j = 1; j <= m; j++) for (let i = 1; i <= n; i++) x[j * P + i] += w * cx[((j - 1) >> 1) * CP + CP + ((i - 1) >> 1) + 1];
    for (let s = 0; s < nu; s++) this.smooth(Lv, false);
  }
  apply(r, z, c0, NX) {
    const f = this.L[0], P = f.P;
    for (let j = 0; j < f.m; j++) { const o = c0 + NX * j, k0 = (j + 1) * P + 1; for (let i = 0; i < f.n; i++) f.b[k0 + i] = r[o + i]; }
    this.cycle(0); let t = 0;
    for (let j = 0; j < f.m; j++) { const o = c0 + NX * j, k0 = (j + 1) * P + 1; for (let i = 0; i < f.n; i++) { const v = f.x[k0 + i]; z[o + i] = v; t += v * r[o + i]; } }
    return t;
  }
}
MG.f32 = false;
MG.prototype.omega = 2.0;
MG.prototype.nu = 3;
globalThis.MG = MG;

// Two-phase incompressible flow on a 2D staggered grid.
// Interface: geometric VOF, Youngs normals, PLIC, unsplit semi-Lagrangian flux polygons
// (back-traced face nodes + one vertex that sets the polygon area to dt*u_f exactly), VF = L/(L+G).
// Momentum: the NGA2 tpns "upwind" path. Staggered face densities are transported with the same
// mass fluxes as momentum; both switch to upwind where the face density jumps.
// Two midpoint sub-iterations per step; pressure and surface tension in one variable-coefficient
// projection, the surface-tension jump sigma*kappa_f*(VF_R-VF_L)/h on the pressure-gradient stencil.
// Curvature: weighted integral fit of a parabola to the PLIC segments within 2.5 cells.
'use strict';
const EPS_VF = 1e-8;
const cls_ok = (s, c) => s.VF[c] >= 1 - EPS_VF;

class TwoPhase {
  constructor(nx, ny, H, p) {
    this.nx = nx; this.ny = ny; this.h = H / ny; this.H = H; this.W = nx * this.h;
    const G = 2; this.G = G; this.NX = nx + 2 * G; this.NY = ny + 2 * G; const N = this.NX * this.NY; this.N = N;
    this.rhoL = p.rhoL; this.rhoG = p.rhoG; this.muL = p.muL; this.muG = p.muG; this.sigma = p.sigma; this.gx = p.gx || 0; this.gy = p.gy;
    const AT = p.f32 ? Float32Array : Float64Array, F = () => new AT(N);
    // cell fields
    this.VF = F(); this.D = F(); this.D2 = F();
    this.TX = new Float64Array((nx + 1) * (ny + 1)); this.TY = new Float64Array((nx + 1) * (ny + 1));
    this.src = F(); this.srcOn = false;   // gas volume source, cell areas per second (negative = vent)
    this.CXx = F(); this.CYx = F(); this.CXy = F(); this.CYy = F();
    this.remap = 'flux'; this.pnx = F(); this.pny = F(); this.pd = F(); this.kap = F(); this.slen = F();
    this.sx0 = F(); this.sy0 = F(); this.sx1 = F(); this.sy1 = F();
    this.hl = F(); this.hr = F(); this.hb = F(); this.ht = F();   // liquid fraction of each cell half
    this.mu = F(); this.phi = F();
    // faces: U[c] lives on the left face of cell c, V[c] on its bottom face
    this.U = F(); this.V = F(); this.Uo = F(); this.Vo = F(); this.Um = F(); this.Vm = F();
    this.rU = F(); this.rV = F(); this.rUo = F(); this.rVo = F();
    this.FLx = F(); this.FTx = F(); this.FLy = F(); this.FTy = F(); this.FDx = F(); this.FDy = F();
    // momentum flux work arrays (cell centres and corners)
    this.cmU = F(); this.cfU = F(); this.cmV = F(); this.cfV = F();
    this.kmU = F(); this.kmV = F(); this.tau = F(); this.kfU = F(); this.kfV = F();
    // pressure solve
    this.Ad = F(); this.Ae = F(); this.An = F(); this.pc = F(); this.b = F(); this.r = F(); this.z = F(); this.s = F(); this.q = F(); this.w = F();
    this.Pjx = F(); this.Pjy = F();
    this.px = new Float64Array(32); this.py = new Float64Array(32); this.qx = new Float64Array(32); this.qy = new Float64Array(32);
    this.cls = new Uint8Array(N); this.near = new Uint8Array(N);
    this.useMG = true;
    this.stats = { pcg: 0, clipped: 0, rhoclamp: 0 };
  }
  c(I, J) { return (J + this.G) * this.NX + I + this.G; }

  // ---------- geometry helpers ----------
  // keep a*x+b*y <= k; polygon (inX,inY,n) -> (outX,outY) ; returns new count
  static clip(inX, inY, n, a, b, k, outX, outY) {
    let m = 0;
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n, xi = inX[i], yi = inY[i], xj = inX[j], yj = inY[j];
      const si = a * xi + b * yi - k, sj = a * xj + b * yj - k;
      if (si <= 0) { outX[m] = xi; outY[m] = yi; m++; }
      if ((si < 0 && sj > 0) || (si > 0 && sj < 0)) { const t = si / (si - sj); outX[m] = xi + t * (xj - xi); outY[m] = yi + t * (yj - yi); m++; }
    }
    return m;
  }
  static area(x, y, n) { let s = 0; for (let i = 0; i < n; i++) { const j = (i + 1) % n; s += x[i] * y[j] - x[j] * y[i]; } return 0.5 * s; }

  // fraction of the unit square below the plane n.xi <= d (xi relative to centre)
  static vfOf(nx, ny, d) {
    const a = Math.abs(nx), b = Math.abs(ny), s = a + b; if (s < 1e-14) return d >= 0 ? 1 : 0;
    const al = (d + 0.5 * s) / s; if (al <= 0) return 0; if (al >= 1) return 1;
    const m1 = Math.min(a, b) / s, m2 = 1 - m1;
    if (m1 < 1e-12) return al;
    if (al < m1) return al * al / (2 * m1 * m2);
    if (al <= m2) return (al - 0.5 * m1) / m2;
    return 1 - (1 - al) * (1 - al) / (2 * m1 * m2);
  }
  static dOf(nx, ny, vf) {
    const a = Math.abs(nx), b = Math.abs(ny), s = a + b, m1 = Math.min(a, b) / s, m2 = 1 - m1;
    let al;
    if (m1 < 1e-12) al = vf;
    else { const v1 = m1 / (2 * m2); al = vf < v1 ? Math.sqrt(2 * m1 * m2 * vf) : vf <= 1 - v1 ? vf * m2 + 0.5 * m1 : 1 - Math.sqrt(2 * m1 * m2 * (1 - vf)); }
    return al * s - 0.5 * s;
  }
  // liquid area of cell c inside the rectangle [x0,x1]x[y0,y1] (cell-local, centre at 0)
  liqRect(c, x0, x1, y0, y1) {
    const v = this.VF[c], A = (x1 - x0) * (y1 - y0);
    if (v <= EPS_VF) return 0; if (v >= 1 - EPS_VF) return A;
    const px = this.px, py = this.py, qx = this.qx, qy = this.qy;
    px[0] = x0; py[0] = y0; px[1] = x1; py[1] = y0; px[2] = x1; py[2] = y1; px[3] = x0; py[3] = y1;
    const n = TwoPhase.clip(px, py, 4, this.pnx[c], this.pny[c], this.pd[c], qx, qy);
    return n < 3 ? 0 : TwoPhase.area(qx, qy, n);
  }

  // ---------- boundary fill of cell fields (mirror) ----------
  ghostVF() {
    const { nx, ny } = this;
    for (const A of [this.VF, this.D]) {
      for (let J = 0; J < ny; J++) for (let g = 1; g <= 2; g++) { A[this.c(-g, J)] = A[this.c(g - 1, J)]; A[this.c(nx - 1 + g, J)] = A[this.c(nx - g, J)]; }
      for (let I = -2; I < nx + 2; I++) for (let g = 1; g <= 2; g++) { A[this.c(I, -g)] = A[this.c(I, g - 1)]; A[this.c(I, ny - 1 + g)] = A[this.c(I, ny - g)]; }
    }
  }
  ghostPLIC() {
    const { nx, ny } = this, A = [this.pnx, this.pny, this.pd, this.kap, this.slen];
    const cp = (dst, src, fx, fy) => { this.pnx[dst] = fx * this.pnx[src]; this.pny[dst] = fy * this.pny[src]; this.pd[dst] = this.pd[src]; this.slen[dst] = this.slen[src];
      const cx = this.cx(src), cy = this.cy(src), dx = this.cx(dst), dy = this.cy(dst);
      this.sx0[dst] = dx + fx * (this.sx0[src] - cx); this.sx1[dst] = dx + fx * (this.sx1[src] - cx);
      this.sy0[dst] = dy + fy * (this.sy0[src] - cy); this.sy1[dst] = dy + fy * (this.sy1[src] - cy); };
    for (let J = 0; J < ny; J++) for (let g = 1; g <= 2; g++) { cp(this.c(-g, J), this.c(g - 1, J), -1, 1); cp(this.c(nx - 1 + g, J), this.c(nx - g, J), -1, 1); }
    for (let I = -2; I < nx + 2; I++) for (let g = 1; g <= 2; g++) { cp(this.c(I, -g), this.c(I, g - 1), 1, -1); cp(this.c(I, ny - 1 + g), this.c(I, ny - g), 1, -1); }
  }
  cx(c) { return (c % this.NX) - this.G + 0.5; }
  cy(c) { return ((c / this.NX) | 0) - this.G + 0.5; }

  // ---------- reconstruction ----------
  reconstruct() {
    this.ghostVF();
    const { nx, ny, NX, VF } = this;
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) {
      const c = this.c(I, J), v = VF[c];
      this.slen[c] = 0;
      if (v <= EPS_VF || v >= 1 - EPS_VF) { this.pnx[c] = 0; this.pny[c] = 0; this.pd[c] = v > 0.5 ? 1 : -1; continue; }
      const gx = (VF[c + 1 + NX] + 2 * VF[c + 1] + VF[c + 1 - NX] - VF[c - 1 + NX] - 2 * VF[c - 1] - VF[c - 1 - NX]) / 8;
      const gy = (VF[c + NX + 1] + 2 * VF[c + NX] + VF[c + NX - 1] - VF[c - NX + 1] - 2 * VF[c - NX] - VF[c - NX - 1]) / 8;
      let m = Math.hypot(gx, gy), nX = 0, nY = 1; if (m > 1e-14) { nX = -gx / m; nY = -gy / m; }
      const d = TwoPhase.dOf(nX, nY, v); this.pnx[c] = nX; this.pny[c] = nY; this.pd[c] = d;
      // segment of the plane inside the cell (slab clipping of p0 + t*(-nY,nX))
      const p0x = nX * d, p0y = nY * d, tx = -nY, ty = nX; let t0 = -2, t1 = 2;
      if (Math.abs(tx) > 1e-14) { let a = (-0.5 - p0x) / tx, b = (0.5 - p0x) / tx; if (a > b) { const s = a; a = b; b = s; } t0 = Math.max(t0, a); t1 = Math.min(t1, b); }
      if (Math.abs(ty) > 1e-14) { let a = (-0.5 - p0y) / ty, b = (0.5 - p0y) / ty; if (a > b) { const s = a; a = b; b = s; } t0 = Math.max(t0, a); t1 = Math.min(t1, b); }
      if (t1 > t0) {
        const ccx = I + 0.5, ccy = J + 0.5;
        this.sx0[c] = ccx + p0x + t0 * tx; this.sy0[c] = ccy + p0y + t0 * ty; this.sx1[c] = ccx + p0x + t1 * tx; this.sy1[c] = ccy + p0y + t1 * ty; this.slen[c] = t1 - t0;
      }
    }
    this.ghostPLIC();
    // half-cell liquid fractions, for the staggered densities
    for (let J = -1; J <= ny; J++) for (let I = -1; I <= nx; I++) {
      const c = this.c(I, J), v = VF[c];
      if (v <= EPS_VF || v >= 1 - EPS_VF) { const f = v > 0.5 ? 1 : 0; this.hl[c] = this.hr[c] = this.hb[c] = this.ht[c] = f; continue; }
      if (I < 0 || I >= nx || J < 0 || J >= ny) { this.hl[c] = this.hr[c] = this.hb[c] = this.ht[c] = v; continue; }
      this.hl[c] = 2 * this.liqRect(c, -0.5, 0, -0.5, 0.5); this.hr[c] = 2 * this.liqRect(c, 0, 0.5, -0.5, 0.5);
      this.hb[c] = 2 * this.liqRect(c, -0.5, 0.5, -0.5, 0); this.ht[c] = 2 * this.liqRect(c, -0.5, 0.5, 0, 0.5);
    }
    this.curvature();
  }

  curvature() {
    const { nx, ny, NX, slen } = this, R = 2.5;
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) {
      const c = this.c(I, J); this.kap[c] = 0; if (slen[c] <= 0) continue;
      const nX = this.pnx[c], nY = this.pny[c], tX = -nY, tY = nX;
      const mx = 0.5 * (this.sx0[c] + this.sx1[c]), my = 0.5 * (this.sy0[c] + this.sy1[c]);
      let m00 = 0, m01 = 0, m02 = 0, m11 = 0, m12 = 0, m22 = 0, b0 = 0, b1 = 0, b2 = 0, cnt = 0;
      for (let dj = -2; dj <= 2; dj++) for (let di = -2; di <= 2; di++) {
        const q = c + di + dj * NX; if (slen[q] <= 0) continue;
        if (this.pnx[q] * nX + this.pny[q] * nY < 0.25) continue;
        const qmx = 0.5 * (this.sx0[q] + this.sx1[q]) - mx, qmy = 0.5 * (this.sy0[q] + this.sy1[q]) - my;
        const dist = Math.hypot(qmx, qmy) / R; if (dist >= 1) continue;
        const w = (1 + 4 * dist) * Math.pow(1 - dist, 4);
        let ta = (this.sx0[q] - mx) * tX + (this.sy0[q] - my) * tY, ea = (this.sx0[q] - mx) * nX + (this.sy0[q] - my) * nY;
        let tb = (this.sx1[q] - mx) * tX + (this.sy1[q] - my) * tY, eb = (this.sx1[q] - mx) * nX + (this.sy1[q] - my) * nY;
        if (tb < ta) { let s = ta; ta = tb; tb = s; s = ea; ea = eb; eb = s; }
        const L = tb - ta; if (L < 1e-9) continue;
        // integral equation: int_ta^tb (c0 + c1 t + c2 t^2) dt = int_ta^tb eta dt
        const r0 = L, r1 = 0.5 * (tb * tb - ta * ta), r2 = (tb * tb * tb - ta * ta * ta) / 3, rh = 0.5 * L * (ea + eb);
        m00 += w * r0 * r0; m01 += w * r0 * r1; m02 += w * r0 * r2; m11 += w * r1 * r1; m12 += w * r1 * r2; m22 += w * r2 * r2;
        b0 += w * r0 * rh; b1 += w * r1 * rh; b2 += w * r2 * rh; cnt++;
      }
      if (cnt < 3) continue;
      const det = m00 * (m11 * m22 - m12 * m12) - m01 * (m01 * m22 - m12 * m02) + m02 * (m01 * m12 - m11 * m02);
      if (!(Math.abs(det) > 1e-14 * (m00 * m11 * m22 + 1e-300))) continue;
      const c1 = (m00 * (b1 * m22 - m12 * b2) - b0 * (m01 * m22 - m12 * m02) + m02 * (m01 * b2 - b1 * m02)) / det;
      const c2 = (m00 * (m11 * b2 - b1 * m12) - m01 * (m01 * b2 - b1 * m02) + b0 * (m01 * m12 - m11 * m02)) / det;
      let k = -2 * c2 / Math.pow(1 + c1 * c1, 1.5);
      if (k > 1) k = 1; else if (k < -1) k = -1;
      this.kap[c] = k / this.h;
    }
  }

  // ---------- VOF transport ----------
  velAt(x, y, out) {   // x,y in cell units; velocity in cells/s
    const { nx, ny, NX, G } = this, ih = 1 / this.h;
    let fx = x, fy = y - 0.5; if (fy < 0) fy = 0; if (fy > ny - 1) fy = ny - 1; if (fx < 0) fx = 0; if (fx > nx) fx = nx;
    let i0 = Math.min(Math.floor(fx), nx - 1), j0 = Math.min(Math.floor(fy), ny - 2); if (j0 < 0) j0 = 0; const ax = fx - i0, ay = fy - j0;
    let c = (j0 + G) * NX + i0 + G;
    out[0] = ih * ((1 - ax) * (1 - ay) * this.U[c] + ax * (1 - ay) * this.U[c + 1] + (1 - ax) * ay * this.U[c + NX] + ax * ay * this.U[c + 1 + NX]);
    fx = x - 0.5; fy = y; if (fx < 0) fx = 0; if (fx > nx - 1) fx = nx - 1; if (fy < 0) fy = 0; if (fy > ny) fy = ny;
    i0 = Math.min(Math.floor(fx), nx - 2); if (i0 < 0) i0 = 0; j0 = Math.min(Math.floor(fy), ny - 1); const bx = fx - i0, by = fy - j0;
    c = (j0 + G) * NX + i0 + G;
    out[1] = ih * ((1 - bx) * (1 - by) * this.V[c] + bx * (1 - by) * this.V[c + 1] + (1 - bx) * by * this.V[c + NX] + bx * by * this.V[c + 1 + NX]);
  }
  trace(x, y, dt, o) {
    const v = this._v || (this._v = new Float64Array(2));
    this.velAt(x, y, v); const xh = x - 0.5 * dt * v[0], yh = y - 0.5 * dt * v[1];
    this.velAt(xh, yh, v); let X = x - dt * v[0], Y = y - dt * v[1];
    o[0] = Math.min(Math.max(X, 0), this.nx); o[1] = Math.min(Math.max(Y, 0), this.ny);
  }
  // liquid area of a (geometric) triangle
  triLiquid(ax, ay, bx, by, cx, cy) {
    const px = this.px, py = this.py, qx = this.qx, qy = this.qy, { nx, ny } = this;
    const i0 = Math.max(0, Math.floor(Math.min(ax, bx, cx))), i1 = Math.min(nx - 1, Math.ceil(Math.max(ax, bx, cx)) - 1);
    const j0 = Math.max(0, Math.floor(Math.min(ay, by, cy))), j1 = Math.min(ny - 1, Math.ceil(Math.max(ay, by, cy)) - 1);
    let L = 0, LD = 0;
    for (let J = j0; J <= j1; J++) for (let I = i0; I <= i1; I++) {
      const c = this.c(I, J), v = this.VF[c]; if (v <= EPS_VF) continue;
      px[0] = ax; py[0] = ay; px[1] = bx; py[1] = by; px[2] = cx; py[2] = cy;
      let n = TwoPhase.clip(px, py, 3, -1, 0, -I, qx, qy); if (n < 3) continue;
      n = TwoPhase.clip(qx, qy, n, 1, 0, I + 1, px, py); if (n < 3) continue;
      n = TwoPhase.clip(px, py, n, 0, -1, -J, qx, qy); if (n < 3) continue;
      n = TwoPhase.clip(qx, qy, n, 0, 1, J + 1, px, py); if (n < 3) continue;
      let a;
      if (v >= 1 - EPS_VF) a = Math.abs(TwoPhase.area(px, py, n));
      else { const nX = this.pnx[c], nY = this.pny[c], k = this.pd[c] + nX * (I + 0.5) + nY * (J + 0.5);
        n = TwoPhase.clip(px, py, n, nX, nY, k, qx, qy); if (n < 3) continue; a = Math.abs(TwoPhase.area(qx, qy, n)); }
      L += a; LD += a * this.D[c];
    }
    this._LD = LD;
    return L;
  }
  // signed liquid flux through the face whose nodes are (x1,y1),(x2,y2); target = dt*u_f/h (cell units)
  faceFlux(x1, y1, x2, y2, ex, ey, dt, target) {
    const A = this._a || (this._a = new Float64Array(2)), B = this._b || (this._b = new Float64Array(2)), n1 = this.nx + 1;
    const ka = y1 * n1 + x1, kb = y2 * n1 + x2; A[0] = this.TX[ka]; A[1] = this.TY[ka]; B[0] = this.TX[kb]; B[1] = this.TY[kb];
    const P = this._P || (this._P = { x: new Float64Array(5), y: new Float64Array(5) });
    const X = P.x, Y = P.y;
    X[0] = x1; Y[0] = y1; X[1] = x2; Y[1] = y2; X[2] = B[0]; Y[2] = B[1]; X[4] = A[0]; Y[4] = A[1];
    const mx = 0.5 * (A[0] + B[0]), my = 0.5 * (A[1] + B[1]);
    X[3] = mx; Y[3] = my; const a0 = TwoPhase.area(X, Y, 5);
    X[3] = mx + ex; Y[3] = my + ey; const k = TwoPhase.area(X, Y, 5) - a0;
    const s = this.nocorr ? 0 : Math.abs(k) > 1e-12 ? (target - a0) / k : 0;
    this._T = this.nocorr ? a0 : target;
    X[3] = mx + s * ex; Y[3] = my + s * ey;
    const acc = this._facc || (this._facc = new Float64Array(3)); acc[0] = acc[1] = acc[2] = 0;
    this.accPoly(X, Y, 5, 1, acc, true);
    const L = acc[1], LD = acc[2];
    this._FD = LD;
    return L;
  }
  pureAround(I0, I1, J0, J1) {   // returns 0 or 1 if every cell in the box is that pure value, else -1
    const { nx, ny } = this; let val = -1;
    for (let J = Math.max(0, J0); J <= Math.min(ny - 1, J1); J++) for (let I = Math.max(0, I0); I <= Math.min(nx - 1, I1); I++) {
      const v = this.VF[this.c(I, J)], p = v <= EPS_VF ? 0 : v >= 1 - EPS_VF ? 1 : 2;
      if (p === 2) return -1; if (val < 0) val = p; else if (val !== p) return -1;
    }
    return val;
  }
  advectVOF(dt) { if (this.remap === 'cell') return this.advectCell(dt); if (this.remap === 'remap') return this.advectRemap(dt); return this.advectFlux(dt); }
  advectFlux(dt) {
    const { nx, ny, h, NX, cls, near, VF, TX, TY } = this, ih = 1 / h, n1 = nx + 1;
    this.bandMask(false);
    const o = this._o || (this._o = new Float64Array(2));
    for (let J = 0; J <= ny; J++) for (let I = 0; I <= nx; I++) {
      let need = false; for (let dj = -1; dj <= 0 && !need; dj++) for (let di = -1; di <= 0; di++) { const II = I + di, JJ = J + dj; if (II >= 0 && II < nx && JJ >= 0 && JJ < ny && near[this.c(II, JJ)]) { need = true; break } }
      const k = J * n1 + I; if (!need) { TX[k] = I; TY[k] = J; continue }
      this.trace(I, J, dt, o); TX[k] = o[0]; TY[k] = o[1];
    }

    for (let J = 0; J < ny; J++) for (let I = 1; I < nx; I++) {
      const c = this.c(I, J), u = this.U[c], T = dt * u * ih; this.FTx[c] = T;
      if (T === 0) { this.FLx[c] = 0; this.FDx[c] = 0; continue; }
      const p = near[c] || near[c - 1] ? -1 : cls[c];
      if (p >= 0) { this.FLx[c] = p * T; this.FDx[c] = p ? T * (T > 0 ? this.dyeFace(c - 1, c, c - 2) : this.dyeFace(c, c - 1, c + 1)) : 0; } else { this.FLx[c] = this.faceFlux(I, J, I, J + 1, 1, 0, dt, T); this.FTx[c] = this._T; this.FDx[c] = this._FD; }
    }
    for (let J = 1; J < ny; J++) for (let I = 0; I < nx; I++) {
      const c = this.c(I, J), v = this.V[c], T = dt * v * ih; this.FTy[c] = T;
      if (T === 0) { this.FLy[c] = 0; this.FDy[c] = 0; continue; }
      const p = near[c] || near[c - NX] ? -1 : cls[c];
      if (p >= 0) { this.FLy[c] = p * T; this.FDy[c] = p ? T * (T > 0 ? this.dyeFace(c - NX, c, c - 2 * NX) : this.dyeFace(c, c - NX, c + NX)) : 0; } else { this.FLy[c] = this.faceFlux(I + 1, J, I, J, 0, 1, dt, T); this.FTy[c] = this._T; this.FDy[c] = this._FD; }
    }
    let clip = 0;
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) {
      const c = this.c(I, J);
      const L = this.VF[c] + (I > 0 ? this.FLx[c] : 0) - (I < nx - 1 ? this.FLx[c + 1] : 0) + (J > 0 ? this.FLy[c] : 0) - (J < ny - 1 ? this.FLy[c + NX] : 0);
      let T = 1 + (I > 0 ? this.FTx[c] : 0) - (I < nx - 1 ? this.FTx[c + 1] : 0) + (J > 0 ? this.FTy[c] : 0) - (J < ny - 1 ? this.FTy[c + NX] : 0);
      if (this.srcOn) T += this.src[c] * dt;
      const M = this.VF[c] * this.D[c] + (I > 0 ? this.FDx[c] : 0) - (I < nx - 1 ? this.FDx[c + 1] : 0) + (J > 0 ? this.FDy[c] : 0) - (J < ny - 1 ? this.FDy[c + NX] : 0);
      let v = L / T;
      if (v < EPS_VF) { clip += v; v = 0; } else if (v > 1 - EPS_VF) { clip += v - 1; v = 1; }
      this.VF[c] = v; this.D[c] = L > 1e-12 ? Math.min(1, Math.max(0, M / L)) : 0;
    }
    this.stats.clipped += clip;
  }


  // Full semi-Lagrangian remap: each cell's corners are traced back over dt, the pre-image quad is
  // split into two signed triangles and cut against the old cells and their planes. No volume
  // correction: VF = L/(L+G) of the pre-image. The liquid dye rides on the liquid volume.
  accTri(ax, ay, bx, by, cx, cy, sgn, acc) {
    const px = this.px, py = this.py, qx = this.qx, qy = this.qy, { nx, ny } = this;
    const i0 = Math.max(0, Math.floor(Math.min(ax, bx, cx))), i1 = Math.min(nx - 1, Math.ceil(Math.max(ax, bx, cx)) - 1);
    const j0 = Math.max(0, Math.floor(Math.min(ay, by, cy))), j1 = Math.min(ny - 1, Math.ceil(Math.max(ay, by, cy)) - 1);
    for (let J = j0; J <= j1; J++) for (let I = i0; I <= i1; I++) {
      const c = this.c(I, J), v = this.VF[c];
      px[0] = ax; py[0] = ay; px[1] = bx; py[1] = by; px[2] = cx; py[2] = cy;
      let n = TwoPhase.clip(px, py, 3, -1, 0, -I, qx, qy); if (n < 3) continue;
      n = TwoPhase.clip(qx, qy, n, 1, 0, I + 1, px, py); if (n < 3) continue;
      n = TwoPhase.clip(px, py, n, 0, -1, -J, qx, qy); if (n < 3) continue;
      n = TwoPhase.clip(qx, qy, n, 0, 1, J + 1, px, py); if (n < 3) continue;
      const A = Math.abs(TwoPhase.area(px, py, n)); acc[0] += sgn * A;
      if (v <= EPS_VF) continue;
      let L = A;
      if (v < 1 - EPS_VF) { const nX = this.pnx[c], nY = this.pny[c], k = this.pd[c] + nX * (I + 0.5) + nY * (J + 0.5);
        const m = TwoPhase.clip(px, py, n, nX, nY, k, qx, qy); L = m < 3 ? 0 : Math.abs(TwoPhase.area(qx, qy, m)); }
      acc[1] += sgn * L; acc[2] += sgn * L * this.D[c];
    }
  }

  // Split a polygon by the grid lines it crosses and add each cell piece's total, liquid and dye area
  // (signed by sgn) into acc. Pieces are produced by successive vertical then horizontal splits.
  accPoly(X, Y, n, sgn, acc, signed = false) {
    const { nx, ny } = this;
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (let k = 0; k < n; k++) { if (X[k] < x0) x0 = X[k]; if (X[k] > x1) x1 = X[k]; if (Y[k] < y0) y0 = Y[k]; if (Y[k] > y1) y1 = Y[k]; }
    const i0 = Math.max(0, Math.floor(x0)), i1 = Math.min(nx - 1, Math.ceil(x1) - 1), j0 = Math.max(0, Math.floor(y0)), j1 = Math.min(ny - 1, Math.ceil(y1) - 1);
    let B = this._B; if (!B) { B = this._B = []; for (let k = 0; k < 8; k++) B.push(new Float64Array(24)); }
    // ping-pong buffers: remaining polygon (r), column piece (c), remaining in column (e), cell piece (p)
    let rx = B[0], ry = B[1], tx = B[2], ty = B[3]; const cx = B[4], cy = B[5], px = B[6], py = B[7];
    const ex0 = this._E || (this._E = [new Float64Array(24), new Float64Array(24), new Float64Array(24), new Float64Array(24)]);
    let m = n; for (let k = 0; k < n; k++) { rx[k] = X[k]; ry[k] = Y[k]; }
    for (let I = i0; I <= i1 && m >= 3; I++) {
      let mc;
      if (I < i1) { mc = TwoPhase.clip(rx, ry, m, 1, 0, I + 1, cx, cy); m = TwoPhase.clip(rx, ry, m, -1, 0, -(I + 1), tx, ty); let t = rx; rx = tx; tx = t; t = ry; ry = ty; ty = t; }
      else { mc = m; for (let k = 0; k < m; k++) { cx[k] = rx[k]; cy[k] = ry[k]; } m = 0; }
      if (mc < 3) continue;
      let ex = ex0[0], ey = ex0[1], fx = ex0[2], fy = ex0[3], me = mc;
      for (let k = 0; k < mc; k++) { ex[k] = cx[k]; ey[k] = cy[k]; }
      for (let J = j0; J <= j1 && me >= 3; J++) {
        let mp;
        if (J < j1) { mp = TwoPhase.clip(ex, ey, me, 0, 1, J + 1, px, py); me = TwoPhase.clip(ex, ey, me, 0, -1, -(J + 1), fx, fy); let t = ex; ex = fx; fx = t; t = ey; ey = fy; fy = t; }
        else { mp = me; for (let k = 0; k < me; k++) { px[k] = ex[k]; py[k] = ey[k]; } me = 0; }
        if (mp < 3) continue;
        const A = signed ? TwoPhase.area(px, py, mp) : Math.abs(TwoPhase.area(px, py, mp)); acc[0] += sgn * A;
        const c = this.c(I, J), v = this.VF[c]; if (v <= EPS_VF) continue;
        let L = A;
        if (v < 1 - EPS_VF) { const nX = this.pnx[c], nY = this.pny[c], k = this.pd[c] + nX * (I + 0.5) + nY * (J + 0.5), qx = this.qx, qy = this.qy;
          const q = TwoPhase.clip(px, py, mp, nX, nY, k, qx, qy); L = q < 3 ? 0 : (signed ? TwoPhase.area(qx, qy, q) : Math.abs(TwoPhase.area(qx, qy, q))); }
        acc[1] += sgn * L; acc[2] += sgn * L * this.D[c];
      }
    }
  }
  // band mask: mixed cells, cells whose phase (or dye, inside the liquid) differs from a neighbour, dilated by two cells
  bandMask(withDye) {
    const { nx, ny, NX, cls, near, VF, D } = this, tmp = this._bm || (this._bm = new Uint8Array(this.N));
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) { const c = this.c(I, J), v = VF[c]; cls[c] = v <= EPS_VF ? 0 : v >= 1 - EPS_VF ? 1 : 2; }
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) { const c = this.c(I, J), k = cls[c]; let f = k === 2;
      if (!f && I < nx - 1 && (cls[c + 1] !== k || (withDye && k === 1 && Math.abs(D[c + 1] - D[c]) > 1e-3))) f = true;
      if (!f && J < ny - 1 && (cls[c + NX] !== k || (withDye && k === 1 && Math.abs(D[c + NX] - D[c]) > 1e-3))) f = true;
      near[c] = f ? 1 : 0; }
    // the pairwise test marks only the lower/left cell of a differing pair: dilate by 1 toward +x/+y, then by 2 everywhere
    for (let J = ny - 1; J >= 0; J--) for (let I = nx - 1; I >= 0; I--) { const c = this.c(I, J); if (near[c]) { if (I < nx - 1) near[c + 1] |= 2; if (J < ny - 1) near[c + NX] |= 2; } }
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) { const c = this.c(I, J); let f = 0; for (let d = -2; d <= 2; d++) { const II = I + d; if (II >= 0 && II < nx && near[c + d]) { f = 1; break; } } tmp[c] = f; }
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) { const c = this.c(I, J); let f = 0; for (let d = -2; d <= 2; d++) { const JJ = J + d; if (JJ >= 0 && JJ < ny && tmp[c + d * NX]) { f = 1; break; } } near[c] = f; }
  }

  // Conservative remap: each band cell's pre-image is its traced quad plus one signed correction
  // triangle per edge. Each face's correction vertex is shared by the two cells on either side and is
  // placed so the face's flux polygon has area dt*u_f, so the pre-images tile exactly as the fluxes do.
  corrVertex(x1, y1, x2, y2, ex, ey, target, outX, outY, c) {
    const n1 = this.nx + 1, ka = y1 * n1 + x1, kb = y2 * n1 + x2, X = this._cx || (this._cx = new Float64Array(5)), Y = this._cy || (this._cy = new Float64Array(5));
    X[0] = x1; Y[0] = y1; X[1] = x2; Y[1] = y2; X[2] = this.TX[kb]; Y[2] = this.TY[kb]; X[4] = this.TX[ka]; Y[4] = this.TY[ka];
    const mx = 0.5 * (X[2] + X[4]), my = 0.5 * (Y[2] + Y[4]);
    X[3] = mx; Y[3] = my; const a0 = TwoPhase.area(X, Y, 5);
    X[3] = mx + ex; Y[3] = my + ey; const k = TwoPhase.area(X, Y, 5) - a0;
    const s = Math.abs(k) > 1e-12 ? (target - a0) / k : 0;
    outX[c] = mx + s * ex; outY[c] = my + s * ey;
  }
  advectRemap(dt) {
    const { nx, ny, NX, h, near, cls, VF, D, D2, TX, TY } = this, ih = 1 / h, n1 = nx + 1;
    this.bandMask(false);
    const o = this._o || (this._o = new Float64Array(2));
    for (let J = 0; J <= ny; J++) for (let I = 0; I <= nx; I++) {
      let need = false; for (let dj = -1; dj <= 0 && !need; dj++) for (let di = -1; di <= 0; di++) { const II = I + di, JJ = J + dj; if (II >= 0 && II < nx && JJ >= 0 && JJ < ny && near[this.c(II, JJ)]) { need = true; break } }
      const k = J * n1 + I; if (!need) { TX[k] = I; TY[k] = J; continue }
      this.trace(I, J, dt, o); TX[k] = o[0]; TY[k] = o[1];
    }
    // correction vertices on the faces of band cells (wall faces included: their target is zero)
    for (let J = 0; J < ny; J++) for (let I = 0; I <= nx; I++) { const c = this.c(I, J);
      if (!((I < nx && near[c]) || (I > 0 && near[c - 1]))) continue;
      this.corrVertex(I, J, I, J + 1, 1, 0, dt * this.U[c] * ih, this.CXx, this.CYx, c); }
    for (let J = 0; J <= ny; J++) for (let I = 0; I < nx; I++) { const c = this.c(I, J);
      if (!((J < ny && near[c]) || (J > 0 && near[c - NX]))) continue;
      this.corrVertex(I + 1, J, I, J, 0, 1, dt * this.V[c] * ih, this.CXy, this.CYy, c); }
    const acc = this._acc || (this._acc = new Float64Array(3));
    const VFn = this._VFn || (this._VFn = new Float64Array(this.N)); VFn.set(VF); D2.set(D);
    const QX = this._QX || (this._QX = new Float64Array(4)), QY = this._QY || (this._QY = new Float64Array(4));
    const tri = (ax, ay, bx, by, cx, cy) => { const sa = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay); if (Math.abs(sa) < 1e-14) return;
      QX[0] = ax; QY[0] = ay; QX[1] = bx; QY[1] = by; QX[2] = cx; QY[2] = cy; this.accPoly(QX, QY, 3, sa > 0 ? 1 : -1, acc); };
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) {
      const c = this.c(I, J); if (!near[c]) continue;
      const k00 = J * n1 + I, k10 = k00 + 1, k11 = k00 + n1 + 1, k01 = k00 + n1;
      const ax = TX[k00], ay = TY[k00], bx = TX[k10], by = TY[k10], cx = TX[k11], cy = TY[k11], dx = TX[k01], dy = TY[k01];
      acc[0] = acc[1] = acc[2] = 0;
      const OX = this._OX || (this._OX = new Float64Array(8)), OY = this._OY || (this._OY = new Float64Array(8));
      OX[0] = ax; OY[0] = ay; OX[1] = this.CXy[c]; OY[1] = this.CYy[c]; OX[2] = bx; OY[2] = by; OX[3] = this.CXx[c + 1]; OY[3] = this.CYx[c + 1];
      OX[4] = cx; OY[4] = cy; OX[5] = this.CXy[c + NX]; OY[5] = this.CYy[c + NX]; OX[6] = dx; OY[6] = dy; OX[7] = this.CXx[c]; OY[7] = this.CYx[c];
      this.accPoly(OX, OY, 8, 1, acc, true);
      let v = acc[0] > 1e-12 ? acc[1] / acc[0] : VF[c];
      if (v < EPS_VF) { this.stats.clipped += v; v = 0; } else if (v > 1 - EPS_VF) { this.stats.clipped += v - 1; v = 1; }
      VFn[c] = v; if (acc[1] > 1e-12) D2[c] = Math.min(1, Math.max(0, acc[2] / acc[1]));
    }
    // dye outside the band: conservative fluxes, second-order upwind (van Leer) between pure-liquid cells
    for (let J = 0; J < ny; J++) for (let I = 1; I < nx; I++) { const c = this.c(I, J), T = dt * this.U[c] * ih;
      this.FDx[c] = (T === 0 || cls[c] !== 1 || cls[c - 1] !== 1) ? 0 : T * (T > 0 ? this.dyeFace(c - 1, c, c - 2) : this.dyeFace(c, c - 1, c + 1)); this.FTx[c] = T; }
    for (let J = 1; J < ny; J++) for (let I = 0; I < nx; I++) { const c = this.c(I, J), T = dt * this.V[c] * ih;
      this.FDy[c] = (T === 0 || cls[c] !== 1 || cls[c - NX] !== 1) ? 0 : T * (T > 0 ? this.dyeFace(c - NX, c, c - 2 * NX) : this.dyeFace(c, c - NX, c + NX)); this.FTy[c] = T; }
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) { const c = this.c(I, J); if (near[c] || cls[c] !== 1) continue;
      const M = D[c] + (I > 0 ? this.FDx[c] : 0) - (I < nx - 1 ? this.FDx[c + 1] : 0) + (J > 0 ? this.FDy[c] : 0) - (J < ny - 1 ? this.FDy[c + NX] : 0);
      const T = 1 + (I > 0 ? this.FTx[c] : 0) - (I < nx - 1 ? this.FTx[c + 1] : 0) + (J > 0 ? this.FTy[c] : 0) - (J < ny - 1 ? this.FTy[c + NX] : 0);
      D2[c] = Math.min(1, Math.max(0, M / T)); }
    VF.set(VFn); D.set(D2);
  }
  advectCell(dt) {
    const { nx, ny, NX, near, VF, D, D2, TX, TY } = this, n1 = nx + 1;
    this.bandMask(true);
    const o = this._o || (this._o = new Float64Array(2));
    for (let J = 0; J <= ny; J++) for (let I = 0; I <= nx; I++) {
      // only nodes of cells that will be remapped
      let need = false; for (let dj = -1; dj <= 0 && !need; dj++) for (let di = -1; di <= 0; di++) { const II = I + di, JJ = J + dj; if (II >= 0 && II < nx && JJ >= 0 && JJ < ny && near[this.c(II, JJ)]) { need = true; break } }
      const k = J * n1 + I; if (!need) { TX[k] = I; TY[k] = J; continue }
      this.trace(I, J, dt, o); TX[k] = o[0]; TY[k] = o[1];
    }
    const acc = this._acc || (this._acc = new Float64Array(3)); let lost = 0;
    D2.set(D); const VFn = this._VFn || (this._VFn = new Float64Array(this.N)); VFn.set(VF);
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) {
      const c = this.c(I, J); if (!near[c]) continue;
      const k00 = J * n1 + I, k10 = k00 + 1, k11 = k00 + n1 + 1, k01 = k00 + n1;
      acc[0] = acc[1] = acc[2] = 0;
      const ax = TX[k00], ay = TY[k00], bx = TX[k10], by = TY[k10], cx = TX[k11], cy = TY[k11], dx = TX[k01], dy = TY[k01];
      const s1 = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay), s2 = (cx - ax) * (dy - ay) - (dx - ax) * (cy - ay);
      const s3 = (cx - bx) * (dy - by) - (dx - bx) * (cy - by), s4 = (dx - bx) * (ay - by) - (ax - bx) * (dy - by);
      const P = this._Q || (this._Q = [new Float64Array(4), new Float64Array(4)]), QX = P[0], QY = P[1];
      if (s1 > 0 && s2 > 0 && s3 > 0 && s4 > 0) { QX[0] = ax; QY[0] = ay; QX[1] = bx; QY[1] = by; QX[2] = cx; QY[2] = cy; QX[3] = dx; QY[3] = dy; this.accPoly(QX, QY, 4, 1, acc); }
      else {
        if (s1 !== 0) { QX[0] = ax; QY[0] = ay; QX[1] = bx; QY[1] = by; QX[2] = cx; QY[2] = cy; this.accPoly(QX, QY, 3, s1 > 0 ? 1 : -1, acc); }
        if (s2 !== 0) { QX[0] = ax; QY[0] = ay; QX[1] = cx; QY[1] = cy; QX[2] = dx; QY[2] = dy; this.accPoly(QX, QY, 3, s2 > 0 ? 1 : -1, acc); }
      }
      let v = acc[0] > 1e-12 ? acc[1] / acc[0] : VF[c];
      if (v < EPS_VF) v = 0; else if (v > 1 - EPS_VF) v = 1;
      VFn[c] = v; D2[c] = acc[1] > 1e-12 ? Math.min(1, Math.max(0, acc[2] / acc[1])) : D[c];
    }
    VF.set(VFn); D.set(D2);
  }

  // dye value on a pure-liquid face: second-order upwind, van Leer limited (bounded), first order next to anything else
  dyeFace(cu, cd, cuu) {
    const D = this.D, du = D[cu], dd = D[cd], g = dd - du;
    if (cls_ok(this, cuu) && Math.abs(g) > 1e-12) { const r = (du - D[cuu]) / g, psi = (r + Math.abs(r)) / (1 + Math.abs(r)); return du + 0.5 * psi * g; }
    return du;
  }
  // ---------- properties ----------
  rhoOf(f) { return this.rhoG + (this.rhoL - this.rhoG) * f; }
  muOf(f) { return this.muG * this.muL / (this.muL * (1 - f) + this.muG * f); }
  oldDensities() {
    const { nx, ny, NX } = this;
    for (let J = 0; J < ny; J++) for (let I = 0; I <= nx; I++) { const c = this.c(I, J); this.rUo[c] = this.rhoOf(0.5 * (this.hr[c - 1] + this.hl[c])); }
    for (let J = 0; J <= ny; J++) for (let I = 0; I < nx; I++) { const c = this.c(I, J); this.rVo[c] = this.rhoOf(0.5 * (this.ht[c - NX] + this.hb[c])); }
  }
  viscosity() {
    const { nx, ny, NX, VF } = this;
    for (let J = -1; J <= ny; J++) for (let I = -1; I <= nx; I++) { const c = this.c(I, J); this.mu[c] = this.muOf(VF[c]); }
  }

  // ---------- momentum: NGA2 tpns prepare_advection_upwind + get_dmomdt, 2D, explicit viscosity ----------
  momentum(dt) {
    const { nx, ny, NX, h } = this, ih = 1 / h, U = this.Um, V = this.Vm, rUo = this.rUo, rVo = this.rVo, VF = this.VF;
    const reps = 1e-3 * Math.min(this.rhoL, this.rhoG);
    // corner shear stress tau_xy at node (I,J), I=0..nx, J=0..ny
    for (let J = 0; J <= ny; J++) for (let I = 0; I <= nx; I++) {
      const c = this.c(I, J);
      if ((I === 0 || I === nx) && (J === 0 || J === ny)) { this.tau[c] = 0; continue; }
      const f = 0.25 * (VF[c] + VF[c - 1] + VF[c - NX] + VF[c - 1 - NX]), mu = this.muOf(f);
      let dudy, dvdx;
      if (J === 0) dudy = 2 * U[c] * ih; else if (J === ny) dudy = -2 * U[c - NX] * ih; else dudy = (U[c] - U[c - NX]) * ih;
      if (I === 0) dvdx = 2 * V[c] * ih; else if (I === nx) dvdx = -2 * V[c - 1] * ih; else dvdx = (V[c] - V[c - 1]) * ih;
      if (I === 0 || I === nx) dudy = 0; if (J === 0 || J === ny) dvdx = 0;
      this.tau[c] = mu * (dudy + dvdx);
    }
    // U control volumes. x-fluxes at cell centres (I=0..nx-1)
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) {
      const c = this.c(I, J), ul = U[c], ur = U[c + 1], uc = 0.5 * (ul + ur);
      let wl = 0.5, wr = 0.5; if (Math.abs(rUo[c + 1] - rUo[c]) > reps) { if (uc >= 0) { wl = 1; wr = 0; } else { wl = 0; wr = 1; } }
      const rh = wl * rUo[c] + wr * rUo[c + 1], uh = wl * ul + wr * ur;
      this.cmU[c] = rh * uc; this.cfU[c] = -rh * uh * uc + 2 * this.mu[c] * (ur - ul) * ih;
    }
    // U control volumes. y-fluxes at corners (I=1..nx-1, J=0..ny)
    for (let J = 0; J <= ny; J++) for (let I = 1; I < nx; I++) {
      const c = this.c(I, J);
      if (J === 0 || J === ny) { this.kmU[c] = 0; this.kfU[c] = this.tau[c]; continue; }
      const vt = 0.5 * (V[c - 1] + V[c]), ub = U[c - NX], ut = U[c], rb = rUo[c - NX], rt = rUo[c];
      let wb = 0.5, wt = 0.5; if (Math.abs(rt - rb) > reps) { if (vt >= 0) { wb = 1; wt = 0; } else { wb = 0; wt = 1; } }
      const rh = wb * rb + wt * rt, uh = wb * ub + wt * ut;
      this.kmU[c] = rh * vt; this.kfU[c] = -rh * uh * vt + this.tau[c];
    }
    // V control volumes. y-fluxes at cell centres
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) {
      const c = this.c(I, J), vb = V[c], vt = V[c + NX], vc = 0.5 * (vb + vt);
      let wb = 0.5, wt = 0.5; if (Math.abs(rVo[c + NX] - rVo[c]) > reps) { if (vc >= 0) { wb = 1; wt = 0; } else { wb = 0; wt = 1; } }
      const rh = wb * rVo[c] + wt * rVo[c + NX], vh = wb * vb + wt * vt;
      this.cmV[c] = rh * vc; this.cfV[c] = -rh * vh * vc + 2 * this.mu[c] * (vt - vb) * ih;
    }
    // V control volumes. x-fluxes at corners (I=0..nx, J=1..ny-1)
    for (let J = 1; J < ny; J++) for (let I = 0; I <= nx; I++) {
      const c = this.c(I, J);
      if (I === 0 || I === nx) { this.kmV[c] = 0; this.kfV[c] = this.tau[c]; continue; }
      const ut = 0.5 * (U[c - NX] + U[c]), vl = V[c - 1], vr = V[c], rl = rVo[c - 1], rr = rVo[c];
      let wl = 0.5, wr = 0.5; if (Math.abs(rr - rl) > reps) { if (ut >= 0) { wl = 1; wr = 0; } else { wl = 0; wr = 1; } }
      const rh = wl * rl + wr * rr, vh = wl * vl + wr * vr;
      this.kmV[c] = rh * ut; this.kfV[c] = -rh * vh * ut + this.tau[c];
    }
    const rmin = 0.5 * Math.min(this.rhoL, this.rhoG);
    for (let J = 0; J < ny; J++) for (let I = 1; I < nx; I++) {
      const c = this.c(I, J);
      let r = rUo[c] - dt * ih * (this.cmU[c] - this.cmU[c - 1] + this.kmU[c + NX] - this.kmU[c]);
      if (r < rmin) { r = rmin; this.stats.rhoclamp++; }
      this.rU[c] = r;
      const R = ih * (this.cfU[c] - this.cfU[c - 1] + this.kfU[c + NX] - this.kfU[c]) + r * this.gx;
      this.U[c] = (rUo[c] * this.Uo[c] + dt * R) / r;
    }
    for (let J = 1; J < ny; J++) for (let I = 0; I < nx; I++) {
      const c = this.c(I, J);
      let r = rVo[c] - dt * ih * (this.cmV[c] - this.cmV[c - NX] + this.kmV[c + 1] - this.kmV[c]);
      if (r < rmin) { r = rmin; this.stats.rhoclamp++; }
      this.rV[c] = r;
      const R = ih * (this.cfV[c] - this.cfV[c - NX] + this.kfV[c + 1] - this.kfV[c]) + r * this.gy;
      this.V[c] = (rVo[c] * this.Vo[c] + dt * R) / r;
    }
  }

  // ---------- projection with the surface-tension jump ----------
  project(dt, tol) {
    const { nx, ny, NX, h, VF, kap, slen, sigma } = this, ih = 1 / h;
    const Ad = this.Ad, Ae = this.Ae, An = this.An, b = this.b, pc = this.pc, Pjx = this.Pjx, Pjy = this.Pjy;
    // surface tension face jumps
    for (let J = 0; J < ny; J++) for (let I = 1; I < nx; I++) {
      const c = this.c(I, J), sl = slen[c - 1] + slen[c];
      const k = sl > 0 ? (slen[c - 1] * kap[c - 1] + slen[c] * kap[c]) / sl : 0;
      Pjx[c] = sigma * k * (VF[c] - VF[c - 1]) * ih;
    }
    for (let J = 1; J < ny; J++) for (let I = 0; I < nx; I++) {
      const c = this.c(I, J), sl = slen[c - NX] + slen[c];
      const k = sl > 0 ? (slen[c - NX] * kap[c - NX] + slen[c] * kap[c]) / sl : 0;
      Pjy[c] = sigma * k * (VF[c] - VF[c - NX]) * ih;
    }
    // operator and right-hand side
    let mean = 0;
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) {
      const c = this.c(I, J);
      const be = I < nx - 1 ? 1 / this.rU[c + 1] : 0, bw = I > 0 ? 1 / this.rU[c] : 0, bn = J < ny - 1 ? 1 / this.rV[c + NX] : 0, bs = J > 0 ? 1 / this.rV[c] : 0;
      Ad[c] = be + bw + bn + bs; Ae[c] = -be; An[c] = -bn;
      const div = (I < nx - 1 ? this.U[c + 1] : 0) - (I > 0 ? this.U[c] : 0) + (J < ny - 1 ? this.V[c + NX] : 0) - (J > 0 ? this.V[c] : 0);
      const pj = be * (I < nx - 1 ? Pjx[c + 1] : 0) - bw * (I > 0 ? Pjx[c] : 0) + bn * (J < ny - 1 ? Pjy[c + NX] : 0) - bs * (J > 0 ? Pjy[c] : 0);
      b[c] = -(h / dt) * (div - (this.srcOn ? this.src[c] * h : 0)) - h * pj; mean += b[c];
    }
    mean /= nx * ny;
    let bmax = 0;
    for (let J = 0; J < ny; J++) for (let I = 0; I < nx; I++) { const c = this.c(I, J); b[c] -= mean; bmax = Math.max(bmax, Math.abs(b[c])); }
    const c0 = this.c(0, 0); Ad[c0] *= 2;   // pin one cell; the right-hand side is consistent
    this.pcg(bmax * tol);
    const phi = this.phi;
    for (let J = 0; J < ny; J++) for (let I = 1; I < nx; I++) { const c = this.c(I, J); this.U[c] -= dt / this.rU[c] * ((phi[c] - phi[c - 1]) * ih - Pjx[c]); }
    for (let J = 1; J < ny; J++) for (let I = 0; I < nx; I++) { const c = this.c(I, J); this.V[c] -= dt / this.rV[c] * ((phi[c] - phi[c - NX]) * ih - Pjy[c]); }
  }
  pcg(tol) {
    const { nx, ny, NX, G, Ad, Ae, An, pc, b, r, z, s, q, w } = this, x = this.phi;
    const tau = 0.97, o0 = G * NX + G, o1 = (ny - 1 + G) * NX + G;
    for (let o = o0; o <= o1; o += NX) for (let c = o, e = o + nx; c < e; c++) {
      const pw = pc[c - 1], ps = pc[c - NX], aw = Ae[c - 1] * pw, as = An[c - NX] * ps;
      let d = Ad[c] - aw * aw - as * as - tau * (Ae[c - 1] * An[c - 1] * pw * pw + An[c - NX] * Ae[c - NX] * ps * ps);
      if (d < 0.25 * Ad[c]) d = Ad[c]; pc[c] = 1 / Math.sqrt(d);
    }
    const mul = (xx, yy) => { let t = 0; for (let o = o0; o <= o1; o += NX) for (let c = o, e = o + nx; c < e; c++) {
        const v = Ad[c] * xx[c] + Ae[c] * xx[c + 1] + Ae[c - 1] * xx[c - 1] + An[c] * xx[c + NX] + An[c - NX] * xx[c - NX]; yy[c] = v; t += v * xx[c]; } return t; };
    const prec = (rr, zz) => { let t = 0;
      for (let o = o0; o <= o1; o += NX) for (let c = o, e = o + nx; c < e; c++) w[c] = (rr[c] - Ae[c - 1] * pc[c - 1] * w[c - 1] - An[c - NX] * pc[c - NX] * w[c - NX]) * pc[c];
      for (let o = o1; o >= o0; o -= NX) for (let c = o + nx - 1; c >= o; c--) { const v = (w[c] - Ae[c] * pc[c] * zz[c + 1] - An[c] * pc[c] * zz[c + NX]) * pc[c]; zz[c] = v; t += v * rr[c]; }
      return t; };
    if (this.useMG) { if (!this.mg) this.mg = new MG(nx, ny); this.mg.setup(Ad, Ae, An, o0, NX); const mg = this.mg;
      this._prec = (rr, zz) => mg.apply(rr, zz, o0, NX); } else this._prec = prec;
    const P = this._prec;
    mul(x, q); let rmax = 0;
    for (let o = o0; o <= o1; o += NX) for (let c = o, e = o + nx; c < e; c++) { const v = b[c] - q[c]; r[c] = v; const a = v < 0 ? -v : v; if (a > rmax) rmax = a; }
    let it = 0;
    if (rmax > tol) {
      let sig = P(r, z); s.set(z);
      for (it = 1; it <= 400; it++) {
        const al = sig / mul(s, q); rmax = 0;
        for (let o = o0; o <= o1; o += NX) for (let c = o, e = o + nx; c < e; c++) { x[c] += al * s[c]; const v = r[c] - al * q[c]; r[c] = v; const a = v < 0 ? -v : v; if (a > rmax) rmax = a; }
        if (rmax < tol) break;
        const sn = P(r, z), be = sn / sig;
        for (let o = o0; o <= o1; o += NX) for (let c = o, e = o + nx; c < e; c++) s[c] = z[c] + be * s[c];
        sig = sn;
      }
    }
    this.stats.pcg = it;
  }

  // ---------- one time step ----------
  step(dt, tol = 1e-3) {
    this.Uo.set(this.U); this.Vo.set(this.V);
    this.oldDensities();
    this.advectVOF(dt);
    this.reconstruct();
    this.viscosity();
    for (let it = 0; it < 2; it++) {
      for (let k = 0; k < this.N; k++) { this.Um[k] = 0.5 * (this.U[k] + this.Uo[k]); this.Vm[k] = 0.5 * (this.V[k] + this.Vo[k]); }
      this.momentum(dt);
      this.project(dt, tol);
    }
  }
  // largest stable step
  maxDt(cfl = 0.7) {
    const { nx, ny, h } = this; let um = 1e-9;
    for (let J = 0; J < ny; J++) for (let I = 0; I <= nx; I++) um = Math.max(um, Math.abs(this.U[this.c(I, J)]));
    for (let J = 0; J <= ny; J++) for (let I = 0; I < nx; I++) um = Math.max(um, Math.abs(this.V[this.c(I, J)]));
    const dtc = cfl * h / um;
    const dts = this.sigma > 0 ? 0.9 * Math.sqrt((this.rhoL + this.rhoG) * h * h * h / (4 * Math.PI * this.sigma)) : 1;
    const dtv = 0.2 * h * h * Math.min(this.rhoL / this.muL, this.rhoG / this.muG);
    return Math.min(dtc, dts, dtv);
  }
  liquidVolume() { let s = 0; for (let J = 0; J < this.ny; J++) for (let I = 0; I < this.nx; I++) s += this.VF[this.c(I, J)]; return s; }
}
globalThis.TwoPhase = TwoPhase;


{
const cv=document.getElementById('c'),ctx=cv.getContext('2d'),kv=document.getElementById('k'),kctx=kv.getContext('2d'),dyeC=document.createElement('canvas'),dctx=dyeC.getContext('2d'),ov=document.getElementById('o'),octx=ov.getContext('2d'),hint=document.getElementById('hint'),slowEl=document.getElementById('slow');
const H=0.1,POOL=0.013;
let MG2=0,LP=null,dimg=null,sim=null,dpr=1,px=1,hold=null,running=true,last=0,debt=0,visc=1,sten=1,wasFull=false,slowAvg=4,simAcc=0,realAcc=0;
const grav={x:0,y:-9.81};
const props=()=>({rhoL:1000,rhoG:1.2,muL:1e-3*visc,muG:1.8e-5,sigma:0.072*sten,gx:grav.x,gy:grav.y});
function pool(depth){const s=sim;s.U.fill(0);s.V.fill(0);s.phi.fill(0);s.VF.fill(0);s.D.fill(0);
  for(let J=0;J<s.ny;J++)for(let I=0;I<s.nx;I++)s.VF[s.c(I,J)]=Math.min(1,Math.max(0,(depth-J*s.h)/s.h));s.reconstruct()}
function make(){
  dpr=Math.min(devicePixelRatio||1,2);const cw=ov.clientWidth,ch=ov.clientHeight;
  ov.width=kv.width=Math.round(cw*dpr);ov.height=kv.height=Math.round(ch*dpr);
  const m=cv.clientWidth-cw;MG2=Math.round(m/2*dpr);cv.width=ov.width+2*MG2;cv.height=ov.height+2*MG2;
  const ny=cw<600?36:48,nx=Math.max(16,Math.round(ny*cw/ch));
  sim=new TwoPhase(nx,ny,H,props());px=ov.height/ny;pool(POOL);dyeC.width=nx;dyeC.height=ny;dimg=dctx.createImageData(nx,ny);
  cv.style.setProperty('--blur',Math.max(0.8,0.3*ch/ny).toFixed(1)+'px');
}
function addDisc(cxm,cym,Rm,vx,vy){const s=sim,h=s.h,cx=cxm/h,cy=cym/h,R=Rm/h;
  for(let J=Math.max(0,Math.floor(cy-R-1));J<Math.min(s.ny,cy+R+1);J++)for(let I=Math.max(0,Math.floor(cx-R-1));I<Math.min(s.nx,cx+R+1);I++){
    let n=0;for(let a=0;a<8;a++)for(let b=0;b<8;b++){const x=I+(a+.5)/8-cx,y=J+(b+.5)/8-cy;if(x*x+y*y<=R*R)n++}
    if(n){const c=s.c(I,J),v0=s.VF[c],v=Math.min(1,v0+n/64);s.D[c]=(v0*s.D[c]+(v-v0))/v;s.VF[c]=v}}
  for(let J=0;J<s.ny;J++)for(let I=1;I<s.nx;I++){const x=I-cx,y=J+.5-cy;if(x*x+y*y<R*R)s.U[s.c(I,J)]=vx}
  for(let J=1;J<s.ny;J++)for(let I=0;I<s.nx;I++){const x=I+.5-cx,y=J-cy;if(x*x+y*y<R*R)s.V[s.c(I,J)]=vy}
  s.reconstruct()}
function draw(){
  const s=sim,Hc=ov.height;ctx.setTransform(1,0,0,1,0,0);ctx.fillStyle='#fff';ctx.fillRect(0,0,cv.width,cv.height);ctx.fillStyle='#161616';
  const P=new Path2D();
  const qx=new Float64Array(8),qy=new Float64Array(8),rx=new Float64Array(8),ry=new Float64Array(8);
  for(let J=0;J<s.ny;J++){let run=-1;
    for(let I=0;I<=s.nx;I++){const v=I<s.nx?s.VF[s.c(I,J)]:0,full=v>=1-1e-8;
      if(full){if(run<0)run=I;continue}
      if(run>=0){P.rect(run*px,Hc-(J+1)*px,(I-run)*px+0.5,px+0.5);run=-1}
      if(I<s.nx&&v>1e-8){const c=s.c(I,J);qx[0]=-.5;qy[0]=-.5;qx[1]=.5;qy[1]=-.5;qx[2]=.5;qy[2]=.5;qx[3]=-.5;qy[3]=.5;
        const n=TwoPhase.clip(qx,qy,4,s.pnx[c],s.pny[c],s.pd[c],rx,ry);if(n<3)continue;
        P.moveTo((I+.5+rx[0])*px,Hc-(J+.5+ry[0])*px);for(let k=1;k<n;k++)P.lineTo((I+.5+rx[k])*px,Hc-(J+.5+ry[k])*px);P.closePath()}}}
  // the liquid, and its mirror images across the four walls and corners
  const Wd=s.nx*px,Hd=s.ny*px;
  for(const sx of [-1,0,1])for(const sy of [-1,0,1]){ctx.setTransform(sx?-1:1,0,0,sy?-1:1,MG2+(sx>0?2*Wd:0),MG2+(sy>0?2*Hd:0));ctx.fill(P)}
  ctx.setTransform(1,0,0,1,0,0);
  // dye: one pixel per cell, liquid colour from ink (pool) to carnelian (new drops), smoothed when scaled
  const d=dimg.data;
  for(let J=0;J<s.ny;J++)for(let I=0;I<s.nx;I++){const c=s.c(I,J);let k=c;
    if(s.VF[c]<0.5){let best=s.VF[c];for(let dj=-1;dj<=1;dj++)for(let di=-1;di<=1;di++){const q=c+di+dj*s.NX;if(s.VF[q]>best){best=s.VF[q];k=q}}}
    const t=s.D[k],o=4*((s.ny-1-J)*s.nx+I);d[o]=22+178*t;d[o+1]=22-6*t;d[o+2]=22+24*t;d[o+3]=255}
  dctx.putImageData(dimg,0,0);kctx.imageSmoothingEnabled=true;kctx.drawImage(dyeC,0,0,kv.width,kv.height);
  octx.clearRect(0,0,ov.width,ov.height);
  if(hold&&hold.gas){const x=hold.x/s.h*px,y=Hc-hold.y/s.h*px;octx.fillStyle='#ededed';octx.beginPath();octx.arc(x,y,radius()/s.h*px,0,7);octx.fill()}
  else if(hold){const R=radius(),x=hold.x/s.h*px,y=Hc-hold.y/s.h*px;octx.fillStyle='rgb(200,16,46)';octx.beginPath();octx.arc(x,y,R/s.h*px,0,7);octx.fill()}
}
const fill=()=>sim.liquidVolume()/(sim.nx*sim.ny);
const radius=()=>Math.min(DRIP,H*Math.sqrt(0.0004+0.006*(performance.now()-hold.t0)/1000));
// Visit counts (GoatCounter): each kind of interaction is reported at most once per page view.
const sent=new Set(),track=(path,title)=>{const g=window.goatcounter;if(sent.has(path)||!g||!g.count)return;sent.add(path);g.count({path,title,event:true})};
function toSim(e){const b=ov.getBoundingClientRect();return{x:(e.clientX-b.left)/b.width*sim.W,y:H-(e.clientY-b.top)/b.height*H}}
ov.addEventListener('pointerdown',e=>{if(!sim)return;const q=toSim(e),gas=inLiquid(q.x,q.y);if(!gas&&fill()>0.55)return;ov.setPointerCapture(e.pointerId);
  hold={gas,x:q.x,y:q.y,t0:performance.now(),hist:[[performance.now(),q.x,q.y]]};hint.style.opacity=0});
ov.addEventListener('pointermove',e=>{if(!hold||!sim)return;const q=toSim(e),t=performance.now();hold.x=q.x;hold.y=q.y;hold.hist.push([t,q.x,q.y]);while(hold.hist.length>2&&t-hold.hist[0][0]>80)hold.hist.shift()});
// Liquid gathers at the pointer while it is held and drips off once the drop reaches DRIP;
// releasing the pointer lets go of whatever is gathered. Drop size is prescribed, not physical.
const DRIP=0.006,MINR=0.0025;
function drip(){const R=radius(),h=hold.hist,a=h[0],b=h[h.length-1],dt=(b[0]-a[0])/1000;
  let vx=0,vy=0;if(dt>0.01&&performance.now()-b[0]<80){vx=(b[1]-a[1])/dt*slowAvg;vy=(b[2]-a[2])/dt*slowAvg;const m=Math.hypot(vx,vy),cap=1.2;if(m>cap){vx*=cap/m;vy*=cap/m}}
  const x=Math.min(Math.max(hold.x,R+sim.h),sim.W-R-sim.h),y=Math.min(Math.max(hold.y,R+sim.h),H-R-sim.h);
  if(hold.gas){if(inLiquid(hold.x,hold.y)){addBubble(x,y,R);track('splash-bubble','Made a bubble')}}else{addDisc(x,y,R,vx,vy);track('splash-drop','Dropped water')}hold.t0=performance.now()}
const release=()=>{if(!hold)return;if(radius()>=MINR&&(hold.gas||fill()<=0.55))drip();hold=null};
// Pressing inside the liquid grows a bubble the same way: it gathers at the pointer and lets go at DRIP.
// The carved-out water is removed: the bubble takes its place.
function inLiquid(x,y){const I=Math.floor(x/sim.h),J=Math.floor(y/sim.h);return I>=0&&I<sim.nx&&J>=0&&J<sim.ny&&sim.VF[sim.c(I,J)]>0.5}
function addBubble(cxm,cym,Rm){const s=sim,h=s.h,cx=cxm/h,cy=cym/h,R=Rm/h;
  for(let J=Math.max(0,Math.floor(cy-R-1));J<Math.min(s.ny,cy+R+1);J++)for(let I=Math.max(0,Math.floor(cx-R-1));I<Math.min(s.nx,cx+R+1);I++){
    let n=0;for(let a=0;a<8;a++)for(let b=0;b<8;b++){const x=I+(a+.5)/8-cx,y=J+(b+.5)/8-cy;if(x*x+y*y<=R*R)n++}
    if(n){const c=s.c(I,J),v0=s.VF[c],v=v0*(1-n/64);s.VF[c]=v<1e-8?0:v}}
  s.reconstruct()}
ov.addEventListener('pointerup',release);ov.addEventListener('pointercancel',release);
// iOS: keep a long press from turning into text selection, the callout menu or the magnifier.
for(const t of ['touchstart','touchmove'])ov.addEventListener(t,e=>e.preventDefault(),{passive:false});
ov.addEventListener('contextmenu',e=>e.preventDefault());
// Tilt (phones and tablets, opt-in): gravity follows the way the device is held. The part of gravity
// that lies in the screen plane drives the flow, so a device lying flat leaves the water weightless.
// beta/gamma give gravity in device axes; the screen angle turns it into screen axes. iOS asks permission.
const tb=document.getElementById('tilt');
if(tb&&'DeviceOrientationEvent' in window&&matchMedia('(pointer: coarse)').matches){
 let on=false,seen=false;tb.hidden=false;
 const setG=(x,y)=>{grav.x=x;grav.y=y;if(sim){sim.gx=x;sim.gy=y}};
 const onTilt=e=>{if(e.beta==null||e.gamma==null)return;seen=true;
  const b=e.beta*Math.PI/180,g=e.gamma*Math.PI/180,dx=Math.cos(b)*Math.sin(g),dy=-Math.sin(b);
  const a=(typeof window.orientation==='number'?window.orientation:(screen.orientation&&screen.orientation.angle)||0)*Math.PI/180;
  const sx=dx*Math.cos(a)-dy*Math.sin(a),sy=dx*Math.sin(a)+dy*Math.cos(a),k=0.25;
  setG(grav.x+k*(9.81*sx-grav.x),grav.y+k*(9.81*sy-grav.y))};
 const label=(t,p)=>{tb.textContent=t;tb.setAttribute('aria-pressed',p)};
 const stop=()=>{on=false;removeEventListener('deviceorientation',onTilt);setG(0,-9.81);label('Tilt to steer gravity','false')};
 tb.addEventListener('click',async()=>{if(on)return stop();
  try{if(typeof DeviceOrientationEvent.requestPermission==='function'&&await DeviceOrientationEvent.requestPermission()!=='granted')return label('Motion access was not allowed','false')}
  catch(err){return label('Motion access was not allowed','false')}
  on=true;seen=false;addEventListener('deviceorientation',onTilt);label('Tilt is on: tap to stop','true');track('splash-tilt','Turned on tilt');
  setTimeout(()=>{if(on&&!seen){stop();label('No tilt sensor found','false')}},1500)})}
const vs=document.getElementById('visc'),ts=document.getElementById('sten'),vo=document.getElementById('viscv'),to=document.getElementById('stenv');
const upd=()=>{visc=+Math.pow(10,+vs.value/50-1).toPrecision(2);sten=(+ts.value)/100;vo.textContent=visc+'× water';to.textContent=sten===0?'off':sten.toFixed(1)+'× water';
  if(sim){sim.muL=1e-3*visc;sim.sigma=0.072*sten}};
vs.oninput=()=>{upd();track('splash-viscosity','Changed viscosity')};ts.oninput=()=>{upd();track('splash-surface-tension','Changed surface tension')};upd();
let rw=0,rh=0;new ResizeObserver(()=>{const w=ov.clientWidth,hh=ov.clientHeight;if(Math.abs(w-rw)>40||Math.abs(hh-rh)>40){rw=w;rh=hh;make()}}).observe(ov);
new IntersectionObserver(es=>{running=es[0].isIntersecting}).observe(ov);
const TARGET=4,BUDGET=11,FADE=1.5;
function loop(t){const real=Math.min(0.05,(t-last)/1000||0.016);last=t;
  if(running&&!document.hidden&&sim){
    debt=Math.min(debt+real/TARGET,0.004);const t0=performance.now();let adv=0;
    while(debt>0){const dt=Math.min(sim.maxDt(),0.004);sim.step(dt);const f=Math.exp(-dt/FADE),D=sim.D;for(let k=0;k<D.length;k++)D[k]*=f;debt-=dt;adv+=dt;if(performance.now()-t0>BUDGET)break}
    if(debt>0)debt=0;
    if(hold){if(!hold.gas&&fill()>0.55)hold.t0=performance.now();else if(radius()>=DRIP)drip()}
    realAcc+=real;simAcc+=adv;if(realAcc>0.5){const f=realAcc/Math.max(simAcc,1e-9);slowAvg=f;slowEl.textContent='Slow motion: '+Math.round(f)+'× slower than real time';realAcc=0;simAcc=0}
    draw();
    const full=fill()>0.55;if(full!==wasFull){wasFull=full;if(full){track('splash-full','Filled the tank');hint.classList.add('full');hint.textContent='The tank is full: press inside the water to make room with bubbles';hint.style.opacity=1}}}
  requestAnimationFrame(loop)}
requestAnimationFrame(loop);
}
