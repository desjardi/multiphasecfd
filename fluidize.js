// Fluidize it: air blown up through a bed of glass beads, in two dimensions. The physics runs on the
// graphics processor (fluidize-gpu.js, WebGPU) with a bigger bed, drawing the beads itself, or else in
// a Web Worker (fluidize-sim.js) on its own thread and clock, sending the beads for this page to draw.
// This page draws the column, passes on the sliders, the finger and the tilt.
{
const U_MAX = 1.6;                            // the air slider's top speed [m/s], about twice minimum fluidization
const JET_W = 0.01, JET_MAX = 10;             // a finger blows through a 1 cm opening, at up to 10 m/s (its slider)
const G = 9.81;
// the solver: on the GPU, or the worker; messages wait until it is there
let onGPU = false, target = null; const queue = [];
const sim = {postMessage(m) { if (target) target.postMessage(m); else queue.push(m); }};
const gv = document.createElement('canvas'); gv.id = 'gv'; gv.setAttribute('aria-hidden', 'true');   // where the GPU draws the beads
let W = 0, HT = 0, N = 0, R = 0, DX = 0, UMF = 0.5, xy = new Float32Array(0), col = new Uint8Array(0), U0 = 0, jet = null;
let simRatio = 1, perStep = 0, gx = 0, gy = -G;
const onMsg = e => {
  const m = e.data;
  if (m.t === 'failed') useWorker();   // the GPU gave up: carry on in the worker
  else if (m.t === 'init') { W = m.W; HT = m.HT; N = m.N; R = m.R; DX = m.DX; UMF = m.UMF; layout(); setAir(); setFinger(); }
  else if (m.t === 'state') { if (m.xy) xy = m.xy; if (m.col) col = m.col; simRatio = m.ratio; perStep = m.perStep; }
};
function attach(t) { target = t; t.onmessage = onMsg; for (const m of queue.splice(0)) t.postMessage(m); }
function useWorker() { if (target && target.terminate) target.terminate(); gv.remove(); onGPU = false; W = 0; attach(new Worker('fluidize-sim.js')); visible(); }
// ---------- page ----------
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const slow = document.getElementById('slow'), hint = document.getElementById('hint');
const us = document.getElementById('air'), uo = document.getElementById('airv');
const js = document.getElementById('finger'), jo = document.getElementById('fingerv');
const narrow = matchMedia('(max-width: 560px)');
let Wpx = 0, Hpx = 0, Sc = 1, OX = 0, OY = 0, dpr = 1, raf = 0, last = 0, touched = false;
const sent = new Set(), track = (path, title) => { const g = window.goatcounter; if (sent.has(path) || !g || !g.count) return; sent.add(path); g.count({path, title, event: true}); };
function layout() {
  const r = cv.getBoundingClientRect(); dpr = Math.min(devicePixelRatio || 1, 2);
  Wpx = Math.max(1, Math.round(r.width * dpr)); Hpx = Math.max(1, Math.round(r.height * dpr)); cv.width = Wpx; cv.height = Hpx;
  Sc = Math.min(0.92 * Hpx / HT, 0.9 * Wpx / W); OX = (Wpx - W * Sc) / 2; OY = (Hpx + HT * Sc) / 2;
  if (onGPU && W) sim.postMessage({t: 'view', sc: Sc, ox: OX, oy: OY, w: Wpx, h: Hpx});
}
const X = v => OX + v * Sc, Y = v => OY - v * Sc;
function reset() { const r = cv.getBoundingClientRect(); sim.postMessage({t: 'reset', aspect: r.width / Math.max(1, r.height)}); }
function setFinger() {
  const u = +js.value / 100 * JET_MAX; sim.postMessage({t: 'finger', J: u * JET_W});
  jo.textContent = u === 0 ? 'off' : `${u.toFixed(1)} m/s through 1 cm`;
}
function setAir() {
  U0 = +us.value / 100 * U_MAX; sim.postMessage({t: 'air', u: U0});
  const r = U0 / UMF, regime = U0 === 0 ? 'no air' : r < 1 ? 'packed: the air seeps through' : r < 2.5 ? 'bubbling' : 'slugging';
  uo.textContent = `${U0.toFixed(2)} m/s · ${r.toFixed(1)}× minimum fluidization · ${regime}`;
}
// each frame draws the latest beads from the worker; the corner says how the worker keeps up with
// real time. With ?debug, the frame rate and the worker's cost per step too
const debug = /[?&]debug\b/.test(location.search);
let fps = 60, drawMs = 0;
function frame(now) {
  raf = 0;
  const real = last ? (now - last) / 1000 : 1 / 60; last = now;
  fps = 0.95 * fps + 0.05 / Math.max(real, 1e-3);
  let txt = simRatio < 1.15 ? 'real time' : `${simRatio < 10 ? simRatio.toFixed(1) : Math.round(simRatio)}× slower${narrow.matches ? '' : ' than real time'}`;
  if (debug) txt += ` · ${Math.round(fps)} fps · ${perStep.toFixed(3)} ms/step · draw ${drawMs.toFixed(1)} ms`;
  slow.textContent = txt;
  const t1 = performance.now(); if (W) draw(); drawMs = 0.9 * drawMs + 0.1 * (performance.now() - t1);
  kick();
}
function kick() { if (!raf) raf = requestAnimationFrame(frame); }
const COLORS = ['#c9b27c', '#2f5d6a'];  // sand, dark teal
function draw() {
  ctx.clearRect(0, 0, Wpx, Hpx);
  // the column, its distributor and the air coming in (on the GPU, the column's inside and the beads are drawn there)
  if (!onGPU) { ctx.fillStyle = '#f7f7f5'; ctx.fillRect(X(0), Y(HT), W * Sc, HT * Sc); }
  ctx.strokeStyle = 'rgba(22,22,22,.35)'; ctx.lineWidth = Math.max(1, dpr);
  const ar = Math.min(1, U0 / U_MAX);
  if (ar > 0) {
    ctx.beginPath();
    for (let i = 1; i < 8; i++) { const ax = X(W * i / 8), ay = Y(0) + 6 * dpr, l = (4 + 22 * ar) * dpr; ctx.moveTo(ax, ay + l); ctx.lineTo(ax, ay); ctx.moveTo(ax - 3 * dpr, ay + 4 * dpr); ctx.lineTo(ax, ay); ctx.lineTo(ax + 3 * dpr, ay + 4 * dpr); }
    ctx.stroke();
  }
  const r = Math.max(1, R * Sc);
  for (let k = 0; k < 2 && !onGPU; k++) {
    ctx.fillStyle = COLORS[k]; ctx.beginPath();
    for (let i = 0, n = Math.min(N, xy.length / 2, col.length); i < n; i++) if (col[i] === k) { const px = X(xy[2 * i]), py = Y(xy[2 * i + 1]); ctx.moveTo(px + r, py); ctx.arc(px, py, r, 0, 2 * Math.PI); }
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
const blow = j => { jet = j; sim.postMessage({t: 'jet', jet: j}); };
cv.addEventListener('pointerdown', e => { if (!W) return; cv.setPointerCapture(e.pointerId); blow(toWorld(e)); if (!touched) { touched = true; hint.style.opacity = 0; } track('fluidize-jet', 'Blew air in'); });
cv.addEventListener('pointermove', e => { if (jet) blow(toWorld(e)); });
const off = () => { if (jet) blow(null); };
cv.addEventListener('pointerup', off); cv.addEventListener('pointercancel', off);
cv.addEventListener('contextmenu', e => e.preventDefault());
cv.addEventListener('touchstart', e => e.preventDefault(), {passive: false});
us.addEventListener('input', () => { setAir(); track('fluidize-air', 'Changed the air speed'); });
js.addEventListener('input', () => { setFinger(); track('fluidize-finger', 'Changed the finger'); });
document.getElementById('layers').addEventListener('click', () => { sim.postMessage({t: 'layers'}); track('fluidize-layers', 'Recolored the layers'); });
document.getElementById('reset').addEventListener('click', reset);
new ResizeObserver(() => { if (W) { layout(); draw(); } }).observe(cv);

// Tilt (phones and tablets, opt-in): gravity follows the way the device is held, as in Make a splash.
// Only the part of gravity in the screen's plane acts, so tipping the device sideways by an angle pushes
// sideways by g times its sine however flat it is held, and a device lying flat leaves the particles
// weightless (the air then lifts them). Scaling it back up to full g instead would make the direction
// swing wildly when the device is held nearly flat. beta/gamma give gravity in device axes; the screen
// angle turns it into screen axes. iOS asks permission.
const tb = document.getElementById('tilt');
if (window.DeviceOrientationEvent && matchMedia('(pointer: coarse)').matches) {
  tb.hidden = false; let on = false, seen = false;
  const label = (t, p) => { tb.textContent = t; tb.setAttribute('aria-pressed', p); };
  const onTilt = e => {
    if (e.beta == null || e.gamma == null) return; seen = true;
    const b = e.beta * Math.PI / 180, g = e.gamma * Math.PI / 180;
    const dx = Math.cos(b) * Math.sin(g), dy = -Math.sin(b);
    const a = (typeof window.orientation === 'number' ? window.orientation : (screen.orientation && screen.orientation.angle) || 0) * Math.PI / 180;
    const sx = dx * Math.cos(a) - dy * Math.sin(a), sy = dx * Math.sin(a) + dy * Math.cos(a), k = 0.25;
    gx += (G * sx - gx) * k; gy += (G * sy - gy) * k; sim.postMessage({t: 'g', gx, gy});
  };
  const stop = () => { on = false; removeEventListener('deviceorientation', onTilt); gx = 0; gy = -G; sim.postMessage({t: 'g', gx, gy}); label('Tilt to steer gravity', 'false'); };
  tb.addEventListener('click', async () => {
    if (on) return stop();
    try { if (typeof DeviceOrientationEvent.requestPermission === 'function' && await DeviceOrientationEvent.requestPermission() !== 'granted') return label('Motion access was not allowed', 'false'); }
    catch (err) { return label('Motion access was not allowed', 'false'); }
    on = true; seen = false; addEventListener('deviceorientation', onTilt); label('Tilt is on: tap to stop', 'true'); track('fluidize-tilt', 'Turned on tilt');
    setTimeout(() => { if (on && !seen) { stop(); label('No tilt sensor found', 'false'); } }, 1500);
  });
}
// the worker rests while the page is out of sight
const visible = () => sim.postMessage({t: 'run', on: !document.hidden});
document.addEventListener('visibilitychange', visible); visible();
kick();
// the GPU solver if this browser has WebGPU and it compiles, else the worker
(async () => {
  cv.parentNode.insertBefore(gv, cv);
  const g = window.FluidizeGPU && await window.FluidizeGPU(gv).catch(() => null);
  if (g) { onGPU = true; attach(g); reset(); } else useWorker();
})();
}
