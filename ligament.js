// Breaking a ligament: three numerical behaviors side by side.
// PLACEHOLDER: the shapes below come from simple rules, not from simulations. When NGA2 results
// exist, replace state() and buildLiquid() with interface surfaces loaded per method, mesh and pull step.
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';

// ---------- the placeholder model (lengths in units of R0, the initial drop radius) ----------
const V0 = 4 / 3 * Math.PI;                  // volume of the initial drop, conserved
const RC = 0.08;                             // sub-grid model: physical thread radius at breakup
const RP = 1.89;                             // Rayleigh–Plateau: drop radius / thread radius at breakup
const K = 3.71;                              // how fast the thread thins with pull
const dist = s => 8 * s;                     // distance between the centers of the two end bulbs
const thread = s => 0.9 * Math.exp(-K * s);  // thread radius as a function of pull s in [0, 1]
const ball = r => 4 / 3 * Math.PI * r ** 3;

// smooth maximum, so the thread blends into the bulbs; no blending where one side is absent
function smax(a, b, k = 0.12) {
  if (a <= 0) return b; if (b <= 0) return a;
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.max(a, b) + h * h * k * 0.25;
}
// radius of the intact ligament at height y: two bulbs of radius rb joined by a thread of radius rt
function radius(y, d, rb, rt) {
  const up = Math.sqrt(Math.max(0, rb * rb - (y - d / 2) ** 2));
  const dn = Math.sqrt(Math.max(0, rb * rb - (y + d / 2) ** 2));
  return smax(smax(up, dn), Math.abs(y) <= d / 2 ? rt : 0);
}
function volume(d, rb, rt) {
  const Y = d / 2 + rb, n = 600, dy = 2 * Y / n; let v = 0;
  for (let i = 0; i < n; i++) { const r = radius(-Y + (i + 0.5) * dy, d, rb, rt); v += Math.PI * r * r * dy; }
  return v;
}
// bulb radius that conserves the drop's volume for a given bulb distance and thread radius
function bulb(d, rt) {
  let lo = 0.2, hi = 1.3;
  for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2; if (volume(d, m, rt) > V0) hi = m; else lo = m; }
  return (lo + hi) / 2;
}
// pull at which each method breaks the thread, for cell size h
function breakAt(method, h) {
  if (method === 'vof') return Math.log(0.9 / (h / 2)) / K;  // thread one cell wide
  if (method === 'sgs') return Math.log(0.9 / RC) / K;       // physical radius, independent of h
  return Infinity;                                           // adaptive: never
}
function state(method, s, h) {
  const sb = breakAt(method, h);
  if (s < sb) { const d = dist(s), rt = thread(s); return {broken: false, d, rt, rb: bulb(d, rt)}; }
  // broken: the bulbs keep the size they had at breakup and keep moving apart;
  // the thread's volume becomes a row of drops between them
  const rb = bulb(dist(sb), thread(sb)), vt = Math.max(V0 - 2 * ball(rb), 1e-6);
  const target = method === 'vof' ? h : RP * RC;            // vof: drops two cells across
  const n = Math.max(1, Math.round(vt / ball(target))), rd = Math.cbrt(vt / n / ball(1));
  const d = dist(s), gap = d - 2 * rb, drops = [];
  for (let i = 0; i < n; i++) {
    // numerical breakup leaves irregular debris; the sub-grid model leaves an even row
    const jit = method === 'vof' ? Math.sin(i * 12.9898 + n) * 0.3 * h : 0;
    drops.push({y: -gap / 2 + (i + 0.5) * gap / n, x: jit, r: rd});
  }
  return {broken: true, d, rb, sb, rd, n, drops};
}

// ---------- rendering ----------
const METHODS = ['vof', 'adaptive', 'sgs'];
const views = [...document.querySelectorAll('#views figure')];
const camera = new THREE.PerspectiveCamera(30, 0.6, 0.1, 200);
camera.position.set(7, 3, 20);
const controls = new OrbitControls(camera, document.getElementById('views'));
controls.enablePan = false; controls.minDistance = 6; controls.maxDistance = 45;
let h = 1 / 8, pull = 0;

const panes = views.map((fig, i) => {
  const canvas = fig.querySelector('canvas');
  const renderer = new THREE.WebGLRenderer({canvas, antialias: true, alpha: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  const scene = new THREE.Scene();
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  const sun = new THREE.DirectionalLight(0xffffff, 1.2); sun.position.set(5, 10, 7); scene.add(sun);
  const material = new THREE.MeshPhysicalMaterial({color: 0x27343f, roughness: 0.18, metalness: 0, clearcoat: 1, clearcoatRoughness: 0.08});
  const liquid = new THREE.Group(); scene.add(liquid);
  const grid = new THREE.Group(); scene.add(grid);
  return {method: METHODS[i], canvas, renderer, scene, material, liquid, grid, ro: fig.querySelector('.ro')};
});

function clear(group) { for (const o of [...group.children]) { o.geometry.dispose(); group.remove(o); } }
function buildGrid(p) {
  clear(p.grid);
  const pts = [], X = Math.ceil(1.5 / h) * h, Y = Math.ceil(5.4 / h) * h;
  for (let x = -X; x <= X + 1e-9; x += h) pts.push(x, -Y, 0, x, Y, 0);
  for (let y = -Y; y <= Y + 1e-9; y += h) pts.push(-X, y, 0, X, y, 0);
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  p.grid.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({color: 0x8c8c86, transparent: true, opacity: 0.45})));
}
const sphere = (r, x, y, m) => { const o = new THREE.Mesh(new THREE.SphereGeometry(r, 40, 24), m); o.position.set(x, y, 0); return o; };
function buildLiquid(p, st) {
  clear(p.liquid);
  if (!st.broken) {
    const Y = st.d / 2 + st.rb, n = 260, pts = [];
    for (let i = 0; i < n; i++) {  // denser sampling near the two tips
      const y = -Y * Math.cos(Math.PI * i / (n - 1));
      pts.push(new THREE.Vector2(i === 0 || i === n - 1 ? 0 : radius(y, st.d, st.rb, st.rt), y));
    }
    p.liquid.add(new THREE.Mesh(new THREE.LatheGeometry(pts, 96), p.material));
  } else {
    p.liquid.add(sphere(st.rb, 0, st.d / 2, p.material), sphere(st.rb, 0, -st.d / 2, p.material));
    for (const q of st.drops) p.liquid.add(sphere(q.r, q.x, q.y, p.material));
  }
}
const pct = s => Math.round(s * 100) + '%';
function readout(p, st) {
  if (!st.broken) {
    const neck = 2 * radius(0, st.d, st.rb, st.rt), c = neck / h;  // narrowest diameter, at the middle
    p.ro.textContent = `Neck ⌀ ${neck.toFixed(3)} R₀ = ${c.toFixed(1)} cells` + (c < 1 ? ', thinner than the mesh' : '');
  } else {
    p.ro.textContent = `Broke at ${pct(st.sb)} pull into ${st.n} drop${st.n > 1 ? 's' : ''} of ⌀ ${(2 * st.rd).toFixed(2)} R₀ (${(2 * st.rd / h).toFixed(1)} cells)`;
  }
}
function render() { for (const p of panes) p.renderer.render(p.scene, camera); }
function update(newMesh) {
  for (const p of panes) {
    if (newMesh) buildGrid(p);
    const st = state(p.method, pull, h); buildLiquid(p, st); readout(p, st);
  }
  render();
}

// ---------- controls ----------
const slider = document.getElementById('pull'), out = document.getElementById('pullv');
slider.addEventListener('input', () => { pull = slider.value / 1000; out.textContent = pct(pull); update(false); });
for (const b of document.querySelectorAll('.seg .btn')) b.addEventListener('click', () => {
  for (const o of document.querySelectorAll('.seg .btn')) o.setAttribute('aria-pressed', o === b);
  h = 1 / +b.dataset.n; document.getElementById('meshv').textContent = `cell size R₀/${b.dataset.n}`; update(true);
});
controls.addEventListener('change', render);
new ResizeObserver(() => {
  for (const p of panes) { const w = p.canvas.clientWidth, hh = p.canvas.clientHeight; if (w && hh) p.renderer.setSize(w, hh, false); }
  const c = panes[0].canvas; if (c.clientWidth && c.clientHeight) { camera.aspect = c.clientWidth / c.clientHeight; camera.updateProjectionMatrix(); }
  render();
}).observe(document.getElementById('views'));
out.textContent = pct(pull); update(true);
