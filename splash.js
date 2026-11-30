// Make a splash: the page. The solver runs on the graphics processor (splash-gpu.js, WebGPU) on a
// finer grid, or else in a Web Worker (splash-sim.js) on its own thread and clock; both talk to the
// page the same way, so nothing done here (drawing, following the pointer) can slow them down. This
// page draws the tank they send, grows drops and bubbles at the pointer, and passes on the sliders
// and the tilt.
'use strict';
{
const cv=document.getElementById('c'),ctx=cv.getContext('2d'),kv=document.getElementById('k'),kctx=kv.getContext('2d'),dyeC=document.createElement('canvas'),dctx=dyeC.getContext('2d'),ov=document.getElementById('o'),octx=ov.getContext('2d'),hint=document.getElementById('hint'),slowEl=document.getElementById('slow');
const H=0.1;
let sim=null,onGPU=false,lastVF=null;  // the solver: on the GPU (drawing the tank itself), or the worker; the latest volume fractions
const wv=document.createElement('canvas');wv.id='w';wv.setAttribute('aria-hidden','true');  // the GPU's view of the tank
let g=null,fr=null;  // the grid the worker set up ({nx, ny, h, W, NX, G}), and the latest tank it sent
let gen=0,MG2=0,dimg=null,dpr=1,px=1,hold=null,visc=1,sten=1,wasFull=false,slowAvg=4,shown=0,inView=true;
const grav={x:0,y:-9.81};
const debug=/[?&]debug\b/.test(location.search);  // with ?debug: which solver, its grid, its PCG iterations
const onMsg=e=>{const m=e.data;
  if(m.t==='failed'){useWorker();return}  // the GPU gave up: carry on in the worker
  if(m.gen!==gen)return;  // left over from a grid before a resize
  if(m.t==='init'){g=m;dyeC.width=g.nx;dyeC.height=g.ny;dimg=dctx.createImageData(g.nx,g.ny);px=ov.height/g.ny}
  else if(m.t==='frame'){fr=m;slowAvg=m.ratio;if(m.VF)lastVF=m.VF}};
function useWorker(){if(sim&&sim.terminate)sim.terminate();wv.remove();cv.hidden=kv.hidden=false;sim=new Worker('splash-sim.js');onGPU=false;sim.onmessage=onMsg;make();run()}
const cell=(I,J)=>(J+g.G)*g.NX+I+g.G;
// keep a*x+b*y <= k: a cell's square clipped by its interface line, (inX,inY,n) -> (outX,outY); returns the new count
function clip(inX, inY, n, a, b, k, outX, outY) {
  let m = 0;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n, xi = inX[i], yi = inY[i], xj = inX[j], yj = inY[j];
    const si = a * xi + b * yi - k, sj = a * xj + b * yj - k;
    if (si <= 0) { outX[m] = xi; outY[m] = yi; m++; }
    if ((si < 0 && sj > 0) || (si > 0 && sj < 0)) { const t = si / (si - sj); outX[m] = xi + t * (xj - xi); outY[m] = yi + t * (yj - yi); m++; }
  }
  return m;
}
function make(){
  if(!sim)return;
  dpr=Math.min(devicePixelRatio||1,2);const cw=ov.clientWidth,ch=ov.clientHeight;
  ov.width=kv.width=Math.round(cw*dpr);ov.height=kv.height=Math.round(ch*dpr);
  const m=cv.clientWidth-cw;MG2=Math.round(m/2*dpr);cv.width=ov.width+2*MG2;cv.height=ov.height+2*MG2;
  const ny=onGPU?(cw<600?64:96):(cw<600?36:48),nx=Math.max(16,Math.round(ny*cw/ch));
  g=null;fr=null;lastVF=null;sim.postMessage({t:'make',gen:++gen,nx,ny,visc,sten,gx:grav.x,gy:grav.y});
  cv.style.setProperty('--blur',Math.max(0.8,0.3*ch/ny).toFixed(1)+'px');
}
function draw(){
  if(onGPU)return drawHold();  // the GPU draws the tank itself
  const Hc=ov.height,VF=fr.VF,nx=g.nx,ny=g.ny;ctx.setTransform(1,0,0,1,0,0);ctx.fillStyle='#fff';ctx.fillRect(0,0,cv.width,cv.height);ctx.fillStyle='#161616';
  const P=new Path2D();
  const qx=new Float64Array(8),qy=new Float64Array(8),rx=new Float64Array(8),ry=new Float64Array(8);
  for(let J=0;J<ny;J++){let run=-1;
    for(let I=0;I<=nx;I++){const v=I<nx?VF[cell(I,J)]:0,full=v>=1-1e-8;
      if(full){if(run<0)run=I;continue}
      if(run>=0){P.rect(run*px,Hc-(J+1)*px,(I-run)*px+0.5,px+0.5);run=-1}
      if(I<nx&&v>1e-8){const c=cell(I,J);qx[0]=-.5;qy[0]=-.5;qx[1]=.5;qy[1]=-.5;qx[2]=.5;qy[2]=.5;qx[3]=-.5;qy[3]=.5;
        const n=clip(qx,qy,4,fr.pnx[c],fr.pny[c],fr.pd[c],rx,ry);if(n<3)continue;
        P.moveTo((I+.5+rx[0])*px,Hc-(J+.5+ry[0])*px);for(let k=1;k<n;k++)P.lineTo((I+.5+rx[k])*px,Hc-(J+.5+ry[k])*px);P.closePath()}}}
  // the liquid, and its mirror images across the four walls and corners
  const Wd=nx*px,Hd=ny*px;
  for(const sx of [-1,0,1])for(const sy of [-1,0,1]){ctx.setTransform(sx?-1:1,0,0,sy?-1:1,MG2+(sx>0?2*Wd:0),MG2+(sy>0?2*Hd:0));ctx.fill(P)}
  ctx.setTransform(1,0,0,1,0,0);
  // dye: one pixel per cell, liquid colour from ink (pool) to carnelian (new drops), smoothed when scaled
  const d=dimg.data,D=fr.D;
  for(let J=0;J<ny;J++)for(let I=0;I<nx;I++){const c=cell(I,J);let k=c;
    if(VF[c]<0.5){let best=VF[c];for(let dj=-1;dj<=1;dj++)for(let di=-1;di<=1;di++){const q=c+di+dj*g.NX;if(VF[q]>best){best=VF[q];k=q}}}
    const t=D[k],o=4*((ny-1-J)*nx+I);d[o]=22+178*t;d[o+1]=22-6*t;d[o+2]=22+24*t;d[o+3]=255}
  dctx.putImageData(dimg,0,0);kctx.imageSmoothingEnabled=true;kctx.drawImage(dyeC,0,0,kv.width,kv.height);
  drawHold()}
function drawHold(){  // the drop (or bubble) gathering at the pointer
  const Hc=ov.height;octx.clearRect(0,0,ov.width,ov.height);
  if(hold&&hold.gas){const x=hold.x/g.h*px,y=Hc-hold.y/g.h*px;octx.fillStyle='#ededed';octx.beginPath();octx.arc(x,y,radius()/g.h*px,0,7);octx.fill()}
  else if(hold){const R=radius(),x=hold.x/g.h*px,y=Hc-hold.y/g.h*px;octx.fillStyle='rgb(200,16,46)';octx.beginPath();octx.arc(x,y,R/g.h*px,0,7);octx.fill()}
}
const fill=()=>fr?fr.fill:0;
const radius=()=>Math.min(DRIP,H*Math.sqrt(0.0004+0.006*(performance.now()-hold.t0)/1000));
// Visit counts (GoatCounter): each kind of interaction is reported at most once per page view.
const sent=new Set(),track=(path,title)=>{const g=window.goatcounter;if(sent.has(path)||!g||!g.count)return;sent.add(path);g.count({path,title,event:true})};
function toSim(e){const b=ov.getBoundingClientRect();return{x:(e.clientX-b.left)/b.width*g.W,y:H-(e.clientY-b.top)/b.height*H}}
ov.addEventListener('pointerdown',e=>{if(!g||!fr)return;const q=toSim(e),gas=inLiquid(q.x,q.y);if(!gas&&fill()>0.55)return;ov.setPointerCapture(e.pointerId);
  hold={gas,x:q.x,y:q.y,t0:performance.now(),hist:[[performance.now(),q.x,q.y]]};hint.style.opacity=0});
ov.addEventListener('pointermove',e=>{if(!hold||!g)return;const q=toSim(e),t=performance.now();hold.x=q.x;hold.y=q.y;hold.hist.push([t,q.x,q.y]);while(hold.hist.length>2&&t-hold.hist[0][0]>80)hold.hist.shift()});
// Liquid gathers at the pointer while it is held and drips off once the drop reaches DRIP;
// releasing the pointer lets go of whatever is gathered. Drop size is prescribed, not physical.
// The worker adds the drop (or carves the bubble) to the tank.
const DRIP=0.006,MINR=0.0025;
function drip(){const R=radius(),h=hold.hist,a=h[0],b=h[h.length-1],dt=(b[0]-a[0])/1000;
  let vx=0,vy=0;if(dt>0.01&&performance.now()-b[0]<80){vx=(b[1]-a[1])/dt*slowAvg;vy=(b[2]-a[2])/dt*slowAvg;const m=Math.hypot(vx,vy),cap=1.2;if(m>cap){vx*=cap/m;vy*=cap/m}}
  const x=Math.min(Math.max(hold.x,R+g.h),g.W-R-g.h),y=Math.min(Math.max(hold.y,R+g.h),H-R-g.h);
  if(hold.gas){if(inLiquid(hold.x,hold.y)){sim.postMessage({t:'bubble',x,y,R});track('splash-bubble','Made a bubble')}}else{sim.postMessage({t:'drop',x,y,R,vx,vy});track('splash-drop','Dropped water')}hold.t0=performance.now()}
const release=()=>{if(!hold)return;if(g&&radius()>=MINR&&(hold.gas||fill()<=0.55))drip();hold=null};
// Pressing inside the liquid grows a bubble the same way: it gathers at the pointer and lets go at DRIP.
function inLiquid(x,y){if(!g||!fr)return false;const I=Math.floor(x/g.h),J=Math.floor(y/g.h);return I>=0&&I<g.nx&&J>=0&&J<g.ny&&!!lastVF&&lastVF[cell(I,J)]>0.5}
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
 const setG=(x,y)=>{grav.x=x;grav.y=y;if(sim)sim.postMessage({t:'g',gx:x,gy:y})};
 const onTilt=e=>{if(e.beta==null||e.gamma==null)return;seen=true;
  const b=e.beta*Math.PI/180,gm=e.gamma*Math.PI/180,dx=Math.cos(b)*Math.sin(gm),dy=-Math.sin(b);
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
  if(sim)sim.postMessage({t:'props',visc,sten})};
vs.oninput=()=>{upd();track('splash-viscosity','Changed viscosity')};ts.oninput=()=>{upd();track('splash-surface-tension','Changed surface tension')};upd();
let rw=0,rh=0;new ResizeObserver(()=>{const w=ov.clientWidth,hh=ov.clientHeight;if(Math.abs(w-rw)>40||Math.abs(hh-rh)>40){rw=w;rh=hh;make()}}).observe(ov);
// the worker rests while the tank is scrolled away or the page is out of sight
const run=()=>{if(sim)sim.postMessage({t:'run',on:inView&&!document.hidden})};
new IntersectionObserver(es=>{inView=es[0].isIntersecting;run()}).observe(ov);
document.addEventListener('visibilitychange',run);
function loop(t){
  if(g&&fr){
    if(hold){if(!hold.gas&&fill()>0.55)hold.t0=performance.now();else if(radius()>=DRIP)drip()}
    if(t-shown>500){shown=t;slowEl.textContent='Slow motion: '+Math.round(slowAvg)+'× slower than real time'+(debug?` · ${onGPU?'GPU':'CPU'} ${g.nx}×${g.ny}`+(fr.its?` · PCG ${fr.its.toFixed(1)} per projection`:'')+(fr.dbg?` · ${fr.dbg}`:''):'')}
    draw();
    const full=fill()>0.55;if(full!==wasFull){wasFull=full;if(full){track('splash-full','Filled the tank');hint.classList.add('full');hint.textContent='The tank is full: press inside the water to make room with bubbles';hint.style.opacity=1}}}
  requestAnimationFrame(loop)}
requestAnimationFrame(loop);
// the GPU solver if this browser has WebGPU and it compiles, else the worker
(async()=>{ov.parentNode.insertBefore(wv,ov);const gs=window.SplashGPU&&await window.SplashGPU(wv).catch(()=>null);
  if(gs){sim=gs;onGPU=true;cv.hidden=kv.hidden=true;sim.onmessage=onMsg;make();run()}else useWorker()})();
}
