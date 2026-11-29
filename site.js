// Shared behaviour for all pages: escaping helper, headshot fallback, video playback.
window.esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
{
// Headshots: media/people/first-last.jpg, else placeholder.jpg, else initials.
for(const im of document.querySelectorAll('.av img')){const f=()=>{if(!im.dataset.fb){im.dataset.fb=1;im.src='media/people/placeholder.jpg';im.alt=''}else{const d=im.parentNode;d.textContent=d.dataset.i}};im.addEventListener('error',f);if(im.complete&&!im.naturalWidth)f()}
// Contact email: read from contact.json, which lives only in the repo and is never generated.
const em=document.getElementById('email');
if(em)fetch('contact.json').then(r=>r.json()).then(c=>{if(c.email){em.innerHTML=`<a href="mailto:${esc(c.email)}">${esc(c.email)}</a>`;em.parentNode.hidden=false}}).catch(()=>{});
// Videos play only while visible, and stay still with reduced motion or data saver on.
const still=matchMedia('(prefers-reduced-motion: reduce)').matches||!!(navigator.connection&&navigator.connection.saveData);
const vids=[...document.querySelectorAll('video.vid')];
if(still){vids.forEach(v=>{v.removeAttribute('autoplay');v.pause()})}
else{
 const io=new IntersectionObserver(es=>es.forEach(e=>{const v=e.target;if(e.isIntersecting){v.play().catch(()=>{})}else{v.pause()}}),{rootMargin:'100px'});
 vids.forEach(v=>io.observe(v));
}
}
