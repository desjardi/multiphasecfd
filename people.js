// Lab members and alumni. Edit the arrays; photos go in media/people/first-last.jpg.
{
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const ini=n=>n.split(' ').map(w=>w[0]).join('').slice(0,2);
const slug=n=>n.normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase().replace(/[^a-z]+/g,'-').replace(/^-|-$/g,'');
const av=n=>`<div class="av" data-i="${esc(ini(n))}"><img src="media/people/${slug(n)}.jpg" alt="${esc(n)}"></div>`;
const li=([n,r])=>`<li>${av(n)}<div><span class="name">${esc(n)}</span><span>${esc(r)}</span></div></li>`;
const PHD=[["Zonghao Zou","Since 2022"],["Chase Lee","Since 2022"],["Andrew Cahaly","Since 2022"],["Jean Pecquet","Since 2026"],["Abhijeet Gopalakrishnan","Since 2026"]];
const MS=[["Arnav Kalgutkar","Since 2025"],["Nicole Dcunha","Since 2026"]];
const el=id=>document.getElementById(id);
if(el('phd'))el('phd').innerHTML=PHD.map(li).join('');
if(el('ms'))el('ms').innerHTML=MS.map(li).join('');
const AL=[
 ["2022–2025","Joseph Giliberto","Ph.D.: Toward predictive simulation of non-Newtonian spray atomization","Institute for Defense Analyses"],
 ["2018–2024","Austin Han","Ph.D.: Numerical modeling for mesh-independent simulations of spray atomization","Argonne National Laboratory"],
 ["2022–2023","Fabien Evrard","Postdoc, Marie Skłodowska-Curie Fellow","Faculty, UIUC"],
 ["2016–2022","Lam Vu","Ph.D.: Multi-scale modeling and control of liquid–gas flows with a focus on spray atomization","The Aerospace Corporation"],
 ["2016–2021","Michael Kuhn","Ph.D.: Simulating atomization in compressible environments through a novel all-Mach multiphase algorithm","NREL"],
 ["2016–2021","Joshua McCraney","Ph.D.: Capillarity: draining and surface vibrations",""],
 ["2014–2020","Robert Chiodi","Ph.D.: Advancement of numerical methods for simulating primary atomization","Los Alamos National Laboratory"],
 ["2017–2019","Mahesh Natarajan","Postdoc","Lawrence Berkeley National Laboratory"],
 ["2014–2018","Ravi Patel","Ph.D.: Mesoscale simulation and analysis of particle-laden flows","Sandia National Laboratories"],
 ["2014–2018","Sheng Wang","Ph.D.: Towards large-scale simulations of two-phase flows with moving contact lines",""],
 ["2012–2018","John Palmore","Ph.D.: Numerical framework for simulating multiphase flows with phase change","Faculty, University of Washington"],
 ["2012–2017","Houssem Kasbaoui","Ph.D.: Clustering of heavy inertial aerosols in sheared flows","Faculty, Arizona State University"],
 ["2014–2016","Peter Ireland","Postdoc","WindESCo"],
 ["2014–2015","Gilou Agbaglah","Postdoc","Faculty, Wayne State University"],
 ["2013–2015","Sunil Arolla","Postdoc","Faculty, IIT Palakkad"],
 ["2010–2014","Jeremy McCaslin","Ph.D.: Development and application of numerical methods for interfacial dynamics in turbulent liquid–gas flows","ANSYS"],
 ["2009–2014","Jesse Capecelatro","Ph.D.: A mesoscopic formalism for simulating particle-laden flows with applications in energy conversion processes","Faculty, University of Michigan"],
 ["2009–2014","Mark Owkes","Ph.D.: Numerical methods for simulating multiphase flows with a focus on atomization","Faculty, Montana State University"],
 ["2011–2014","Peter Brady","Postdoc","Los Alamos National Laboratory"],
 ["2008–2010","Bret Van Poppel","Ph.D. (CU Boulder): Numerical methods for simulating multiphase electrohydrodynamic flows with application to liquid fuel injection","Faculty, U.S. Military Academy, West Point"]];
if(el('alum'))el('alum').innerHTML=AL.map(r=>`<tr>${r.map(c=>`<td>${esc(c)}</td>`).join('')}</tr>`).join('');
// Where alumni are now, as one sentence (Contact page, #alumni-now), built from the last column of AL.
const now=el('alumni-now');
if(now){const short={'U.S. Military Academy, West Point':'West Point'},list=new Intl.ListFormat('en',{type:'conjunction'});
 const uniq=a=>[...new Set(a)].map(x=>short[x]||x),fac=uniq(AL.map(r=>r[3]).filter(x=>x.startsWith('Faculty, ')).map(x=>x.slice(9))),oth=uniq(AL.map(r=>r[3]).filter(x=>x&&!x.startsWith('Faculty, ')));
 now.textContent=`Our former students and postdocs are now faculty at ${list.format(fac)}, and researchers and engineers at ${list.format(oth)}.`}

}
