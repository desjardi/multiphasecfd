# multiphasecfd.com

Website of the Computational ThermoFluids Lab (Cornell MAE), served with GitHub Pages.

## Pages
- `index.html`: home (hero video, about, research areas, contact)
- `research.html`, `codes.html`, `people.html`, `publications.html`, `splash.html`, `contact.html`

Every page shares `style.css` and `site.js`. The header, navigation and footer are repeated in each page, so a change to the menu or footer has to be made in all seven pages.

## Editing content
- People and alumni: the arrays `PHD`, `MS` and `AL` in `people.js`.
- Headshots: `media/people/first-last.jpg` (for example `zonghao-zou.jpg`), square crops; anyone without a photo shows `placeholder.jpg` (Ezra Cornell).
- Publications: the array `P` in `publications.js`, one object per paper, newest first. The home page shows the first three automatically.
- Relevant papers on Research: the `data-dois` attribute of each section's list in `research.html` (DOIs that exist in `publications.js`).
- Alumni placements on Contact: generated from the last column of `AL` in `people.js`.
- Research media: one `<figure>` per section in `research.html`; clips live in `media/research/` (H.264 MP4 plus a poster JPEG each).
- Hero video: `media/hero.mp4` (720 px wide) for larger screens and `media/hero-phone.mp4` (540 px, about a third of the size) for screens up to 600 px wide. If the clip changes, re-encode both; the phone version came from `ffmpeg -i media/hero.mp4 -vf scale=540:-2:flags=lanczos -c:v libx264 -preset slow -crf 28 -pix_fmt yuv420p -an -movflags +faststart media/hero-phone.mp4`. Videos stay still for visitors who ask for reduced motion or have data saver on.

To update the site, edit the files, commit, and push to `main`; GitHub Pages republishes within a minute or two.

The `CNAME` file tells GitHub Pages to serve the site at www.multiphasecfd.com. The domain is registered with Wix, whose DNS points `www` (CNAME) at desjardi.github.io and the bare domain (A records) at GitHub's Pages servers.

`.nojekyll` tells GitHub Pages to serve the files as they are, without running Jekyll.

`gallery.html` only redirects the old site's `/gallery` address to Research.

`llms.txt` is a plain-text summary of the lab for AI assistants and search tools (format: https://llmstxt.org): what the lab does, the main pages, NGA2 and its agent guide, and the key papers. Update it when the research areas, the relevant papers on Research, or the NGA2 links change.

`splash.html`, `splash.js` and `splash-sim.js` (Make a splash): a 2-D two-phase flow solver (geometric VOF with PLIC interfaces and fitted curvature, NGA2-style momentum, a multigrid-preconditioned pressure solve) for water and air in a 10 cm tank, played 4 times slower than real time. The solver runs in a Web Worker (`splash-sim.js`) on its own thread and clock, so nothing the page does can slow it; the page (`splash.js`) draws the tank it sends, grows drops and bubbles at the pointer, and passes on the viscosity and surface-tension sliders and the tilt.

`fluidize.html`, `fluidize.js` and `fluidize-sim.js` (Fluidize it; the physics runs in a Web Worker, `fluidize-sim.js`, on its own thread and clock, so nothing the page does can slow it; the page draws what it sends): air blown up through about 2,600 glass beads (1.5 mm) in a column 10 cm wide and 18 cm tall, in two dimensions (a slab one bead thick). The beads are soft spheres with friction (discrete elements); the air is a simplified volume-filtered Euler–Lagrange model on 3.6 mm cells: its inertia is neglected, so its pressure follows from mass conservation and Gidaspow's drag (Ergun when packed, Wen and Yu when dilute), solved by conjugate gradients every 8 bead steps, and each bead feels the pressure gradient and the drag. The slider sets the air speed through the distributor (up to `U_MAX`, about twice minimum fluidization, which the page computes from Ergun); pressing and holding blows extra air in at the finger through a 1 cm opening (`JET_W`), at up to 10 m/s (`JET_MAX`, the default) set by its own slider: the air the whole distributor passes at 1 m/s; tilt steers gravity on phones. Plays in real time when the device keeps up (`SLOW`): the worker catches up with real time in slices of at most 10 ms and drops any backlog over 50 ms, so a slower device runs slower, as the corner shows; `?debug` adds the frame rate and the cost per step. Unlisted (not in the menu or sitemap, `noindex`) until it is reviewed.

`404.html` is what GitHub Pages shows for any address that has no page, so its links all start with `/`. It suggests the page the address most likely meant (for example People for `/team`) and records the visit in GoatCounter as `404/<address>`, which shows which old links people still follow.

`ligament.html` and `ligament.js` compare how three methods break a stretched ligament (standard VOF, adaptive reconstruction, adaptive reconstruction with a sub-grid breakup model), in three synced 3D views built with three.js. The shapes are a placeholder generated from simple rules, so the page is unlisted (not in the menu or sitemap, `noindex`). To use real results, replace `state()` and `buildLiquid()` in `ligament.js` with interface surfaces exported from NGA2 for each method, mesh and pull step, then remove the placeholder note and `noindex`, and add the page to the menu and sitemap.

`crack.html` and `crack.js` (Crack it): press anywhere to place a little slingshot, pull back and let go to fire a steel ball at a disk hanging from a clamp on two wires. It runs on the graphics processor with WebGPU (Chrome or Edge, Safari 26 or later; other browsers get a message): the disk is a 2-D peridynamic solid with a model similar to the lab's solver (an ordinary state-based linear solid in plane strain, a horizon of 3h with a tapered influence function, bonds that break for good past a critical stretch with 15% scatter, a light dashpot on each bond, soft-sphere contact, velocity-Verlet steps), about 7,800 points 0.3 mm apart, computed live with gravity on every point, contact between all pieces, the clamp (2.5 times the disk's mass) swinging on its wires and the balls, all on one clock 4 times slower than real time (`SLOW`; slower if the GPU cannot keep up). Five compute passes per step (drift and contact binning, bond breaking and dilatation, forces with contact checked at every point, the clamp and balls with a 256-thread reduction, each point emptying the bin it used) and a render pass that draws straight from the GPU's buffers; the points are read back every 12 frames for the aiming line and the count of broken bonds. The forces on the balls are added up in fixed point with integer atomics, because Safari's shader compiler cannot compile `atomicCompareExchangeWeak`. Each frame takes as many steps as keep the pace, capped by how the GPU keeps up (frames late against the median interval, or more than two frames of work queued); `?debug` shows the frame rate, steps per frame and the GPU's turnaround. If the GPU refuses a shader or pipeline, the tank says so, with the compiler's error, instead of staying blank. The materials are stand-ins chosen so the whole event fits one clock: glass-like (E = 0.3 MPa, so its waves travel at about 10 m/s instead of glass's 5 km/s, breaking at 2.5% stretch), tough (E = 0.1 MPa, breaking at 12%) and jelly (E = 2 kPa); each is set by E, ν, density, breaking stretch and damping in `MAT` at the top of `crack.js`. The band of the disk within 7.5 mm of the clamp is up to three times stronger (`GRIP`), fading out with depth: the swing bends the disk most at the clamp's edge, which otherwise cracked first on every shot. Unlisted (not in the menu or sitemap, `noindex`) until it is reviewed.

Visits are counted with GoatCounter (no cookies, no personal data): one script tag at the end of each page; the dashboard is at https://desjardi.goatcounter.com. Make a splash also reports a few interactions as events, each at most once per visit.
