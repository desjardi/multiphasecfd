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

`crack.html` and `crack.js` (Crack it): press anywhere to place a little slingshot, pull back and let go to fire a 2 mm steel ball at a disk hanging on two wires from a clamp (2.5 times the disk's weight). The disk is a 2-D peridynamic solid with a model similar to the lab's solver: an ordinary state-based linear solid in plane strain, a horizon of 3h with a tapered influence function, bonds that break for good past a critical stretch set by the fracture energy (with 15% strength scatter), clamped points moving with the clamp, soft-sphere contact, light damping of the fastest vibrations, velocity-Verlet steps. The simulation never pauses. Glass and acrylic run on two clocks: the ball, the swinging disk and the pieces are rigid bodies under gravity, played 15 times slower than real time (`SLOW`); a strike faster than the material's `vb` (the slowest ball that breaks bonds, measured with the solver) drops into bullet time, computed with the solver until the breaking has nearly stopped, after which the pieces still held by the clamp (linked only through points that kept most of their bonds) become the hanging body, with the impulse the clamp took, and the others fly off and fall; slower strikes bounce (`BOUNCE`). Jelly (E = 2 kPa) is soft enough to compute live all the time, at the same 15 times: gravity on every point, the clamp taking its points' load and moving on its wires, a fast ball shortening the step (the clock slows) and stiffening its own contact. Materials are set by E, ν, density, K_IC, damping and `vb` at the top of `crack.js`; the slingshot's speeds by `V_MIN`, `V_MAX` and `PULL`. It is unlisted (not in the menu or sitemap, `noindex`) until it is reviewed.

Visits are counted with GoatCounter (no cookies, no personal data): one script tag at the end of each page; the dashboard is at https://desjardi.goatcounter.com. Make a splash also reports a few interactions as events, each at most once per visit.
