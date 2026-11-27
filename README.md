# multiphasecfd.com

Website of the Computational ThermoFluids Lab (Cornell MAE), served with GitHub Pages.

## Pages
- `index.html`: home (hero video, about, research areas, contact)
- `research.html`, `codes.html`, `people.html`, `publications.html`, `splash.html`, `contact.html`

Every page shares `style.css` and `site.js`. The header, navigation and footer are repeated in each page, so a change to the menu or footer has to be made in all seven pages.

## Editing content
- People and alumni: the arrays `PHD`, `MS` and `AL` in `people.js`.
- Headshots: `media/people/first-last.jpg` (for example `zonghao-zou.jpg`), square crops; anyone without a photo shows `placeholder.jpg` (Ezra Cornell).
- Publications: the array `P` in `publications.js`, one object per paper, newest first.
- Research media: one `<figure>` per section in `research.html`; clips live in `media/research/` (H.264 MP4 plus a poster JPEG each).

To update the site, edit the files, commit, and push to `main`; GitHub Pages republishes within a minute or two.

`.nojekyll` tells GitHub Pages to serve the files as they are, without running Jekyll.
