# Portfolio frontend acceptance criteria

- [x] All frontend work is isolated in front_end; existing AI/AR protocol unchanged.
- [x] Product landing page, actual PICO 4 images, technology/product/experience sections.
- [x] Responsive, keyboard-operable demo entry and personal workspace.
- [x] No account backend/password management; demo identity is clearly labelled.
- [x] Simulated showcase can run without backend and shows no fake live metrics.
- [x] Session controls, response text, audio controls, vicinity objects and timeline.
- [x] Real image upload and camera frame protocol with loading/failure/retry states.
- [x] Pause/end/source switch/unmount clean up media/socket/request resources.
- [x] Preferences, service reachability, audio test, summary export/clear.
- [x] Desktop/tablet/mobile layout and automated accessible contrast checks.
- [x] Type checking, production build and browser interaction tests.
- [ ] Live AI endpoint verification: backend was not running during frontend checks.
- [ ] Physical PICO session mirroring/control: intentionally outside this implementation.

Design: editorial dark olive/charcoal surfaces, electric lime accents, Space
Grotesk headings and Manrope body text, local product photography, restrained
motion. Product identity: LUMORA — See beyond sight.

Known boundaries: demo identity only; HTTPS/CORS/proxy configuration is a hosting
concern; browser speech depends on installed voices. No deployment or Git publish.

Verification complete: production build, TypeScript, Prettier, ten Chrome browser
tests (including axe checks), and whitespace validation pass. Responsive landing
and workspace screenshots were inspected at desktop/tablet/mobile sizes. The
development preview is available at http://127.0.0.1:5173/ while Vite is running.
