# Frontend guidance

- Scope: standalone React + TypeScript + Vite portfolio website. All frontend
  code stays here; do not move AI code into the website or change Service/ to
  accommodate a demo. Parent instructions and the user's AR integration boundary
  remain applicable.
- Routes use URL hashes (`#/`, `#/login`, `#/workspace`) for static hosting.
  Branding/design tokens live in src/styles.css. Use existing lucide icons and
  local images/fonts. Keep simulated scenes visibly labelled; never fabricate
  live latency, hardware connection status or model results.
- Login is a demo identity, not authentication. Use session storage for profile;
  persist preferences/session summaries only. Never persist frames or audio.
- src/lib/api.ts owns response parsing, upload validation and address validation.
  src/hooks/useGuidance.ts owns async lifecycle, media tracks, socket, timer and
  request cleanup. Preserve one in-flight camera frame and the existing wire keys.
- Showcase speech uses browser speech synthesis; real mode uses returned WAV.
  A language preference affects showcase only; live language is backend-controlled.
- Use semantic elements, labelled controls, visible focus, reduced-motion support,
  readable contrast and 360px+ responsive layouts. Check new interactions in a
  real browser. Avoid hiding layout defects with global horizontal clipping;
  decorative landing artwork alone may clip intentionally.
- Commands: npm run dev, npm run build, npm run typecheck,
  npm run format:check, npm test. Node 24.19 and npm 11 are available.
- Playwright uses installed Chrome with optional CHROME_PATH override. Network
  interception/fake camera test the contract; do not claim live AI/PICO verification.
- Keep assets attributed in public/ASSETS.md. Vite's development proxy avoids
  changing backend CORS. Production hosting needs its own reverse proxy.
