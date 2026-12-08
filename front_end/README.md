# LUMORA — See beyond sight

Standalone portfolio frontend for the existing blind-guidance AI project. All
website code and assets live in `front_end/`; the Python AI implementation stays
in `Service/`. This frontend does not modify the AR application's protocol.

## Run locally

Requirements: Node.js 22.12+ (verified with Node 24.19) and npm.

```powershell
cd D:\backend_algorithm_blind_person_guidance\front_end
npm install
npm run dev
```

Open **http://127.0.0.1:5173/**. The showcase works without Python or Ollama.
Use **Experience LUMORA** for instant guest entry, or **Enter workspace** for a
demo identity form. No password, account server or real authentication is used.
Your demo name/email stay in session storage in that browser tab. Preferences
and at most 20 session summaries stay in local storage; no image/audio history
is persisted. Use Session history → Clear history to remove summaries.

## What is included

- Product website with local PICO 4 imagery, responsive navigation, pipeline
  explanation and a clear invitation into the workspace.
- Demo sign-in, personal greeting and responsive workspace navigation.
- Clearly labelled showcase scenes: city, indoor and open walkway. Their photos,
  boxes and guidance are illustrative, not actual detector outputs.
- Start, pause, resume and end controls; scene switching; fresh-response replay;
  optional autoplay; response age; vicinity lists; measured live response time.
- Real image-upload test and browser-camera WebSocket client.
- Local session summaries and JSON export, connection guide and HTTP reachability
  check, audio test, larger guidance text and stronger contrast preferences.
- Chinese/English showcase speech using the browser's installed voices. Live
  guidance plays the returned WAV and uses the backend's configured language.

For a portfolio recording: open the home page, enter as guest, choose Showcase,
start a session, and select scenes. Enable autoplay if desired. The simulated
label remains visible so recordings do not imply a live model evaluation.

## Connect the real AI service

Start the existing Python service and Ollama separately, as documented in the
repository README. The frontend never starts, downloads or changes AI models.

**Image upload:** leave HTTP service base empty in Preferences. Vite proxies
`/algorithm/...` to `http://127.0.0.1:8888` so the backend needs no CORS changes.
Choose Upload image, select JPEG/PNG/WebP up to 7 MiB, then Analyze image. Backend
decoding/pixel limits and inference limits still apply.

For a backend on another computer, copy `.env.example` to `.env.local`, change
`LUMORA_API_TARGET`, then restart Vite. You can alternatively specify a direct
HTTP base in the workspace, but cross-origin requests need server CORS support.
The service check uses `/openapi.json`; it checks HTTP reachability and route
presence only, not GPU/Ollama/model readiness.

**Live camera:** set the WebSocket URL to `ws://127.0.0.1:8766/`, or your server's
LAN address, allow camera access, and start. The client sends exactly:

```json
{ "image": "<base64 JPEG>", "mode": "detection", "send_time": 1710000000000 }
```

It ignores existing heartbeat messages and uses existing response keys: `audio`,
`text_command`, `imp_image_info`, `other_image_info`, `resized_image`, and
`mode_selection`. At most one frame awaits inference at a time. Pausing, ending,
switching sources or leaving the workspace stops tracks and closes the socket.
No microphone permission is requested. HTTP upload responses retain their
current shape; the dedicated medicine route is not used by this UI.

Port **8888 is HTTP** and **8766 is WebSocket**. The preferences form catches
the port mismatch that produces HTTP 403 during a WebSocket handshake.

Camera access requires localhost or HTTPS. A deployed HTTPS frontend needs
`wss://` and an appropriate API reverse proxy. `npm run preview` serves the built
static site; it does not include the development API proxy. Configure same-origin
`/algorithm` and `/backend` routing at your host or set `VITE_API_BASE` at build
time for a CORS-enabled service.

## Glasses integration boundary

PICO 4 continues using the AR engineer's app and existing backend connection.
This workspace submits its own frames; it does not mirror the glasses' session,
pair with hardware, or remotely start/pause the AR app. Mirroring needs a separate
subscription channel and agreement with the AR engineer. Device status is never
shown as connected solely because the portfolio site is open.

## Development and verification

```powershell
npm run build
npm run typecheck
npm run format:check
npm test
```

Playwright uses the installed Chrome at
`C:/Program Files/Google/Chrome/Application/chrome.exe`. Set `CHROME_PATH` for
another installation. No browser download is required. Browser tests fake the
external HTTP/WebSocket responses and camera device; they exercise UI behavior,
forms, source cleanup, payload contracts, responsive viewports and automated
axe WCAG AA checks. They do not establish real detector/LLM accuracy or verify
physical PICO hardware, actual camera quality or audible output on the glasses.

Verified for this implementation: `npm run build`, `npm run typecheck`,
`npm run format:check`, all **10 Playwright tests**, and `git diff --check` pass.
Desktop (1440px), tablet (900px) and mobile (390px, plus a 360px navigation check)
were exercised in installed Chrome; landing/workspace screenshots were visually
inspected. The home, demo-entry and live-workspace states passed automated axe
WCAG A/AA checks. This is not a full accessibility certification. The actual
Python AI server was not listening on port 8888, so real model inference through
this UI remains unverified; failure states and existing payload contracts passed.

Screenshots/traces appear under ignored `test-results/`; the normal production
build is in ignored `dist/`. There is no production deployment or real account
infrastructure. Visual design respects reduced motion and keyboard focus.

## Structure

```text
front_end/
  public/          Local images, fonts, favicon, asset attribution
  src/components/  Product page, demo entry, workspace UI
  src/hooks/       Session/transport/audio lifecycle
  src/lib/         Backend contract and browser storage helpers
  src/data/        Explicitly simulated showcase content
  tests/           Playwright browser regression tests
```

See [public/ASSETS.md](public/ASSETS.md) for image/font sources. The imagery is
attributed to its owners; LUMORA is an independent concept, with no claimed PICO
affiliation or endorsement. Replace product imagery with your own photographs if
you need independently cleared assets for commercial promotion.
