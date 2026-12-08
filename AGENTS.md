# Project engineering guidance

- Python 3.10+, FastAPI HTTP routes under Service/api, standalone websockets
  listener managed by Service/main.py, orchestration in Service/model_service.
- Native detection/OCR/TTS components are lazy dependencies. Keep their full
  worker lifetime behind the shared InferenceGate, including caller cancellation.
  Do not release capacity merely because an HTTP/WS response timed out.
- Preserve the existing WebSocket field names, mode values, port 8766,
  HEARTBEAT_INTERVAL, client_queues and device-facing response shape.
- Preserve the navigation LLM stage explicitly requested by the user. Send both
  vicinity lists with IDs, depth, zones and boxes on every frame, including empty
  scenes. The LLM's validated response goes to TTS; do not replace its direction
  analysis with Python geometry rules. Invalid/offline responses use a stop
  fallback, not a movement planner. Prompt for path confirmation before cautious
  straight travel/bypass; never claim detections prove clearance. Chinese input
  labels/zones are localized in copies without changing raw detection metadata.
  Medicine names need high-confidence, exact OCR evidence;
  spoken medicine facts come directly from the local catalog.
- Resource limits live in Service/common/safety.py. Authentication is outside
  this task at the user's request; preserve existing client access.
- Audio may be reused only for exact matching text and the same TTS backend.
  Never cache frame detections, OCR results, or navigation decisions. Keep cache
  memory bounded. Clear the cache inside the worker after speech settings change.
- Model checkpoints and native dependencies are external setup described in README.
  Do not download models or contact external inference services in regression tests.
- Existing environment: beijing_env/Scripts/python.exe. Requirements are UTF-16;
  preserve that encoding when editing the dependency list.
- Verification commands (PowerShell, repository root):
  - .\beijing_env\Scripts\python.exe project_testing.py
  - .\beijing_env\Scripts\python.exe -m compileall -q Service project_testing.py
  - .\beijing_env\Scripts\python.exe -m compileall -q project_benchmark.py
  - git diff --check
- project_testing.py uses unittest, real FastAPI/ASGI and loopback WebSocket
  transports with fake native/provider boundaries. Live model or hardware
  verification is separate and must be reported explicitly.
- project_benchmark.py measures one synthetic native workload including the
  configured Ollama navigation call, with cold/warm results separated. Use
  --disable-audio-cache for the control. LLM fallbacks fail the benchmark. Never
  present old LLM-free cache-hit timings as current full-pipeline latency.
