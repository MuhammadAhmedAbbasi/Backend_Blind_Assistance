# Service safety changes

Branch: fix/service-high-risk. Scope: high-risk findings from the Service review,
with WebSocket integration names and message shapes retained.

## Acceptance criteria and implementation

| Risk | Implemented behavior | Regression coverage in project_testing.py |
| --- | --- | --- |
| Empty detections / unsafe movement text | Restored LLM analysis of both vicinity lists; bounded structured output, Chinese language checks and stop fallback on failure | Both lists/all fields delivered, empty-scene LLM invocation, model response to TTS, invalid/offline fallback |
| Dropped obstacle classes | Keep all YOLO classes and pass the configured confidence into inference | Chair/suitcase and threshold checks |
| Broken medicine lookup | Search every catalog record; portable package-relative path | All seven names, unknown name, exact stored doses/warnings |
| Invented medicine names/facts | Confidence >= 0.8, exact name in one OCR observation, enum validation, model answer must match observed candidate; facts rendered from catalog | Empty, low-confidence, injected, ambiguous, unsupported and malformed output |
| Unbounded LLM requests | Navigation and OCR verifier have 15-second HTTP timeouts, temperature zero, and 192/64-token output bounds respectively | Client configuration, parse failure and timeout |
| Stale frames | Separate receiver and inference tasks; one newest pending frame; 5-second age budget measured by server clock | Real loopback first/newest frames, expired/superseded checks |
| Cancellation races | Worker owns shared permit until actual completion; shield from caller cancellation | Cancellation, deadline, queue timeout, capacity recovery |
| Resource exhaustion | 7 MiB compressed image, 8 million pixels before OpenCV decode, bounded HTTP bodies, 4 pending inference calls, 16 HTTP requests and 16 WS clients | Image/body limits, HTTP overload, inference capacity and WS connection limit |
| Client access | Authentication intentionally unchanged at the user's request | Existing clients connect without credentials |

## Integration decisions

- Existing WebSocket variable names, response keys, modes, heartbeat interval,
  max message size and port are retained. Handler scheduling changes internally.
- Existing HTTP response shapes are retained, including the dedicated medicine
  route's audio_bytes key. Error statuses now distinguish input (400), size (413),
  overload (503), and inference deadline (504).
- The user's explicit requirement is to keep LLM navigation analysis. Both vicinity
  lists with IDs, depth, left/right zones and boxes are sent on every frame, even
  when empty. The configured qwen2.5:3b model generates the action and complete
  speech text; Python no longer selects directions using box geometry. Prompt
  version vicinity-navigation-v1 asks for path confirmation before straight travel
  or bypass. Schema/language checks and an occupied-vicinity straight-action guard
  validate output; invalid/offline/timeout results use a logged stop fallback.
- Chinese input names and zones are localized in copies, including all 80 default
  COCO labels, with 障碍物 for unknown names. The LLM is instructed to group
  repeated categories and produce all-Chinese speech; English text is rejected.
  Raw detector metadata and WebSocket fields remain unchanged.
- Medicine descriptions include all nonempty stored fields, preserving dosage,
  contraindications and warnings. This can produce longer audio.
- OCR evidence must contain an exact full medicine name in one high-confidence
  observation. Split or misspelled names fail closed rather than being guessed.
- Native models are loaded lazily inside the serialized worker. An invalid image
  or an API import does not initialize the model stack.

## Verification

Run from the repository root:

```powershell
.\beijing_env\Scripts\python.exe project_testing.py
.\beijing_env\Scripts\python.exe -m compileall -q Service project_testing.py
git diff --check
```

The safety implementation's default suite passed all 25 tests. Compileall and git diff --check also
passed. The suite uses real HTTP/ASGI and loopback WebSocket transports, with
fake native models and provider responses. No external network or downloads.
Use the opt-in --live-image command in README to check a running real deployment.

A separate native smoke check passed on a synthetic blank image through HTTP and
loopback WebSocket using installed YOLO/depth models and Windows TTS, with valid
nonempty WAV outputs. This checks integration, not navigation accuracy.

The saved live_integration function also passed against real loopback HTTP and
WebSocket servers using the native detection/TTS stack. A preceding cold-start
attempt exceeded its external 80-second harness limit and was terminated; the
retry passed. A diagnostic traceback on the retry showed native YOLO model
fusion still running after 20 seconds. Cold-start duration is variable; no
latency guarantee or benchmark conclusion is claimed.

The subsequent performance change adds bounded reuse of exact-text audio only.
Every frame still runs detection/OCR, and changed text is synthesized afresh.
Benchmark evidence and workload limits are in benchmarks/README.md; regression
coverage for freshness, cache eviction, memory bounds and failures is in
project_testing.py. The expanded 33-test suite, compilation, whitespace checks,
and WebSocket variable-name compatibility check passed.

After the action-guidance clarification and Chinese-label fix, all 42 tests pass.
They cover empty scenes, conditional side bypass, center/mixed/invalid geometry,
all spoken name mappings, repeated categories, and real HTTP/loopback WebSocket
delivery to the speech boundary with original metadata labels preserved. Native
Windows TTS also produced nonempty WAV files for empty, left-obstacle, and central
repeated-table examples with simulated detector output. This validates synthesis
and integration; acoustic playback on glasses and real-world route decisions have
not been verified by these checks.

After the user's explicit request to restore the LLM, the updated 48-test suite
passes. Model boundaries are mocked; a separate transport-contract test exercises
the real ChatOllama adapter's JSON request/schema and response parsing. Both lists,
all detector fields, empty-frame invocation, fresh per-frame model calls, original
metadata, response-to-speech delivery, and offline/invalid-output fallbacks are
covered. Compilation and whitespace checks pass. Live model quality/latency remains
unverified for this restoration, as explained below.

A native medicine HTTP smoke check also passed using a synthetic Chinese label,
cached EasyOCR models (downloads disabled), local qwen2.5:3b verification, catalog
lookup and Windows TTS. The returned name matched the observed label, the stored
dosage was preserved verbatim, and the WAV was nonempty. This is not a clinical
or real-package OCR accuracy evaluation.

## Remaining limits

- Authentication is outside scope at the user's request. Existing clients
  continue to connect without credentials. Resource limits apply to both transports.
- Restoring the LLM adds per-frame generation latency. Historical 65 ms audio-cache
  measurements excluded navigation LLM inference and are not current full-pipeline
  results. Live frames keep the five-second age budget; slow or cold model calls
  can expire. The benchmark now measures the LLM separately and rejects fallbacks.
- No live navigation model verification was possible for this restoration: local
  Ollama was not listening, and automatic approval review blocked starting it
  (reason: blocked by policy). Mocked integration uses the real Ollama adapter
  with a fake HTTP transport to verify request/response serialization.
- Python cannot safely terminate a native inference thread. A timed-out worker
  retains its permit; a permanently hung native library requires process restart.
  Other requests receive bounded timeout/overload errors. Process isolation is
  a future architectural change.
- Initial native model loading may exceed the live frame age budget; resend a
  fresh frame after warmup. The REST response budget is 60 seconds.
- Object detection still cannot identify every hazard or establish physical path
  clearance. Depth calibration, realistic OCR and navigation evaluation remain.
- The local medicine catalog is unchanged and has not received clinical review.
- The separate WS listener still requires a single Uvicorn worker. Other medium
  findings from the review are outside this change.
- No commit, push, merge or deployment is included.
