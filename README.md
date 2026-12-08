# Blind Assistance Backend

Backend services for an assistive vision system. The service accepts camera frames, detects nearby obstacles, generates navigation guidance, performs medicine recognition, and returns text, structured metadata, and optional audio.

## Capabilities

- YOLO object detection and Depth Anything V2 depth estimation.
- Chinese and English LLM action guidance using both vicinity lists, with localized spoken object names.
- Medicine OCR and medicine-information lookup.
- Text-to-speech audio responses.
- REST and WebSocket interfaces.
- CPU fallback when CUDA is unavailable.
- Bounded inference concurrency and latest-frame processing for live clients.

## Requirements

- Python 3.10 or later.
- NVIDIA GPU with a compatible CUDA/PyTorch installation is recommended.
- Ollama for navigation analysis and medicine-name verification.
- Depth Anything V2 and YOLO model files.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For NVIDIA systems, install the PyTorch build matching the installed CUDA runtime by using the official PyTorch selector.

## Model Setup

Place the model files in the directories expected by `Service/models/detection_model.py`. The default configuration expects:

```text
Models/
├── Depth-Anything-V2/
│   └── depth_anything_v2/
└── Depth-Anything-V2-Small/
    └── depth_anything_v2_vits.pth
```

The default YOLO weight is `yolo11x.pt`. Model names and paths are controlled by `Service/config.json`.

Install and start Ollama:

```powershell
ollama serve
ollama pull qwen2.5:3b
```

Update the Ollama URLs in `Service/config.json` when Ollama runs on another host.

## Configuration

Edit [Service/config.json](Service/config.json) for model names, Ollama URLs, image dimensions, confidence thresholds, language mode, and output locations. Generated files are kept under:

```text
runtime_data/
├── audio/
├── files/
└── images/
```

The directories are created automatically. Debug image output is disabled by default.

## Running

From the repository root:

```powershell
python Service\main.py
```

or:

```powershell
python -m Service.main
```

The service exposes HTTP on `http://localhost:8888` and WebSocket on `ws://localhost:8766`.

## REST API

### Blind guidance and medicine mode

`POST /algorithm/api/blind/detect/`

Multipart fields:

| Field | Required | Values |
|---|---:|---|
| `file` | Yes | Image upload |
| `glasses_mode` | Yes | `detection` or `Drug_detection` |

Example:

```powershell
curl.exe -X POST "http://localhost:8888/algorithm/api/blind/detect/" `
  -F "file=@sample.jpg" `
  -F "glasses_mode=detection"
```

### Dedicated medicine endpoint

`POST /algorithm/api/drug_detection/detect`

```powershell
curl.exe -X POST "http://localhost:8888/algorithm/api/drug_detection/detect" `
  -F "file=@medicine.jpg"
```

Responses contain base64 audio, text guidance, detection metadata, and optional medicine information.

## WebSocket API

Connect to `ws://localhost:8766` and send:

```json
{
  "image": "<base64 image>",
  "mode": "detection",
  "send_time": 1710000000000
}
```

Supported modes are `detection` and `Drug_detection`. The server sends periodic heartbeats. Live clients should send the newest frame; stale frames are dropped intentionally. The WebSocket message limit is 10 MB.

## Streamlit Test Client

The manual client is `Service/testing/testing.py`.

```powershell
pip install streamlit
streamlit run Service/testing/testing.py
```

It supports endpoint selection, timeouts, mode selection, JSON inspection, audio playback, and WAV download. Set `BLIND_API_URL` to provide a default endpoint.

## Docker

```powershell
docker build -t blind-assistance-backend .
docker run --gpus all -p 8888:8888 -p 8766:8766 blind-assistance-backend
```

For production GPU deployments, use an NVIDIA CUDA base image and provide model files and Ollama connectivity explicitly.

## Validation

```powershell
python -m compileall -q Service
```

Run the integration/regression suite:

```powershell
.\beijing_env\Scripts\python.exe project_testing.py
```

The suite checks real FastAPI and loopback WebSocket transports with native/provider boundaries mocked. It includes medicine lookup, conservative guidance, invalid inputs, upload/body limits, cancellation, timeouts, overload and latest-frame processing. No downloads or external inference calls are made.

To test a running deployment with real models and audio, opt in with an image:

```powershell
.\beijing_env\Scripts\python.exe project_testing.py --live-image path\to\sample.jpg --live-mode detection
```

Use --live-mode Drug_detection for medicine, and --http-url / --ws-url to select another deployment. The live check validates HTTP and WebSocket responses and nonempty WAV audio. Live calls send the specified image to the selected server.

Safety limits are defined in Service/common/safety.py: 7 MiB compressed images, 8 million decoded pixels, 4 pending inference calls, 5-second queue wait, 60-second response deadline, and 5-second live frame age. A native worker that exceeds its response deadline keeps its slot until it actually finishes.

Navigation preserves the LLM stage: image → detection/depth → inside/outside
vicinity lists with IDs, depth, left/right zones and bounding boxes → configured
Ollama model → validated Chinese/English action response → TTS. Every frame,
including an empty scene, is analyzed by the model. Python does not calculate a
replacement direction. The prompt asks for concise actions, consideration of both
lists, and path confirmation before cautious straight travel or bypass. Relative
depth is not metres and detections do not prove clearance. The structured model
output is checked for schema, language, and a straight action into an occupied
vicinity. Unavailable, timed-out or invalid responses use a logged stop-and-check
fallback. Chinese inputs use translated names such as 椅子 and 桌子 and localized
zones; output containing English names is rejected. Raw English labels/zones in
HTTP/WebSocket metadata remain unchanged. Unknown spoken labels fall back to
障碍物. Medicine matching requires an exact name in
high-confidence OCR; spoken facts retain local catalog wording and warnings.
See [SERVICE_SAFETY_REVIEW.md](SERVICE_SAFETY_REVIEW.md) for remaining limitations.

## Response-time optimization

The service reuses generated audio when the exact guidance/medicine text repeats.
It still decodes and processes every image and runs medicine OCR for each request.
The in-memory audio cache retains at most 16 entries and 8 MiB of text/base64 data;
failed or oversized audio is not retained. Replacing the TTS backend clears the
cache. If speech settings change in place, call `clear_audio_cache()` inside the
serialized inference worker. Cache limits are in `Service/common/safety.py`.

A historical repeated-blank-frame benchmark on the installed RTX 4070 SUPER
measured 274 ms median without the audio cache and 65 ms with it. Those samples
predate restoration of the navigation LLM and exclude its inference time: they
are not current full-pipeline response times. Audio reuse still avoids synthesis
when exact output text repeats, but every frame calls the navigation LLM. Initial
model loading, LLM analysis and synthesis of new text still take time. Live frames
retain their five-second freshness budget; slow/cold analyses can expire and need
a fresh frame after model warmup.
See [benchmarks/README.md](benchmarks/README.md) for raw samples and limitations.

To reproduce using the installed detection/depth/TTS stack:

```powershell
.\beijing_env\Scripts\python.exe project_benchmark.py --disable-audio-cache --output runtime_data/performance/before.json
.\beijing_env\Scripts\python.exe project_benchmark.py --output runtime_data/performance/after.json
```

This native benchmark uses a synthetic image and calls the configured Ollama
navigation model on every request. Start Ollama and install the configured model
first; missing/invalid model responses fail the benchmark. It does not download
checkpoints. Run the two commands sequentially on the same machine. The default
project_testing.py suite still mocks provider calls and performs no external inference.

## Operational Notes

- Inference workers retain a shared permit through cancellation and timeouts. Pending inference and active HTTP/WS clients are bounded.
- Blocking inference runs outside the async event loop.
- Invalid images return client errors; internal details remain in server logs.
- Existing clients continue to connect without authentication, as requested. Resource limits apply to both transports.
- Validate depth calibration and navigation behavior with real-world tests before safety-critical use.

## Project Layout

```text
Service/
├── api/                   REST routes
├── base_models/           Abstract model interfaces
├── common/                Shared helpers
├── handler/               WebSocket handling
├── model_service/         Inference orchestration
├── models/                Detection, OCR, guidance, and TTS
├── testing/               Streamlit test client
├── config.json            Runtime configuration
└── main.py                Application entry point
```

Review the licenses for YOLO, Depth Anything V2, EasyOCR, Ollama models, and downloaded checkpoints before redistribution or commercial deployment.

