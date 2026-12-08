# Exact-text audio cache benchmark

These measurements use the installed YOLO11x, Depth Anything V2 small and Windows
TTS on an NVIDIA GeForce RTX 4070 SUPER. Python 3.10.0, PyTorch 2.7.1+cu126,
Ultralytics 8.3.170. Input is a synthetic 320 x 240 blank PNG resized by the
existing detector to 960 x 640. Concurrency is one, with one cold request followed
by five identical warm requests. The model checkpoints, dimensions, guidance text
hash and input hash match between runs. No inference/accuracy settings changed.

These historical samples predate the subsequent action-guidance/localization
updates and restoration of the navigation LLM. They exclude LLM inference and
establish the audio cache's benefit only for that recorded workload. They do not
describe current full-pipeline latency. The current benchmark calls the configured
Ollama navigation model and reports guidance_llm_ms separately; rerun with Ollama
running to measure the current pipeline. LLM fallbacks fail the benchmark.

| Processing stage | No audio cache, median ms | Cached audio, median ms |
| --- | ---: | ---: |
| Decode | 0.321 | 0.312 |
| Detection, depth and rendering | 65.973 | 63.846 |
| Speech | 206.475 | 0.004 |
| Total synchronous service call | 273.527 | 65.072 |

Total warm ranges: 269.271–298.380 ms uncached, 64.580–76.833 ms cached.
Cold calls: 4.463 seconds uncached, 4.422 seconds cached. Cold-call differences
are startup variability, not an established improvement. Initial profiling before
the cache implementation measured a similar 268.237 ms warm median, with
204.431 ms spent in speech.

The controlled warm median decreased by 76.2%, about 4.2 times faster on this
repeated-text workload. Raw samples: [before](audio_cache_before.json) and
[after](audio_cache_after.json). WAV outputs were checked for nonzero frames on
every request. Guidance text was unchanged.

## Reproduce

From the repository root, run sequentially:

```powershell
.\beijing_env\Scripts\python.exe project_benchmark.py --disable-audio-cache --output runtime_data/performance/before.json
.\beijing_env\Scripts\python.exe project_benchmark.py --output runtime_data/performance/after.json
```

The uncached control was collected with the cache disabled through the benchmark
flag; it does not require reverting service code. The cached sample was collected
immediately after implementing the cache, with the default cache enabled.

## Scope and correctness

- No HTTP/WebSocket serialization, queueing, network latency or client playback
  time is included. This is not a production p95/p99 benchmark or load test.
- A blank frame produces repeated identical guidance and therefore cache hits.
  New scene descriptions still require synthesis. Medicine OCR and Ollama costs
  are not measured here; no medicine latency claim is made.
- Safety checks and fresh per-frame detection/OCR remain in place. Only audio
  matching the exact final text is reused. The cache is bounded to 16 entries and
  8 MiB of text/base64 data, with LRU eviction. Python object overhead is additional
  and bounded by the entry count. No image or patient-specific request data is
  persisted by the cache.
- Failed audio is never cached; replacing the speech backend clears the cache.
  Call clear_audio_cache() inside the serialized worker when changing voice or
  speech settings on an existing backend. Catalog wording changes produce a new
  text key. Entries last until eviction, clearing, or process restart.
- Unit/HTTP integration tests verify cache hits still run detection/OCR and that
  changed scenes/medicines, eviction, oversized entries and failures behave correctly.
