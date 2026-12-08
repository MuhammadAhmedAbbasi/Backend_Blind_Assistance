"""Bounded native benchmark: python project_benchmark.py --output result.json.

Uses a synthetic blank frame, installed detection/depth/TTS and configured Ollama
navigation model. No downloads. Reports cold setup separately from repeated warm
requests. This measures one repeated-scene workload, not navigation accuracy or
production p95 latency. Compare on the same machine with unchanged model config.
"""

import argparse
import base64
from collections import defaultdict
import contextlib
from dataclasses import replace
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import statistics
import time
import wave

from PIL import Image

from Service.config import detection_model, depth_model, image_height, image_width, llm_model
from Service.models.guidance_model_chinese import PROMPT_VERSION
from Service.model_service import detection_new
from Service.model_service.detection_new import BlindDetection


def benchmark(repeats, disable_audio_cache=False):
    project_root = Path(__file__).resolve().parent
    for checkpoint in (
        project_root / "Models/detection_models" / detection_model,
        project_root / "Models/Depth-Anything-V2-Small" / depth_model,
    ):
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Install the local checkpoint before benchmarking: {checkpoint}")
    buffer = io.BytesIO()
    Image.new("RGB", (320, 240), "white").save(buffer, "PNG")
    content = buffer.getvalue()
    measurements = defaultdict(list)

    def timed(name, function):
        def invoke(*args, **kwargs):
            started = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                measurements[name].append((time.perf_counter() - started) * 1000)
        return invoke

    service = BlindDetection()
    load_models = service._load_detection_models
    instrumented_guidance = False

    def load_and_instrument():
        nonlocal instrumented_guidance
        load_models()
        if not instrumented_guidance:
            for guidance in (service.guidance_model_chinese, service.guidance_model_english):
                guidance.invoke = timed("guidance_llm_ms", guidance.invoke)
            instrumented_guidance = True

    service._load_detection_models = timed("model_setup_ms", load_and_instrument)
    service._speech = timed("speech_ms", service._speech)
    decode = detection_new.decode_image
    limits = detection_new.LIMITS
    if disable_audio_cache:
        detection_new.LIMITS = replace(limits, max_cached_audio_entries=0)
    detection_new.decode_image = timed("decode_ms", decode)
    answers = []
    try:
        for index in range(repeats + 1):
            started = time.perf_counter()
            result = service._image_processing_sync(image_bytes=content)
            if result.answer in {
                service.guidance_model_chinese.fallback, service.guidance_model_english.fallback,
            }:
                raise RuntimeError("Navigation LLM fell back; cannot record a successful benchmark")
            measurements["total_ms"].append((time.perf_counter() - started) * 1000)
            answers.append(result.answer)
            with wave.open(io.BytesIO(base64.b64decode(result.audio_bytes))) as audio:
                if audio.getnframes() <= 0:
                    raise RuntimeError("Empty audio in benchmark response")
            if index == 0:
                service.detection_model.process_frame = timed(
                    "detection_depth_render_ms", service.detection_model.process_frame
                )
    finally:
        detection_new.decode_image = decode
        detection_new.LIMITS = limits
    import torch

    cold = {key: values[0] for key, values in measurements.items()
            if key != "detection_depth_render_ms"}
    warm = {}
    for key, values in measurements.items():
        values = values if key == "detection_depth_render_ms" else values[1:]
        warm[key] = {
            "samples": values, "median": statistics.median(values),
            "min": min(values), "max": max(values),
        }
    return {
        "workload": "synthetic blank frame, 1 cold + repeated identical warm frames",
        "input_sha256": hashlib.sha256(content).hexdigest(),
        "warm_repeats": repeats,
        "audio_cache_enabled": not disable_audio_cache,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": importlib.metadata.version("ultralytics"),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "detection_model": detection_model, "depth_model": depth_model,
        "llm_model": llm_model, "prompt_version": PROMPT_VERSION,
        "processing_size": [image_width, image_height],
        "same_guidance_all_requests": len(set(answers)) == 1,
        "guidance_sha256": hashlib.sha256(answers[0].encode()).hexdigest(),
        "cold": cold, "warm": warm,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--disable-audio-cache", action="store_true",
                        help="Measure the uncached baseline without changing service code")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 50:
        parser.error("--repeats must be between 1 and 50")
    with contextlib.redirect_stdout(__import__("sys").stderr):
        results = benchmark(args.repeats, args.disable_audio_cache)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
