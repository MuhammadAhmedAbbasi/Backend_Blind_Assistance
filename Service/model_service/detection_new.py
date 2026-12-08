import asyncio
import base64
from collections import OrderedDict
import logging
import os
import time
from pathlib import Path

import cv2

from Service.common.image_input import decode_image
from Service.common.image_processing_return import ImageProcessingReturn
from Service.common.inference import InferenceGate
from Service.common.medicine_catalog import NO_MATCH, NOTHING_DETECTED, SUPPORTED_MEDICINES
from Service.common.safety import LIMITS, StaleFrameError
from Service.common.save_image import save_image
from Service.config import (
    mode, file_suffix, file_prefix, file_directory, drug_detection_mode,
    blind_guidance_mode, save_debug_images,
)

logger = logging.getLogger(__name__)


class BlindDetection:
    def __init__(self, *, detection_model=None, guidance_model_chinese=None,
                 guidance_model_english=None, intelli=None, perscription_model=None,
                 tts_model=None):
        # Initialize native models only inside the protected worker, when needed.
        self.detection_model = detection_model
        self.guidance_model_chinese = guidance_model_chinese
        self.guidance_model_english = guidance_model_english
        self.intelli = intelli
        self.perscription_model = perscription_model
        self.tts_model = tts_model
        self._audio_cache = OrderedDict()
        self._audio_cache_bytes = 0
        self._audio_cache_backend = tts_model

    def _load_detection_models(self):
        if self.detection_model is None:
            from Service.models.detection_model import DetectionLogic
            self.detection_model = DetectionLogic()
        if self.guidance_model_chinese is None:
            from Service.models.guidance_model_chinese import GuidanceModelChinese
            self.guidance_model_chinese = GuidanceModelChinese()
        if self.guidance_model_english is None:
            from Service.models.guidance_model_english import GuidanceModelEnglish
            self.guidance_model_english = GuidanceModelEnglish()

    def _load_medicine_models(self):
        if self.intelli is None:
            from Service.models.intelligent_drug_detection import IntelligentDrugDetection
            self.intelli = IntelligentDrugDetection()
        if self.perscription_model is None:
            from Service.models.medicine_model_chinese import MedicineModelChinese
            self.perscription_model = MedicineModelChinese()

    def _speech(self, text):
        # Called only from the serialized inference worker. Cache the final
        # audio, never image/OCR/detection results or decisions about a new frame.
        if self.tts_model is None:
            from Service.models.tts_model import TTS
            self.tts_model = TTS()
        if self._audio_cache_backend is not self.tts_model:
            self.clear_audio_cache()
        cached = self._audio_cache.get(text)
        if cached is not None:
            self._audio_cache.move_to_end(text)
            return cached[0]
        audio, _ = self.tts_model.text_to_speech_and_show_bytes(text)
        if not audio:
            raise RuntimeError("Speech synthesis failed")
        entry_bytes = len(text.encode("utf-8")) + len(audio)
        if (LIMITS.max_cached_audio_entries > 0
                and entry_bytes <= LIMITS.max_cached_audio_bytes):
            while self._audio_cache and (
                len(self._audio_cache) >= LIMITS.max_cached_audio_entries
                or self._audio_cache_bytes + entry_bytes > LIMITS.max_cached_audio_bytes
            ):
                _, (_, removed_bytes) = self._audio_cache.popitem(last=False)
                self._audio_cache_bytes -= removed_bytes
            self._audio_cache[text] = (audio, entry_bytes)
            self._audio_cache_bytes += entry_bytes
        return audio

    def clear_audio_cache(self):
        """Call inside the inference worker after changing speech settings."""
        self._audio_cache.clear()
        self._audio_cache_bytes = 0
        self._audio_cache_backend = self.tts_model

    def _image_processing_sync(self, image_path: str = None, image_bytes: bytes = None,
                               glasses_mode: str = "detection") -> ImageProcessingReturn:
        if glasses_mode not in {blind_guidance_mode, drug_detection_mode}:
            raise ValueError("Invalid Mode Selected. Please choose 'detection' or 'Drug_detection'.")
        if (image_bytes is None) == (image_path is None):
            raise ValueError("Provide exactly one image source")
        if image_path is not None:
            with Path(image_path).open("rb") as source:
                image_bytes = source.read(LIMITS.max_upload_bytes + 1)
        img = decode_image(image_bytes)
        if glasses_mode == blind_guidance_mode:
            self._load_detection_models()
            resized_frame, depth_vis, outside_vicinity, inside_vicinity = self.detection_model.process_frame(img)
            if save_debug_images:
                save_dir_path = Path(__file__).resolve().parents[2] / file_directory
                save_image(resized_frame, os.fspath(save_dir_path), file_prefix)
            success, encoded_image = cv2.imencode(file_suffix, resized_frame)
            if not success:
                raise RuntimeError("Unable to encode processed image")
            resized_image_base64 = base64.b64encode(encoded_image).decode('utf-8')
            guidance_models = {
                'ZH': self.guidance_model_chinese,
                'EN': self.guidance_model_english,
            }
            model = guidance_models.get(mode)
            if model is None:
                raise RuntimeError("Invalid guidance language configuration")
            guidance_result = model.invoke(inside_vicinity, outside_vicinity)
            guidance_audio_bytes_base64 = self._speech(guidance_result)
            return ImageProcessingReturn(
                audio_bytes=guidance_audio_bytes_base64,
                answer=guidance_result,
                imp_image_info=inside_vicinity,
                other_image_info=outside_vicinity,
                resized_image=resized_image_base64,
                mode_selection=glasses_mode,
                medicine_info=None,
            )

        self._load_medicine_models()
        medicine_name, ocr_detection = self.intelli.invoke(img)
        # Defense at the orchestration boundary too: no unsupported name reaches lookup.
        if medicine_name == NOTHING_DETECTED:
            medicine_info = '未检测到药物，请将药物放在摄像头前以获得清晰的视图'
        elif medicine_name not in SUPPORTED_MEDICINES:
            medicine_name = NO_MATCH
            medicine_info = '无法可靠确认药品名称，请核对包装并咨询药师。'
        else:
            medicine_info = self.perscription_model.invoke(medicine_name)
        medicine_audio_bytes_base64 = self._speech(medicine_info)
        return ImageProcessingReturn(
            audio_bytes=medicine_audio_bytes_base64,
            mode_selection=glasses_mode,
            medicine_info=medicine_info,
            ocr_detection=ocr_detection,
            medicine_name=medicine_name,
        )

    async def image_processing(self, *, image_path: str = None, image_bytes: bytes = None,
                               glasses_mode: str = "detection", expires_at=None,
                               is_superseded=None) -> ImageProcessingReturn:
        def process_current_frame():
            if ((expires_at is not None and time.monotonic() >= expires_at)
                    or (is_superseded is not None and is_superseded())):
                raise StaleFrameError("Frame expired or was superseded")
            result = self._image_processing_sync(image_path, image_bytes, glasses_mode)
            if expires_at is not None and time.monotonic() >= expires_at:
                raise StaleFrameError("Frame expired during inference")
            return result

        return await _INFERENCE_LIMIT.run(process_current_frame)


_INFERENCE_LIMIT = InferenceGate()
blind_algo = BlindDetection()
