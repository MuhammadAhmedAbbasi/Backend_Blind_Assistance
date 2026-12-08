"""Check compressed size and dimensions before OpenCV allocates pixels."""

import io
import warnings

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from Service.common.safety import LIMITS


def decode_image(image_bytes: bytes, limits=LIMITS):
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ValueError("Image data must contain a nonempty image")
    if len(image_bytes) > limits.max_upload_bytes:
        raise ValueError("Image exceeds the upload size limit")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(image_bytes)) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Supported image formats are JPEG, PNG and WEBP")
                width, height = image.size
                if width <= 0 or height <= 0 or width * height > limits.max_image_pixels:
                    raise ValueError("Image exceeds the decoded pixel limit")
                image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("Unable to decode image") from exc
    try:
        image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError("Unable to decode image") from exc
    if image is None:
        raise ValueError("Unable to decode image")
    if image.shape[0] * image.shape[1] > limits.max_image_pixels:
        raise ValueError("Image exceeds the decoded pixel limit")
    return image


async def read_upload(file, limits=LIMITS):
    image_bytes = await file.read(limits.max_upload_bytes + 1)
    if len(image_bytes) > limits.max_upload_bytes:
        from fastapi import HTTPException
        raise HTTPException(status_code=413, detail="Image exceeds the upload size limit")
    return image_bytes
