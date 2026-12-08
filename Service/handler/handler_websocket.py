from Service.model_service.detection_new import blind_algo
import json
import base64
import websockets
import asyncio
import os

import logging
from collections import defaultdict, deque
import time
from Service.config import (
    audio_save_path, file_save_path, blind_guidance_mode, drug_detection_mode,
)
from Service.common.safety import (
    LIMITS, InferenceBusy, InferenceTimeout, StaleFrameError,
)
from Service.logs.log import logger
from datetime import datetime


HEARTBEAT_INTERVAL = 5


base_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

file_path = os.path.join(base_path, file_save_path)
audio_path = os.path.join(base_path, audio_save_path)

# Existing integration names and wire fields are intentionally retained.
client_queues = defaultdict(lambda: deque(maxlen=1))


async def send_heartbeat(websocket):
    while True:
        try:
            heartbeat_message = {
                "audio": None,
                'text_command': None,
                'imp_image_info': None,
                'other_image_info': None,
                'resized_image': None,
                'mode_selection': "Heartbeat",
                'medicine_info': None
            }
            message = json.dumps(heartbeat_message)
            await websocket.send(message)
        except websockets.exceptions.ConnectionClosed:
            break
        await asyncio.sleep(HEARTBEAT_INTERVAL)


async def blind_glasses_handler(websocket):
    heartbeat_task = None
    client_id = id(websocket)
    count = 1
    if len(client_queues) >= LIMITS.max_websocket_clients:
        await websocket.close(code=1013, reason="Connection capacity reached")
        return
    # Reserve a client slot before the first await.
    client_queues[client_id]
    frame_ready = asyncio.Event()
    frame_received_at = time.monotonic()
    receiver_task = None
    processing_task = None

    async def receive_messages():
        nonlocal count, frame_received_at
        async for data in websocket:
            try:
                my_own_start_T = time.monotonic()
                message = json.loads(data)
                if not isinstance(message, dict):
                    raise ValueError("Message must be a JSON object")
                start_t = message.get("send_time")
                if start_t:
                    try:
                        start_t = float(start_t)
                        if start_t > 1e12:
                            start_t /= 1000.0
                        latency_up = time.time() - start_t
                        logger.debug("Client-to-server latency: %.3fs", latency_up)
                    except (ValueError, TypeError, OverflowError):
                        logger.warning("Could not parse send_time")
                parsing_duration = time.monotonic() - my_own_start_T
                mode = message.get("mode", "default")
                if not isinstance(mode, str) or mode not in {blind_guidance_mode, drug_detection_mode}:
                    raise ValueError("Invalid mode selected")
                image_base64 = message.get("image")
                if not isinstance(image_base64, str) or not image_base64:
                    raise ValueError("No image data received")
                if len(image_base64) > 4 * ((LIMITS.max_upload_bytes + 2) // 3):
                    raise ValueError("Image exceeds the upload size limit")
                # Validate before replacing a valid pending frame.
                image_bytes = base64.b64decode(image_base64, validate=True)
                if not image_bytes:
                    raise ValueError("No image data received")
                if len(image_bytes) > LIMITS.max_upload_bytes:
                    raise ValueError("Image exceeds the upload size limit")
                client_queues[client_id].clear()
                client_queues[client_id].append(message)
                frame_received_at = time.monotonic()
                count += 1
                frame_ready.set()
            except json.JSONDecodeError:
                error_msg = "Invalid JSON format"
                await websocket.send(json.dumps({"error": error_msg}))
            except base64.binascii.Error:
                error_msg = "Invalid base64 image data"
                await websocket.send(json.dumps({"error": error_msg}))
            except (ValueError, TypeError) as e:
                await websocket.send(json.dumps({"error": str(e)}))

    async def process_messages():
        while True:
            await frame_ready.wait()
            frame_ready.clear()
            if not client_queues[client_id]:
                continue
            raw_message = client_queues[client_id].popleft()
            raw_count = count
            expires_at = frame_received_at + LIMITS.max_frame_age_seconds
            code_processing_time = time.monotonic()
            try:
                image_base64 = raw_message.get("image")
                image_bytes = base64.b64decode(image_base64, validate=True)
                raw_mode = raw_message.get("mode", "default")
                models_processing_start_time = time.monotonic()
                obstacles = await blind_algo.image_processing(
                    image_bytes=image_bytes,
                    glasses_mode=raw_mode,
                    expires_at=expires_at,
                    is_superseded=lambda: count != raw_count,
                )
                models_processing_end_time = time.monotonic() - models_processing_start_time
                gaojinwei_time = str(datetime.now())[11:23]
                response = {
                    "audio": obstacles.audio_bytes,
                    'text_command': obstacles.answer,
                    'imp_image_info': obstacles.imp_image_info,
                    'other_image_info': obstacles.other_image_info,
                    'resized_image': obstacles.resized_image,
                    'mode_selection': obstacles.mode_selection,
                    'medicine_info': obstacles.medicine_info,
                    "sending_time": gaojinwei_time
                }
                send_parse_time = time.monotonic()
                await websocket.send(json.dumps(response))
                end_overall = time.monotonic() - code_processing_time
                logger.debug("Inference %.3fs; response total %.3fs",
                             models_processing_end_time, end_overall)
            except StaleFrameError:
                # A newer pending frame will be processed on the next iteration.
                if not client_queues[client_id]:
                    await websocket.send(json.dumps({"error": "Frame expired; send a fresh image"}))
            except (InferenceBusy, InferenceTimeout, ValueError) as e:
                await websocket.send(json.dumps({"error": str(e)}))
            except websockets.exceptions.ConnectionClosed:
                raise
            except Exception:
                logger.exception("Error processing request")
                await websocket.send(json.dumps({"error": "Image processing failed"}))

    try:
        heartbeat_task = asyncio.create_task(send_heartbeat(websocket))
        receiver_task = asyncio.create_task(receive_messages())
        processing_task = asyncio.create_task(process_messages())
        logger.info("Connection established with device %s", websocket.remote_address)
        # Stop all connection tasks if any one finishes or fails.
        done, pending = await asyncio.wait(
            {heartbeat_task, receiver_task, processing_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in done:
            await task
    except websockets.exceptions.ConnectionClosed:
        pass
    except Exception:
        logger.exception("Connection error")
    finally:
        for task in (heartbeat_task, receiver_task, processing_task):
            if task is not None:
                task.cancel()
        await asyncio.gather(
            *(task for task in (heartbeat_task, receiver_task, processing_task)
              if task is not None),
            return_exceptions=True,
        )
        client_queues.pop(client_id, None)
        logger.info("Closing connection with %s", websocket.remote_address)
