"""Serialize actual worker lifetimes, including cancelled HTTP/WS callers."""

import asyncio
import logging

from Service.common.safety import LIMITS, InferenceBusy, InferenceTimeout

logger = logging.getLogger(__name__)


class InferenceGate:
    def __init__(self, limits=LIMITS):
        self.limits = limits
        self._semaphore = asyncio.Semaphore(1)
        self._pending = 0
        self._workers = set()

    def _worker_finished(self, worker):
        self._workers.discard(worker)
        self._pending -= 1
        self._semaphore.release()
        # Retrieve exceptions even if the original caller timed out/disconnected.
        if not worker.cancelled():
            worker.exception()

    async def run(self, function, *args):
        if self._pending >= self.limits.max_pending_inferences:
            raise InferenceBusy("Inference capacity reached; retry later")
        self._pending += 1
        acquired = False
        worker = None
        try:
            try:
                await asyncio.wait_for(
                    self._semaphore.acquire(), self.limits.queue_timeout_seconds
                )
            except asyncio.TimeoutError as exc:
                raise InferenceBusy("Inference queue wait expired; retry later") from exc
            acquired = True
            worker = asyncio.create_task(asyncio.to_thread(function, *args))
            self._workers.add(worker)
            worker.add_done_callback(self._worker_finished)
            try:
                # Native inference continues after cancellation. Its permit stays
                # owned until the worker really finishes.
                return await asyncio.wait_for(
                    asyncio.shield(worker), self.limits.inference_timeout_seconds
                )
            except asyncio.TimeoutError as exc:
                logger.warning("Inference response deadline exceeded")
                raise InferenceTimeout("Image processing timed out") from exc
        finally:
            if worker is None:
                self._pending -= 1
                if acquired:
                    self._semaphore.release()
