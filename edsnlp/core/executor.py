from __future__ import annotations

import asyncio
import threading
import time
from copy import copy
from itertools import count
from queue import Empty, Queue
from typing import TYPE_CHECKING, Callable, Literal

from edsnlp.core.stream import BatchifyOp, StreamRecord
from edsnlp.data.base import MemoryBasedReader
from edsnlp.utils.stream_sentinels import FragmentEndSentinel, StreamSentinel

if TYPE_CHECKING:
    from edsnlp.core.stream import Stream


STOP = object()


class ExecutorReader(MemoryBasedReader):
    DATA_FIELDS = ("queue",)

    def __init__(
        self,
        queue: Queue,
        flush_after: int | None = None,
        batch_wait_timeout: float | None | Literal["auto"] = "auto",
        min_batch_wait: float = 0.001,
        max_batch_wait: float = 0.05,
        batch_wait_estimate: Callable[[], float] | None = None,
    ):
        super().__init__()
        self.queue = queue
        self.flush_after = flush_after
        self.batch_wait_timeout = batch_wait_timeout
        self.min_batch_wait = min_batch_wait
        self.max_batch_wait = max_batch_wait
        self.batch_wait_estimate = batch_wait_estimate
        self.read_in_worker = False
        self.emitted_sentinels = set()
        self.shuffle = False

    def read_records(self):
        batch = []
        batch_deadline = None
        while True:
            timeout = None
            if batch:
                timeout = (
                    None
                    if batch_deadline is None
                    else max(0.0, batch_deadline - time.monotonic())
                )
            try:
                item = self.queue.get(timeout=timeout)
            except Empty:
                started_at = time.monotonic()
                for record in batch:
                    record.metadata["batch_started_at"] = started_at
                    record.metadata["batch_size"] = len(batch)
                yield FragmentEndSentinel("executor")
                batch = []
                batch_deadline = None
                continue
            if item is STOP:
                if batch:
                    started_at = time.monotonic()
                    for record in batch:
                        record.metadata["batch_started_at"] = started_at
                        record.metadata["batch_size"] = len(batch)
                    yield FragmentEndSentinel("executor")
                break
            if not batch:
                if self.batch_wait_timeout == "auto":
                    budget = (
                        self.batch_wait_estimate()
                        if self.batch_wait_estimate is not None
                        else self.max_batch_wait
                    )
                    budget = min(
                        self.max_batch_wait,
                        max(self.min_batch_wait, budget),
                    )
                else:
                    budget = self.batch_wait_timeout
                batch_deadline = None if budget is None else time.monotonic() + budget
            batch.append(item)
            yield item
            if self.flush_after is not None and len(batch) >= self.flush_after:
                started_at = time.monotonic()
                for record in batch:
                    record.metadata["batch_started_at"] = started_at
                    record.metadata["batch_size"] = len(batch)
                yield FragmentEndSentinel("executor")
                batch = []
                batch_deadline = None


class StreamExecutor:
    def __init__(
        self,
        stream: "Stream",
        *,
        batch_wait_timeout: float | None | Literal["auto"] = "auto",
        min_batch_wait: float = 0.001,
        max_batch_wait: float = 0.05,
    ):
        self._validate(stream)
        self.stream = stream
        self._task_ids = count()
        self._input_queue = Queue()
        self._closed = False
        self._error = None
        self._lock = threading.Lock()
        self._futures = {}
        self._loops = {}
        self._batch_seconds_per_item = None
        self._fallback_batch_wait = 0.01

        from edsnlp.core.stream import Stream

        ops = []
        flush_after = None
        for op in stream.ops:
            if isinstance(op, BatchifyOp):
                op = copy(op)
                if flush_after is None and isinstance(op.size, int):
                    flush_after = op.size
                op.sentinel_mode = "split"
            ops.append(op)

        runner_stream = Stream(
            reader=ExecutorReader(
                self._input_queue,
                flush_after=flush_after,
                batch_wait_timeout=batch_wait_timeout,
                min_batch_wait=min_batch_wait,
                max_batch_wait=max_batch_wait,
                batch_wait_estimate=self.batch_wait_estimate,
            ),
            writer=stream.writer,
            ops=ops,
            config=stream.config,
        )
        self.runner = runner_stream.execute()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, item):
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._closed:
                raise RuntimeError("Executor is closed")
            if self._error is not None:
                raise self._error
            task_id = next(self._task_ids)
            future = loop.create_future()
            self._futures[task_id] = future
            self._loops[task_id] = loop
            self._input_queue.put(StreamRecord(task_id, item))
            return future

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._input_queue.put(STOP)
        self.thread.join()

    def _run(self):
        try:
            for item in self.runner:
                if isinstance(item, StreamSentinel):
                    continue
                if not isinstance(item, StreamRecord):
                    raise TypeError("Executor stream must preserve stream records")
                self._resolve(item)
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
            self.fail_pending(exc)
        else:
            self.fail_pending(RuntimeError("Executor closed"))

    def _resolve(self, item):
        with self._lock:
            future = self._futures.pop(item.id, None)
            loop = self._loops.pop(item.id, None)
            batch_started_at = item.metadata.get("batch_started_at")
            batch_size = item.metadata.get("batch_size")
        if future is not None and loop is not None:
            value = item.value
            if item.error is not None:
                loop.call_soon_threadsafe(
                    lambda fut=future, err=item.error: None
                    if fut.done()
                    else fut.set_exception(err)
                )
            else:
                loop.call_soon_threadsafe(
                    lambda fut=future, val=value: None
                    if fut.done()
                    else fut.set_result(val)
                )
        if batch_started_at is not None and batch_size:
            with self._lock:
                seconds_per_item = (time.monotonic() - batch_started_at) / batch_size
                previous = self._batch_seconds_per_item
                self._batch_seconds_per_item = (
                    seconds_per_item
                    if previous is None
                    else 0.2 * seconds_per_item + 0.8 * previous
                )

    def batch_wait_estimate(self) -> float:
        with self._lock:
            if self._batch_seconds_per_item is not None:
                return self._batch_seconds_per_item
        return self._fallback_batch_wait

    def fail_pending(self, exc):
        with self._lock:
            items = [
                (task_id, future, self._loops[task_id])
                for task_id, future in self._futures.items()
            ]
            self._futures = {}
            self._loops = {}
        for _, future, loop in items:
            loop.call_soon_threadsafe(
                lambda fut=future, err=exc: None
                if fut.done()
                else fut.set_exception(err)
            )

    async def aclose(self) -> None:
        await asyncio.to_thread(self.close)

    async def __aenter__(self) -> "StreamExecutor":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    @staticmethod
    def _validate(stream: "Stream") -> None:
        if stream.reader is not None:
            raise ValueError(
                "Executors can only be built from streams without a reader"
            )
        if stream.writer is not None:
            raise ValueError("Executors do not support writers")
        if stream.backend == "spark":
            raise ValueError("Executors do not support the spark backend")
        if any(not op.elementwise for op in stream.ops):
            raise ValueError("Executors require an elementwise stream")
