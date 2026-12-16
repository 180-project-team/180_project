"""Single-process admission and background execution for heavy work."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from app.modules.experiments.entities import ExperimentBusy, ExperimentUnavailable


class ExperimentExecutor:
    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="experiment")
        self._lock = Lock()
        self._busy = False
        self._closing = False

    def reserve(self) -> None:
        with self._lock:
            if self._closing:
                raise ExperimentUnavailable
            if self._busy:
                raise ExperimentBusy
            self._busy = True

    def release(self) -> None:
        with self._lock:
            self._busy = False

    def submit(self, job: Callable[[], None]) -> None:
        """Transfer responsibility for a reserved slot to the background job."""
        with self._lock:
            if self._closing:
                raise ExperimentUnavailable
            self._pool.submit(self._run, job)

    def _run(self, job: Callable[[], None]) -> None:
        try:
            job()
        finally:
            self.release()

    def stop_accepting(self) -> None:
        with self._lock:
            self._closing = True

    def shutdown(self) -> None:
        self.stop_accepting()
        self._pool.shutdown(wait=True)
