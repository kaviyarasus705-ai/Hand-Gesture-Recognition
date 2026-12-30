"""Non-blocking text-to-speech converter using pyttsx3 on a dedicated worker thread."""
from __future__ import annotations

import queue
import threading
import time
from typing import Optional


class GestureSpeechConverter:
    """Safely speaks recognized gestures without freezing video or GUI loops."""

    def __init__(
        self,
        enabled: bool = False,
        rate: int = 175,
        cooldown_seconds: float = 2.0,
    ) -> None:
        self.enabled = bool(enabled)
        self.rate = int(rate)
        self.cooldown_seconds = max(0.2, float(cooldown_seconds))

        self._queue: queue.Queue[Optional[str]] = queue.Queue(maxsize=8)
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._last_spoken_text: str = ""
        self._last_spoken_time: float = 0.0
        self.last_error: Optional[str] = None
        self.available: bool = self._check_available()

    @staticmethod
    def _check_available() -> bool:
        try:
            import pyttsx3  # noqa: F401
            return True
        except Exception:
            return False

    def start(self) -> None:
        if not self.available:
            self.last_error = "pyttsx3 is not installed or unavailable."
            return
        if self._worker and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._run_worker,
            name="GestureTTSWorker",
            daemon=True,
        )
        self._worker.start()

    def speak(self, text: str, force: bool = False) -> bool:
        """Queue text to be spoken asynchronously. Returns True if enqueued."""
        clean = (text or "").strip()
        if not clean or not self.available:
            return False
        if not self.enabled and not force:
            return False

        now = time.monotonic()
        if (
            not force
            and clean == self._last_spoken_text
            and (now - self._last_spoken_time) < self.cooldown_seconds
        ):
            return False

        self.start()
        try:
            self._queue.put_nowait(clean)
            self._last_spoken_text = clean
            self._last_spoken_time = now
            return True
        except queue.Full:
            return False

    def _run_worker(self) -> None:
        # Windows SAPI5 requires COM initialization inside the worker thread
        com_inited = False
        try:
            import pythoncom

            pythoncom.CoInitialize()
            com_inited = True
        except Exception:
            pass

        engine = None
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            while not self._stop_event.is_set():
                try:
                    msg = self._queue.get(timeout=0.25)
                except queue.Empty:
                    continue
                if msg is None:
                    break
                try:
                    engine.setProperty("rate", self.rate)
                    engine.say(msg)
                    engine.runAndWait()
                except Exception as exc:
                    self.last_error = str(exc)
        except Exception as exc:
            self.last_error = f"TTS engine error: {exc}"
        finally:
            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass
            if com_inited:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=1.5)
        self._worker = None
