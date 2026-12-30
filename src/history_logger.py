"""Timestamped gesture recognition history logger with CSV/JSON export."""
from __future__ import annotations

import csv
import json
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Deque, List, Optional

import config


@dataclass
class HistoryEntry:
    timestamp: str
    gesture: str
    confidence: float
    handedness: str
    finger_gesture: str = ""
    extended_fingers: int = 0


class GestureHistoryLogger:
    """Tracks recent recognized gestures without flooding logs every single frame."""

    def __init__(
        self,
        max_entries: int = 300,
        min_interval_seconds: float = 0.8,
        enabled: bool = True,
        csv_path: Path | str = config.HISTORY_LOG_PATH,
    ) -> None:
        self.max_entries = max(10, int(max_entries))
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self.enabled = bool(enabled)
        self.csv_path = Path(csv_path)

        self._lock = threading.Lock()
        self._entries: Deque[HistoryEntry] = deque(maxlen=self.max_entries)
        self._last_gesture: str = ""
        self._last_time: float = 0.0

    def record(
        self,
        gesture: str,
        confidence: float,
        handedness: str = "",
        finger_gesture: str = "",
        extended_fingers: int = 0,
        force: bool = False,
    ) -> Optional[HistoryEntry]:
        if not self.enabled or not gesture or gesture in ("No Hand",):
            return None

        now_mono = time.monotonic()
        with self._lock:
            same = gesture == self._last_gesture
            if not force and same and (now_mono - self._last_time) < self.min_interval_seconds:
                return None

            entry = HistoryEntry(
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                gesture=gesture,
                confidence=round(float(confidence), 4),
                handedness=handedness,
                finger_gesture=finger_gesture,
                extended_fingers=int(extended_fingers),
            )
            self._entries.appendleft(entry)
            self._last_gesture = gesture
            self._last_time = now_mono
            return entry

    def get_entries(self, limit: int = 100) -> List[HistoryEntry]:
        with self._lock:
            return list(self._entries)[: max(1, int(limit))]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._last_gesture = ""
            self._last_time = 0.0

    def export_csv(self, path: Optional[Path | str] = None) -> Path:
        out_path = Path(path) if path else self.csv_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        entries = self.get_entries(limit=self.max_entries)
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "timestamp",
                    "gesture",
                    "confidence",
                    "handedness",
                    "finger_gesture",
                    "extended_fingers",
                ]
            )
            for e in entries:
                writer.writerow(
                    [
                        e.timestamp,
                        e.gesture,
                        f"{e.confidence:.4f}",
                        e.handedness,
                        e.finger_gesture,
                        e.extended_fingers,
                    ]
                )
        return out_path

    def export_json(self, path: Path | str) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        entries = [asdict(e) for e in self.get_entries(limit=self.max_entries)]
        out_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        return out_path
