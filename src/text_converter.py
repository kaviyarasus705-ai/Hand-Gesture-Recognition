"""Gesture-to-text conversion with stability debouncing and editable mappings."""
from __future__ import annotations

import time
from typing import Dict, List, Optional


class GestureTextConverter:
    """Converts sustained hand gestures into clean text tokens/sentences."""

    def __init__(
        self,
        gesture_map: Optional[Dict[str, str]] = None,
        stability_frames: int = 10,
        cooldown_seconds: float = 1.2,
        enabled: bool = True,
    ) -> None:
        self.gesture_map: Dict[str, str] = dict(gesture_map or {})
        self.stability_frames = max(1, int(stability_frames))
        self.cooldown_seconds = max(0.1, float(cooldown_seconds))
        self.enabled = bool(enabled)

        self._candidate: Optional[str] = None
        self._streak: int = 0
        self._last_emitted_gesture: Optional[str] = None
        self._last_emitted_time: float = float("-inf")
        self._tokens: List[str] = []

    def update(self, gesture_label: Optional[str], now: Optional[float] = None) -> Optional[str]:
        """Feed a frame's recognized gesture label. Returns emitted text if triggered."""
        if not self.enabled or not gesture_label or gesture_label in ("Unknown", "No Hand"):
            self._candidate = None
            self._streak = 0
            return None

        ts = time.monotonic() if now is None else float(now)

        if gesture_label == self._candidate:
            self._streak += 1
        else:
            self._candidate = gesture_label
            self._streak = 1

        if self._streak < self.stability_frames:
            return None

        elapsed = ts - self._last_emitted_time
        if gesture_label == self._last_emitted_gesture and elapsed < self.cooldown_seconds:
            return None
        if elapsed < self.cooldown_seconds * 0.6:
            return None

        token = self.gesture_map.get(gesture_label, gesture_label)
        if token.lower() == "[backspace]":
            self.backspace()
        elif token.lower() == "[clear]":
            self.clear()
        elif token.lower() == "[space]":
            self._tokens.append("")
        else:
            self._tokens.append(token)

        self._last_emitted_gesture = gesture_label
        self._last_emitted_time = ts
        return token

    @property
    def text(self) -> str:
        return " ".join(self._tokens).strip()

    def set_mapping(self, gesture_label: str, mapped_text: str) -> None:
        self.gesture_map[gesture_label.strip()] = mapped_text.strip()

    def backspace(self) -> None:
        if self._tokens:
            self._tokens.pop()

    def clear(self) -> None:
        self._tokens.clear()
        self._candidate = None
        self._streak = 0
        self._last_emitted_gesture = None
        self._last_emitted_time = float("-inf")
