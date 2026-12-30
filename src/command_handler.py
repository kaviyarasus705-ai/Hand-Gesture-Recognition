"""Safe custom gesture command dispatcher with explicit OS-action gating."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional


SAFE_COMMANDS = ("none", "append_text", "speak_last", "log_event", "capture_screenshot")
OS_COMMANDS = ("volume_up", "volume_down", "play_pause")


@dataclass
class CommandResult:
    gesture: str
    command: str
    executed: bool
    message: str


class GestureCommandHandler:
    """Maps recognized gestures to application actions (and opt-in OS actions)."""

    def __init__(
        self,
        command_map: Optional[Dict[str, str]] = None,
        enabled: bool = False,
        enable_os_commands: bool = False,
        cooldown_seconds: float = 2.0,
    ) -> None:
        self.command_map: Dict[str, str] = dict(command_map or {})
        self.enabled = bool(enabled)
        # Safety invariant: OS commands stay disabled unless explicitly confirmed by user
        self.enable_os_commands = bool(enable_os_commands)
        self.cooldown_seconds = max(0.3, float(cooldown_seconds))

        self._last_trigger: Dict[str, float] = {}
        self._callbacks: Dict[str, Callable[[str], Optional[str]]] = {}

    def register_callback(
        self, command_name: str, callback: Callable[[str], Optional[str]]
    ) -> None:
        self._callbacks[command_name] = callback

    def set_mapping(self, gesture_label: str, command_name: str) -> None:
        self.command_map[gesture_label.strip()] = command_name.strip()

    @staticmethod
    def available_commands(include_os: bool = False) -> List[str]:
        return list(SAFE_COMMANDS + (OS_COMMANDS if include_os else ()))

    def handle(
        self, gesture_label: Optional[str], now: Optional[float] = None
    ) -> Optional[CommandResult]:
        if not self.enabled or not gesture_label or gesture_label in ("Unknown", "No Hand"):
            return None

        command = self.command_map.get(gesture_label, "none")
        if not command or command == "none":
            return None

        ts = time.monotonic() if now is None else float(now)
        last_ts = self._last_trigger.get(gesture_label, 0.0)
        if (ts - last_ts) < self.cooldown_seconds:
            return None

        if command in OS_COMMANDS:
            if not self.enable_os_commands:
                return CommandResult(
                    gesture=gesture_label,
                    command=command,
                    executed=False,
                    message=f"Blocked OS command '{command}' (enable & confirm in Settings).",
                )
            msg = self._execute_os_command(command)
            self._last_trigger[gesture_label] = ts
            return CommandResult(gesture_label, command, True, msg)

        cb = self._callbacks.get(command)
        if cb is None:
            return CommandResult(
                gesture=gesture_label,
                command=command,
                executed=False,
                message=f"Command '{command}' has no registered handler.",
            )

        self._last_trigger[gesture_label] = ts
        detail = cb(gesture_label) or f"Executed '{command}'"
        return CommandResult(gesture_label, command, True, detail)

    @staticmethod
    def _execute_os_command(command: str) -> str:
        """Send Windows virtual media key event only after explicit user opt-in."""
        import ctypes

        vk_map = {
            "volume_up": 0xAF,   # VK_VOLUME_UP
            "volume_down": 0xAE, # VK_VOLUME_DOWN
            "play_pause": 0xB3,  # VK_MEDIA_PLAY_PAUSE
        }
        vk = vk_map.get(command)
        if vk is None:
            return f"Unsupported OS command: {command}"
        try:
            user32 = ctypes.windll.user32
            user32.keybd_event(vk, 0, 0, 0)
            user32.keybd_event(vk, 0, 2, 0)  # KEYEVENTF_KEYUP
            return f"Sent OS media key for '{command}'"
        except Exception as exc:
            return f"OS command '{command}' failed: {exc}"
