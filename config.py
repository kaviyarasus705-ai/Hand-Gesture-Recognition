"""Centralized configuration and path management for Hand Gesture Recognition."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parent

SRC_DIR = PROJECT_ROOT / "src"
MODELS_DIR = PROJECT_ROOT / "models"
DATASET_DIR = PROJECT_ROOT / "dataset"
ASSETS_DIR = PROJECT_ROOT / "assets"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"
TESTS_DIR = PROJECT_ROOT / "tests"
ORIGINAL_REF_DIR = PROJECT_ROOT / "original_reference"

# Dataset files
GESTURES_CSV = DATASET_DIR / "gestures.csv"
LABELS_CSV = DATASET_DIR / "labels.csv"
POINT_HISTORY_CSV = DATASET_DIR / "point_history.csv"

# Model files
KEYPOINT_MODEL_TFLITE = MODELS_DIR / "keypoint_classifier.tflite"
KEYPOINT_MODEL_HDF5 = MODELS_DIR / "keypoint_classifier.hdf5"
KEYPOINT_LABELS_CSV = MODELS_DIR / "keypoint_classifier_label.csv"

POINT_HISTORY_MODEL_TFLITE = MODELS_DIR / "point_history_classifier.tflite"
POINT_HISTORY_MODEL_HDF5 = MODELS_DIR / "point_history_classifier.hdf5"
POINT_HISTORY_LABELS_CSV = MODELS_DIR / "point_history_classifier_label.csv"

TRAINING_METADATA_PATH = MODELS_DIR / "training_metadata.json"
CONFUSION_MATRIX_PATH = SCREENSHOTS_DIR / "confusion_matrix.png"
HISTORY_LOG_PATH = DATASET_DIR / "recognition_history.csv"
USER_CONFIG_PATH = PROJECT_ROOT / "user_config.json"

# Ensure required runtime directories exist
for _dir in (MODELS_DIR, DATASET_DIR, ASSETS_DIR, SCREENSHOTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


DEFAULT_GESTURE_TEXT_MAP: Dict[str, str] = {
    "Open": "Hello",
    "Close": "Stop",
    "Pointer": "Look",
}

DEFAULT_GESTURE_COMMANDS: Dict[str, str] = {
    "Open": "append_text",
    "Close": "speak_last",
    "Pointer": "log_event",
}


@dataclass
class AppConfig:
    """Mutable runtime settings persisted to user_config.json."""

    # Camera settings
    camera_index: int = 0
    frame_width: int = 960
    frame_height: int = 540
    mirror_feed: bool = True
    prefer_dshow: bool = True

    # MediaPipe detection settings
    static_image_mode: bool = False
    max_num_hands: int = 2
    min_detection_confidence: float = 0.6
    min_tracking_confidence: float = 0.5

    # Classification settings
    classifier_confidence_threshold: float = 0.55
    point_history_length: int = 16
    point_history_threshold: float = 0.5
    pointer_gesture_name: str = "Pointer"

    # Visual overlay toggles
    show_landmarks: bool = True
    show_bounding_box: bool = True
    show_fps: bool = True
    enable_finger_gesture: bool = True

    # Feature module toggles
    enable_text_conversion: bool = True
    enable_speech: bool = False
    enable_commands: bool = False
    enable_os_commands: bool = False  # Requires explicit user confirmation
    enable_history: bool = True

    # Timing / debounce settings
    text_stability_frames: int = 10
    text_cooldown_seconds: float = 1.2
    speech_cooldown_seconds: float = 2.0
    speech_rate: int = 175
    command_cooldown_seconds: float = 2.0

    # Custom mappings
    gesture_text_map: Dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_GESTURE_TEXT_MAP)
    )
    gesture_commands: Dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_GESTURE_COMMANDS)
    )

    def save(self, path: Path = USER_CONFIG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = USER_CONFIG_PATH) -> "AppConfig":
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return cls()
            defaults = asdict(cls())
            valid_kwargs = {k: v for k, v in raw.items() if k in defaults}
            cfg = cls(**valid_kwargs)
            # Never auto-enable OS commands silently on restart unless saved explicitly as True
            # Still respect user's saved flag only if boolean.
            cfg.enable_os_commands = bool(valid_kwargs.get("enable_os_commands", False))
            return cfg
        except Exception:
            return cls()
