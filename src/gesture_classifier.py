"""Thread-safe TensorFlow Lite classifiers with confidence scores and hot reload."""
from __future__ import annotations

import csv
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import tensorflow as tf

import config


@dataclass
class PredictionResult:
    """Single inference result from a gesture classifier."""

    class_id: int
    label: str
    confidence: float
    probabilities: List[float]
    is_known: bool


def load_labels(csv_path: Path | str) -> List[str]:
    """Read gesture class names from a single-column CSV file (UTF-8 / BOM safe)."""
    path = Path(csv_path)
    if not path.exists():
        return []
    labels: List[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if row and row[0].strip():
                labels.append(row[0].strip())
    return labels


class KeyPointClassifier:
    """Classifies 42D normalized hand landmarks into static hand gestures."""

    def __init__(
        self,
        model_path: Path | str = config.KEYPOINT_MODEL_TFLITE,
        label_path: Path | str = config.KEYPOINT_LABELS_CSV,
        confidence_threshold: float = 0.55,
        num_threads: int = 1,
    ) -> None:
        self.model_path = Path(model_path)
        self.label_path = Path(label_path)
        self.confidence_threshold = float(confidence_threshold)
        self.num_threads = max(1, int(num_threads))

        self._lock = threading.Lock()
        self._interpreter: Optional[tf.lite.Interpreter] = None
        self._input_details = None
        self._output_details = None
        self.labels: List[str] = []
        self.expected_features: int = 42

        self.reload()

    def reload(self) -> None:
        """Load or hot-reload the TFLite model and label mapping from disk."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Keypoint classifier model not found: {self.model_path}. "
                "Train a model or copy the pretrained model into models/."
            )
        labels = load_labels(self.label_path)
        if not labels:
            raise FileNotFoundError(
                f"Gesture labels file missing or empty: {self.label_path}."
            )

        interpreter = tf.lite.Interpreter(
            model_path=str(self.model_path),
            num_threads=self.num_threads,
        )
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        expected = int(input_details[0]["shape"][-1])

        with self._lock:
            self._interpreter = interpreter
            self._input_details = input_details
            self._output_details = output_details
            self.labels = labels
            self.expected_features = expected

    def predict(
        self,
        landmark_list: Sequence[float],
        confidence_threshold: Optional[float] = None,
    ) -> PredictionResult:
        """Run inference and return class id, label, confidence, and probability vector."""
        if len(landmark_list) != self.expected_features:
            raise ValueError(
                f"Expected {self.expected_features} features, got {len(landmark_list)}."
            )

        thresh = (
            self.confidence_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )

        with self._lock:
            if self._interpreter is None:
                raise RuntimeError("Classifier interpreter is not loaded.")
            input_tensor = np.array([landmark_list], dtype=np.float32)
            self._interpreter.set_tensor(self._input_details[0]["index"], input_tensor)
            self._interpreter.invoke()
            raw = np.squeeze(
                self._interpreter.get_tensor(self._output_details[0]["index"])
            )
            labels = list(self.labels)

        probs = np.atleast_1d(raw).astype(np.float32)
        class_id = int(np.argmax(probs))
        confidence = float(probs[class_id])
        label = labels[class_id] if class_id < len(labels) else f"Class {class_id}"
        is_known = confidence >= thresh
        return PredictionResult(
            class_id=class_id,
            label=label if is_known else "Unknown",
            confidence=confidence,
            probabilities=[float(p) for p in probs],
            is_known=is_known,
        )

    def __call__(self, landmark_list: Sequence[float]) -> int:
        """Backward-compatible call returning only the predicted class ID."""
        return self.predict(landmark_list).class_id


class PointHistoryClassifier:
    """Classifies 32D fingertip coordinate history into dynamic finger gestures."""

    def __init__(
        self,
        model_path: Path | str = config.POINT_HISTORY_MODEL_TFLITE,
        label_path: Path | str = config.POINT_HISTORY_LABELS_CSV,
        score_th: float = 0.5,
        invalid_value: int = 0,
        num_threads: int = 1,
    ) -> None:
        self.model_path = Path(model_path)
        self.label_path = Path(label_path)
        self.score_th = float(score_th)
        self.invalid_value = int(invalid_value)
        self.num_threads = max(1, int(num_threads))

        self._lock = threading.Lock()
        self._interpreter: Optional[tf.lite.Interpreter] = None
        self._input_details = None
        self._output_details = None
        self.labels: List[str] = []
        self.expected_features: int = 32

        self.reload()

    def reload(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Point history classifier model not found: {self.model_path}."
            )
        labels = load_labels(self.label_path)
        if not labels:
            raise FileNotFoundError(
                f"Point history labels file missing or empty: {self.label_path}."
            )

        interpreter = tf.lite.Interpreter(
            model_path=str(self.model_path),
            num_threads=self.num_threads,
        )
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        expected = int(input_details[0]["shape"][-1])

        with self._lock:
            self._interpreter = interpreter
            self._input_details = input_details
            self._output_details = output_details
            self.labels = labels
            self.expected_features = expected

    def predict(self, point_history: Sequence[float]) -> PredictionResult:
        if len(point_history) != self.expected_features:
            raise ValueError(
                f"Expected {self.expected_features} features, got {len(point_history)}."
            )

        with self._lock:
            if self._interpreter is None:
                raise RuntimeError("Point history interpreter is not loaded.")
            input_tensor = np.array([point_history], dtype=np.float32)
            self._interpreter.set_tensor(self._input_details[0]["index"], input_tensor)
            self._interpreter.invoke()
            raw = np.squeeze(
                self._interpreter.get_tensor(self._output_details[0]["index"])
            )
            labels = list(self.labels)

        probs = np.atleast_1d(raw).astype(np.float32)
        best_id = int(np.argmax(probs))
        best_conf = float(probs[best_id])
        is_known = best_conf >= self.score_th
        out_id = best_id if is_known else self.invalid_value
        out_label = labels[out_id] if out_id < len(labels) else f"Class {out_id}"
        return PredictionResult(
            class_id=out_id,
            label=out_label,
            confidence=best_conf,
            probabilities=[float(p) for p in probs],
            is_known=is_known,
        )

    def __call__(self, point_history: Sequence[float]) -> int:
        return self.predict(point_history).class_id
