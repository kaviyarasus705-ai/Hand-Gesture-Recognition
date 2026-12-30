"""Reusable real-time webcam recognition pipeline shared by GUI and CLI apps."""
from __future__ import annotations

import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Deque, List, Optional, Tuple

import cv2 as cv
import numpy as np

import config
from src.command_handler import GestureCommandHandler
from src.fps_calc import CvFpsCalc
from src.gesture_classifier import KeyPointClassifier, PointHistoryClassifier, PredictionResult
from src.gesture_trainer import GestureTrainer
from src.hand_detector import HandDetection, HandDetector, pre_process_point_history
from src.history_logger import GestureHistoryLogger
from src.speech_converter import GestureSpeechConverter
from src.text_converter import GestureTextConverter


@dataclass
class HandResult:
    detection: HandDetection
    prediction: PredictionResult


@dataclass
class FrameTelemetry:
    timestamp: float = 0.0
    fps: float = 0.0
    hands_detected: int = 0
    primary_gesture: str = "No Hand"
    primary_confidence: float = 0.0
    primary_handedness: str = ""
    primary_orientation: str = ""
    extended_fingers: int = 0
    finger_gesture: str = ""
    status_text: str = "Idle"
    built_text: str = ""
    last_command_msg: str = ""
    recording_active: bool = False
    recording_label: str = ""
    recording_progress: int = 0
    recording_target: int = 0
    hand_results: List[HandResult] = field(default_factory=list)


def open_camera(
    device_index: int = 0,
    width: int = 960,
    height: int = 540,
    prefer_dshow: bool = True,
) -> cv.VideoCapture:
    """Open webcam safely on Windows (trying DirectShow first to avoid MSMF hangs)."""
    backends = [cv.CAP_DSHOW, cv.CAP_ANY] if prefer_dshow else [cv.CAP_ANY, cv.CAP_DSHOW]
    last_cap: Optional[cv.VideoCapture] = None
    for backend in backends:
        cap = cv.VideoCapture(int(device_index), backend)
        if cap.isOpened():
            cap.set(cv.CAP_PROP_FRAME_WIDTH, int(width))
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, int(height))
            cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                return cap
        if cap is not None:
            cap.release()
        last_cap = cap
    raise RuntimeError(
        f"Unable to open camera device {device_index}. "
        "Verify the webcam is connected, not used by another app (Zoom/Teams/Camera), "
        "and allowed in Windows Settings -> Privacy -> Camera."
    )


class GesturePipeline:
    """Coordinates webcam capture, MediaPipe tracking, classification, and feature modules."""

    def __init__(self, cfg: Optional[config.AppConfig] = None) -> None:
        self.cfg = cfg or config.AppConfig.load()

        self.trainer = GestureTrainer()
        self.keypoint_classifier = KeyPointClassifier(
            confidence_threshold=self.cfg.classifier_confidence_threshold,
        )
        self.point_history_classifier: Optional[PointHistoryClassifier] = None
        try:
            self.point_history_classifier = PointHistoryClassifier(
                score_th=self.cfg.point_history_threshold,
            )
        except Exception:
            self.point_history_classifier = None

        self.text_converter = GestureTextConverter(
            gesture_map=self.cfg.gesture_text_map,
            stability_frames=self.cfg.text_stability_frames,
            cooldown_seconds=self.cfg.text_cooldown_seconds,
            enabled=self.cfg.enable_text_conversion,
        )
        self.speech_converter = GestureSpeechConverter(
            enabled=self.cfg.enable_speech,
            rate=self.cfg.speech_rate,
            cooldown_seconds=self.cfg.speech_cooldown_seconds,
        )
        self.history_logger = GestureHistoryLogger(
            enabled=self.cfg.enable_history,
        )
        self.command_handler = GestureCommandHandler(
            command_map=self.cfg.gesture_commands,
            enabled=self.cfg.enable_commands,
            enable_os_commands=self.cfg.enable_os_commands,
            cooldown_seconds=self.cfg.command_cooldown_seconds,
        )
        self._register_default_command_callbacks()

        self._fps_calc = CvFpsCalc(buffer_len=10)
        self._point_history: Deque[List[int]] = deque(maxlen=self.cfg.point_history_length)
        self._finger_gesture_history: Deque[int] = deque(maxlen=self.cfg.point_history_length)

        # Latest frame/state shared safely with UI thread
        self._state_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_telemetry = FrameTelemetry()
        self._last_error: Optional[str] = None

        # Background capture thread state
        self._running = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Burst sample recording state
        self._rec_lock = threading.Lock()
        self._rec_active = False
        self._rec_class_id = -1
        self._rec_label = ""
        self._rec_target = 0
        self._rec_count = 0
        self._rec_last_capture = 0.0
        self._rec_interval = 0.06  # ~16 samples/sec
        self._on_recording_done: Optional[Callable[[str, int], None]] = None

        # Latest command message
        self._last_command_msg = ""

    def _register_default_command_callbacks(self) -> None:
        self.command_handler.register_callback(
            "append_text",
            lambda g: f"Text: {self.text_converter.gesture_map.get(g, g)}",
        )
        self.command_handler.register_callback(
            "speak_last",
            lambda g: (
                "Spoke gesture"
                if self.speech_converter.speak(
                    self.text_converter.gesture_map.get(g, g), force=True
                )
                else "Speech unavailable"
            ),
        )
        self.command_handler.register_callback(
            "log_event",
            lambda g: f"Logged event for '{g}'",
        )
        self.command_handler.register_callback(
            "capture_screenshot",
            lambda _g: f"Saved {self.save_screenshot().name}",
        )

    def apply_config(self, cfg: Optional[config.AppConfig] = None) -> None:
        if cfg is not None:
            self.cfg = cfg
        self.keypoint_classifier.confidence_threshold = self.cfg.classifier_confidence_threshold
        self.text_converter.enabled = self.cfg.enable_text_conversion
        self.text_converter.gesture_map = dict(self.cfg.gesture_text_map)
        self.text_converter.stability_frames = self.cfg.text_stability_frames
        self.text_converter.cooldown_seconds = self.cfg.text_cooldown_seconds
        self.speech_converter.enabled = self.cfg.enable_speech
        self.speech_converter.rate = self.cfg.speech_rate
        self.speech_converter.cooldown_seconds = self.cfg.speech_cooldown_seconds
        self.history_logger.enabled = self.cfg.enable_history
        self.command_handler.enabled = self.cfg.enable_commands
        self.command_handler.enable_os_commands = self.cfg.enable_os_commands
        self.command_handler.command_map = dict(self.cfg.gesture_commands)
        self.command_handler.cooldown_seconds = self.cfg.command_cooldown_seconds

    def reload_classifier(self) -> List[str]:
        self.keypoint_classifier.reload()
        return list(self.keypoint_classifier.labels)

    def start_recording(
        self,
        class_id: int,
        label: str,
        target_samples: int = 80,
        on_done: Optional[Callable[[str, int], None]] = None,
    ) -> None:
        with self._rec_lock:
            self._rec_active = True
            self._rec_class_id = int(class_id)
            self._rec_label = label
            self._rec_target = max(1, int(target_samples))
            self._rec_count = 0
            self._rec_last_capture = 0.0
            self._on_recording_done = on_done

    def cancel_recording(self) -> None:
        with self._rec_lock:
            self._rec_active = False

    def is_recording(self) -> bool:
        with self._rec_lock:
            return self._rec_active

    def save_screenshot(self, prefix: str = "gesture") -> Path:
        with self._state_lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
        if frame is None:
            raise RuntimeError("No video frame available to capture.")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = config.SCREENSHOTS_DIR / f"{prefix}_{ts}.png"
        cv.imwrite(str(out_path), frame)
        return out_path

    def process_frame(
        self,
        raw_bgr: np.ndarray,
        detector: HandDetector,
        draw_hud: bool = False,
    ) -> Tuple[np.ndarray, FrameTelemetry]:
        """Process a single BGR frame (usable headless in tests and live loops)."""
        fps = self._fps_calc.get()
        frame = cv.flip(raw_bgr, 1) if self.cfg.mirror_feed else raw_bgr.copy()
        detections = detector.process(frame)

        hand_results: List[HandResult] = []
        finger_gesture_label = ""
        primary_gesture = "No Hand"
        primary_conf = 0.0
        primary_hand = ""
        primary_orient = ""
        primary_fingers = 0

        if detections:
            for idx, det in enumerate(detections):
                pred = self.keypoint_classifier.predict(
                    det.preprocessed_landmarks,
                    confidence_threshold=self.cfg.classifier_confidence_threshold,
                )
                hand_results.append(HandResult(detection=det, prediction=pred))

                # Capture training sample if burst recording is active (use primary hand)
                if idx == 0:
                    self._maybe_record_sample(det.preprocessed_landmarks)
                    primary_gesture = pred.label
                    primary_conf = pred.confidence
                    primary_hand = det.handedness
                    primary_orient = det.orientation
                    primary_fingers = det.extended_count

                    # Dynamic fingertip history gesture tracking on pointer sign
                    if (
                        self.cfg.enable_finger_gesture
                        and self.point_history_classifier is not None
                    ):
                        if pred.label.lower() == self.cfg.pointer_gesture_name.lower():
                            self._point_history.append(det.landmarks[8])
                        else:
                            self._point_history.append([0, 0])

                        if len(self._point_history) == self.cfg.point_history_length:
                            hist_vec = pre_process_point_history(
                                frame.shape, self._point_history
                            )
                            if len(hist_vec) == self.point_history_classifier.expected_features:
                                fg_pred = self.point_history_classifier.predict(hist_vec)
                                self._finger_gesture_history.append(fg_pred.class_id)
                                most_common = Counter(
                                    self._finger_gesture_history
                                ).most_common(1)
                                if most_common:
                                    cid = most_common[0][0]
                                    labels = self.point_history_classifier.labels
                                    finger_gesture_label = (
                                        labels[cid] if cid < len(labels) else ""
                                    )

                accent = (72, 219, 132) if pred.is_known else (0, 175, 255)
                frame = detector.draw_detection(
                    frame,
                    det,
                    gesture_label=pred.label,
                    confidence=pred.confidence,
                    show_landmarks=self.cfg.show_landmarks,
                    show_bounding_box=self.cfg.show_bounding_box,
                    accent_color=accent,
                )

            # Update downstream feature modules with primary gesture
            emitted = self.text_converter.update(primary_gesture)
            if emitted:
                self.speech_converter.speak(emitted)
            elif primary_gesture not in ("Unknown", "No Hand"):
                # Optional speak directly when text conversion is disabled
                if not self.cfg.enable_text_conversion and self.cfg.enable_speech:
                    self.speech_converter.speak(primary_gesture)

            self.history_logger.record(
                gesture=primary_gesture,
                confidence=primary_conf,
                handedness=primary_hand,
                finger_gesture=finger_gesture_label,
                extended_fingers=primary_fingers,
            )

            cmd_res = self.command_handler.handle(primary_gesture)
            if cmd_res is not None:
                self._last_command_msg = cmd_res.message
        else:
            self._point_history.append([0, 0])
            self.text_converter.update(None)

        if self.cfg.enable_finger_gesture:
            frame = detector.draw_point_history(frame, self._point_history)

        with self._rec_lock:
            rec_active = self._rec_active
            rec_label = self._rec_label
            rec_progress = self._rec_count
            rec_target = self._rec_target

        if draw_hud:
            self._draw_hud(
                frame,
                fps=fps,
                hands_count=len(detections),
                gesture=primary_gesture,
                confidence=primary_conf,
                finger_gesture=finger_gesture_label,
                rec_active=rec_active,
                rec_label=rec_label,
                rec_progress=rec_progress,
                rec_target=rec_target,
            )

        status_text = (
            f"Recording '{rec_label}' ({rec_progress}/{rec_target})"
            if rec_active
            else ("Hand Detected" if detections else "No Hand Detected")
        )

        telemetry = FrameTelemetry(
            timestamp=time.time(),
            fps=fps,
            hands_detected=len(detections),
            primary_gesture=primary_gesture,
            primary_confidence=primary_conf,
            primary_handedness=primary_hand,
            primary_orientation=primary_orient,
            extended_fingers=primary_fingers,
            finger_gesture=finger_gesture_label,
            status_text=status_text,
            built_text=self.text_converter.text,
            last_command_msg=self._last_command_msg,
            recording_active=rec_active,
            recording_label=rec_label,
            recording_progress=rec_progress,
            recording_target=rec_target,
            hand_results=hand_results,
        )
        return frame, telemetry

    def _maybe_record_sample(self, features: List[float]) -> None:
        done_cb = None
        done_label = ""
        done_count = 0
        with self._rec_lock:
            if not self._rec_active:
                return
            now = time.monotonic()
            if (now - self._rec_last_capture) < self._rec_interval:
                return
            self._rec_last_capture = now
            self.trainer.log_sample(self._rec_class_id, features)
            self._rec_count += 1
            if self._rec_count >= self._rec_target:
                self._rec_active = False
                done_cb = self._on_recording_done
                done_label = self._rec_label
                done_count = self._rec_count
        if done_cb is not None:
            done_cb(done_label, done_count)

    def _draw_hud(
        self,
        image: np.ndarray,
        fps: float,
        hands_count: int,
        gesture: str,
        confidence: float,
        finger_gesture: str,
        rec_active: bool,
        rec_label: str,
        rec_progress: int,
        rec_target: int,
    ) -> None:
        h, w = image.shape[:2]
        overlay = image.copy()
        cv.rectangle(overlay, (0, 0), (w, 42), (18, 22, 30), -1)
        cv.addWeighted(overlay, 0.72, image, 0.28, 0, image)

        if self.cfg.show_fps:
            cv.putText(
                image,
                f"FPS: {fps:.1f}",
                (12, 27),
                cv.FONT_HERSHEY_SIMPLEX,
                0.65,
                (110, 231, 183),
                2,
                cv.LINE_AA,
            )

        summary = f"Hands: {hands_count}  |  Gesture: {gesture}"
        if hands_count > 0:
            summary += f" ({confidence * 100:.0f}%)"
        cv.putText(
            image,
            summary,
            (150, 27),
            cv.FONT_HERSHEY_SIMPLEX,
            0.62,
            (243, 244, 246),
            2,
            cv.LINE_AA,
        )

        if finger_gesture:
            cv.putText(
                image,
                f"Finger Gesture: {finger_gesture}",
                (12, 68),
                cv.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 220, 110),
                2,
                cv.LINE_AA,
            )

        if rec_active:
            cv.rectangle(image, (12, h - 46), (380, h - 14), (20, 20, 180), -1)
            cv.putText(
                image,
                f"REC '{rec_label}': {rec_progress}/{rec_target}",
                (22, h - 24),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv.LINE_AA,
            )

    # ------------------------------------------------------------------
    # Background thread lifecycle (used by GUI)
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._running.is_set():
            return
        self._last_error = None
        self._running.set()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="GestureCaptureThread",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._running.clear()
        self.cancel_recording()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        with self._state_lock:
            self._latest_telemetry.status_text = "Stopped"
            self._latest_telemetry.hands_detected = 0
            self._latest_telemetry.primary_gesture = "No Hand"

    def shutdown(self) -> None:
        self.stop()
        self.speech_converter.stop()

    def is_running(self) -> bool:
        return self._running.is_set()

    def get_latest(self) -> Tuple[Optional[np.ndarray], FrameTelemetry, Optional[str]]:
        with self._state_lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            return frame, self._latest_telemetry, self._last_error

    def _capture_loop(self) -> None:
        cap: Optional[cv.VideoCapture] = None
        detector: Optional[HandDetector] = None
        try:
            self._fps_calc.reset()
            cap = open_camera(
                device_index=self.cfg.camera_index,
                width=self.cfg.frame_width,
                height=self.cfg.frame_height,
                prefer_dshow=self.cfg.prefer_dshow,
            )
            detector = HandDetector(
                static_image_mode=self.cfg.static_image_mode,
                max_num_hands=self.cfg.max_num_hands,
                min_detection_confidence=self.cfg.min_detection_confidence,
                min_tracking_confidence=self.cfg.min_tracking_confidence,
            )
            consecutive_failures = 0
            while self._running.is_set():
                ret, raw = cap.read()
                if not ret or raw is None:
                    consecutive_failures += 1
                    if consecutive_failures > 20:
                        raise RuntimeError("Webcam stopped returning frames.")
                    time.sleep(0.03)
                    continue
                consecutive_failures = 0

                processed, telemetry = self.process_frame(raw, detector, draw_hud=False)
                with self._state_lock:
                    self._latest_frame = processed
                    self._latest_telemetry = telemetry
                    self._last_error = None
        except Exception as exc:
            with self._state_lock:
                self._last_error = str(exc)
                self._latest_telemetry.status_text = f"Error: {exc}"
            self._running.clear()
        finally:
            if detector is not None:
                detector.close()
            if cap is not None:
                cap.release()
