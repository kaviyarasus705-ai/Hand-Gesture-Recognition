"""MediaPipe Hands wrapper with 21-landmark extraction, finger tracking, and rendering."""
from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2 as cv
import mediapipe as mp
import numpy as np

# MediaPipe 21-landmark hand skeleton connections
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index finger
    (5, 6), (6, 7), (7, 8),
    # Middle finger
    (9, 10), (10, 11), (11, 12),
    # Ring finger
    (13, 14), (14, 15), (15, 16),
    # Pinky finger
    (17, 18), (18, 19), (19, 20),
    # Palm
    (2, 5), (5, 9), (9, 13), (13, 17), (17, 0),
)

FINGERTIP_INDICES = {4, 8, 12, 16, 20}


@dataclass
class HandDetection:
    """Structured information for a single detected hand."""

    handedness: str
    handedness_score: float
    landmarks: List[List[int]]  # 21 pixel coordinates [x, y]
    landmarks_norm: List[Tuple[float, float, float]]  # 21 MediaPipe normalized (x, y, z)
    bounding_rect: List[int]  # [x1, y1, x2, y2]
    finger_states: Dict[str, bool]
    extended_count: int
    orientation: str
    preprocessed_landmarks: List[float]  # 42 normalized relative features


def calc_bounding_rect(image: np.ndarray, landmarks) -> List[int]:
    """Compute pixel bounding box [x1, y1, x2, y2] from MediaPipe landmarks."""
    image_height, image_width = image.shape[:2]
    points = np.array(
        [
            [
                min(max(int(lm.x * image_width), 0), image_width - 1),
                min(max(int(lm.y * image_height), 0), image_height - 1),
            ]
            for lm in landmarks.landmark
        ],
        dtype=np.int32,
    )
    x, y, w, h = cv.boundingRect(points)
    return [x, y, x + w, y + h]


def calc_landmark_list(image: np.ndarray, landmarks) -> List[List[int]]:
    """Extract 21 [x, y] pixel coordinates from MediaPipe landmarks."""
    image_height, image_width = image.shape[:2]
    landmark_point: List[List[int]] = []
    for lm in landmarks.landmark:
        lx = min(max(int(lm.x * image_width), 0), image_width - 1)
        ly = min(max(int(lm.y * image_height), 0), image_height - 1)
        landmark_point.append([lx, ly])
    return landmark_point


def pre_process_landmark(landmark_list: Sequence[Sequence[float]]) -> List[float]:
    """Convert 21 (x, y) landmarks to wrist-relative, max-abs normalized 42D vector.

    Includes division-by-zero protection absent in the original reference code.
    """
    if len(landmark_list) != 21:
        raise ValueError(f"Expected 21 landmarks, received {len(landmark_list)}.")

    temp = [[float(pt[0]), float(pt[1])] for pt in landmark_list]
    base_x, base_y = temp[0][0], temp[0][1]
    for point in temp:
        point[0] -= base_x
        point[1] -= base_y

    flattened = list(itertools.chain.from_iterable(temp))
    max_value = max(abs(v) for v in flattened)
    if max_value == 0.0:
        return [0.0] * 42

    return [v / max_value for v in flattened]


def pre_process_point_history(
    image_shape: Tuple[int, ...],
    point_history: Sequence[Sequence[float]],
) -> List[float]:
    """Convert fingertip history into frame-normalized relative motion vector."""
    if not point_history:
        return []
    image_height, image_width = image_shape[:2]
    w = float(max(image_width, 1))
    h = float(max(image_height, 1))

    temp = [[float(pt[0]), float(pt[1])] for pt in point_history]
    base_x, base_y = temp[0][0], temp[0][1]
    for point in temp:
        point[0] = (point[0] - base_x) / w
        point[1] = (point[1] - base_y) / h

    return list(itertools.chain.from_iterable(temp))


def _dist2d(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def estimate_finger_states(landmarks: Sequence[Sequence[int]]) -> Dict[str, bool]:
    """Orientation-robust finger extension estimation using wrist-to-joint ratios.

    Compares fingertip-to-wrist distance against PIP/MCP-to-wrist distance so it
    works for upright, tilted, and sideways hands as well as both left and right.
    """
    wrist = landmarks[0]
    pinky_mcp = landmarks[17]

    # Thumb: tip(4) vs IP(3)/MCP(2) relative to pinky MCP (17) works across rotations
    thumb_tip_d = _dist2d(landmarks[4], pinky_mcp)
    thumb_ip_d = _dist2d(landmarks[3], pinky_mcp)
    thumb_mcp_d = _dist2d(landmarks[2], pinky_mcp)
    thumb_open = thumb_tip_d > max(thumb_ip_d * 1.05, thumb_mcp_d * 1.15)

    def _is_finger_open(tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
        d_tip = _dist2d(landmarks[tip_idx], wrist)
        d_pip = _dist2d(landmarks[pip_idx], wrist)
        d_mcp = _dist2d(landmarks[mcp_idx], wrist)
        return d_tip > d_pip * 1.06 and d_tip > d_mcp * 1.15

    return {
        "thumb": thumb_open,
        "index": _is_finger_open(8, 6, 5),
        "middle": _is_finger_open(12, 10, 9),
        "ring": _is_finger_open(16, 14, 13),
        "pinky": _is_finger_open(20, 18, 17),
    }


def estimate_hand_orientation(landmarks: Sequence[Sequence[int]]) -> str:
    """Estimate gross palm direction from wrist (0) to middle MCP (9)."""
    dx = landmarks[9][0] - landmarks[0][0]
    dy = landmarks[9][1] - landmarks[0][1]
    if abs(dx) > abs(dy):
        return "Right" if dx > 0 else "Left"
    return "Down" if dy > 0 else "Up"


class HandDetector:
    """Safe, reusable wrapper around MediaPipe Hands."""

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "hands"):
            raise RuntimeError(
                "Installed MediaPipe version does not expose mp.solutions.hands. "
                "Install mediapipe==0.10.21 inside the project virtual environment."
            )

        self.static_image_mode = static_image_mode
        self.max_num_hands = max(1, min(int(max_num_hands), 4))
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)

        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=self.static_image_mode,
            max_num_hands=self.max_num_hands,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        self._closed = False

    def process(self, bgr_frame: np.ndarray) -> List[HandDetection]:
        """Detect hands in a BGR frame and return structured HandDetection objects."""
        if self._closed or bgr_frame is None or bgr_frame.size == 0:
            return []

        rgb = cv.cvtColor(bgr_frame, cv.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)
        rgb.flags.writeable = True

        detections: List[HandDetection] = []
        if not results.multi_hand_landmarks:
            return detections

        handedness_list = results.multi_handedness or []
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            if idx < len(handedness_list) and handedness_list[idx].classification:
                cls_info = handedness_list[idx].classification[0]
                hand_label = cls_info.label
                hand_score = float(cls_info.score)
            else:
                hand_label = "Hand"
                hand_score = 0.0

            lm_px = calc_landmark_list(bgr_frame, hand_landmarks)
            lm_norm = [
                (float(lm.x), float(lm.y), float(lm.z)) for lm in hand_landmarks.landmark
            ]
            brect = calc_bounding_rect(bgr_frame, hand_landmarks)
            finger_states = estimate_finger_states(lm_px)
            orientation = estimate_hand_orientation(lm_px)
            preprocessed = pre_process_landmark(lm_px)

            detections.append(
                HandDetection(
                    handedness=hand_label,
                    handedness_score=hand_score,
                    landmarks=lm_px,
                    landmarks_norm=lm_norm,
                    bounding_rect=brect,
                    finger_states=finger_states,
                    extended_count=sum(finger_states.values()),
                    orientation=orientation,
                    preprocessed_landmarks=preprocessed,
                )
            )
        return detections

    @staticmethod
    def draw_detection(
        image: np.ndarray,
        detection: HandDetection,
        gesture_label: str = "",
        confidence: Optional[float] = None,
        show_landmarks: bool = True,
        show_bounding_box: bool = True,
        accent_color: Tuple[int, int, int] = (72, 219, 132),
    ) -> np.ndarray:
        """Render skeleton, keypoints, bounding box, and prediction header."""
        lm_pts = detection.landmarks
        if show_landmarks and len(lm_pts) == 21:
            for start_idx, end_idx in HAND_CONNECTIONS:
                p1 = tuple(lm_pts[start_idx])
                p2 = tuple(lm_pts[end_idx])
                cv.line(image, p1, p2, (20, 24, 30), 5, cv.LINE_AA)
                cv.line(image, p1, p2, accent_color, 2, cv.LINE_AA)

            for idx, (x, y) in enumerate(lm_pts):
                radius = 7 if idx in FINGERTIP_INDICES else 4
                fill = (255, 255, 255) if idx not in FINGERTIP_INDICES else (255, 210, 90)
                cv.circle(image, (x, y), radius, fill, -1, cv.LINE_AA)
                cv.circle(image, (x, y), radius, (20, 24, 30), 1, cv.LINE_AA)

        x1, y1, x2, y2 = detection.bounding_rect
        if show_bounding_box:
            cv.rectangle(image, (x1, y1), (x2, y2), accent_color, 2, cv.LINE_AA)
            header = f"{detection.handedness}"
            if gesture_label:
                header += f": {gesture_label}"
            if confidence is not None:
                header += f" ({confidence * 100:.0f}%)"

            (tw, th), _ = cv.getTextSize(header, cv.FONT_HERSHEY_SIMPLEX, 0.58, 1)
            top_y = max(y1 - th - 12, 0)
            cv.rectangle(image, (x1, top_y), (max(x2, x1 + tw + 12), top_y + th + 10), (20, 24, 30), -1)
            cv.putText(
                image,
                header,
                (x1 + 6, top_y + th + 4),
                cv.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                1,
                cv.LINE_AA,
            )
        return image

    @staticmethod
    def draw_point_history(
        image: np.ndarray,
        point_history: Sequence[Sequence[int]],
    ) -> np.ndarray:
        """Draw fading fingertip trail for dynamic finger gestures."""
        for index, point in enumerate(point_history):
            if point[0] > 0 and point[1] > 0:
                cv.circle(
                    image,
                    (int(point[0]), int(point[1])),
                    1 + int(index / 2),
                    (152, 251, 152),
                    2,
                    cv.LINE_AA,
                )
        return image

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._hands.close()
            except Exception:
                pass

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
