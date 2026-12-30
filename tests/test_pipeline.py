"""Automated verification suite for Hand Gesture Recognition."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.command_handler import GestureCommandHandler
from src.fps_calc import CvFpsCalc
from src.gesture_classifier import KeyPointClassifier, PointHistoryClassifier
from src.gesture_trainer import GestureTrainer
from src.hand_detector import (
    HandDetector,
    estimate_finger_states,
    estimate_hand_orientation,
    pre_process_landmark,
    pre_process_point_history,
)
from src.history_logger import GestureHistoryLogger
from src.pipeline import GesturePipeline, open_camera
from src.speech_converter import GestureSpeechConverter
from src.text_converter import GestureTextConverter


def _synthetic_open_hand() -> list[list[int]]:
    """Return 21 plausible upright open-hand pixel coordinates."""
    return [
        [200, 300],  # 0 wrist
        [170, 270], [145, 240], [120, 215], [95, 195],   # thumb
        [175, 210], [170, 165], [168, 130], [166, 95],   # index
        [200, 205], [200, 155], [200, 115], [200, 80],   # middle
        [225, 212], [230, 165], [232, 130], [234, 98],   # ring
        [250, 225], [260, 185], [266, 155], [272, 128],  # pinky
    ]


def _synthetic_closed_fist() -> list[list[int]]:
    """Return 21 plausible closed-fist pixel coordinates."""
    return [
        [200, 300],  # 0 wrist
        [175, 278], [160, 260], [175, 250], [190, 255],  # thumb tucked
        [175, 230], [175, 215], [180, 238], [182, 252],  # index curled
        [200, 228], [200, 212], [202, 236], [202, 252],  # middle curled
        [225, 232], [225, 216], [220, 238], [218, 254],  # ring curled
        [248, 240], [248, 226], [240, 246], [236, 258],  # pinky curled
    ]


def test_preprocess_landmark_normal_and_zero_guard():
    lm = _synthetic_open_hand()
    vec = pre_process_landmark(lm)
    assert len(vec) == 42
    assert vec[0] == 0.0 and vec[1] == 0.0
    assert max(abs(v) for v in vec) == pytest.approx(1.0)

    # All-identical points must NOT divide by zero
    zeros = [[50, 50] for _ in range(21)]
    vec_zero = pre_process_landmark(zeros)
    assert vec_zero == [0.0] * 42

    with pytest.raises(ValueError):
        pre_process_landmark([[0, 0]] * 10)


def test_preprocess_point_history():
    hist = [[100, 100], [110, 100], [120, 120]]
    out = pre_process_point_history((200, 400, 3), hist)
    assert len(out) == 6
    assert out[0] == 0.0 and out[1] == 0.0
    assert out[2] == pytest.approx(10.0 / 400.0)
    assert out[5] == pytest.approx(20.0 / 200.0)
    assert pre_process_point_history((0, 0, 3), []) == []


def test_finger_states_and_orientation():
    open_states = estimate_finger_states(_synthetic_open_hand())
    assert sum(open_states.values()) == 5
    assert estimate_hand_orientation(_synthetic_open_hand()) == "Up"

    fist_states = estimate_finger_states(_synthetic_closed_fist())
    assert sum(fist_states.values()) <= 1


def test_hand_detector_no_hand():
    with HandDetector(static_image_mode=True, max_num_hands=2) as detector:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.process(blank)
        assert detections == []


def test_classifiers_load_and_predict_real_dataset():
    kpc = KeyPointClassifier(
        model_path=config.KEYPOINT_MODEL_TFLITE,
        label_path=config.KEYPOINT_LABELS_CSV,
    )
    assert len(kpc.labels) >= 3

    # Evaluate on a sample slice from dataset/gestures.csv
    correct = 0
    checked = 0
    with config.GESTURES_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    step = max(1, len(rows) // 60)
    for row in rows[::step]:
        cid = int(row[0])
        feats = [float(v) for v in row[1:]]
        pred = kpc.predict(feats, confidence_threshold=0.0)
        assert 0.0 <= pred.confidence <= 1.0
        assert sum(pred.probabilities) == pytest.approx(1.0, abs=1e-2)
        if pred.class_id == cid:
            correct += 1
        checked += 1
    assert checked >= 50
    assert (correct / checked) >= 0.85

    phc = PointHistoryClassifier(
        model_path=config.POINT_HISTORY_MODEL_TFLITE,
        label_path=config.POINT_HISTORY_LABELS_CSV,
    )
    res = phc.predict([0.0] * 32)
    assert res.label in phc.labels


def test_custom_gesture_training_save_and_reload(tmp_path: Path):
    ds = tmp_path / "gestures.csv"
    lbl = tmp_path / "labels.csv"
    mlbl = tmp_path / "model_labels.csv"
    h5 = tmp_path / "model.hdf5"
    tflite = tmp_path / "model.tflite"
    meta = tmp_path / "meta.json"
    cm = tmp_path / "cm.png"

    trainer = GestureTrainer(
        dataset_path=ds,
        labels_path=lbl,
        model_hdf5_path=h5,
        model_tflite_path=tflite,
        model_labels_path=mlbl,
        metadata_path=meta,
        confusion_matrix_path=cm,
    )

    id_a = trainer.add_label("Wave")
    id_b = trainer.add_label("Pinch")
    id_c = trainer.add_label("ThumbsUp")
    assert (id_a, id_b, id_c) == (0, 1, 2)
    # Dedup check
    assert trainer.add_label("wave") == 0

    rng = np.random.default_rng(7)
    centers = {
        0: np.full(42, -0.6, dtype=np.float32),
        1: np.zeros(42, dtype=np.float32),
        2: np.full(42, 0.6, dtype=np.float32),
    }
    for cid, center in centers.items():
        for _ in range(30):
            sample = np.clip(center + rng.normal(0, 0.08, size=42), -1.0, 1.0)
            trainer.log_sample(cid, sample.tolist())

    summary = trainer.train(epochs=30, batch_size=16, patience=10, save_confusion_matrix=True)
    assert summary.num_classes == 3
    assert summary.total_samples == 90
    assert summary.val_accuracy >= 0.90
    assert tflite.exists() and h5.exists() and cm.exists() and meta.exists()

    clf = KeyPointClassifier(model_path=tflite, label_path=mlbl, confidence_threshold=0.5)
    pred = clf.predict(centers[2].tolist())
    assert pred.label == "ThumbsUp"
    assert pred.confidence >= 0.8

    removed = trainer.delete_class_samples(2)
    assert removed == 30


def test_text_converter_debounce_and_mapping():
    conv = GestureTextConverter(
        gesture_map={"Open": "Hello", "Close": "Bye"},
        stability_frames=3,
        cooldown_seconds=1.0,
        enabled=True,
    )
    assert conv.update("Open", now=0.0) is None
    assert conv.update("Open", now=0.1) is None
    assert conv.update("Open", now=0.2) == "Hello"
    assert conv.update("Open", now=0.5) is None  # cooldown
    assert conv.update("Close", now=0.9) is None
    assert conv.update("Close", now=1.0) is None
    assert conv.update("Close", now=1.1) == "Bye"
    assert conv.text == "Hello Bye"
    conv.backspace()
    assert conv.text == "Hello"
    conv.clear()
    assert conv.text == ""


def test_command_handler_blocks_os_actions_by_default():
    called = []
    handler = GestureCommandHandler(
        command_map={"Open": "log_event", "Close": "volume_up"},
        enabled=True,
        enable_os_commands=False,
        cooldown_seconds=0.5,
    )
    handler.register_callback("log_event", lambda g: (called.append(g) or "logged"))

    r1 = handler.handle("Open", now=1.0)
    assert r1 is not None and r1.executed is True
    assert called == ["Open"]

    r2 = handler.handle("Close", now=2.0)
    assert r2 is not None and r2.executed is False
    assert "Blocked OS command" in r2.message


def test_history_logger_and_exports(tmp_path: Path):
    logger = GestureHistoryLogger(max_entries=10, min_interval_seconds=1.0, enabled=True)
    assert logger.record("Open", 0.92, "Right", "Stop", 5, force=True) is not None
    assert logger.record("Open", 0.90, "Right") is None  # suppressed by interval
    assert logger.record("Close", 0.88, "Left") is not None
    assert len(logger.get_entries()) == 2

    csv_out = logger.export_csv(tmp_path / "hist.csv")
    json_out = logger.export_json(tmp_path / "hist.json")
    assert csv_out.exists() and json_out.exists()
    logger.clear()
    assert logger.get_entries() == []


def test_speech_converter_safe_lifecycle():
    tts = GestureSpeechConverter(enabled=False)
    assert tts.speak("Hello") is False
    tts.stop()


def test_fps_calc():
    calc = CvFpsCalc(buffer_len=5)
    val = calc.get()
    assert val >= 0.0


def test_live_webcam_and_pipeline_cleanup():
    cap = open_camera(device_index=0, width=640, height=480, prefer_dshow=True)
    try:
        ret, frame = cap.read()
        assert ret and frame is not None and frame.size > 0
        pipeline = GesturePipeline(config.AppConfig(enable_speech=False))
        with HandDetector(static_image_mode=False, max_num_hands=2) as detector:
            out_frame, telemetry = pipeline.process_frame(frame, detector, draw_hud=True)
            assert out_frame.shape == frame.shape
            assert telemetry.hands_detected >= 0
            assert telemetry.fps >= 0.0
        pipeline.shutdown()
    finally:
        cap.release()
