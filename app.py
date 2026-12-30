"""OpenCV CLI mode for Real-Time Hand Gesture Recognition (improved from Kazuhito00/app.py)."""
from __future__ import annotations

import argparse
import sys

import cv2 as cv

import config
from src.hand_detector import HandDetector
from src.pipeline import GesturePipeline, open_camera


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-Time Hand Gesture Recognition (OpenCV Window Mode)"
    )
    parser.add_argument("--device", type=int, default=0, help="Camera device index")
    parser.add_argument("--width", type=int, default=960, help="Capture width")
    parser.add_argument("--height", type=int, default=540, help="Capture height")
    parser.add_argument(
        "--max_num_hands", type=int, default=2, help="Maximum hands to track"
    )
    parser.add_argument(
        "--use_static_image_mode", action="store_true", help="MediaPipe static image mode"
    )
    parser.add_argument(
        "--min_detection_confidence",
        type=float,
        default=0.6,
        help="Minimum MediaPipe detection confidence (0.0-1.0)",
    )
    # Fixed upstream bug: original repo erroneously used type=int with default=0.5
    parser.add_argument(
        "--min_tracking_confidence",
        type=float,
        default=0.5,
        help="Minimum MediaPipe tracking confidence (0.0-1.0)",
    )
    parser.add_argument(
        "--speech", action="store_true", help="Enable text-to-speech output"
    )
    return parser.parse_args()


def run_cli(args: argparse.Namespace | None = None) -> int:
    if args is None:
        args = parse_args()

    cfg = config.AppConfig.load()
    cfg.camera_index = args.device
    cfg.frame_width = args.width
    cfg.frame_height = args.height
    cfg.max_num_hands = args.max_num_hands
    cfg.static_image_mode = args.use_static_image_mode
    cfg.min_detection_confidence = args.min_detection_confidence
    cfg.min_tracking_confidence = args.min_tracking_confidence
    if args.speech:
        cfg.enable_speech = True

    pipeline = GesturePipeline(cfg)
    cap = None
    detector = None
    mode = 0  # 0 = inference, 1 = log keypoints
    active_class_id = -1

    print("=== Hand Gesture Recognition (OpenCV Mode) ===")
    print("Keys: [ESC/q] Quit | [k] Log Keypoints Mode | [n] Normal Mode | [0-9] Save Sample")
    print("      [t] Retrain Model | [s] Screenshot | [c] Clear Text")

    try:
        cap = open_camera(
            device_index=cfg.camera_index,
            width=cfg.frame_width,
            height=cfg.frame_height,
            prefer_dshow=cfg.prefer_dshow,
        )
        detector = HandDetector(
            static_image_mode=cfg.static_image_mode,
            max_num_hands=cfg.max_num_hands,
            min_detection_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )

        window_name = "Hand Gesture Recognition"
        while True:
            ret, raw = cap.read()
            if not ret or raw is None:
                print("[ERROR] Failed to read frame from webcam.", file=sys.stderr)
                break

            frame, telemetry = pipeline.process_frame(raw, detector, draw_hud=True)

            if mode == 1:
                cv.putText(
                    frame,
                    "MODE: Logging Key Points (press 0-9 to save sample)",
                    (12, frame.shape[0] - 44),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 220, 255),
                    2,
                    cv.LINE_AA,
                )
            if telemetry.built_text:
                cv.putText(
                    frame,
                    f"Text: {telemetry.built_text[-55:]}",
                    (12, frame.shape[0] - 16),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (255, 255, 255),
                    2,
                    cv.LINE_AA,
                )

            cv.imshow(window_name, frame)
            key = cv.waitKey(10) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("n"):
                mode = 0
                active_class_id = -1
            elif key == ord("k"):
                mode = 1
            elif ord("0") <= key <= ord("9"):
                active_class_id = key - ord("0")
                if mode == 1 and telemetry.hand_results:
                    feats = telemetry.hand_results[0].detection.preprocessed_landmarks
                    pipeline.trainer.log_sample(active_class_id, feats)
                    print(f"[DATASET] Logged sample for class ID {active_class_id}")
            elif key == ord("s"):
                path = pipeline.save_screenshot()
                print(f"[SCREENSHOT] Saved: {path}")
            elif key == ord("c"):
                pipeline.text_converter.clear()
            elif key == ord("t"):
                print("[TRAIN] Retraining model from dataset/gestures.csv ...")
                summary = pipeline.trainer.train(progress_callback=print)
                pipeline.reload_classifier()
                print(
                    f"[TRAIN] Reloaded model ({summary.num_classes} classes, "
                    f"val_acc={summary.val_accuracy * 100:.2f}%)"
                )
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    finally:
        pipeline.shutdown()
        if detector is not None:
            detector.close()
        if cap is not None:
            cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(run_cli())
