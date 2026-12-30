"""Unified entry point for the Hand Gesture Recognition project.

Usage:
    python main.py           # Launch CustomTkinter desktop GUI (default)
    python main.py --cli     # Launch OpenCV webcam window mode
    python main.py --train   # Retrain gesture classifier and export TFLite model
"""
from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-Time Hand Gesture Recognition")
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run lightweight OpenCV window mode instead of the GUI",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train/retrain the gesture classification model from dataset/gestures.csv",
    )
    parser.add_argument(
        "--no-autostart",
        action="store_true",
        help="Open GUI without automatically starting the webcam",
    )
    parser.add_argument("--device", type=int, default=0, help="Camera index for --cli mode")
    args = parser.parse_args()

    if args.train:
        from src.gesture_trainer import GestureTrainer

        trainer = GestureTrainer()
        summary = trainer.train(progress_callback=print)
        print("\n=== Training Summary ===")
        print(f"Classes        : {summary.num_classes} ({', '.join(summary.labels)})")
        print(f"Total Samples  : {summary.total_samples}")
        print(f"Val Accuracy   : {summary.val_accuracy * 100:.2f}%")
        print(f"Val Loss       : {summary.val_loss:.4f}")
        print(f"TFLite Model   : {summary.model_tflite_path}")
        print(f"Confusion Mat. : {summary.confusion_matrix_path}")
        return 0

    if args.cli:
        import app as cli_app

        cli_args = argparse.Namespace(
            device=args.device,
            width=960,
            height=540,
            max_num_hands=2,
            use_static_image_mode=False,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
            speech=False,
        )
        return cli_app.run_cli(cli_args)

    from gui_app import launch_gui

    launch_gui(auto_start=not args.no_autostart)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
