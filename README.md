# Real-Time Hand Gesture Recognition Studio

A complete, modular **Real-Time Hand Gesture Recognition System** built with Python, OpenCV, MediaPipe, TensorFlow / TensorFlow Lite, and CustomTkinter, adapted and extended from [`Kazuhito00/hand-gesture-recognition-using-mediapipe`](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe).

The original upstream repository is preserved locally in `original_reference/` for reference (excluded from version control via `.gitignore`).

---

## 1. Problem Statement & Objectives

Human-computer interaction often relies on touch or physical input devices. This project provides a low-latency, CPU-friendly webcam application that detects hands, extracts 21 landmarks per hand, classifies static hand signs and dynamic fingertip motions in real time, and extends the base classifier with custom gesture training and accessibility features.

**Objectives:**
- Real-time webcam detection and tracking of up to 2 hands with 21 landmarks each.
- Static hand-sign classification (`Open`, `Close`, `Pointer`, plus custom gestures) with confidence scores.
- Dynamic fingertip motion recognition (`Stop`, `Clockwise`, `Counter Clockwise`, `Move`).
- Custom gesture capture, CSV dataset management, and one-click MLP → TensorFlow Lite retraining.
- Clean, responsive desktop GUI with start/stop controls, metrics, and toggleable modules.
- Gesture-to-text, non-blocking text-to-speech, recognition history logging, and safe custom commands.

---

## 2. Technologies Used

| Component | Version (Tested) | Purpose |
| --- | --- | --- |
| Python | 3.10.11 (64-bit) | Isolated project virtual environment (`.venv`) |
| MediaPipe | 0.10.21 | 21-point hand landmark detection (`mp.solutions.hands`) |
| OpenCV | 4.10.0.84 (`opencv-contrib-python`) | Webcam capture (`CAP_DSHOW`), rendering, FPS ticks |
| TensorFlow / TFLite | 2.15.1 | MLP training, quantization, and fast CPU inference |
| NumPy / Protobuf | 1.26.4 / 4.25.9 | Numerical preprocessing and runtime compatibility |
| scikit-learn / Matplotlib | 1.5.2 / 3.9.4 | Stratified splits, metrics, confusion matrix export |
| CustomTkinter / Pillow | 6.0.0 / 12.3.0 | Modern dark-mode desktop GUI and live frame rendering |
| pyttsx3 | 2.99 | Non-blocking offline Windows text-to-speech (SAPI5) |
| pytest | 9.2.0 | Automated unit and webcam integration tests |

---

## 3. System Requirements

- **OS:** Windows 10 / 11 (64-bit)
- **Python:** 3.10.x *(Python 3.14 is not yet supported by TensorFlow 2.15 / MediaPipe 0.10.21)*
- **Hardware:** Built-in or USB webcam, 4+ GB RAM (tested on Intel Core i7-1165G7, 15.8 GB RAM)

---

## 4. Project Structure

```text
Hand-Gesture-Recognition/
├── main.py                      # Unified entry point (GUI, --cli, --train)
├── gui_app.py                   # CustomTkinter desktop GUI
├── app.py                       # Refactored OpenCV CLI window mode
├── config.py                    # Centralized paths & persisted AppConfig
├── run_app.bat                  # One-click Windows launcher
├── requirements.txt             # Exact tested dependency pins
├── README.md                    # Documentation
├── LICENSE                      # Apache License 2.0
│
├── original_reference/          # Unmodified upstream repository
│
├── src/
│   ├── __init__.py
│   ├── fps_calc.py              # Smoothed FPS calculator
│   ├── hand_detector.py         # MediaPipe wrapper, finger states, orientation
│   ├── gesture_classifier.py    # Thread-safe TFLite classifiers + confidence
│   ├── gesture_trainer.py       # Custom CSV manager + MLP/TFLite trainer
│   ├── text_converter.py        # Debounced gesture-to-text builder
│   ├── speech_converter.py      # Threaded pyttsx3 TTS engine
│   ├── command_handler.py       # Custom command dispatcher (OS gated)
│   ├── history_logger.py        # Recognition history + CSV/JSON export
│   └── pipeline.py              # Shared real-time capture/inference engine
│
├── models/
│   ├── keypoint_classifier.tflite
│   ├── keypoint_classifier.hdf5
│   ├── keypoint_classifier_label.csv
│   ├── point_history_classifier.tflite
│   ├── point_history_classifier.hdf5
│   ├── point_history_classifier_label.csv
│   └── training_metadata.json
│
├── dataset/
│   ├── gestures.csv             # 4,450+ normalized 42D keypoint samples
│   ├── labels.csv               # Gesture class names
│   └── point_history.csv        # 5,296 fingertip trajectory samples
│
├── assets/
├── screenshots/
│   └── confusion_matrix.png     # Latest evaluation confusion matrix
└── tests/
    └── test_pipeline.py         # 12 automated unit & live webcam tests
```

---

## 5. Installation & Setup

From inside `Hand-Gesture-Recognition/`:

```powershell
# 1. Create a Python 3.10 virtual environment (leaves global Python untouched)
py -3.10 -m venv .venv

# 2. Activate it
.\.venv\Scripts\Activate.ps1

# 3. Install verified compatible dependencies
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

---

## 6. How to Run

### Option A: Double-click launcher (Windows)
Double-click `run_app.bat`.

### Option B: Desktop GUI (default)
```powershell
.\.venv\Scripts\python.exe main.py
```

### Option C: Lightweight OpenCV Window Mode
```powershell
.\.venv\Scripts\python.exe main.py --cli --device 0
```
**Keyboard shortcuts in OpenCV mode:**
- `ESC` / `q` — Quit cleanly
- `k` — Keypoint sample logging mode (press `0`–`9` to append sample to `dataset/gestures.csv`)
- `n` — Return to normal inference mode
- `t` — Retrain model and hot-reload
- `s` — Save screenshot to `screenshots/`
- `c` — Clear gesture-to-text buffer

### Option D: Retrain Model from Command Line
```powershell
.\.venv\Scripts\python.exe main.py --train
```

---

## 7. Custom Gesture Training Procedure

No code edits are required to add new gestures:

1. Open the GUI and switch to the **Train** tab.
2. Enter a new gesture name (e.g., `ThumbsUp`, `Peace`, `OK`) and click **Add** — it automatically gets the next class ID in `dataset/labels.csv`.
3. Select the gesture label from the dropdown, set **Samples to capture** (recommended: 80–150), ensure your hand is visible in the webcam, and click **Record Samples**.
4. Slightly vary hand tilt, distance, and position while recording.
5. Click **Train & Reload Model** — training runs in a background thread, saves `.hdf5` and quantized `.tflite` models, updates `models/training_metadata.json`, exports `screenshots/confusion_matrix.png`, and hot-reloads the live classifier.

---

## 8. Safety Controls for Custom Commands

- **OS-level system controls** (`volume_up`, `volume_down`, `play_pause`) are **DISABLED by default**.
- Safe in-app commands (`append_text`, `speak_last`, `log_event`, `capture_screenshot`) can be enabled freely.
- Toggling **Enable OS-Level Media Keys** displays an explicit confirmation dialog before any Windows media key event can be triggered.

---

## 9. Issues Diagnosed & Fixed

| Issue | Cause | Fix |
| --- | --- | --- |
| Python 3.14 incompatibility | Default system Python (`3.14.3`) lacks TensorFlow/MediaPipe wheels | Built isolated `.venv` using installed Python `3.10.11` |
| `mediapipe==0.10.14` unavailable on index | Older wheel unavailable; `0.10.30+` removed `mp.solutions` | Pinned `mediapipe==0.10.21` (retains `mp.solutions.hands`) |
| Upstream `--min_tracking_confidence` crash | Original `app.py` defined `type=int` with `default=0.5` | Fixed to `type=float` in refactored `app.py` |
| Potential division-by-zero in preprocessing | `pre_process_landmark` divided by `max_value` without checking `0` | Added explicit zero-guard returning `[0.0] * 42` |
| Relative path failures | Original scripts only worked when invoked from repo root | Centralized absolute paths via `PROJECT_ROOT` in `config.py` |
| First gesture suppressed by text debouncer | `_last_emitted_time` initialized to `0.0` (caught by pytest!) | Initialized to `float("-inf")` in `src/text_converter.py` |
| Windows MSMF webcam stalls | Default OpenCV backend can hang on integrated laptop cameras | Prefer `cv2.CAP_DSHOW` with automatic `CAP_ANY` fallback |
| GUI / TTS thread freezing | Blocking COM/SAPI5 speech or inference on UI thread | Dedicated daemon threads for camera capture, training, and TTS |
| Missing `git` binary | `git` not installed on Windows PATH | Downloaded official GitHub archive directly into `original_reference/` |

---

## 10. Model Evaluation & Screenshots

Trained on `dataset/gestures.csv` (**4,450 samples**: 3,337 train / 1,113 validation, stratified split, early stopping at epoch 114):

- **Validation Accuracy:** **98.11%**
- **Validation Loss:** `0.0923`

| Gesture | Precision | Recall | F1-Score | Support |
| --- | :---: | :---: | :---: | :---: |
| Open | 0.98 | 1.00 | 0.99 | 381 |
| Close | 0.99 | 0.97 | 0.98 | 393 |
| Pointer | 0.98 | 0.98 | 0.98 | 339 |
| **Macro Avg / Weighted Avg** | **0.98** | **0.98** | **0.98** | **1,113** |

![Confusion Matrix](screenshots/confusion_matrix.png)

---

## 11. Test Results (Actually Executed)

Command executed:
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_pipeline.py -v
```

Result: **12 passed, 0 failed** (12.32s):
1. `test_preprocess_landmark_normal_and_zero_guard` — PASSED
2. `test_preprocess_point_history` — PASSED
3. `test_finger_states_and_orientation` — PASSED
4. `test_hand_detector_no_hand` — PASSED
5. `test_classifiers_load_and_predict_real_dataset` — PASSED
6. `test_custom_gesture_training_save_and_reload` — PASSED
7. `test_text_converter_debounce_and_mapping` — PASSED
8. `test_command_handler_blocks_os_actions_by_default` — PASSED
9. `test_history_logger_and_exports` — PASSED
10. `test_speech_converter_safe_lifecycle` — PASSED
11. `test_fps_calc` — PASSED
12. `test_live_webcam_and_pipeline_cleanup` — PASSED

Additional executed checks:
- **GUI startup & clean shutdown smoke test:** PASSED (`Hand Gesture Recognition Studio` created and closed cleanly).
- **CLI `--help` & `--min_tracking_confidence 0.5` parse test:** PASSED (`float`).

> **Note:** Automated tests verify live webcam capture (`640x480` via `CAP_DSHOW`), no-hand MediaPipe handling, and dataset-based gesture accuracy. Live physical hand-in-front-of-camera accuracy depends on lighting, camera framing, and user pose when you run the GUI.

---

## 12. Troubleshooting

- **Webcam does not open:** Close Zoom/Teams/Camera app, check **Windows Settings → Privacy → Camera**, or switch the Camera Device Index (`0`, `1`, `2`) in the **Features** tab.
- **Low FPS or lag:** Lower `frame_width` / `frame_height` in `config.py`, disable **Dynamic Finger Motion Model**, or set `max_num_hands` to `1`.
- **Incorrect predictions:** Ensure good lighting against a contrasting background, or add 80–150 custom samples of your hand pose in the **Train** tab and retrain.
- **TTS silent:** Toggle **Gesture-to-Speech (TTS)** ON in the **Features** tab and verify Windows speech voices are enabled.

---

## 13. Future Enhancements

- Add dynamic motion sequence recording directly inside the GUI **Train** tab (LSTM / point-history retraining).
- Migrate saved Keras archive format from legacy `.hdf5` to `.keras`.
- Support ASL alphabet / two-hand gesture combinations and webcam preview thumbnails.
- Package as a standalone Windows executable using PyInstaller.

---

## 14. Attribution & License

This project builds upon:
- **Original Repository:** [Kazuhito00/hand-gesture-recognition-using-mediapipe](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe) by **Kazuhito Takahashi**
- **License:** Apache License 2.0 (see [LICENSE](LICENSE)). All original copyright and attribution notices are retained.
