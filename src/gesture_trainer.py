"""Custom gesture dataset management and MLP -> TFLite training pipeline."""
from __future__ import annotations

import csv
import json
import threading
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

import config


@dataclass
class TrainingSummary:
    """Metrics and artifact paths returned after training finishes."""

    num_classes: int
    total_samples: int
    train_samples: int
    test_samples: int
    val_accuracy: float
    val_loss: float
    epochs_ran: int
    labels: List[str]
    model_tflite_path: str
    model_hdf5_path: str
    confusion_matrix_path: str
    classification_report_text: str
    trained_at: str


class GestureTrainer:
    """Handles capturing, labeling, validating, and training custom hand gestures."""

    EXPECTED_FEATURES = 42  # 21 landmarks * (x, y)

    def __init__(
        self,
        dataset_path: Path | str = config.GESTURES_CSV,
        labels_path: Path | str = config.LABELS_CSV,
        model_hdf5_path: Path | str = config.KEYPOINT_MODEL_HDF5,
        model_tflite_path: Path | str = config.KEYPOINT_MODEL_TFLITE,
        model_labels_path: Path | str = config.KEYPOINT_LABELS_CSV,
        metadata_path: Path | str = config.TRAINING_METADATA_PATH,
        confusion_matrix_path: Path | str = config.CONFUSION_MATRIX_PATH,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.labels_path = Path(labels_path)
        self.model_hdf5_path = Path(model_hdf5_path)
        self.model_tflite_path = Path(model_tflite_path)
        self.model_labels_path = Path(model_labels_path)
        self.metadata_path = Path(metadata_path)
        self.confusion_matrix_path = Path(confusion_matrix_path)

        self._lock = threading.Lock()
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)
        self.labels_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_tflite_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Label management
    # ------------------------------------------------------------------
    def get_labels(self) -> List[str]:
        if not self.labels_path.exists():
            # Fallback to model labels CSV if present
            if self.model_labels_path.exists():
                self.labels_path.write_text(
                    self.model_labels_path.read_text(encoding="utf-8-sig"),
                    encoding="utf-8",
                )
            else:
                return []
        labels: List[str] = []
        with self.labels_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f):
                if row and row[0].strip():
                    labels.append(row[0].strip())
        return labels

    def save_labels(self, labels: Sequence[str]) -> None:
        clean = [lbl.strip() for lbl in labels if lbl.strip()]
        with self._lock:
            for path in (self.labels_path, self.model_labels_path):
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    for name in clean:
                        writer.writerow([name])

    def add_label(self, name: str) -> int:
        """Add a new gesture label (case-insensitive dedup) and return its class ID."""
        clean = name.strip()
        if not clean:
            raise ValueError("Gesture label cannot be empty.")
        if "," in clean:
            raise ValueError("Gesture label cannot contain commas.")

        labels = self.get_labels()
        for idx, existing in enumerate(labels):
            if existing.lower() == clean.lower():
                return idx

        labels.append(clean)
        self.save_labels(labels)
        return len(labels) - 1

    # ------------------------------------------------------------------
    # Sample logging & inspection
    # ------------------------------------------------------------------
    def log_sample(self, class_id: int, features: Sequence[float]) -> None:
        if class_id < 0:
            raise ValueError(f"Invalid class ID: {class_id}")
        if len(features) != self.EXPECTED_FEATURES:
            raise ValueError(
                f"Expected {self.EXPECTED_FEATURES} landmark features, got {len(features)}."
            )
        row = [int(class_id), *[round(float(v), 6) for v in features]]
        with self._lock:
            with self.dataset_path.open("a", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(row)

    def get_sample_counts(self) -> Dict[int, int]:
        if not self.dataset_path.exists():
            return {}
        counts: Counter[int] = Counter()
        with self._lock:
            with self.dataset_path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.reader(f):
                    if not row or len(row) != self.EXPECTED_FEATURES + 1:
                        continue
                    try:
                        counts[int(row[0])] += 1
                    except ValueError:
                        continue
        return dict(sorted(counts.items()))

    def get_labeled_counts(self) -> List[Tuple[int, str, int]]:
        labels = self.get_labels()
        counts = self.get_sample_counts()
        max_id = max(
            [len(labels) - 1, *counts.keys()],
            default=-1,
        )
        summary: List[Tuple[int, str, int]] = []
        for cid in range(max_id + 1):
            name = labels[cid] if cid < len(labels) else f"Class {cid}"
            summary.append((cid, name, counts.get(cid, 0)))
        return summary

    def delete_class_samples(self, class_id: int) -> int:
        """Remove all samples belonging to a specific class ID. Returns removed count."""
        if not self.dataset_path.exists():
            return 0
        removed = 0
        kept: List[List[str]] = []
        with self._lock:
            with self.dataset_path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.reader(f):
                    if not row:
                        continue
                    try:
                        cid = int(row[0])
                    except ValueError:
                        continue
                    if cid == class_id:
                        removed += 1
                    else:
                        kept.append(row)
            with self.dataset_path.open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerows(kept)
        return removed

    def load_dataset(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.dataset_path}")

        features: List[List[float]] = []
        targets: List[int] = []
        with self._lock:
            with self.dataset_path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.reader(f):
                    if len(row) != self.EXPECTED_FEATURES + 1:
                        continue
                    try:
                        cid = int(row[0])
                        vec = [float(v) for v in row[1:]]
                    except ValueError:
                        continue
                    features.append(vec)
                    targets.append(cid)

        if not features:
            raise ValueError(f"Dataset {self.dataset_path} contains no valid rows.")

        return np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.int32)

    # ------------------------------------------------------------------
    # Training & TFLite export
    # ------------------------------------------------------------------
    def train(
        self,
        epochs: int = 120,
        batch_size: int = 64,
        patience: int = 15,
        test_size: float = 0.25,
        random_seed: int = 42,
        save_confusion_matrix: bool = True,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> TrainingSummary:
        """Train an MLP classifier on gestures.csv, export Keras HDF5 + TFLite."""
        import tensorflow as tf

        def _notify(msg: str) -> None:
            if progress_callback:
                progress_callback(msg)

        _notify("Loading dataset...")
        X, y = self.load_dataset()
        labels = self.get_labels()

        unique_classes = sorted(set(int(c) for c in y))
        if len(unique_classes) < 2:
            raise ValueError(
                f"Need at least 2 gesture classes with samples to train (found {len(unique_classes)})."
            )

        class_counts = Counter(int(c) for c in y)
        too_small = [c for c, n in class_counts.items() if n < 5]
        if too_small:
            names = [labels[c] if c < len(labels) else str(c) for c in too_small]
            raise ValueError(
                f"Classes need at least 5 samples each before training: {', '.join(names)}."
            )

        num_classes = max(unique_classes) + 1
        while len(labels) < num_classes:
            labels.append(f"Class {len(labels)}")
        self.save_labels(labels)

        # Use stratified split when every class has >= 2 samples
        stratify = y if min(class_counts.values()) >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_seed,
            stratify=stratify,
        )

        _notify(
            f"Building MLP for {num_classes} classes ({len(X_train)} train / {len(X_test)} val)..."
        )
        tf.keras.utils.set_random_seed(random_seed)

        # Slightly wider capacity when custom gestures expand class count
        hidden1 = 32 if num_classes > 4 else 20
        hidden2 = 16 if num_classes > 4 else 10
        model = tf.keras.models.Sequential(
            [
                tf.keras.layers.Input(shape=(self.EXPECTED_FEATURES,)),
                tf.keras.layers.Dropout(0.15),
                tf.keras.layers.Dense(hidden1, activation="relu"),
                tf.keras.layers.Dropout(0.25),
                tf.keras.layers.Dense(hidden2, activation="relu"),
                tf.keras.layers.Dense(num_classes, activation="softmax"),
            ]
        )
        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=max(5, int(patience)),
                restore_best_weights=True,
                verbose=0,
            ),
        ]

        _notify("Training neural network...")
        history = model.fit(
            X_train,
            y_train,
            epochs=max(10, int(epochs)),
            batch_size=max(8, min(int(batch_size), len(X_train))),
            validation_data=(X_test, y_test),
            callbacks=callbacks,
            verbose=0,
        )

        val_loss, val_acc = model.evaluate(X_test, y_test, verbose=0)
        epochs_ran = len(history.history.get("loss", []))

        # Evaluation report & confusion matrix
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        present_ids = sorted(set(int(c) for c in np.concatenate([y_test, y_pred])))
        present_names = [labels[c] if c < len(labels) else f"Class {c}" for c in present_ids]
        report_text = classification_report(
            y_test,
            y_pred,
            labels=present_ids,
            target_names=present_names,
            zero_division=0,
        )

        cm_path_str = ""
        if save_confusion_matrix:
            try:
                self._save_confusion_matrix(y_test, y_pred, present_ids, present_names)
                cm_path_str = str(self.confusion_matrix_path)
            except Exception as exc:
                _notify(f"Warning: could not render confusion matrix ({exc}).")

        # Save Keras HDF5 (inference-only)
        _notify("Saving Keras model and exporting TensorFlow Lite...")
        self.model_hdf5_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(self.model_hdf5_path), include_optimizer=False)

        # Convert and save quantized TFLite model
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_bytes = converter.convert()
        self.model_tflite_path.write_bytes(tflite_bytes)

        summary = TrainingSummary(
            num_classes=num_classes,
            total_samples=int(len(X)),
            train_samples=int(len(X_train)),
            test_samples=int(len(X_test)),
            val_accuracy=round(float(val_acc), 4),
            val_loss=round(float(val_loss), 4),
            epochs_ran=int(epochs_ran),
            labels=labels[:num_classes],
            model_tflite_path=str(self.model_tflite_path),
            model_hdf5_path=str(self.model_hdf5_path),
            confusion_matrix_path=cm_path_str,
            classification_report_text=report_text,
            trained_at=datetime.now().isoformat(timespec="seconds"),
        )

        self.metadata_path.write_text(
            json.dumps(asdict(summary), indent=2), encoding="utf-8"
        )
        _notify(
            f"Training complete! Validation accuracy: {summary.val_accuracy * 100:.2f}% "
            f"({epochs_ran} epochs)"
        )
        return summary

    def _save_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        present_ids: List[int],
        present_names: List[str],
    ) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cm = confusion_matrix(y_true, y_pred, labels=present_ids)
        fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=130)
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set(
            xticks=np.arange(len(present_names)),
            yticks=np.arange(len(present_names)),
            xticklabels=present_names,
            yticklabels=present_names,
            ylabel="True Label",
            xlabel="Predicted Label",
            title="Hand Gesture Classification Confusion Matrix",
        )
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

        thresh = cm.max() / 2.0 if cm.size else 0.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    format(cm[i, j], "d"),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "#111827",
                )
        fig.tight_layout()
        self.confusion_matrix_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(self.confusion_matrix_path), bbox_inches="tight")
        plt.close(fig)

    def load_last_metadata(self) -> Optional[dict]:
        if not self.metadata_path.exists():
            return None
        try:
            return json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except Exception:
            return None
