"""Modern CustomTkinter desktop GUI for Real-Time Hand Gesture Recognition."""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Optional

import cv2 as cv
import customtkinter as ctk
from PIL import Image

import config
from src.command_handler import GestureCommandHandler
from src.pipeline import GesturePipeline


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")


class HandGestureGUI(ctk.CTk):
    """Responsive desktop application with live feed, training studio, history & controls."""

    def __init__(self, auto_start: bool = True) -> None:
        super().__init__()
        self.title("Hand Gesture Recognition Studio")
        self.geometry("1080x640")
        self.minsize(920, 560)

        self.cfg = config.AppConfig.load()
        self.pipeline = GesturePipeline(self.cfg)
        self._training_active = False
        self._closed = False
        self._current_ctk_image: Optional[ctk.CTkImage] = None

        self._build_ui()
        self._refresh_training_views()
        self._refresh_command_editors()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

        if auto_start:
            self.after(200, self._start_camera)

        self._poll_ui()

    # ------------------------------------------------------------------
    # UI layout
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2, minsize=390)
        self.grid_rowconfigure(1, weight=1)

        # Header Bar
        header = ctk.CTkFrame(self, height=58, corner_radius=0, fg_color="#111827")
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        title_lbl = ctk.CTkLabel(
            header,
            text="Hand Gesture Recognition Studio",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#F9FAFB",
        )
        title_lbl.grid(row=0, column=0, padx=20, pady=12, sticky="w")

        self.status_badge = ctk.CTkLabel(
            header,
            text="  ● Stopped  ",
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#374151",
            text_color="#E5E7EB",
            corner_radius=12,
            height=28,
        )
        self.status_badge.grid(row=0, column=1, padx=10, sticky="w")

        btn_frame = ctk.CTkFrame(header, fg_color="transparent")
        btn_frame.grid(row=0, column=2, padx=16, pady=10, sticky="e")

        self.start_btn = ctk.CTkButton(
            btn_frame,
            text="Start Camera",
            width=120,
            fg_color="#10B981",
            hover_color="#059669",
            command=self._start_camera,
        )
        self.start_btn.pack(side="left", padx=4)

        self.stop_btn = ctk.CTkButton(
            btn_frame,
            text="Stop",
            width=84,
            fg_color="#EF4444",
            hover_color="#DC2626",
            command=self._stop_camera,
            state="disabled",
        )
        self.stop_btn.pack(side="left", padx=4)

        self.shot_btn = ctk.CTkButton(
            btn_frame,
            text="Screenshot",
            width=100,
            fg_color="#374151",
            hover_color="#4B5563",
            command=self._take_screenshot,
        )
        self.shot_btn.pack(side="left", padx=4)

        # Left column: Video + Metrics + Text Builder
        left = ctk.CTkFrame(self, fg_color="transparent")
        left.grid(row=1, column=0, padx=(16, 8), pady=14, sticky="nsew")
        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)

        video_card = ctk.CTkFrame(left, corner_radius=12, fg_color="#0F172A")
        video_card.grid(row=0, column=0, sticky="nsew")
        video_card.grid_rowconfigure(0, weight=1)
        video_card.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(
            video_card,
            text="Webcam stopped.\nClick 'Start Camera' to begin real-time gesture recognition.",
            font=ctk.CTkFont(size=14),
            text_color="#94A3B8",
        )
        self.video_label.grid(row=0, column=0, padx=8, pady=8, sticky="nsew")

        # Metrics row
        metrics = ctk.CTkFrame(left, fg_color="transparent")
        metrics.grid(row=1, column=0, pady=(10, 0), sticky="ew")
        for i in range(5):
            metrics.grid_columnconfigure(i, weight=1)

        self.metric_gesture = self._make_metric_card(metrics, 0, "GESTURE", "No Hand")
        self.metric_conf = self._make_metric_card(metrics, 1, "CONFIDENCE", "0%")
        self.metric_hands = self._make_metric_card(metrics, 2, "HANDS", "0")
        self.metric_fps = self._make_metric_card(metrics, 3, "FPS", "0.0")
        self.metric_finger = self._make_metric_card(metrics, 4, "FINGER MOTION", "-")

        # Gesture-to-text bar
        text_card = ctk.CTkFrame(left, corner_radius=10, fg_color="#1E293B")
        text_card.grid(row=2, column=0, pady=(10, 0), sticky="ew")
        text_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            text_card,
            text="Gesture-to-Text Output",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#94A3B8",
        ).grid(row=0, column=0, padx=12, pady=(8, 0), sticky="w")

        self.text_output = ctk.CTkEntry(
            text_card,
            placeholder_text="Hold a gesture steadily to append text here...",
            height=36,
            font=ctk.CTkFont(size=14),
        )
        self.text_output.grid(row=1, column=0, padx=12, pady=(4, 10), sticky="ew")

        tb_btns = ctk.CTkFrame(text_card, fg_color="transparent")
        tb_btns.grid(row=1, column=1, padx=(0, 12), pady=(4, 10))
        ctk.CTkButton(tb_btns, text="Speak", width=66, command=self._speak_built_text).pack(side="left", padx=2)
        ctk.CTkButton(tb_btns, text="Copy", width=60, fg_color="#374151", command=self._copy_text).pack(side="left", padx=2)
        ctk.CTkButton(tb_btns, text="Clear", width=60, fg_color="#374151", command=self._clear_text).pack(side="left", padx=2)

        # Right column: Tabbed control panel
        self.tabs = ctk.CTkTabview(self, corner_radius=12)
        self.tabs.grid(row=1, column=1, padx=(8, 16), pady=14, sticky="nsew")

        self.tab_features = self.tabs.add("Features")
        self.tab_train = self.tabs.add("Train")
        self.tab_history = self.tabs.add("History")
        self.tab_commands = self.tabs.add("Commands")

        self._build_features_tab()
        self._build_train_tab()
        self._build_history_tab()
        self._build_commands_tab()

    def _make_metric_card(self, parent, col: int, title: str, initial: str) -> ctk.CTkLabel:
        card = ctk.CTkFrame(parent, corner_radius=10, fg_color="#1E293B")
        card.grid(row=0, column=col, padx=(0 if col == 0 else 4, 0), sticky="ew")
        ctk.CTkLabel(
            card,
            text=title,
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#94A3B8",
        ).pack(anchor="w", padx=10, pady=(7, 0))
        val = ctk.CTkLabel(
            card,
            text=initial,
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color="#F8FAFC",
        )
        val.pack(anchor="w", padx=10, pady=(0, 8))
        return val

    def _build_features_tab(self) -> None:
        scroll = ctk.CTkScrollableFrame(self.tab_features, fg_color="transparent")
        scroll.pack(fill="both", expand=True)

        self.var_landmarks = tk.BooleanVar(value=self.cfg.show_landmarks)
        self.var_bbox = tk.BooleanVar(value=self.cfg.show_bounding_box)
        self.var_mirror = tk.BooleanVar(value=self.cfg.mirror_feed)
        self.var_finger = tk.BooleanVar(value=self.cfg.enable_finger_gesture)
        self.var_text = tk.BooleanVar(value=self.cfg.enable_text_conversion)
        self.var_speech = tk.BooleanVar(value=self.cfg.enable_speech)
        self.var_history = tk.BooleanVar(value=self.cfg.enable_history)
        self.var_commands = tk.BooleanVar(value=self.cfg.enable_commands)

        toggles = [
            ("Show 21 Hand Landmarks", self.var_landmarks),
            ("Show Bounding Boxes", self.var_bbox),
            ("Mirror Webcam Feed", self.var_mirror),
            ("Dynamic Finger Motion Model", self.var_finger),
            ("Gesture-to-Text Conversion", self.var_text),
            ("Gesture-to-Speech (TTS)", self.var_speech),
            ("Gesture History Logging", self.var_history),
            ("Custom Gesture Commands", self.var_commands),
        ]
        for label, var in toggles:
            sw = ctk.CTkSwitch(scroll, text=label, variable=var, command=self._apply_settings)
            sw.pack(anchor="w", padx=8, pady=6)

        ctk.CTkLabel(scroll, text="Recognition Confidence Threshold", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=8, pady=(14, 2)
        )
        self.conf_val_lbl = ctk.CTkLabel(
            scroll, text=f"{int(self.cfg.classifier_confidence_threshold * 100)}%"
        )
        self.conf_val_lbl.pack(anchor="e", padx=12)
        self.conf_slider = ctk.CTkSlider(
            scroll, from_=0.30, to=0.95, number_of_steps=65, command=self._on_conf_slide
        )
        self.conf_slider.set(self.cfg.classifier_confidence_threshold)
        self.conf_slider.pack(fill="x", padx=8, pady=(0, 10))

        cam_row = ctk.CTkFrame(scroll, fg_color="transparent")
        cam_row.pack(fill="x", padx=8, pady=6)
        ctk.CTkLabel(cam_row, text="Camera Device Index:").pack(side="left")
        self.cam_idx_menu = ctk.CTkOptionMenu(
            cam_row,
            values=["0", "1", "2"],
            width=80,
            command=self._on_cam_change,
        )
        self.cam_idx_menu.set(str(self.cfg.camera_index))
        self.cam_idx_menu.pack(side="right")

        self.info_box = ctk.CTkLabel(
            scroll,
            text="",
            justify="left",
            text_color="#94A3B8",
            font=ctk.CTkFont(size=11),
            wraplength=320,
        )
        self.info_box.pack(anchor="w", padx=8, pady=(14, 6))

    def _build_train_tab(self) -> None:
        container = ctk.CTkScrollableFrame(self.tab_train, fg_color="transparent")
        container.pack(fill="both", expand=True)

        # Add new label
        ctk.CTkLabel(container, text="1. Add Custom Gesture Label", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=6, pady=(4, 4)
        )
        add_row = ctk.CTkFrame(container, fg_color="transparent")
        add_row.pack(fill="x", padx=6)
        self.new_label_entry = ctk.CTkEntry(add_row, placeholder_text="e.g. ThumbsUp, Peace, OK")
        self.new_label_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        ctk.CTkButton(add_row, text="Add", width=64, command=self._add_gesture_label).pack(side="right")

        # Capture samples
        ctk.CTkLabel(container, text="2. Capture Samples from Webcam", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=6, pady=(14, 4)
        )
        self.train_label_menu = ctk.CTkOptionMenu(container, values=["Open"])
        self.train_label_menu.pack(fill="x", padx=6, pady=4)

        sample_row = ctk.CTkFrame(container, fg_color="transparent")
        sample_row.pack(fill="x", padx=6, pady=4)
        ctk.CTkLabel(sample_row, text="Samples to capture:").pack(side="left")
        self.sample_count_entry = ctk.CTkEntry(sample_row, width=70)
        self.sample_count_entry.insert(0, "80")
        self.sample_count_entry.pack(side="right")

        rec_btns = ctk.CTkFrame(container, fg_color="transparent")
        rec_btns.pack(fill="x", padx=6, pady=4)
        self.rec_btn = ctk.CTkButton(
            rec_btns, text="Record Samples", fg_color="#2563EB", hover_color="#1D4ED8", command=self._record_samples
        )
        self.rec_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))
        ctk.CTkButton(
            rec_btns, text="Reset Class", width=96, fg_color="#4B5563", command=self._reset_selected_class
        ).pack(side="right")

        self.rec_progress = ctk.CTkProgressBar(container)
        self.rec_progress.set(0)
        self.rec_progress.pack(fill="x", padx=6, pady=(6, 4))

        # Dataset overview
        ctk.CTkLabel(container, text="Dataset Summary", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=6, pady=(10, 2)
        )
        self.dataset_summary_box = ctk.CTkTextbox(container, height=130, font=ctk.CTkFont(family="Consolas", size=11))
        self.dataset_summary_box.pack(fill="x", padx=6, pady=4)

        # Train button
        ctk.CTkLabel(container, text="3. Train & Export TFLite Model", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=6, pady=(10, 4)
        )
        self.train_btn = ctk.CTkButton(
            container,
            text="Train & Reload Model",
            height=38,
            fg_color="#10B981",
            hover_color="#059669",
            command=self._start_training,
        )
        self.train_btn.pack(fill="x", padx=6, pady=4)

        self.train_status_lbl = ctk.CTkLabel(
            container,
            text="Ready to record or train.",
            text_color="#94A3B8",
            wraplength=320,
            justify="left",
            font=ctk.CTkFont(size=12),
        )
        self.train_status_lbl.pack(anchor="w", padx=6, pady=(4, 10))

    def _build_history_tab(self) -> None:
        btn_row = ctk.CTkFrame(self.tab_history, fg_color="transparent")
        btn_row.pack(fill="x", padx=6, pady=(4, 6))
        ctk.CTkButton(btn_row, text="Export CSV", width=100, command=self._export_history).pack(side="left", padx=(0, 6))
        ctk.CTkButton(btn_row, text="Clear", width=76, fg_color="#4B5563", command=self._clear_history).pack(side="left")

        self.history_box = ctk.CTkTextbox(
            self.tab_history,
            font=ctk.CTkFont(family="Consolas", size=11),
            state="disabled",
        )
        self.history_box.pack(fill="both", expand=True, padx=6, pady=(0, 6))

    def _build_commands_tab(self) -> None:
        scroll = ctk.CTkScrollableFrame(self.tab_commands, fg_color="transparent")
        scroll.pack(fill="both", expand=True)

        self.var_os_cmds = tk.BooleanVar(value=self.cfg.enable_os_commands)
        self.os_switch = ctk.CTkSwitch(
            scroll,
            text="Enable OS-Level Media Keys (requires confirm)",
            variable=self.var_os_cmds,
            command=self._on_os_toggle,
        )
        self.os_switch.pack(anchor="w", padx=6, pady=(6, 10))

        self.cmd_status_lbl = ctk.CTkLabel(
            scroll,
            text="Safe app commands only. OS controls disabled by default.",
            text_color="#94A3B8",
            wraplength=320,
            justify="left",
            font=ctk.CTkFont(size=11),
        )
        self.cmd_status_lbl.pack(anchor="w", padx=6, pady=(0, 10))

        self.mappings_frame = ctk.CTkFrame(scroll, fg_color="transparent")
        self.mappings_frame.pack(fill="x", padx=6)

        ctk.CTkButton(
            scroll,
            text="Save Mappings",
            command=self._save_command_mappings,
        ).pack(fill="x", padx=6, pady=(12, 6))

        self._text_map_entries: dict[str, ctk.CTkEntry] = {}
        self._cmd_map_menus: dict[str, ctk.CTkOptionMenu] = {}

    # ------------------------------------------------------------------
    # Camera & control actions
    # ------------------------------------------------------------------
    def _start_camera(self) -> None:
        self._apply_settings()
        self.pipeline.start()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_badge.configure(text="  ● Starting...  ", fg_color="#2563EB")

    def _stop_camera(self) -> None:
        self.pipeline.stop()
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.status_badge.configure(text="  ● Stopped  ", fg_color="#374151")
        self.video_label.configure(
            image=None,
            text="Webcam stopped.\nClick 'Start Camera' to resume.",
        )

    def _take_screenshot(self) -> None:
        try:
            path = self.pipeline.save_screenshot()
            messagebox.showinfo("Screenshot Saved", f"Saved frame to:\n{path}")
        except Exception as exc:
            messagebox.showwarning("Screenshot Failed", str(exc))

    def _speak_built_text(self) -> None:
        txt = self.text_output.get().strip() or self.pipeline.text_converter.text
        if not txt:
            return
        if not self.pipeline.speech_converter.speak(txt, force=True):
            messagebox.showwarning(
                "TTS Unavailable",
                self.pipeline.speech_converter.last_error or "Could not speak text.",
            )

    def _copy_text(self) -> None:
        txt = self.text_output.get().strip()
        if txt:
            self.clipboard_clear()
            self.clipboard_append(txt)

    def _clear_text(self) -> None:
        self.pipeline.text_converter.clear()
        self.text_output.delete(0, "end")

    def _apply_settings(self) -> None:
        self.cfg.show_landmarks = self.var_landmarks.get()
        self.cfg.show_bounding_box = self.var_bbox.get()
        self.cfg.mirror_feed = self.var_mirror.get()
        self.cfg.enable_finger_gesture = self.var_finger.get()
        self.cfg.enable_text_conversion = self.var_text.get()
        self.cfg.enable_speech = self.var_speech.get()
        self.cfg.enable_history = self.var_history.get()
        self.cfg.enable_commands = self.var_commands.get()
        self.cfg.save()
        self.pipeline.apply_config(self.cfg)

    def _on_conf_slide(self, value: float) -> None:
        self.cfg.classifier_confidence_threshold = round(float(value), 2)
        self.conf_val_lbl.configure(text=f"{int(self.cfg.classifier_confidence_threshold * 100)}%")
        self.pipeline.apply_config(self.cfg)
        self.cfg.save()

    def _on_cam_change(self, val: str) -> None:
        new_idx = int(val)
        if new_idx != self.cfg.camera_index:
            self.cfg.camera_index = new_idx
            self.cfg.save()
            if self.pipeline.is_running():
                self._stop_camera()
                self.after(250, self._start_camera)

    # ------------------------------------------------------------------
    # Training studio actions
    # ------------------------------------------------------------------
    def _refresh_training_views(self) -> None:
        rows = self.pipeline.trainer.get_labeled_counts()
        labels = [name for _, name, _ in rows] or ["Open"]
        self.train_label_menu.configure(values=labels)
        if self.train_label_menu.get() not in labels:
            self.train_label_menu.set(labels[0])

        lines = [f"{'ID':<4} {'Gesture':<18} {'Samples':>8}", "-" * 32]
        total = 0
        for cid, name, count in rows:
            lines.append(f"{cid:<4} {name:<18} {count:>8}")
            total += count
        lines.append("-" * 32)
        lines.append(f"{'Total':<23} {total:>8}")

        self.dataset_summary_box.configure(state="normal")
        self.dataset_summary_box.delete("1.0", "end")
        self.dataset_summary_box.insert("1.0", "\n".join(lines))
        self.dataset_summary_box.configure(state="disabled")

        meta = self.pipeline.trainer.load_last_metadata()
        if meta:
            self.info_box.configure(
                text=(
                    f"Model: {meta.get('num_classes')} classes | "
                    f"Val Acc: {meta.get('val_accuracy', 0) * 100:.2f}%\n"
                    f"Trained: {meta.get('trained_at', 'N/A')}"
                )
            )
        else:
            self.info_box.configure(
                text=f"Model: {len(self.pipeline.keypoint_classifier.labels)} pretrained classes loaded."
            )

    def _add_gesture_label(self) -> None:
        name = self.new_label_entry.get().strip()
        if not name:
            return
        try:
            cid = self.pipeline.trainer.add_label(name)
            self.new_label_entry.delete(0, "end")
            self._refresh_training_views()
            self._refresh_command_editors()
            self.train_label_menu.set(name)
            self.train_status_lbl.configure(
                text=f"Added label '{name}' (class ID {cid}). Now capture samples."
            )
        except Exception as exc:
            messagebox.showerror("Invalid Label", str(exc))

    def _record_samples(self) -> None:
        if not self.pipeline.is_running():
            messagebox.showinfo("Camera Off", "Start the camera before recording gesture samples.")
            return
        selected = self.train_label_menu.get()
        labels = self.pipeline.trainer.get_labels()
        if selected not in labels:
            messagebox.showerror("Label Missing", f"Gesture label '{selected}' not found.")
            return
        cid = labels.index(selected)
        try:
            target = int(self.sample_count_entry.get().strip())
            if target < 5:
                raise ValueError("Enter at least 5 samples.")
        except Exception as exc:
            messagebox.showerror("Invalid Sample Count", str(exc))
            return

        self.rec_progress.set(0)
        self.train_status_lbl.configure(
            text=f"Recording {target} samples for '{selected}' — hold your hand in view!"
        )
        self.pipeline.start_recording(
            class_id=cid,
            label=selected,
            target_samples=target,
            on_done=lambda lbl, cnt: self.after(0, self._on_recording_complete, lbl, cnt),
        )

    def _on_recording_complete(self, label: str, count: int) -> None:
        self.rec_progress.set(1.0)
        self.train_status_lbl.configure(
            text=f"Captured {count} samples for '{label}'. Click 'Train & Reload Model' when ready."
        )
        self._refresh_training_views()

    def _reset_selected_class(self) -> None:
        selected = self.train_label_menu.get()
        labels = self.pipeline.trainer.get_labels()
        if selected not in labels:
            return
        cid = labels.index(selected)
        if not messagebox.askyesno(
            "Confirm Reset",
            f"Delete all saved training samples for '{selected}' (class ID {cid})?",
        ):
            return
        removed = self.pipeline.trainer.delete_class_samples(cid)
        self.train_status_lbl.configure(text=f"Removed {removed} samples from '{selected}'.")
        self._refresh_training_views()

    def _start_training(self) -> None:
        if self._training_active:
            return
        self._training_active = True
        self.train_btn.configure(state="disabled", text="Training...")
        self.train_status_lbl.configure(text="Starting training pipeline...")

        def _worker() -> None:
            try:
                summary = self.pipeline.trainer.train(
                    epochs=120,
                    batch_size=64,
                    progress_callback=lambda msg: self.after(
                        0, lambda m=msg: self.train_status_lbl.configure(text=m)
                    ),
                )
                self.pipeline.reload_classifier()
                self.after(0, self._on_training_success, summary)
            except Exception as exc:
                self.after(0, self._on_training_error, str(exc))

        threading.Thread(target=_worker, name="GestureTrainThread", daemon=True).start()

    def _on_training_success(self, summary) -> None:
        self._training_active = False
        self.train_btn.configure(state="normal", text="Train & Reload Model")
        self.train_status_lbl.configure(
            text=(
                f"Done! {summary.num_classes} classes, Val Acc: "
                f"{summary.val_accuracy * 100:.2f}% ({summary.epochs_ran} epochs). Model reloaded!"
            )
        )
        self._refresh_training_views()
        self._refresh_command_editors()

    def _on_training_error(self, err: str) -> None:
        self._training_active = False
        self.train_btn.configure(state="normal", text="Train & Reload Model")
        self.train_status_lbl.configure(text=f"Training error: {err}")
        messagebox.showerror("Training Failed", err)

    # ------------------------------------------------------------------
    # History & command tab actions
    # ------------------------------------------------------------------
    def _export_history(self) -> None:
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("JSON files", "*.json")],
            initialfile="recognition_history.csv",
        )
        if not path:
            return
        if path.lower().endswith(".json"):
            out = self.pipeline.history_logger.export_json(path)
        else:
            out = self.pipeline.history_logger.export_csv(path)
        messagebox.showinfo("Exported", f"History saved to:\n{out}")

    def _clear_history(self) -> None:
        self.pipeline.history_logger.clear()
        self._update_history_box()

    def _update_history_box(self) -> None:
        entries = self.pipeline.history_logger.get_entries(limit=80)
        lines = [
            f"{e.timestamp[11:]}  {e.gesture:<12} {e.confidence * 100:4.0f}%  {e.handedness:<6} {e.finger_gesture}"
            for e in entries
        ]
        self.history_box.configure(state="normal")
        self.history_box.delete("1.0", "end")
        self.history_box.insert("1.0", "\n".join(lines) if lines else "No gestures logged yet.")
        self.history_box.configure(state="disabled")

    def _on_os_toggle(self) -> None:
        if self.var_os_cmds.get():
            confirmed = messagebox.askyesno(
                "Confirm OS-Level Controls",
                "Enabling OS-level controls allows gestures mapped to volume_up, "
                "volume_down, or play_pause to send Windows media key events.\n\n"
                "Do you explicitly want to enable OS-level controls?",
            )
            if not confirmed:
                self.var_os_cmds.set(False)
                return
            self.cmd_status_lbl.configure(
                text="OS-level media keys ENABLED by user confirmation."
            )
        else:
            self.cmd_status_lbl.configure(
                text="Safe app commands only. OS controls disabled."
            )
        self.cfg.enable_os_commands = self.var_os_cmds.get()
        self.cfg.save()
        self.pipeline.apply_config(self.cfg)
        self._refresh_command_editors()

    def _refresh_command_editors(self) -> None:
        for child in self.mappings_frame.winfo_children():
            child.destroy()
        self._text_map_entries.clear()
        self._cmd_map_menus.clear()

        labels = self.pipeline.trainer.get_labels()
        cmds = GestureCommandHandler.available_commands(include_os=self.cfg.enable_os_commands)

        ctk.CTkLabel(
            self.mappings_frame, text="Gesture", font=ctk.CTkFont(weight="bold", size=11)
        ).grid(row=0, column=0, padx=4, pady=4, sticky="w")
        ctk.CTkLabel(
            self.mappings_frame, text="Text Output", font=ctk.CTkFont(weight="bold", size=11)
        ).grid(row=0, column=1, padx=4, pady=4, sticky="w")
        ctk.CTkLabel(
            self.mappings_frame, text="Command", font=ctk.CTkFont(weight="bold", size=11)
        ).grid(row=0, column=2, padx=4, pady=4, sticky="w")

        for r, label in enumerate(labels, start=1):
            ctk.CTkLabel(self.mappings_frame, text=label).grid(row=r, column=0, padx=4, pady=3, sticky="w")
            entry = ctk.CTkEntry(self.mappings_frame, width=105)
            entry.insert(0, self.cfg.gesture_text_map.get(label, label))
            entry.grid(row=r, column=1, padx=4, pady=3)
            self._text_map_entries[label] = entry

            cur_cmd = self.cfg.gesture_commands.get(label, "none")
            if cur_cmd not in cmds:
                cur_cmd = "none"
            menu = ctk.CTkOptionMenu(self.mappings_frame, values=cmds, width=130)
            menu.set(cur_cmd)
            menu.grid(row=r, column=2, padx=4, pady=3)
            self._cmd_map_menus[label] = menu

    def _save_command_mappings(self) -> None:
        for lbl, entry in self._text_map_entries.items():
            self.cfg.gesture_text_map[lbl] = entry.get().strip() or lbl
        for lbl, menu in self._cmd_map_menus.items():
            self.cfg.gesture_commands[lbl] = menu.get()
        self.cfg.save()
        self.pipeline.apply_config(self.cfg)
        self.cmd_status_lbl.configure(text="Saved gesture text & command mappings.")

    # ------------------------------------------------------------------
    # Periodic UI refresh (main thread only)
    # ------------------------------------------------------------------
    def _poll_ui(self) -> None:
        if self._closed:
            return

        frame, telemetry, err = self.pipeline.get_latest()
        if err:
            self.status_badge.configure(text="  ● Camera Error  ", fg_color="#DC2626")
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
            self.video_label.configure(image=None, text=f"Error: {err}")
        elif self.pipeline.is_running() and frame is not None:
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            # Fit cleanly inside label area while preserving aspect ratio
            lw = max(self.video_label.winfo_width() - 12, 320)
            lh = max(self.video_label.winfo_height() - 12, 240)
            ih, iw = rgb.shape[:2]
            scale = min(lw / iw, lh / ih)
            disp_w, disp_h = max(1, int(iw * scale)), max(1, int(ih * scale))

            self._current_ctk_image = ctk.CTkImage(
                light_image=pil_img, dark_image=pil_img, size=(disp_w, disp_h)
            )
            self.video_label.configure(image=self._current_ctk_image, text="")

            if telemetry.recording_active:
                self.status_badge.configure(
                    text=f"  ● Recording {telemetry.recording_progress}/{telemetry.recording_target}  ",
                    fg_color="#DC2626",
                )
                self.rec_progress.set(
                    telemetry.recording_progress / max(1, telemetry.recording_target)
                )
            elif telemetry.hands_detected > 0:
                self.status_badge.configure(text="  ● Hand Detected  ", fg_color="#059669")
            else:
                self.status_badge.configure(text="  ● No Hand  ", fg_color="#D97706")

            self.metric_gesture.configure(text=telemetry.primary_gesture)
            self.metric_conf.configure(
                text=f"{telemetry.primary_confidence * 100:.0f}%"
                if telemetry.hands_detected > 0
                else "—"
            )
            self.metric_hands.configure(text=str(telemetry.hands_detected))
            self.metric_fps.configure(text=f"{telemetry.fps:.1f}")
            self.metric_finger.configure(text=telemetry.finger_gesture or "—")

            if telemetry.built_text != self.text_output.get():
                self.text_output.delete(0, "end")
                self.text_output.insert(0, telemetry.built_text)

            if telemetry.last_command_msg:
                self.cmd_status_lbl.configure(text=f"Last action: {telemetry.last_command_msg}")

        self._update_history_box()
        self.after(33, self._poll_ui)

    def _on_close(self) -> None:
        self._closed = True
        self.pipeline.shutdown()
        self.destroy()


def launch_gui(auto_start: bool = True) -> None:
    app = HandGestureGUI(auto_start=auto_start)
    app.mainloop()


if __name__ == "__main__":
    launch_gui(auto_start=True)
