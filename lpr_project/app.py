from __future__ import annotations

import mimetypes
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from lpr_project.config import CONFIG
from lpr_project.models import QwenOCRModel, YOLOPlateDetector
from lpr_project.processing import (
    MetaLearningCorrector,
    crop_plate_regions,
    detect_plates,
    enhance_for_lpr,
    run_plate_ocr,
)
from lpr_project.utils import (
    build_video_from_frames,
    export_results,
    extract_video_frames,
    prepare_input_from_drive,
    save_image,
)


class LPRSystem:
    def __init__(
        self,
        yolo_model_name: Optional[str] = None,
        qwen_model_name: Optional[str] = None,
    ) -> None:
        self.config = CONFIG
        if yolo_model_name:
            self.config.yolo.model_name = yolo_model_name
        if qwen_model_name:
            self.config.ocr.model_name = qwen_model_name
        self.detector = YOLOPlateDetector(self.config.yolo)
        self.ocr_model = QwenOCRModel(self.config.ocr)
        self.corrector = MetaLearningCorrector(
            self.config.validation,
            self.config.memory_file,
        )

    def _clear_output_dirs(self) -> None:
        for directory in [
            self.config.enhanced_dir,
            self.config.bbox_dir,
            self.config.crops_dir,
            self.config.ocr_dir,
            self.config.analytics_dir,
        ]:
            if directory.exists():
                shutil.rmtree(directory)
            directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _combine_confidence(detector_conf: float, meta_conf: float) -> float:
        return round((0.45 * detector_conf) + (0.55 * meta_conf), 4)

    def _process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_name: str,
        conf_threshold: float,
        log_lines: List[str],
    ) -> Tuple[np.ndarray, List[Dict[str, object]], List[str]]:
        enhanced = enhance_for_lpr(frame_bgr, self.config.enhancement)
        save_image(self.config.enhanced_dir / f"{frame_name}.jpg", enhanced)
        detections = detect_plates(enhanced, self.detector, conf_threshold)
        if not detections:
            log_lines.append(f"{frame_name}: no plates detected")
            save_image(self.config.bbox_dir / f"{frame_name}.jpg", enhanced)
            return enhanced, [], []

        crops = crop_plate_regions(enhanced, detections)
        ocr_results = run_plate_ocr(crops, self.ocr_model, self.config.ocr.prompt)
        rows: List[Dict[str, object]] = []
        labels: List[str] = []

        for idx, (detection, ocr_result) in enumerate(zip(detections, ocr_results)):
            meta = self.corrector.correct(
                ocr_result["raw_text"],
                candidates=ocr_result.get("candidates"),
            )
            final_conf = self._combine_confidence(
                detection["confidence"], meta["meta_confidence"]
            )
            crop_bbox = detection.get("crop_bbox", detection["bbox"])
            x1, y1, x2, y2 = crop_bbox
            crop = enhanced[y1:y2, x1:x2]
            crop_path = self.config.crops_dir / f"{frame_name}_plate_{idx}.jpg"
            if crop.size > 0:
                save_image(crop_path, crop)

            rows.append(
                {
                    "frame_name": frame_name,
                    "plate_text": meta["corrected_text"],
                    "raw_text": meta["raw_text"],
                    "detector_confidence": round(detection["confidence"], 4),
                    "meta_confidence": meta["meta_confidence"],
                    "final_confidence": final_conf,
                    "valid": meta["valid"],
                    "needs_review": meta["needs_review"],
                    "reason": meta["reason"],
                    "ocr_votes": meta["votes"],
                    "bbox": detection["bbox"],
                }
            )
            label_text = meta["corrected_text"] or "UNKNOWN"
            if meta["needs_review"] and label_text:
                label_text = f"{label_text} ?"
            labels.append(label_text)
            log_lines.append(
                f"{frame_name}: {meta['raw_text']} -> {meta['corrected_text']} "
                f"(valid={meta['valid']}, review={meta['needs_review']}, score={final_conf:.2f})"
            )

        annotated = self.detector.annotate(enhanced, detections, labels)
        save_image(self.config.bbox_dir / f"{frame_name}.jpg", annotated)
        return annotated, rows, labels

    def process_image(
        self, image: np.ndarray, conf_threshold: float
    ) -> Tuple[np.ndarray, pd.DataFrame, List[Path], str]:
        self._clear_output_dirs()
        log_lines: List[str] = []
        frame_name = "image_input"
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        annotated, rows, _ = self._process_frame(
            image_bgr, frame_name, conf_threshold, log_lines
        )
        export_paths = export_results(rows, self.config.ocr_dir)
        self.corrector.save()
        dataframe = pd.DataFrame(rows)
        files = list(export_paths.values())
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        return annotated_rgb, dataframe, files, "\n".join(log_lines)

    def process_video(
        self, video_path: str, conf_threshold: float, fps: int
    ) -> Tuple[Optional[str], pd.DataFrame, List[Path], str]:
        self._clear_output_dirs()
        temp_dir = Path(tempfile.mkdtemp(prefix="lpr_frames_"))
        frame_paths, output_fps = extract_video_frames(
            video_path=video_path,
            output_dir=temp_dir,
            fps=fps,
            max_frames=self.config.max_video_frames,
        )
        log_lines: List[str] = [f"Extracted {len(frame_paths)} frames at {output_fps:.2f} FPS"]
        all_rows: List[Dict[str, object]] = []
        voted_labels: List[str] = []

        for frame_path in frame_paths:
            frame_bgr = cv2.imread(str(frame_path))
            _, rows, _ = self._process_frame(
                frame_bgr,
                frame_path.stem,
                conf_threshold,
                log_lines,
            )
            all_rows.extend(rows)
            voted_labels.extend([row["plate_text"] for row in rows if row["valid"]])

        voted_plate = self.corrector.vote(voted_labels)
        if voted_plate["final_plate"]:
            log_lines.append(
                f"Video majority vote plate: {voted_plate['final_plate']} "
                f"(valid={voted_plate['valid']}, review={voted_plate['needs_review']})"
            )

        export_paths = export_results(all_rows, self.config.ocr_dir)
        video_output = self.config.output_root / "annotated_video.mp4"
        build_video_from_frames(self.config.bbox_dir, video_output, output_fps)
        self.corrector.save()
        dataframe = pd.DataFrame(all_rows)
        files = [video_output, *list(export_paths.values())]
        shutil.rmtree(temp_dir, ignore_errors=True)
        return str(video_output), dataframe, files, "\n".join(log_lines)

    def process_drive_link(
        self, drive_link: str, conf_threshold: float, fps: int
    ) -> Tuple[Optional[np.ndarray], Optional[str], pd.DataFrame, List[Path], str]:
        downloaded_path = prepare_input_from_drive(
            drive_link, self.config.output_root / "downloads"
        )
        suffix = downloaded_path.suffix.lower()
        mime_type, _ = mimetypes.guess_type(str(downloaded_path))
        image = cv2.imread(str(downloaded_path))
        is_image = (
            suffix in self.config.supported_image_suffixes
            or (mime_type is not None and mime_type.startswith("image"))
            or image is not None
        )
        if is_image and image is not None:
            annotated, dataframe, files, logs = self.process_image(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB), conf_threshold
            )
            return annotated, None, dataframe, files, logs
        video_path, dataframe, files, logs = self.process_video(
            str(downloaded_path), conf_threshold, fps
        )
        return None, video_path, dataframe, files, logs


SYSTEM: Optional[LPRSystem] = None
SYSTEM_SIGNATURE: tuple[str, str] | None = None


def get_system(
    yolo_model_name: Optional[str] = None,
    qwen_model_name: Optional[str] = None,
) -> LPRSystem:
    global SYSTEM, SYSTEM_SIGNATURE
    signature = (yolo_model_name or "", qwen_model_name or "")
    if SYSTEM is None or SYSTEM_SIGNATURE != signature:
        SYSTEM = LPRSystem(
            yolo_model_name=yolo_model_name,
            qwen_model_name=qwen_model_name,
        )
        SYSTEM_SIGNATURE = signature
    return SYSTEM


def run_lpr(
    image,
    video,
    drive_link,
    confidence,
    fps,
):
    if image is None and video is None and not drive_link:
        raise gr.Error("Provide an image, a video, or a Google Drive link.")

    annotated_image = None
    annotated_video = None
    dataframe = pd.DataFrame()
    file_outputs: List[Path] = []
    logs = ""

    if image is not None:
        annotated_image, dataframe, file_outputs, logs = get_system().process_image(
            image, confidence
        )
    elif video is not None:
        annotated_video, dataframe, file_outputs, logs = get_system().process_video(
            video, confidence, fps
        )
    else:
        annotated_image, annotated_video, dataframe, file_outputs, logs = (
            get_system().process_drive_link(drive_link, confidence, fps)
        )

    detected_text = (
        ", ".join(dataframe["plate_text"].dropna().astype(str).unique().tolist())
        if not dataframe.empty and "plate_text" in dataframe
        else "No plates found"
    )
    if not dataframe.empty:
        valid_count = int(dataframe["valid"].sum()) if "valid" in dataframe else 0
        review_count = int(dataframe["needs_review"].sum()) if "needs_review" in dataframe else 0
        summary_text = (
            f"Records: {len(dataframe)} | Valid: {valid_count} | "
            f"Needs review: {review_count}"
        )
    else:
        summary_text = "Records: 0 | Valid: 0 | Needs review: 0"

    return (
        annotated_image,
        annotated_video,
        detected_text,
        summary_text,
        dataframe,
        [str(path) for path in file_outputs],
        logs,
    )


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="Low-Light LPR", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # End-to-End Meta-Learning Real-Time License Plate Recognition
            Upload an image, video, or Google Drive link to detect and read Indian license plates under low-light conditions.

            Pipeline:
            Input -> frame extraction -> low-light enhancement -> YOLO plate detection -> crop -> Qwen OCR -> meta-correction -> validation -> CSV/Excel export
            """
        )
        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(label="Image Input", type="numpy")
                video_input = gr.Video(label="Video Input")
                drive_input = gr.Textbox(
                    label="Google Drive Link",
                    placeholder="https://drive.google.com/file/d/FILE_ID/view",
                )
                confidence = gr.Slider(
                    minimum=0.1,
                    maximum=0.95,
                    value=0.35,
                    step=0.05,
                    label="Detection Confidence",
                )
                fps = gr.Slider(
                    minimum=1,
                    maximum=12,
                    value=CONFIG.default_video_fps,
                    step=1,
                    label="Frame Sampling FPS",
                )
                run_button = gr.Button("Run LPR", variant="primary")

            with gr.Column(scale=1):
                annotated_image = gr.Image(label="Annotated Image")
                annotated_video = gr.Video(label="Annotated Video")
                plate_text = gr.Textbox(label="Detected Plate Text")
                summary_text = gr.Textbox(label="Run Summary")
                results_table = gr.Dataframe(label="Detection Results")
                download_files = gr.Files(label="Downloads")
                processing_log = gr.Textbox(
                    label="Processing Log", lines=12, max_lines=20
                )

        run_button.click(
            fn=run_lpr,
            inputs=[image_input, video_input, drive_input, confidence, fps],
            outputs=[
                annotated_image,
                annotated_video,
                plate_text,
                summary_text,
                results_table,
                download_files,
                processing_log,
            ],
        )
    return demo


if __name__ == "__main__":
    build_interface().launch(share=True)
