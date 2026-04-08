from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from lpr_project.app import get_system
from lpr_project.config import CONFIG


def _save_uploaded_file(uploaded_file, suffix: Optional[str] = None) -> Path:
    extension = suffix or Path(uploaded_file.name).suffix or ".bin"
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=extension)
    temp_file.write(uploaded_file.getbuffer())
    temp_file.flush()
    temp_file.close()
    return Path(temp_file.name)


def _render_downloads(file_paths: List[Path | str]) -> None:
    st.subheader("Downloads")
    for file_path in file_paths:
        path = Path(file_path)
        if not path.exists():
            continue
        with path.open("rb") as file_handle:
            st.download_button(
                label=f"Download {path.name}",
                data=file_handle.read(),
                file_name=path.name,
                mime="application/octet-stream",
            )


def _show_dataframe(dataframe: pd.DataFrame) -> None:
    if dataframe.empty:
        st.info("No detections generated yet.")
        return
    st.subheader("Detection Results")
    st.dataframe(dataframe, use_container_width=True)


def _discover_yolo_options() -> List[str]:
    weights_dir = CONFIG.yolo_weights_dir
    options = [str(path) for path in sorted(weights_dir.glob("*.pt"))]
    if not options:
        options.append("yolo11n.pt")
    return options


def _discover_qwen_options() -> List[str]:
    options: List[str] = []
    for candidate in [
        CONFIG.weights_root / "qwen_3b_awq",
        CONFIG.weights_root / "qwen_3b",
    ]:
        if candidate.exists():
            options.append(str(candidate))
    if not options:
        options.append("Qwen/Qwen2.5-VL-3B-Instruct")
    return options


def main() -> None:
    st.set_page_config(
        page_title="Low-Light License Plate Recognition",
        page_icon="🚘",
        layout="wide",
    )

    st.title("End-to-End Meta-Learning Real-Time License Plate Recognition")
    st.caption(
        "Pipeline: Input -> frame extraction -> low-light enhancement -> YOLO "
        "plate detection -> crop -> Qwen OCR -> meta-correction -> validation -> export"
    )

    with st.sidebar:
        st.header("Inputs")
        yolo_options = _discover_yolo_options()
        qwen_options = _discover_qwen_options()
        selected_yolo = st.selectbox("YOLO model", yolo_options, index=0)
        selected_qwen = st.selectbox("Qwen model", qwen_options, index=0)
        uploaded_image = st.file_uploader(
            "Upload image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
        )
        uploaded_video = st.file_uploader(
            "Upload video",
            type=["mp4", "avi", "mov", "mkv", "webm"],
        )
        drive_link = st.text_input("Google Drive link")
        confidence = st.slider("Detection confidence", 0.1, 0.95, 0.35, 0.05)
        fps = st.slider("Frame sampling FPS", 1, 12, 2, 1)
        run_button = st.button("Run LPR", use_container_width=True, type="primary")

    if not run_button:
        st.info("Upload an image or video, or paste a Drive link, then click Run LPR.")
        return

    if uploaded_image is None and uploaded_video is None and not drive_link.strip():
        st.error("Provide an image, a video, or a Google Drive link.")
        return

    summary_text = "Records: 0 | Valid: 0 | Needs review: 0"
    detected_text = "No plates found"
    dataframe = pd.DataFrame()
    logs = ""
    file_outputs: List[Path | str] = []
    annotated_image = None
    annotated_video = None

    with st.spinner("Running the LPR pipeline..."):
        try:
            system = get_system(
                yolo_model_name=selected_yolo,
                qwen_model_name=selected_qwen,
            )
        except Exception as exc:
            st.error(
                "Model initialization failed. Check that your YOLO `.pt` file and Qwen folder exist.\n\n"
                f"Details: {exc}"
            )
            st.stop()

        if uploaded_image is not None:
            image_bytes = np.asarray(bytearray(uploaded_image.read()), dtype=np.uint8)
            image_bgr = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
            if image_bgr is None:
                st.error("Unable to decode uploaded image.")
                return
            annotated_image, dataframe, file_outputs, logs = system.process_image(
                cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
                confidence,
            )
        elif uploaded_video is not None:
            video_path = _save_uploaded_file(uploaded_video)
            annotated_video, dataframe, file_outputs, logs = system.process_video(
                str(video_path),
                confidence,
                fps,
            )
        else:
            annotated_image, annotated_video, dataframe, file_outputs, logs = (
                system.process_drive_link(drive_link.strip(), confidence, fps)
            )

    if not dataframe.empty:
        detected_text = ", ".join(
            dataframe["plate_text"].dropna().astype(str).unique().tolist()
        )
        valid_count = int(dataframe["valid"].sum()) if "valid" in dataframe else 0
        review_count = (
            int(dataframe["needs_review"].sum())
            if "needs_review" in dataframe
            else 0
        )
        summary_text = (
            f"Records: {len(dataframe)} | Valid: {valid_count} | Needs review: {review_count}"
        )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Detected Plate Text")
        st.write(detected_text)
        st.subheader("Run Summary")
        st.write(summary_text)
    with col2:
        st.subheader("Processing Log")
        st.text(logs or "No log output.")

    if annotated_image is not None:
        st.subheader("Annotated Image")
        st.image(annotated_image, use_container_width=True)

    if annotated_video is not None:
        st.subheader("Annotated Video")
        st.video(str(annotated_video))

    _show_dataframe(dataframe)
    _render_downloads(file_outputs)


if __name__ == "__main__":
    main()
