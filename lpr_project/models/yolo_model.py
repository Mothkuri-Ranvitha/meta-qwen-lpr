from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from lpr_project.config import YOLOConfig


class YOLOPlateDetector:
    def __init__(self, config: YOLOConfig) -> None:
        self.config = config
        self.device = (
            "cuda"
            if config.device == "cuda" and torch.cuda.is_available()
            else "cpu"
        )
        self.model = YOLO(self._resolve_model_path(config.model_name))
        self.model.to(self.device)

    @staticmethod
    def _resolve_model_path(model_name: str) -> str:
        model_path = Path(model_name)
        if model_path.exists():
            return str(model_path)
        if model_name.count("/") == 1:
            return hf_hub_download(repo_id=model_name, filename="best.pt")
        return model_name

    def predict(self, image: np.ndarray, conf: float = 0.35) -> List[Dict[str, Any]]:
        results = self.model.predict(
            source=image,
            conf=conf,
            iou=self.config.iou,
            imgsz=self.config.image_size,
            device=self.device,
            verbose=False,
        )
        detections: List[Dict[str, Any]] = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes.xyxy.detach().cpu().numpy()
            scores = result.boxes.conf.detach().cpu().numpy()
            classes = result.boxes.cls.detach().cpu().numpy().astype(int)
            for box, score, cls_id in zip(boxes, scores, classes):
                x1, y1, x2, y2 = [int(v) for v in box]
                detections.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "confidence": float(score),
                        "class_id": int(cls_id),
                    }
                )
        return detections

    @staticmethod
    def annotate(
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        labels: List[str],
    ) -> np.ndarray:
        canvas = image.copy()
        for detection, label in zip(detections, labels):
            x1, y1, x2, y2 = detection["bbox"]
            score = detection["confidence"]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
            text = f"{label} ({score:.2f})"
            y_text = max(18, y1 - 8)
            cv2.rectangle(
                canvas,
                (x1, max(0, y_text - 18)),
                (x1 + max(140, len(text) * 10), y_text + 4),
                (0, 0, 0),
                -1,
            )
            cv2.putText(
                canvas,
                text,
                (x1 + 4, y_text),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return canvas
