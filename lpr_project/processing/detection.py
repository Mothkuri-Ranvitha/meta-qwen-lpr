from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from PIL import Image

from lpr_project.models.yolo_model import YOLOPlateDetector


def detect_plates(
    image: np.ndarray,
    detector: YOLOPlateDetector,
    conf_threshold: float,
) -> List[Dict[str, Any]]:
    return detector.predict(image=image, conf=conf_threshold)


def crop_plate_regions(
    image: np.ndarray,
    detections: List[Dict[str, Any]],
    padding: int = 6,
) -> List[Image.Image]:
    crops: List[Image.Image] = []
    height, width = image.shape[:2]
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(width, x2 + padding)
        y2 = min(height, y2 + padding)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        detection["crop_bbox"] = [x1, y1, x2, y2]
        crops.append(Image.fromarray(crop[:, :, ::-1]))
    return crops
