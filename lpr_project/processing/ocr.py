from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np
from PIL import Image

from lpr_project.models.qwen_ocr import QwenOCRModel


def _enhance_clahe(image: Image.Image) -> Image.Image:
    image_rgb = np.array(image)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    enhanced_rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return Image.fromarray(enhanced_rgb)


def _enhance_sharpen(image: Image.Image) -> Image.Image:
    image_rgb = np.array(image)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(image_rgb, -1, kernel)
    return Image.fromarray(sharpened)


def _resize_for_ocr(image: Image.Image, max_side: int = 320) -> Image.Image:
    width, height = image.size
    scale = min(max_side / max(width, height), 1.0)
    resized_width = max(32, int(width * scale))
    resized_height = max(32, int(height * scale))
    return image.resize((resized_width, resized_height))


def run_plate_ocr(
    crops: List[Image.Image],
    ocr_model: QwenOCRModel,
    prompt: str,
) -> List[Dict[str, object]]:
    results: List[Dict[str, str]] = []
    for crop in crops:
        variants = {
            "original": _resize_for_ocr(crop),
            "clahe": _resize_for_ocr(_enhance_clahe(crop)),
            "sharpen": _resize_for_ocr(_enhance_sharpen(crop)),
        }
        variant_results: Dict[str, str] = {}
        for name, variant in variants.items():
            try:
                variant_results[name] = ocr_model.predict_text(variant, prompt=prompt)
            except Exception:
                variant_results[name] = ""
        results.append(
            {
                "raw_text": variant_results.get("original", ""),
                "candidates": [text for text in variant_results.values() if text],
                "variants": variant_results,
            }
        )
    return results
