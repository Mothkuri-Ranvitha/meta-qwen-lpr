from __future__ import annotations

import cv2
import numpy as np

from lpr_project.config import EnhancementConfig


def _apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    inv_gamma = 1.0 / max(gamma, 1e-6)
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)]
    ).astype("uint8")
    return cv2.LUT(image, table)


def _zero_dce_light(image: np.ndarray, iterations: int) -> np.ndarray:
    normalized = image.astype(np.float32) / 255.0
    enhanced = normalized.copy()
    for _ in range(iterations):
        illumination = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=3)
        curve = np.clip(0.6 - illumination, -0.3, 0.6)
        enhanced = np.clip(enhanced + curve * (enhanced - enhanced * enhanced), 0, 1)
    return (enhanced * 255).astype(np.uint8)


def enhance_for_lpr(image: np.ndarray, config: EnhancementConfig) -> np.ndarray:
    denoised = cv2.fastNlMeansDenoisingColored(
        image,
        None,
        h=config.denoise_strength,
        hColor=config.denoise_strength,
        templateWindowSize=7,
        searchWindowSize=21,
    )
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=config.clahe_clip_limit,
        tileGridSize=(
            config.clahe_tile_grid_size,
            config.clahe_tile_grid_size,
        ),
    )
    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    contrasted = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    gamma_corrected = _apply_gamma(contrasted, config.gamma)
    if config.use_zero_dce_light:
        return _zero_dce_light(gamma_corrected, config.zero_dce_iterations)
    return gamma_corrected
