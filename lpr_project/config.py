from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


def _default_qwen_model() -> str:
    env_value = os.getenv("QWEN_MODEL_NAME")
    if env_value:
        return env_value
    project_root = Path(__file__).resolve().parent
    local_candidates = [
        project_root / "weights" / "qwen_3b_awq",
        project_root / "weights" / "qwen_3b",
    ]
    for candidate in local_candidates:
        if candidate.exists():
            return str(candidate)
    return "Qwen/Qwen2.5-VL-3B-Instruct"


def _default_yolo_model() -> str:
    env_value = os.getenv("YOLO_MODEL_NAME")
    if env_value:
        return env_value
    project_root = Path(__file__).resolve().parent
    local_candidates = [
        project_root / "weights" / "yolo" / "best.pt",
        project_root / "weights" / "yolo" / "last.pt",
    ]
    for candidate in local_candidates:
        if candidate.exists():
            return str(candidate)
    return "yolo11n.pt"


@dataclass
class EnhancementConfig:
    denoise_strength: int = 8
    clahe_clip_limit: float = 2.5
    clahe_tile_grid_size: int = 8
    gamma: float = 1.35
    use_zero_dce_light: bool = False
    zero_dce_iterations: int = 4


@dataclass
class OCRConfig:
    model_name: str = field(default_factory=_default_qwen_model)
    max_new_tokens: int = 18
    temperature: float = 0.1
    top_p: float = 0.9
    use_4bit: bool = True
    trust_remote_code: bool = True
    prompt: str = (
        "Read the Indian vehicle license plate in this cropped image. "
        "Return only the plate text in uppercase without spaces or punctuation. "
        "If unsure, prefer the most likely alphanumeric sequence."
    )


@dataclass
class YOLOConfig:
    model_name: str = field(default_factory=_default_yolo_model)
    image_size: int = 960
    device: str = "cuda"
    iou: float = 0.5


@dataclass
class ValidationConfig:
    regex_patterns: List[str] = field(
        default_factory=lambda: [
            r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}$",
            r"^\d{2}BH\d{4}[A-Z]{1,2}$",
            r"^[A-Z]{2}\d{6}[A-Z]$",
        ]
    )
    confusion_map: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "0": ["O", "D", "Q"],
            "1": ["I", "L", "T"],
            "2": ["Z"],
            "5": ["S"],
            "6": ["G"],
            "8": ["B"],
            "A": ["4"],
            "B": ["8"],
            "D": ["0"],
            "G": ["6"],
            "I": ["1", "L"],
            "L": ["1", "I"],
            "O": ["0", "Q", "D"],
            "Q": ["0", "O"],
            "S": ["5"],
            "T": ["1"],
            "Z": ["2"],
        }
    )


@dataclass
class AppConfig:
    project_root: Path = Path(__file__).resolve().parent
    output_root: Path = project_root / "outputs"
    max_video_frames: int = 600
    default_video_fps: int = 2
    supported_image_suffixes: tuple = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    supported_video_suffixes: tuple = (".mp4", ".avi", ".mov", ".mkv", ".webm")
    enhancement: EnhancementConfig = field(default_factory=EnhancementConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    yolo: YOLOConfig = field(default_factory=YOLOConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    @property
    def enhanced_dir(self) -> Path:
        return self.output_root / "enhanced_frames"

    @property
    def bbox_dir(self) -> Path:
        return self.output_root / "bbox_frames"

    @property
    def crops_dir(self) -> Path:
        return self.output_root / "crops"

    @property
    def ocr_dir(self) -> Path:
        return self.output_root / "ocr_output"

    @property
    def analytics_dir(self) -> Path:
        return self.output_root / "analytics"

    @property
    def memory_file(self) -> Path:
        return self.output_root / "session_memory.json"

    @property
    def weights_root(self) -> Path:
        return self.project_root / "weights"

    @property
    def yolo_weights_dir(self) -> Path:
        return self.weights_root / "yolo"

    def ensure_directories(self) -> None:
        for path in [
            self.output_root,
            self.enhanced_dir,
            self.bbox_dir,
            self.crops_dir,
            self.ocr_dir,
            self.analytics_dir,
            self.weights_root,
            self.yolo_weights_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)


CONFIG = AppConfig()
CONFIG.ensure_directories()
