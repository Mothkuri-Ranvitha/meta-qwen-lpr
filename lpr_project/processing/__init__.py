from .detection import crop_plate_regions, detect_plates
from .enhancement import enhance_for_lpr
from .meta_learning import MetaLearningCorrector
from .ocr import run_plate_ocr

__all__ = [
    "crop_plate_regions",
    "detect_plates",
    "enhance_for_lpr",
    "MetaLearningCorrector",
    "run_plate_ocr",
]
