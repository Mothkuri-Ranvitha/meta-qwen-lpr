from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib.pyplot as plt
import pandas as pd


def save_image(path: Path, image) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)
    return path
 
def export_results(
    rows: List[Dict[str, object]],
    output_dir: Path,
    deduplicate: bool = True,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(rows)
    if dataframe.empty:
        dataframe = pd.DataFrame(
            columns=[
                "frame_name",
                "plate_text",
                "raw_text",
                "detector_confidence",
                "meta_confidence",
                "final_confidence",
                "valid",
            ]
        )
    export_frame = dataframe.copy()
    if deduplicate and not export_frame.empty and "plate_text" in export_frame.columns:
        export_frame = export_frame.drop_duplicates(subset=["plate_text", "frame_name"])

    csv_path = output_dir / "lpr_results.csv"
    excel_path = output_dir / "lpr_results.xlsx"
    analytics_path = output_dir / "plate_counts.png"
    summary_path = output_dir / "summary.csv"

    export_frame.to_csv(csv_path, index=False)
    export_frame.to_excel(excel_path, index=False)
    summary_rows = [
        {
            "total_records": int(len(export_frame)),
            "valid_records": int(export_frame["valid"].sum()) if "valid" in export_frame else 0,
            "review_records": int(export_frame["needs_review"].sum()) if "needs_review" in export_frame else 0,
            "unique_plate_text": int(export_frame["plate_text"].nunique()) if "plate_text" in export_frame else 0,
        }
    ]
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    plt.figure(figsize=(10, 4))
    if not export_frame.empty:
        counts = export_frame["plate_text"].value_counts().head(10)
        counts.plot(kind="bar", color="#2E7D32")
        plt.ylabel("Count")
        plt.xlabel("Plate")
        plt.title("Top Detected License Plates")
        plt.tight_layout()
    else:
        plt.text(0.5, 0.5, "No valid detections", ha="center", va="center")
        plt.axis("off")
        plt.tight_layout()
    plt.savefig(analytics_path)
    plt.close()

    return {
        "csv": csv_path,
        "excel": excel_path,
        "analytics": analytics_path,
        "summary": summary_path,
    }
