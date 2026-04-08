from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import gdown


def _extract_file_id(url: str) -> Optional[str]:
    patterns = [
        r"/file/d/([a-zA-Z0-9_-]+)",
        r"id=([a-zA-Z0-9_-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def prepare_input_from_drive(drive_link: str, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    file_id = _extract_file_id(drive_link)
    if file_id is None:
        raise ValueError("Unsupported Google Drive link.")
    downloaded_path = gdown.download(
        id=file_id,
        output=str(target_dir),
        quiet=False,
        fuzzy=True,
    )
    if not downloaded_path:
        raise ValueError("Failed to download file from Google Drive.")
    return Path(downloaded_path)
