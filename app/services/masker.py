from __future__ import annotations

import cv2
import numpy as np

from app.services.sensitive_detector import Box


def apply_black_masks(
    image: np.ndarray, boxes: list[Box], padding: int = 8
) -> np.ndarray:
    masked = image.copy()
    h, w = masked.shape[:2]

    for box in boxes:
        x1 = max(0, box.x1 - padding)
        y1 = max(0, box.y1 - padding)
        x2 = min(w - 1, box.x2 + padding)
        y2 = min(h - 1, box.y2 + padding)
        cv2.rectangle(masked, (x1, y1), (x2, y2), (0, 0, 0), thickness=-1)

    return masked
