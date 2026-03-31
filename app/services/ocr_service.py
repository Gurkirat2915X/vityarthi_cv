from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import easyocr
import numpy as np


@dataclass
class OCRToken:
    text: str
    left: int
    top: int
    width: int
    height: int
    conf: float


def _normalize_lang(lang: str) -> tuple[str, ...]:
    raw = [
        part.strip().lower()
        for part in lang.replace(";", ",").split(",")
        if part.strip()
    ]
    if not raw:
        return ("en",)

    mapped: list[str] = []
    for code in raw:
        if code in {"eng", "en", "english"}:
            mapped.append("en")
        else:
            mapped.append(code)
    return tuple(dict.fromkeys(mapped))


@lru_cache(maxsize=4)
def _get_reader(langs: tuple[str, ...]) -> easyocr.Reader:
    return easyocr.Reader(list(langs), gpu=False, verbose=False)


def extract_tokens(image: np.ndarray, lang: str = "eng") -> list[OCRToken]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresholded = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    langs = _normalize_lang(lang)
    reader = _get_reader(langs)
    raw_results = reader.readtext(thresholded, detail=1, paragraph=False)
    results: list[OCRToken] = []

    for item in raw_results:
        if len(item) < 3:
            continue

        box, text, conf = item
        text = (text or "").strip()
        if not text:
            continue

        try:
            conf = float(conf)
        except (TypeError, ValueError):
            continue

        if conf <= 0:
            continue

        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue

        xs = [
            int(point[0])
            for point in box
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ]
        ys = [
            int(point[1])
            for point in box
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ]
        if not xs or not ys:
            continue

        left = max(0, min(xs))
        top = max(0, min(ys))
        right = max(xs)
        bottom = max(ys)
        width = max(1, right - left)
        height = max(1, bottom - top)

        results.append(
            OCRToken(
                text=text,
                left=left,
                top=top,
                width=width,
                height=height,
                conf=conf,
            )
        )

    return results
