from __future__ import annotations

import re
from typing import NamedTuple

from app.services.ocr_service import OCRToken


class Box(NamedTuple):
    x1: int
    y1: int
    x2: int
    y2: int


AADHAAR_PATTERN = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
PAN_PATTERN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
ALNUM_MIXED_PATTERN = re.compile(r"^(?=.*[a-z])(?=.*\d)[a-z0-9]+$")

KEYWORDS = {
    "dob",
    "dateofbirth",
    "date",
    "birth",
    "id",
    "idno",
    "idnumber",
    "no",
    "number",
    "aadhaar",
    "aadhar",
    "pan",
    "signature",
    "sign",
}


RULE_REGEX_AADHAAR = "regex:aadhaar"
RULE_REGEX_PAN = "regex:pan"
RULE_KEYWORD_CONTEXT = "keyword:context"
RULE_ALNUM_COMBO = "pattern:alnum_combo"


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _token_box(token: OCRToken) -> Box:
    return Box(
        token.left, token.top, token.left + token.width, token.top + token.height
    )


def _same_line(a: OCRToken, b: OCRToken) -> bool:
    return abs(a.top - b.top) <= max(a.height, b.height)


def _is_alnum_combo(text: str) -> bool:
    normalized = _normalize_text(text)
    if len(normalized) < 4:
        return False
    return ALNUM_MIXED_PATTERN.match(normalized) is not None


def merge_boxes(boxes: list[Box], margin: int = 8) -> list[Box]:
    if not boxes:
        return []

    merged = sorted(boxes, key=lambda b: (b.y1, b.x1))
    changed = True

    while changed:
        changed = False
        next_round: list[Box] = []
        while merged:
            current = merged.pop(0)
            has_merged = False
            for idx, candidate in enumerate(merged):
                if (
                    current.x1 <= candidate.x2 + margin
                    and current.x2 + margin >= candidate.x1
                    and current.y1 <= candidate.y2 + margin
                    and current.y2 + margin >= candidate.y1
                ):
                    current = Box(
                        min(current.x1, candidate.x1),
                        min(current.y1, candidate.y1),
                        max(current.x2, candidate.x2),
                        max(current.y2, candidate.y2),
                    )
                    merged.pop(idx)
                    merged.insert(0, current)
                    has_merged = True
                    changed = True
                    break
            if not has_merged:
                next_round.append(current)
        merged = next_round

    return merged


def detect_sensitive_regions(tokens: list[OCRToken]) -> tuple[list[Box], list[str]]:
    boxes: list[Box] = []
    rules: set[str] = set()

    for token in tokens:
        raw = token.text.strip()
        upper = raw.upper()

        if AADHAAR_PATTERN.search(raw):
            boxes.append(_token_box(token))
            rules.add(RULE_REGEX_AADHAAR)

        if PAN_PATTERN.search(upper):
            boxes.append(_token_box(token))
            rules.add(RULE_REGEX_PAN)

        if _is_alnum_combo(raw):
            boxes.append(_token_box(token))
            rules.add(RULE_ALNUM_COMBO)

    # Split Aadhaar support: catch formats read as 3 adjacent 4-digit tokens.
    ordered = sorted(tokens, key=lambda t: (t.top, t.left))
    for idx in range(0, max(0, len(ordered) - 2)):
        trio = ordered[idx : idx + 3]
        if not (_same_line(trio[0], trio[1]) and _same_line(trio[1], trio[2])):
            continue

        is_4_digit = [re.fullmatch(r"\d{4}", t.text.strip()) is not None for t in trio]
        if not all(is_4_digit):
            continue

        if trio[1].left - (trio[0].left + trio[0].width) > 80:
            continue
        if trio[2].left - (trio[1].left + trio[1].width) > 80:
            continue

        boxes.extend([_token_box(trio[0]), _token_box(trio[1]), _token_box(trio[2])])
        rules.add(RULE_REGEX_AADHAAR)

    # Alphanumeric combo support across adjacent OCR tokens on same line.
    # Example: "ABC" + "1234" should be treated as one sensitive ID-like value.
    for idx in range(0, max(0, len(ordered) - 1)):
        left = ordered[idx]
        right = ordered[idx + 1]

        if not _same_line(left, right):
            continue

        gap = right.left - (left.left + left.width)
        if gap > 40:
            continue

        left_norm = _normalize_text(left.text)
        right_norm = _normalize_text(right.text)
        if not left_norm or not right_norm:
            continue

        combined = left_norm + right_norm
        has_alpha = any(ch.isalpha() for ch in combined)
        has_digit = any(ch.isdigit() for ch in combined)
        if has_alpha and has_digit and len(combined) >= 4:
            boxes.extend([_token_box(left), _token_box(right)])
            rules.add(RULE_ALNUM_COMBO)

    # Keyword proximity: mask tokens on the same line to the right of field labels.
    for token in ordered:
        normalized = _normalize_text(token.text)
        if normalized not in KEYWORDS:
            continue

        anchor = _token_box(token)
        for candidate in ordered:
            if candidate is token:
                continue

            cand_box = _token_box(candidate)
            same_line = abs(cand_box.y1 - anchor.y1) <= max(
                token.height, candidate.height
            )
            to_right = cand_box.x1 >= anchor.x2 - 20
            nearby = cand_box.x1 - anchor.x2 <= 420
            useful_text = len(_normalize_text(candidate.text)) >= 2
            not_keyword = _normalize_text(candidate.text) not in KEYWORDS

            if same_line and to_right and nearby and useful_text and not_keyword:
                boxes.append(cand_box)
                rules.add(RULE_KEYWORD_CONTEXT)

    return merge_boxes(boxes), sorted(rules)
