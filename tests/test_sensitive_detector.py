from app.services.ocr_service import OCRToken
from app.services.sensitive_detector import (
    RULE_ALNUM_COMBO,
    RULE_KEYWORD_CONTEXT,
    RULE_REGEX_AADHAAR,
    RULE_REGEX_PAN,
    detect_sensitive_regions,
)


def test_detect_sensitive_regions_with_regex_and_keywords():
    tokens = [
        OCRToken("DOB", 10, 10, 40, 20, 95),
        OCRToken("12/01/2000", 60, 10, 90, 20, 95),
        OCRToken("1234 5678 9012", 10, 40, 140, 20, 95),
        OCRToken("ABCDE1234F", 10, 70, 120, 20, 95),
    ]

    boxes, rules = detect_sensitive_regions(tokens)
    assert len(boxes) >= 3
    assert RULE_KEYWORD_CONTEXT in rules
    assert RULE_REGEX_AADHAAR in rules
    assert RULE_REGEX_PAN in rules


def test_detect_sensitive_regions_for_split_aadhaar_tokens():
    tokens = [
        OCRToken("Aadhaar", 10, 10, 80, 20, 95),
        OCRToken("1234", 110, 10, 40, 20, 95),
        OCRToken("5678", 160, 10, 40, 20, 95),
        OCRToken("9012", 210, 10, 40, 20, 95),
    ]

    boxes, rules = detect_sensitive_regions(tokens)
    assert len(boxes) >= 1
    assert RULE_REGEX_AADHAAR in rules


def test_detect_sensitive_regions_for_alnum_combo_token_and_pair():
    tokens = [
        OCRToken("AB12CD", 10, 10, 70, 20, 95),
        OCRToken("Ref", 10, 40, 35, 20, 95),
        OCRToken("8899", 50, 40, 45, 20, 95),
    ]

    boxes, rules = detect_sensitive_regions(tokens)
    assert len(boxes) >= 2
    assert RULE_ALNUM_COMBO in rules
