import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _dummy_image_bytes() -> bytes:
    image = np.full((220, 320, 3), 255, dtype=np.uint8)
    cv2.putText(
        image, "DOB 12/01/2000", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2
    )
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_api_rejects_non_image():
    resp = client.post(
        "/api/process", files={"file": ("a.txt", b"not image", "text/plain")}
    )
    assert resp.status_code == 400


def test_api_process_image(monkeypatch):
    from app import main
    from app.services.ocr_service import OCRToken

    def fake_extract_tokens(_image, lang="eng"):
        return [
            OCRToken("DOB", 10, 10, 30, 20, 99),
            OCRToken("12/01/2000", 45, 10, 95, 20, 99),
        ]

    monkeypatch.setattr(main, "extract_tokens", fake_extract_tokens)

    payload = _dummy_image_bytes()
    resp = client.post(
        "/api/process", files={"file": ("sample.png", payload, "image/png")}
    )

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/png")
    assert int(resp.headers["x-masked-regions"]) >= 1


def test_web_process_debug_mode(monkeypatch):
    from app import main
    from app.services.ocr_service import OCRToken

    def fake_extract_tokens(_image, lang="en"):
        return [
            OCRToken("DOB", 10, 10, 30, 20, 0.99),
            OCRToken("12/01/2000", 45, 10, 95, 20, 0.97),
        ]

    monkeypatch.setattr(main, "extract_tokens", fake_extract_tokens)

    payload = _dummy_image_bytes()
    resp = client.post(
        "/process",
        data={"debug": "true"},
        files={"file": ("sample.png", payload, "image/png")},
    )

    assert resp.status_code == 200
    assert "Debug OCR View" in resp.text
    assert "12/01/2000" in resp.text
