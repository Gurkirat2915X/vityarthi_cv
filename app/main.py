from __future__ import annotations

import base64
from io import BytesIO

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from app.config import get_settings
from app.schemas import ProcessMetadata
from app.services.image_pipeline import deskew_document
from app.services.masker import apply_black_masks
from app.services.ocr_service import OCRToken, extract_tokens
from app.services.sensitive_detector import Box, detect_sensitive_regions

app = FastAPI(title="Document Privacy Masker", version="0.1.0")
templates = Jinja2Templates(directory="app/templates")
settings = get_settings()


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request=request, name="index.html", context={})


def _validate_upload(file: UploadFile, payload: bytes) -> None:
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    size_limit = settings.max_upload_mb * 1024 * 1024
    if len(payload) > size_limit:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max is {settings.max_upload_mb} MB.",
        )

    content_type = (file.content_type or "").lower()
    if content_type and content_type not in {
        "image/jpeg",
        "image/png",
        "image/bmp",
        "image/webp",
    }:
        raise HTTPException(
            status_code=400, detail="Unsupported file type. Use JPG/PNG/BMP/WEBP."
        )


def _decode_image(payload: bytes) -> np.ndarray:
    arr = np.frombuffer(payload, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Unable to decode image.")
    return image


def _encode_png(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode processed image.")
    return encoded.tobytes()


def _draw_debug_overlay(
    image: np.ndarray, tokens: list[OCRToken], boxes: list[Box]
) -> np.ndarray:
    overlay = image.copy()

    for token in tokens:
        x1, y1 = token.left, token.top
        x2, y2 = token.left + token.width, token.top + token.height
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (55, 190, 80), 1)

    for box in boxes:
        cv2.rectangle(overlay, (box.x1, box.y1), (box.x2, box.y2), (30, 30, 220), 2)

    return overlay


def process_image_bytes(
    payload: bytes, debug: bool = False
) -> tuple[bytes, ProcessMetadata, dict[str, object] | None]:
    image = _decode_image(payload)
    deskewed, deskew_applied = deskew_document(
        image, min_area_ratio=settings.contour_min_area_ratio
    )
    tokens = extract_tokens(deskewed, lang=settings.ocr_lang)
    boxes, rules = detect_sensitive_regions(tokens)
    masked = apply_black_masks(deskewed, boxes, padding=settings.mask_padding)

    metadata = ProcessMetadata(
        masked_regions=len(boxes), matched_rules=rules, deskew_applied=deskew_applied
    )
    debug_payload: dict[str, object] | None = None
    if debug:
        overlay = _draw_debug_overlay(deskewed, tokens, boxes)
        overlay_b64 = base64.b64encode(_encode_png(overlay)).decode("ascii")
        debug_payload = {
            "overlay_image": overlay_b64,
            "token_count": len(tokens),
            "tokens": [
                {
                    "text": token.text,
                    "conf": round(token.conf, 3),
                    "left": token.left,
                    "top": token.top,
                    "width": token.width,
                    "height": token.height,
                }
                for token in tokens[:120]
            ],
            "masked_boxes": [
                {"x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2}
                for box in boxes
            ],
        }

    return _encode_png(masked), metadata, debug_payload


@app.post("/api/process")
async def process_api(file: UploadFile = File(...)) -> StreamingResponse:
    payload = await file.read()
    _validate_upload(file, payload)
    image_bytes, metadata, _ = process_image_bytes(payload, debug=False)

    headers = {
        "X-Masked-Regions": str(metadata.masked_regions),
        "X-Matched-Rules": ",".join(metadata.matched_rules),
        "X-Deskew-Applied": str(metadata.deskew_applied).lower(),
    }
    return StreamingResponse(
        BytesIO(image_bytes), media_type="image/png", headers=headers
    )


@app.post("/process", response_class=HTMLResponse)
async def process_web(
    request: Request, file: UploadFile = File(...), debug: bool = Form(False)
) -> HTMLResponse:
    payload = await file.read()
    _validate_upload(file, payload)

    image_bytes, metadata, debug_payload = process_image_bytes(payload, debug=debug)
    b64 = base64.b64encode(image_bytes).decode("ascii")

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "result_image": b64,
            "metadata": metadata,
            "filename": file.filename,
            "debug_enabled": debug,
            "debug": debug_payload,
        },
    )
