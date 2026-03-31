# Document Privacy Masker 

FastAPI + OpenCV + EasyOCR web app that masks sensitive information from document photos before sharing/uploading.

## Problem Statement

People often share photos of IDs and forms that contain sensitive data such as DOB, Aadhaar number, PAN number, or signatures. This project provides a practical privacy utility that:

1. Detects document boundaries from an image.
2. Deskews the document using perspective transform.
3. Runs OCR to read text and locate sensitive fields.
4. Draws black masks over those sensitive regions.

This directly connects to course topics: Canny edge detection, contour approximation, thresholding, and image warping.

## Features

- FastAPI web UI for upload and masked image preview.
- API endpoint for programmatic image masking.
- OpenCV deskew pipeline using contour detection and 4-point perspective transform.
- EasyOCR token extraction with bounding boxes.
- Sensitive field detection via:
  - keyword context (DOB, ID, PAN, signature, etc.)
  - regex patterns for Aadhaar and PAN formats
- Region merge and padded black masking.
- Unit and API tests with pytest.

## Project Structure

```
app/
	main.py
	config.py
	schemas.py
	templates/index.html
	services/
		image_pipeline.py
		ocr_service.py
		sensitive_detector.py
		masker.py
tests/
	test_api.py
	test_image_pipeline.py
	test_sensitive_detector.py
report/
	PROJECT_REPORT.md
pyproject.toml
.env.example
```

## Prerequisites

- Python 3.11+

Copy `.env.example` to `.env` and set:

```env
OCR_LANG=en
MAX_UPLOAD_MB=8
MASK_PADDING=8
CONTOUR_MIN_AREA_RATIO=0.2
```

Notes:

1. EasyOCR is installed through pip/uv with project dependencies.
2. On first run, EasyOCR downloads its model files automatically.

## Setup (uv)

```powershell
uv sync
```

## Run

```powershell
uv run uvicorn app.main:app --reload
```

Open: `http://127.0.0.1:8000`

## API Usage

### Health

`GET /health`

Response:

```json
{ "status": "ok" }
```

### Process Image

`POST /api/process` with multipart form field `file`.

Example:

```powershell
curl -X POST "http://127.0.0.1:8000/api/process" -F "file=@sample.png" --output masked.png
```

Returns `image/png` with metadata in headers:

- `X-Masked-Regions`
- `X-Matched-Rules`
- `X-Deskew-Applied`

## Testing

```powershell
uv run pytest
```

## Technical Workflow

1. Load uploaded image.
2. Preprocess and detect edges using Canny.
3. Find contours and select a likely 4-point document contour.
4. Apply perspective warp to deskew.
5. Run OCR and get token-level text boxes.
6. Detect sensitive regions using regex and keyword proximity.
7. Merge overlapping boxes and draw black rectangles.
8. Return masked image.

## Limitations

- OCR quality drops for blurred, very low-light, or heavily rotated images.
- Signature masking is label-driven (looks for words like "Signature") and does not do handwriting segmentation.
- Regex rules are currently tuned for common Aadhaar and PAN formats.

## Future Improvements

- Better field association using line/paragraph grouping from OCR.
- Multi-language OCR support via configurable language packs.
- Optional PDF export and audit logs.
- Lightweight confidence scoring for mask reliability.
