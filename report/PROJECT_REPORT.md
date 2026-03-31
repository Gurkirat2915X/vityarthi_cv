# BYOP Project Report: Document Privacy Masker

## Student Details

Name: Gurkirat Singh Dhillon

Registration Number: 23BAI10203

## 1. Project Title

Document Privacy Masker: Sensitive Information Redaction in Document Images using OpenCV and OCR

## 2. Problem Chosen and Why It Matters

In daily life, people frequently upload or share photos of IDs, certificates, and forms. These images often contain private details such as date of birth, Aadhaar number, PAN number, and signatures. If shared without masking, this can lead to privacy leaks and identity misuse.

The project addresses a practical privacy-first problem by automatically detecting and blacking out sensitive information before upload.

## 3. Course Concept Relevance

This project applies the following course topics:

1. Canny edge detection for boundary extraction.
2. Contour approximation for document quadrilateral detection.
3. Perspective warping for deskewing documents.
4. Thresholding and preprocessing to improve OCR readability.
5. Image-space region masking using bounding boxes.

## 4. Approach and System Design

The solution is implemented as a FastAPI web application.

### 4.1 Input and Validation

- User uploads an image (PNG/JPG/BMP/WEBP).
- File size and type are validated.

### 4.2 Document Detection and Deskew

- Convert image to grayscale, blur, run Canny.
- Find contours sorted by area.
- Select a 4-point contour candidate above confidence threshold.
- Apply 4-point perspective transform.
- Fallback to original image if contour is not reliable.

### 4.3 OCR Extraction

- Use adaptive thresholding.
- Run EasyOCR.
- Collect token text, confidence, and bounding box coordinates.

### 4.4 Sensitive Field Detection

Two strategies are combined:

1. Regex matching:
   - Aadhaar-like pattern: 12 digits (with optional spaces).
   - PAN format: 5 letters + 4 digits + 1 letter.
2. Keyword context:
   - Detect labels such as DOB, Aadhaar, PAN, ID, Signature.
   - Mask nearby text tokens on the same line.

### 4.5 Mask Rendering

- Merge overlapping/adjacent regions.
- Add padding for safer redaction.
- Draw filled black rectangles over final regions.

### 4.6 Output

- Web UI preview of masked result.
- API endpoint returning image/png and metadata headers.

## 5. Key Decisions

1. Chose FastAPI to support both API and browser-based UI.
2. Used OpenCV contour-based deskew (course-aligned and lightweight).
3. Used EasyOCR as a simple Python package without external OCR binaries.
4. Combined regex + keyword proximity for practical masking coverage.
5. Added fallback behavior (no hard failure when contour is not found).

## 6. Challenges Faced

1. OCR quality varies with image quality and lighting.
2. Field-value association can be noisy in unstructured documents.
3. Signature detection without ML segmentation is limited.
4. Need to balance false positives vs false negatives in redaction.

## 7. Testing and Validation

1. Unit test for point ordering utility used in perspective correction.
2. Unit test for sensitive detector rules (regex + keyword behavior).
3. API tests for health endpoint, invalid upload rejection, and successful processing path.
4. Manual runs with sample document images to verify visible masking.

## 8. Learning Outcomes

1. Learned to convert image-processing logic into a usable web product.
2. Understood practical trade-offs of OCR-based detection pipelines.
3. Improved confidence in combining CV + backend APIs in one project.
4. Practiced writing maintainable modules and testable service code.

## 9. Limitations

1. Not a guaranteed legal-grade redaction tool.
2. OCR errors can miss sensitive text in poor inputs.
3. Current signature handling depends on nearby label words.

## 10. Future Scope

1. Add line-level semantic grouping for better field extraction.
2. Extend regex and keyword dictionaries for more document types.
3. Add multilingual OCR options.
4. Add optional confidence heatmap and operator review mode.
