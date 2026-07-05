# PDF Translation Pipeline

## Overview

This repository implements a multi-stage pipeline for translating Spanish PDF documents into English while preserving the original layout as closely as possible. The project combines OCR, LLM-based translation, image processing, font matching, inpainting, and PDF editing.

---

# Project Structure

```text
.
├── analyze_pdf.py
├── Translator_Olamd_gemma3.py
├── textimage.py
├── pdfminer.py
├── fix_orientation_by_text.py
├── Trim.py
├── Images/
├── Output/
├── translated_texts/
└── Fonts/
```

---

# Execution Pipeline

```text
PDF
 │
 ├── analyze_pdf.py
 │      Translate vector text directly inside PDF
 │
 ├── pdfminer.py
 │      Extract embedded images
 │
 ├── fix_orientation_by_text.py
 │      Correct image orientation
 │
 ├── Translator_Olamd_gemma3.py
 │      OCR + LLM translation
 │
 ├── Trim.py
 │      Remove invalid translations
 │
 ├── textimage.py
 │      Remove original text and render translated text
 │
 └── Final translated assets
```

---

# File Documentation

## analyze_pdf.py

Purpose:
- Processes vector-based PDF text.
- Detects text blocks.
- Sends each line to Ollama.
- Removes original text using redaction.
- Reinserts translated text while preserving size, rotation and color.

Main components:
- PDFTranslatorPipeline
- translate_text()
- process_vector_text()
- process_pdf()
- get_bg_color()

Input:
- PDF files

Output:
- Translated PDF

Dependencies:
- PyMuPDF
- Ollama

---

## Translator_Olamd_gemma3.py

Purpose:
- OCR extraction from images.
- Translation using Gemma running in Ollama.
- Stores translations as mapping files.

Input:
- Images/

Output:
- translated_texts/*.txt

Main steps:
1. OCR
2. Confidence filtering
3. LLM translation
4. Save mapping

Dependencies:
- PaddleOCR
- Ollama
- Torch

---

## Trim.py

Purpose:
- Cleans translation files.

Removes:
- Numeric-only entries
- Symbol-only entries
- Duplicate translations
- Invalid lines

Input:
- translated_texts/

Output:
- Clean translation mapping files

---

## textimage.py

Purpose:
- Rebuilds translated images.

Pipeline:
1. OCR detection
2. Translation lookup
3. Fuzzy matching
4. Text color estimation
5. Font selection
6. Background inpainting
7. Draw translated text
8. Save final image

Major technologies:
- PaddleOCR
- SimpleLaMa
- RapidFuzz
- OpenCV
- Pillow
- KMeans

Input:
- Images/

Output:
- Output/

---

## pdfminer.py

Purpose:
- Extracts raster images from PDF pages.
- Merges fragmented image regions.
- Saves high-resolution images.

Input:
- PDF

Output:
- Organized images

Technology:
- PyMuPDF

---

## fix_orientation_by_text.py

Purpose:
- Detects the correct image orientation.

Method:
- Rotate image by 0, 90, 180 and 270 degrees.
- OCR each rotation.
- Select the rotation with the highest confidence.
- Save corrected image.

Technology:
- EasyOCR
- OpenCV

---

# External Dependencies

- Python
- Ollama
- Gemma 3
- PyMuPDF
- PaddleOCR
- EasyOCR
- OpenCV
- Pillow
- Torch
- RapidFuzz
- SimpleLaMa
- scikit-learn

---

# Processing Flow

1. Load source documents.
2. Extract vector text or raster images.
3. Correct image orientation.
4. Detect Spanish text using OCR.
5. Translate using Gemma through Ollama.
6. Remove invalid translations.
7. Inpaint original text.
8. Render translated text using matching fonts.
9. Export translated documents.

---

# Notes

- Translation quality depends on the selected Ollama model.
- GPU acceleration is recommended.
- Font availability significantly affects rendering quality.
- OCR confidence directly impacts translation accuracy.

---

# License

Specify an appropriate open-source license before publishing this repository.
