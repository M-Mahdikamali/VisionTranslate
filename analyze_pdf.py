import os
import fitz  # PyMuPDF
import ollama
import math
from collections import Counter
import re


class PDFTranslatorPipeline:
    # def __init__(self, model_name="gemma3-27b-vision"):
    def __init__(self, model_name="gemma3:27b-it-q8_0"):
        print(f"Using Ollama Model: {model_name}")
        self.model_name = model_name

        self.system_prompt =(
            "### ROLE ###\n"

            "### TASK ###\n"
            
            "### CRITICAL RULE: ABBREVIATIONS & ACRONYMS ###\n"

            "### OUTPUT RULES ###\n"
        )

    def get_bg_color(self, page, bbox):
        try:
            pix = page.get_pixmap(clip=bbox)
            w, h = pix.width, pix.height
            if w <= 0 or h <= 0: return (1, 1, 1)

            pixels = []
            for x in range(w):
                pixels.append(pix.pixel(x, 0)[:3])
                pixels.append(pix.pixel(x, h - 1)[:3])
            for y in range(1, h - 1):
                pixels.append(pix.pixel(0, y)[:3])
                pixels.append(pix.pixel(w - 1, y)[:3])

            if not pixels: return (1, 1, 1)
            most_common = Counter(pixels).most_common(1)[0][0]
            return (most_common[0] / 255.0, most_common[1] / 255.0, most_common[2] / 255.0)
        except Exception:
            return (1, 1, 1)

    def translate_text(self, text):
        if not text.strip():
            return ""

        try:
            response = ollama.generate(
                model=self.model_name,
                system=self.system_prompt,
                prompt=f"Spanish: {text}\nEnglish:",
                options={
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "stop": ["\n", "Spanish:", "English:"]
                }
            )
            translated = response['response'].strip()
            return translated
        except Exception as e:
            print(f"Ollama Error: {e}")
            return text

    def is_header_or_footer(self, bbox, page_height):
        y0, y1 = bbox[1], bbox[3]
        margin = page_height * 0.05
        return y0 < margin or y1 > (page_height - margin)

    def process_vector_text(self, page, page_height):
        blocks = page.get_text("dict")["blocks"]

        excluded_phrases = ["Oh,", "yeah.", "example forbidden word" , "Subject to the limitations of the title page legend"]
        block_num = 0
        for b in blocks:
            block_num += 1
            if b['type'] == 0:
                line_num = 0
                for l in b["lines"]:
                    line_num += 1
                    bbox = l["bbox"]

                    if self.is_header_or_footer(bbox, page_height):
                        bg_color = self.get_bg_color(page, bbox)
                        page.add_redact_annot(fitz.Rect(0, bbox[1], page.rect.width, bbox[3]), fill=bg_color)
                        page.apply_redactions()
                        continue

                    direction = l.get("dir", (1.0, 0.0))
                    angle_deg = math.degrees(math.atan2(direction[1], direction[0]))
                    if -45 < angle_deg <= 45:
                        rotate_angle = 0
                    elif 45 < angle_deg <= 135:
                        rotate_angle = 90
                    elif 135 < angle_deg <= 225 or -225 < angle_deg <= -135:
                        rotate_angle = 180
                    else:
                        rotate_angle = 270

                    line_text = ""
                    original_size = 11
                    original_color = (0, 0, 0)
                    style_captured = False

                    span_num = 0
                    for s in l["spans"]:
                        span_num += 1
                        line_text += s["text"] + " "
                        if not style_captured and s["text"].strip():
                            original_size = s["size"]
                            c = s["color"]
                            original_color = (((c >> 16) & 255) / 255.0, ((c >> 8) & 255) / 255.0, (c & 255) / 255.0)
                            style_captured = True

                    line_text = line_text.strip()
                    if not line_text: continue

                    print(f"Translating: {line_text}...")
                    translated_text = self.translate_text(line_text)

                    skip_writing = False
                    for phrase in excluded_phrases:
                        if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", translated_text, re.IGNORECASE):
                            skip_writing = True
                            break

                    if skip_writing:
                        print(f" -> Blocked: {translated_text}")
                        bg_color = self.get_bg_color(page, bbox)
                        page.add_redact_annot(bbox, fill=bg_color)
                        page.apply_redactions()
                        continue

                    bg_color = self.get_bg_color(page, bbox)
                    page.add_redact_annot(bbox, fill=bg_color)
                    page.apply_redactions()

                    rect = fitz.Rect(bbox)
                    rect.x1 += 5

                    font_size = original_size
                    success = False

                    while font_size > 4:
                        rc = page.insert_textbox(
                            rect,
                            translated_text,
                            fontsize=font_size,
                            fontname="helv",
                            color=original_color,
                            align=0,  
                            rotate=rotate_angle
                        )
                        if rc >= 0:
                            success = True
                            break
                        font_size -= 0.5

                    if not success:
                        page.insert_textbox(
                            rect,
                            translated_text,
                            fontsize=5,
                            fontname="helv",
                            color=original_color,
                            align=0,
                            rotate=rotate_angle
                        )

    def process_pdf(self, input_path, output_path):
        print(f"\n--- Processing: {os.path.basename(input_path)} ---")
        doc = fitz.open(input_path)
        for page_num in range(len(doc)):
            print(f"Page {page_num + 1}/{len(doc)}")
            self.process_vector_text(doc[page_num], doc[page_num].rect.height)

        doc.save(output_path, garbage=4, deflate=True)
        doc.close()


def main():
    input_folder = "PDF-Spanish-new"
    output_folder = "Output-pdf-new"
    os.makedirs(output_folder, exist_ok=True)
    # pipeline = PDFTranslatorPipeline(model_name="gemma3-27b-vision")
    pipeline = PDFTranslatorPipeline(model_name="gemma3:27b-it-q8_0")

    for filename in os.listdir(input_folder):
        if filename.lower().endswith(".pdf"):
            pipeline.process_pdf(
                os.path.join(input_folder, filename),
                os.path.join(output_folder, f"Translated_{filename}")
            )


if __name__ == "__main__":
    main()