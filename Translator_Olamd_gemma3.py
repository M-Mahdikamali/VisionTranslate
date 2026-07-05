import os
import ollama
import torch
from paddleocr import PaddleOCR


IMAGE_FOLDER = "Images"
OUTPUT_FOLDER = "translated_texts"
# MODEL = "gemma3-27b-vision"
MODEL = "gemma3:27b-it-q8_0"
TARGET_LANGUAGE = "English"


SYSTEM_PROMPT = f"""
    ### ROLE ###\n
    
    ### TASK ###\n
    
    ### CRITICAL RULE: ABBREVIATIONS & ACRONYMS ###\n

    ### OUTPUT RULES ###\n

"""

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("Loading PaddleOCR...")
ocr = PaddleOCR(
    use_angle_cls=True,
    lang='es',
    use_gpu=torch.cuda.is_available(),
    show_log=False,
    det_limit_side_len=2048,
    det_db_thresh=0.1,
    det_db_box_thresh=0.3,
    det_db_unclip_ratio=2.0,
    drop_score=0.4,
    rec_batch_num=6
)
print("PaddleOCR loaded successfully.")



def translate_with_ollama(text):
    """Sends text to Ollama and returns only the translated string."""
    if not text.strip():
        return ""

    try:
        response = ollama.generate(
            model=MODEL,
            system=SYSTEM_PROMPT,
            prompt=text,
            options={
                "temperature": 0.0,
                "num_ctx": 4096
            }
        )
        # Strip whitespace and quotes that LLMs sometimes add
        return response['response'].strip().replace('"', '')
    except Exception as e:
        return f"ERROR: {e}"


def process_images_and_translate():
    if not os.path.exists(IMAGE_FOLDER):
        print(f"Error: Folder '{IMAGE_FOLDER}' not found!")
        return

    image_files = [
        f for f in os.listdir(IMAGE_FOLDER)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))
    ]

    if not image_files:
        print(f"No images found in folder '{IMAGE_FOLDER}'!")
        return

    print(f"🚀 Found {len(image_files)} images. Using {MODEL}...")

    for image_file in image_files:
        image_path = os.path.join(IMAGE_FOLDER, image_file)
        output_file = os.path.join(OUTPUT_FOLDER, f"{os.path.splitext(image_file)[0]}.txt")

        print(f"📖 Processing: {image_file}")

        # Run OCR
        result = ocr.ocr(image_path, cls=True)

        ocr_texts = []
        ocr_data = []
        if result and result[0]:
            for line in result[0]:
                box = line[0]
                text = line[1][0]
                confidence = line[1][1]
                if confidence > 0.5:
                    ocr_data.append({"box": box, "text": text})

        with open(output_file, "w", encoding="utf-8") as f:
            for item in ocr_data:
                original_text = item["text"]
                box_coords = item["box"]
                if original_text.strip():
                    translated_text = translate_with_ollama(original_text)
                    output_line = f"{box_coords} ==> {original_text} ==> {translated_text}\n"
                    f.write(output_line)
                    print(f"Processed: {original_text} -> {translated_text}")
                    print(output_line.strip())

        print(f"✓ Translations saved in '{output_file}'.\n")


if __name__ == "__main__":
    process_images_and_translate()
    print("🎉 All tasks complete!")
    