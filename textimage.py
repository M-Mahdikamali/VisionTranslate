import os
import torch
import cv2
import numpy as np
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import KMeans
from simple_lama_inpainting import SimpleLama
from rapidfuzz import process, fuzz
import math

INPUT_DIR = "Images"
OUTPUT_DIR = "Output"
TRANSLATIONS_DIR = "translated_texts"
FONT_FOLDER = "Fonts"

for dir_path in [OUTPUT_DIR, INPUT_DIR, TRANSLATIONS_DIR, FONT_FOLDER]:
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)


def load_translations(filepath):
    translation_map = {}
    try:
        if not os.path.exists(filepath): return translation_map
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if '==>' in line:
                    parts = line.split('==>')
                    if len(parts) >= 3:
                        translation_map[parts[1].strip()] = parts[2].strip()
    except Exception as e:
        print(f"Error loading translations: {e}")
    return translation_map


def normalize_text(t):
    if t is None: return ""
    return t.lower().strip().replace("á", "a").replace("é", "e").replace("í", "i").replace("ó", "o").replace("ú","u").replace("ñ", "n")


def fuzzy_translate(original_text, translations):
    if not translations: return original_text
    clean = normalize_text(original_text)
    normalized_map = {normalize_text(k): v for k, v in translations.items()}
    if clean in normalized_map: return normalized_map[clean]
    match, score, _ = process.extractOne(clean, list(normalized_map.keys()), scorer=fuzz.WRatio)
    return normalized_map[match] if score >= 80 else original_text


def get_optimal_font(text, font_path, box_width, box_height):
    font_size = max(float(box_height) * 0.85, 6.0)

    try:
        # اگر font_path خالی باشد، اخطار می‌دهیم
        if font_path is None:
            raise ValueError("Path to font not found.")
        font = ImageFont.truetype(font_path, int(font_size))
    except Exception as e:
        # اگر فونت لود نشود، از فونت پیش‌فرض استفاده می‌کند (که زمخت است)
        print(f" [Warning] An error occurred while loading the font. Use the default. Reason: {e}")
        return ImageFont.load_default()

    while font_size > 4.0:
        bbox = font.getbbox(text)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

        if tw <= box_width * 0.95 and th <= box_height * 0.85:
            break

        font_size -= 0.5
        font = ImageFont.truetype(font_path, int(font_size))

    return font


def select_best_font(original_roi, text, font_folder, box_width, box_height):
    all_fonts = [f for f in os.listdir(font_folder) if f.endswith(('.ttf', '.otf'))]

    banned_keywords = [ 'bd', 'black', 'heavy', 'blk']
    regular_fonts = []

    for f in all_fonts:
        f_lower = f.lower()
        if not any(keyword in f_lower for keyword in banned_keywords):
            regular_fonts.append(f)

    if not regular_fonts:
        print("Warning: No regular (non-bold) fonts found in folder! Please add normal font.")
        return None

    best_font_path = os.path.join(font_folder, regular_fonts[0])
    best_score = -1

    # آماده‌سازی تصویر اصلی
    roi_gray = cv2.cvtColor(original_roi, cv2.COLOR_BGR2GRAY)
    roi_res = cv2.resize(roi_gray, (box_width, box_height))
    _, original_bin = cv2.threshold(roi_res, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    for font_name in regular_fonts:
        f_path = os.path.join(font_folder, font_name)
        try:
            test_font = get_optimal_font(text, f_path, box_width, box_height)
            test_img = Image.new("L", (box_width, box_height), 0)
            ImageDraw.Draw(test_img).text((0, 0), text, font=test_font, fill=255)

            test_bin = np.array(test_img)

            intersection = np.sum(np.logical_and(original_bin, test_bin))
            union = np.sum(np.logical_or(original_bin, test_bin))
            score = intersection / union

            if score > best_score:
                best_score = score
                best_font_path = f_path
        except:
            continue

    return best_font_path

def get_color_and_precise_mask(image, box, full_mask):
    try:
        pts = np.array(box, dtype=np.int32)
        x, y, w, h = cv2.boundingRect(pts)
        roi = image[y:y + h, x:x + w]
        pixels = roi.reshape(-1, 3)
        kmeans = KMeans(n_clusters=2, random_state=42, n_init='auto').fit(pixels)
        text_cluster = np.argmin(np.unique(kmeans.labels_, return_counts=True)[1])
        color_bgr = kmeans.cluster_centers_[text_cluster]

        mask_roi = np.zeros((h, w), dtype=np.uint8)
        mask_roi.view(-1)[kmeans.labels_ == text_cluster] = 255
        full_mask[y:y + h, x:x + w] = cv2.bitwise_or(full_mask[y:y + h, x:x + w],
                                                     cv2.dilate(mask_roi, np.ones((3, 3), np.uint8)))
        return (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
    except:
        cv2.fillPoly(full_mask, [np.array(box, dtype=np.int32)], 255)
        return (0, 0, 0)


def draw_high_precision_text(image_pil, text, position, color, font, angle=0):
    bbox = font.getbbox(text)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = 30
    txt_canvas = Image.new("L", (tw + pad * 2, th + pad * 2), 0)
    ImageDraw.Draw(txt_canvas).text((pad, pad), text, font=font, fill=255)
    rotated_mask = txt_canvas.rotate(-angle, expand=True, resample=Image.BICUBIC)
    color_layer = Image.new("RGB", rotated_mask.size, color)
    image_pil.paste(color_layer, (int(position[0] - pad), int(position[1] - pad)), rotated_mask)
    return image_pil


print("Initializing AI Engine...")
ocr = PaddleOCR(use_angle_cls=True, lang='es', use_gpu=True, det_db_thresh=0.3)
simple_lama = SimpleLama()

for filename in os.listdir(INPUT_DIR):
    if not filename.lower().endswith((".png", ".jpg", ".jpeg")): continue
    path = os.path.join(INPUT_DIR, filename)
    img_cv = cv2.imread(path)
    base_name = os.path.splitext(filename)[0]
    translations = load_translations(os.path.join(TRANSLATIONS_DIR, f"{base_name}.txt"))

    ocr_res = ocr.ocr(path, cls=True)
    if not (ocr_res and ocr_res[0]): continue

    mask = np.zeros(img_cv.shape[:2], dtype="uint8")
    draw_queue = []

    for line in ocr_res[0]:
        box, (text, conf) = line[0], line[1]
        translated = fuzzy_translate(text, translations)
        if text != translated:
            pts = np.array(box, dtype=np.int32)
            x, y, w, h = cv2.boundingRect(pts)
            color = get_color_and_precise_mask(img_cv, box, mask)

            roi_original = img_cv[y:y + h, x:x + w]
            best_f_path = select_best_font(roi_original, text, FONT_FOLDER, w, h)

            font_name_only = os.path.basename(best_f_path) if best_f_path else "Default"
            print(f"word: '{translated}' | frame size: {h}px | selected font: {font_name_only}")

            draw_queue.append({
                "text": translated, "pos": (x, y), "color": color,
                "angle": math.degrees(math.atan2(box[1][1] - box[0][1], box[1][0] - box[0][0])),
                "font": get_optimal_font(translated, best_f_path, w, h)
            })

    img_pil = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
    img_clean = simple_lama(img_pil, Image.fromarray(mask).convert("L"))
    for item in draw_queue:
        img_clean = draw_high_precision_text(img_clean, item["text"], item["pos"], item["color"], item["font"],
                                             item["angle"])

    cv2.imwrite(os.path.join(OUTPUT_DIR, filename), cv2.cvtColor(np.array(img_clean), cv2.COLOR_RGB2BGR))

print("\n--- DONE! ---")

