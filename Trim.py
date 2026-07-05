import os
import re

folder = "translated_texts"


def normalize(text):
    if not text: return ""
    text = str(text).strip().lower()
    text = re.sub(r"\s+", "", text)
    return text


def is_only_numbers_and_symbols(text):
    has_letters = bool(re.search(r'[^\W\d_]', text))
    return not has_letters


files = [f for f in os.listdir(folder) if f.endswith(".txt")]

if not files:
    print(f"No text file found in folder '{folder}'!")

for filename in files:
    file_path = os.path.join(folder, filename)
    print(f"\n--- Checking file: {filename} ---")

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        result = []

        for line in lines:
            line_clean = line.strip()
            if not line_clean:
                continue

            if "==>" not in line:
                print(f"❌ Deleted (no arrow): {line_clean}")
                continue

            parts = line.split("==>")

            if len(parts) >= 3:
                spanish_text = parts[1].strip()
                english_text = parts[2].strip()

                if is_only_numbers_and_symbols(spanish_text):
                    print(f"❌ Removed (number/symbol only): '{spanish_text}'")
                    continue

                spanish_norm = normalize(spanish_text)
                english_norm = normalize(english_text)

                if spanish_norm == english_norm:
                    print(f"❌ Deleted (translation and text are the same): '{spanish_text}' == '{english_text}'")
                    continue

                result.append(line)
                print(f"✅Confirmed: '{spanish_text}' -> '{english_text}'")

            else:
                print(f"❌ Deleted (the line structure is incomplete, it does not have 3 parts): {line_clean}")

        # ذخیره خروجی
        with open(file_path, "w", encoding="utf-8") as f:
            f.writelines(result)

    except Exception as e:
        print(f"Error processing {filename}: {e}")

print("\nDone! Checking is done.")