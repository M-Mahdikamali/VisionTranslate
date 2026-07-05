import fitz
import os

pdf_path = r"C:\XXX.pdf"
output_dir = "Images_Source/Organized_Images"

os.makedirs(output_dir, exist_ok=True)

doc = fitz.open(pdf_path)

zoom = 3
mat = fitz.Matrix(zoom, zoom)


def merge_rects(rects, distance=5):
    if not rects:
        return []

    merged = True
    while merged:
        merged = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                r1_expanded = fitz.Rect(rects[i].x0 - distance, rects[i].y0 - distance,
                                        rects[i].x1 + distance, rects[i].y1 + distance)
                r2_expanded = fitz.Rect(rects[j].x0 - distance, rects[j].y0 - distance,
                                        rects[j].x1 + distance, rects[j].y1 + distance)

                if r1_expanded.intersects(r2_expanded):
                    rects[i] = rects[i] | rects[j]
                    del rects[j]
                    merged = True
                    break
            if merged:
                break
    return rects


for page_index in range(len(doc)):
    page = doc[page_index]
    image_info = page.get_image_info()

    all_rects = [fitz.Rect(img["bbox"]) for img in image_info]

    grouped_rects = merge_rects(all_rects, distance=5)

    print(
        f"Page {page_index + 1}: Found {len(all_rects)} image chunks, merged into {len(grouped_rects)} complete images.")

    for img_index, rect in enumerate(grouped_rects):
        try:
            pix = page.get_pixmap(matrix=mat, clip=rect)

            img_filename = f"page_{page_index + 1}_img_{img_index + 1}.png"
            img_path = os.path.join(output_dir, img_filename)

            pix.save(img_path)
        except Exception as e:
            print(f"Error extracting image {img_index + 1} on page {page_index + 1}: {e}")

print("Extraction of integrated images finished successfully.")