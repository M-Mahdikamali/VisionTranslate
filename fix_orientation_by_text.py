import os
import cv2
import easyocr


def process_folder(folder_path):
    reader = easyocr.Reader(['es'], gpu=True)

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            file_path = os.path.join(folder_path, filename)
            image = cv2.imread(file_path)

            if image is None: continue

            best_angle = 0
            max_conf = -1

            for angle in [0, 90, 180, 270]:
                if angle == 0:
                    rotated = image
                elif angle == 90:
                    rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
                elif angle == 180:
                    rotated = cv2.rotate(image, cv2.ROTATE_180)
                elif angle == 270:
                    rotated = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

                results = reader.readtext(rotated)
                avg_conf = sum([res[2] for res in results]) / len(results) if results else 0

                if avg_conf > max_conf:
                    max_conf = avg_conf
                    best_angle = angle

            if best_angle != 0:
                if best_angle == 90:
                    image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
                elif angle == 180:
                    image = cv2.rotate(image, cv2.ROTATE_180)
                elif angle == 270:
                    image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

                cv2.imwrite(file_path, image)
                print(f"[FIXED] {filename}")
            else:
                print(f"[SKIPPED] {filename}")


process_folder(r"C:\Users\XXX\Images")