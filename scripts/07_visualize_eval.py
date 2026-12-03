import os
import math
import cv2

FRAMES_DIR = "data/frames/eval"
AUTO_DIR = "data/auto_labels/eval"
CLEAN_DIR = "data/clean_labels/eval"
OUT_DIR = "outputs/eval_comparisons"

VEHICLE_LENGTH_M = 4.5
HFOV_DEG = 65.0
MAX_SAMPLES = 12


def load_boxes(txt_path, img_w, img_h):
    boxes = []
    if not os.path.exists(txt_path):
        return boxes
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            _, xc, yc, w, h = map(float, parts[:5])
            x1 = int((xc - w / 2.0) * img_w)
            y1 = int((yc - h / 2.0) * img_h)
            x2 = int((xc + w / 2.0) * img_w)
            y2 = int((yc + h / 2.0) * img_h)
            px_w = max(w * img_w, 1.0)
            px_h = max(h * img_h, 1.0)
            boxes.append((x1, y1, x2, y2, max(px_w, px_h)))
    return boxes


def est_zone(s_px, img_w, img_h):
    ref_dim = max(img_w, img_h)
    focal_px = (ref_dim / 2.0) / math.tan(math.radians(HFOV_DEG) / 2.0)
    dist_m = (VEHICLE_LENGTH_M * focal_px) / s_px
    if dist_m <= 200.0:
        return f"0-200m ({dist_m:.0f}m)"
    elif dist_m <= 400.0:
        return f"200-400m ({dist_m:.0f}m)"
    return f">400m ({dist_m:.0f}m)"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    txt_files = sorted([f for f in os.listdir(CLEAN_DIR) if f.endswith(".txt")])[:MAX_SAMPLES]

    for tf in txt_files:
        stem = os.path.splitext(tf)[0]
        img_path = os.path.join(FRAMES_DIR, stem + ".jpg")
        img = cv2.imread(img_path)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]

        clean_boxes = load_boxes(os.path.join(CLEAN_DIR, tf), img_w, img_h)
        auto_boxes = load_boxes(os.path.join(AUTO_DIR, tf), img_w, img_h)

        # Зелені бокси = Clean GT
        for x1, y1, x2, y2, s_px in clean_boxes:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)
            label = f"GT: {est_zone(s_px, img_w, img_h)}"
            cv2.putText(img, label, (x1, max(16, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)

        # Червоні бокси = Baseline Auto
        for x1, y1, x2, y2, _ in auto_boxes:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, "AUTO", (x1, min(img_h - 6, y2 + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        out_path = os.path.join(OUT_DIR, stem + "_compare.jpg")
        cv2.imwrite(out_path, img)

    print(f"Збережено {len(txt_files)} порівняльних кадрів у {OUT_DIR}")


if __name__ == "__main__":
    main()
