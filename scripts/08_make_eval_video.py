import os
import math
import cv2

FRAMES_DIR = "data/frames/eval"
AUTO_DIR = "data/auto_labels/eval"
CLEAN_DIR = "data/clean_labels/eval"
OUT_VIDEO = "outputs/eval_demo.mp4"

VEHICLE_LENGTH_M = 4.5
HFOV_DEG = 65.0
FPS = 4.0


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
            s_px = max(w * img_w, h * img_h, 1.0)
            boxes.append((x1, y1, x2, y2, s_px))
    return boxes


def zone_label(s_px, img_w, img_h):
    ref_dim = max(img_w, img_h)
    focal_px = (ref_dim / 2.0) / math.tan(math.radians(HFOV_DEG) / 2.0)
    dist_m = (VEHICLE_LENGTH_M * focal_px) / s_px
    return "0-200m" if dist_m <= 200.0 else ("200-400m" if dist_m <= 400.0 else ">400m")


def main():
    os.makedirs(os.path.dirname(OUT_VIDEO), exist_ok=True)
    frames = sorted([f for f in os.listdir(FRAMES_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    if not frames:
        print("No eval frames found.")
        return

    # Normalize all frames to a single landscape canvas (1280x720) so mixed aspect ratios write cleanly
    target_w, target_h = 1280, 720
    writer = cv2.VideoWriter(OUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (target_w, target_h))

    for fname in frames:
        img = cv2.imread(os.path.join(FRAMES_DIR, fname))
        if img is None:
            continue
        h0, w0 = img.shape[:2]
        stem = os.path.splitext(fname)[0]

        for x1, y1, x2, y2, s_px in load_boxes(os.path.join(CLEAN_DIR, stem + ".txt"), w0, h0):
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(img, f"GT {zone_label(s_px, w0, h0)}", (x1, max(16, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)

        for x1, y1, x2, y2, _ in load_boxes(os.path.join(AUTO_DIR, stem + ".txt"), w0, h0):
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, "AUTO", (x1, min(h0 - 6, y2 + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        canvas = cv2.resize(img, (target_w, target_h))
        cv2.putText(canvas, f"{fname} | Green=Clean GT, Red=Baseline Auto", (20, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(canvas)

    writer.release()
    print(f"Saved eval demo video to {OUT_VIDEO}")


if __name__ == "__main__":
    main()
