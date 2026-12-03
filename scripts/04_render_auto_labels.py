import os
import cv2

FRAMES_DIR = "data/frames"
AUTO_LABELS_DIR = "data/auto_labels"
PREVIEW_DIR = "outputs/qa_preview"


def render_split(split_name):
    img_dir = os.path.join(FRAMES_DIR, split_name)
    lbl_dir = os.path.join(AUTO_LABELS_DIR, split_name)
    out_dir = os.path.join(PREVIEW_DIR, split_name)
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(img_dir):
        print(f"Не знайдено папку кадрів: {img_dir}")
        return

    img_files = sorted([
        f for f in os.listdir(img_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    for fname in img_files:
        img_path = os.path.join(img_dir, fname)
        img = cv2.imread(img_path)
        if img is None:
            continue

        h_img, w_img = img.shape[:2]
        lbl_path = os.path.join(lbl_dir, os.path.splitext(fname)[0] + ".txt")
        box_count = 0

        if os.path.exists(lbl_path):
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    _, xc, yc, w, h = map(float, parts[:5])
                    x1 = int((xc - w / 2.0) * w_img)
                    y1 = int((yc - h / 2.0) * h_img)
                    x2 = int((xc + w / 2.0) * w_img)
                    y2 = int((yc + h / 2.0) * h_img)

                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        img, "vehicle", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
                    )
                    box_count += 1

        # Додаємо лічильник боксів у лівий верхній кут
        cv2.putText(
            img, f"auto boxes: {box_count}", (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2
        )
        cv2.imwrite(os.path.join(out_dir, fname), img)

    print(f"[{split_name.upper():<5}] згенеровано {len(img_files)} прев'ю у {out_dir}")


def main():
    render_split("train")
    render_split("eval")


if __name__ == "__main__":
    main()
