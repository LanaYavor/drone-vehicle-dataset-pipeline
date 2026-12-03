import os
import csv
import cv2
from ultralytics import YOLO

FRAMES_DIR = "data/frames"
AUTO_LABELS_DIR = "data/auto_labels"
SUMMARY_CSV = "data/auto_labels_summary.csv"

# Загальна pretrained-модель на COCO (не готовий aerial-датасет — відповідає Правилу 3)
MODEL_WEIGHTS = "yolo11n.pt"
CONF_THRESHOLD = 0.25

# Класи транспорту в COCO: 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
COCO_VEHICLE_IDS = {1, 2, 3, 5, 7}


def process_split(model, split_name):
    in_dir = os.path.join(FRAMES_DIR, split_name)
    out_dir = os.path.join(AUTO_LABELS_DIR, split_name)
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(in_dir):
        print(f"Папку не знайдено: {in_dir}")
        return [], 0

    img_files = sorted([
        f for f in os.listdir(in_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    rows = []
    total_boxes = 0

    for fname in img_files:
        img_path = os.path.join(in_dir, fname)
        img = cv2.imread(img_path)
        if img is None:
            continue

        results = model.predict(source=img_path, conf=CONF_THRESHOLD, verbose=False)
        boxes_written = 0
        lines = []

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                if cls_id in COCO_VEHICLE_IDS:
                    # xywhn -> нормалізовані [x_center, y_center, width, height]
                    xc, yc, w, h = box.xywhn[0].tolist()
                    conf = float(box.conf[0].item())
                    # Усі транспортні засоби зводимо до одного класу 0 ("vehicle")
                    lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f} {conf:.4f}")
                    boxes_written += 1

        txt_name = os.path.splitext(fname)[0] + ".txt"
        txt_path = os.path.join(out_dir, txt_name)

        # Записуємо без confidence у стандартні 5 колонок YOLO, щоб легко читати/редагувати
        yolo_lines = [" ".join(line.split()[:5]) for line in lines]
        with open(txt_path, mode="w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))

        total_boxes += boxes_written
        rows.append({
            "split": split_name,
            "frame_file": fname,
            "label_file": txt_name,
            "auto_vehicle_boxes": boxes_written
        })

    print(f"[{split_name.upper():<5}] оброблено {len(img_files)} кадрів -> знайдено {total_boxes} боксів 'vehicle'")
    return rows, total_boxes


def main():
    model = YOLO(MODEL_WEIGHTS)
    all_rows = []

    train_rows, train_boxes = process_split(model, "train")
    eval_rows, eval_boxes = process_split(model, "eval")
    all_rows.extend(train_rows)
    all_rows.extend(eval_rows)

    with open(SUMMARY_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "frame_file", "label_file", "auto_vehicle_boxes"]
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nГотово! Усього автобоксів: {train_boxes + eval_boxes} (train: {train_boxes}, eval: {eval_boxes})")
    print(f"Звіт збережено у: {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
