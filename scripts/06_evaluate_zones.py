import os
import csv
import json
import math
import cv2
import numpy as np

FRAMES_DIR = "data/frames"
AUTO_LABELS_DIR = "data/auto_labels"
CLEAN_LABELS_DIR = "data/clean_labels"
OUT_DIR = "outputs"

VEHICLE_LENGTH_M = 4.5
HFOV_DEG = 65.0
ASSUMED_FPS = 1.0  # припущення частоти кадрів для перерахунку в секунди та хвилини


def load_yolo_boxes(txt_path, img_w, img_h, is_pred=False):
    boxes = []
    if not os.path.exists(txt_path):
        return boxes
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            _, xc, yc, w, h = map(float, parts[:5])
            conf = float(parts[5]) if (is_pred and len(parts) >= 6) else 1.0
            px_w = w * img_w
            px_h = h * img_h
            x1 = (xc - w / 2.0) * img_w
            y1 = (yc - h / 2.0) * img_h
            x2 = (xc + w / 2.0) * img_w
            y2 = (yc + h / 2.0) * img_h
            boxes.append({
                "xc": xc, "yc": yc, "w": w, "h": h,
                "px_w": px_w, "px_h": px_h,
                "conf": conf,
                "xyxy": [x1, y1, x2, y2]
            })
    return boxes


def estimate_distance_m(box, img_w, img_h, length_m=VEHICLE_LENGTH_M, hfov_deg=HFOV_DEG):
    s_px = max(box["px_w"], box["px_h"], 1.0)
    ref_dim = max(img_w, img_h)
    hfov_rad = math.radians(hfov_deg)
    focal_px = (ref_dim / 2.0) / math.tan(hfov_rad / 2.0)
    return (length_m * focal_px) / s_px


def distance_zone(dist_m):
    if dist_m <= 200.0:
        return "0-200m"
    elif dist_m <= 400.0:
        return "200-400m"
    else:
        return ">400m"


def compute_iou(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    area2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0.0 else 0.0


def compute_ap50(preds_in_zone, total_gt_in_zone):
    if total_gt_in_zone == 0:
        return None
    if not preds_in_zone:
        return 0.0

    preds_sorted = sorted(preds_in_zone, key=lambda x: x["conf"], reverse=True)
    matched_gt = set()
    tp = np.zeros(len(preds_sorted), dtype=np.float64)
    fp = np.zeros(len(preds_sorted), dtype=np.float64)

    for idx, p in enumerate(preds_sorted):
        best_iou = 0.0
        best_gt_key = None
        for g in p["candidate_gt"]:
            gt_key = g["gt_id"]
            if gt_key in matched_gt:
                continue
            iou = compute_iou(p["xyxy"], g["xyxy"])
            if iou > best_iou:
                best_iou = iou
                best_gt_key = gt_key
        if best_iou >= 0.5 and best_gt_key is not None:
            tp[idx] = 1.0
            matched_gt.add(best_gt_key)
        else:
            fp[idx] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / total_gt_in_zone
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx_change = np.where(mrec[1:] != mrec[:-1])[0] + 1
    ap = np.sum((mrec[idx_change] - mrec[idx_change - 1]) * mpre[idx_change])
    return float(ap)


def diff_auto_vs_clean(auto_boxes, clean_boxes, iou_fixed_thresh=0.5):
    matched_auto = set()
    matched_clean = set()
    fixed_count = 0

    pairs = []
    for i, ab in enumerate(auto_boxes):
        for j, cb in enumerate(clean_boxes):
            iou = compute_iou(ab["xyxy"], cb["xyxy"])
            if iou > 0.1:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)

    for iou, i, j in pairs:
        if i not in matched_auto and j not in matched_clean:
            matched_auto.add(i)
            matched_clean.add(j)
            if iou < iou_fixed_thresh:
                fixed_count += 1

    added_count = len(clean_boxes) - len(matched_clean)
    removed_count = len(auto_boxes) - len(matched_auto)
    return added_count, removed_count, fixed_count


def video_group(stem):
    if stem.startswith("eval_1"):
        return "eval_1"
    if stem.startswith("eval_2"):
        return "eval_2"
    return "other"


def evaluate_split(split_name, only_labeled_frames=False):
    clean_dir = os.path.join(CLEAN_LABELS_DIR, split_name)
    auto_dir = os.path.join(AUTO_LABELS_DIR, split_name)
    frames_dir = os.path.join(FRAMES_DIR, split_name)

    if only_labeled_frames:
        txt_files = sorted([f for f in os.listdir(clean_dir) if f.endswith(".txt")])
        frame_names = [os.path.splitext(f)[0] + ".jpg" for f in txt_files]
    else:
        frame_names = sorted([
            f for f in os.listdir(frames_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

    zones = ["0-200m", "200-400m", ">400m"]
    zone_gt = {z: 0 for z in zones}
    zone_tp = {z: 0 for z in zones}
    zone_fp = {z: 0 for z in zones}
    zone_first_tp_frame = {z: None for z in zones}
    zone_preds_for_ap = {z: [] for z in zones}

    total_auto = 0
    total_clean = 0
    total_added = 0
    total_removed = 0
    total_fixed = 0
    sub_counts = {}
    per_frame_rows = []

    for frame_idx, fname in enumerate(frame_names):
        img_path = os.path.join(frames_dir, fname)
        img = cv2.imread(img_path)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        stem = os.path.splitext(fname)[0]
        grp = video_group(stem)

        if grp not in sub_counts:
            sub_counts[grp] = {"frames": 0, "clean_boxes": 0, "0-200m": 0, "200-400m": 0, ">400m": 0}
        sub_counts[grp]["frames"] += 1

        auto_boxes = load_yolo_boxes(os.path.join(auto_dir, stem + ".txt"), img_w, img_h, is_pred=True)
        clean_boxes = load_yolo_boxes(os.path.join(clean_dir, stem + ".txt"), img_w, img_h, is_pred=False)

        added, removed, fixed = diff_auto_vs_clean(auto_boxes, clean_boxes)
        total_auto += len(auto_boxes)
        total_clean += len(clean_boxes)
        total_added += added
        total_removed += removed
        total_fixed += fixed
        sub_counts[grp]["clean_boxes"] += len(clean_boxes)

        f_zones = {z: 0 for z in zones}
        gt_items = []
        for j, cb in enumerate(clean_boxes):
            d = estimate_distance_m(cb, img_w, img_h)
            z = distance_zone(d)
            zone_gt[z] += 1
            f_zones[z] += 1
            sub_counts[grp][z] += 1
            gt_items.append({
                "gt_id": f"{frame_idx}_{j}",
                "zone": z,
                "xyxy": cb["xyxy"],
                "matched": False
            })

        # Сортуємо передбачення за впевненістю для чесного TP/FP та AP@0.5
        auto_sorted = sorted(auto_boxes, key=lambda b: b["conf"], reverse=True)
        for ab in auto_sorted:
            pred_z = distance_zone(estimate_distance_m(ab, img_w, img_h))
            best_iou = 0.0
            best_gt = None
            for g in gt_items:
                iou = compute_iou(ab["xyxy"], g["xyxy"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt = g

            # Додаємо до списку кандидатів AP для зони передбачення
            zone_preds_for_ap[pred_z].append({
                "conf": ab["conf"],
                "xyxy": ab["xyxy"],
                "candidate_gt": [g for g in gt_items if g["zone"] == pred_z]
            })

            if best_iou >= 0.5 and best_gt is not None and not best_gt["matched"]:
                best_gt["matched"] = True
                gz = best_gt["zone"]
                zone_tp[gz] += 1
                if zone_first_tp_frame[gz] is None:
                    zone_first_tp_frame[gz] = frame_idx
            else:
                zone_fp[pred_z] += 1

        per_frame_rows.append({
            "split": split_name,
            "video_group": grp,
            "frame": fname,
            "resolution": f"{img_w}x{img_h}",
            "auto_boxes": len(auto_boxes),
            "clean_boxes": len(clean_boxes),
            "added": added,
            "removed": removed,
            "fixed": fixed,
            "gt_0_200m": f_zones["0-200m"],
            "gt_200_400m": f_zones["200-400m"],
            "gt_over_400m": f_zones[">400m"]
        })

    n_frames = max(len(per_frame_rows), 1)
    zone_metrics = {}
    for z in zones:
        tp = zone_tp[z]
        fp = zone_fp[z]
        fn = max(0, zone_gt[z] - tp)
        det_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        false_alarms_per_min = (fp * 60.0) / (n_frames / ASSUMED_FPS)
        ttfd_sec = round(zone_first_tp_frame[z] / ASSUMED_FPS, 2) if zone_first_tp_frame[z] is not None else None
        ap50 = compute_ap50(zone_preds_for_ap[z], zone_gt[z])

        zone_metrics[z] = {
            "gt": zone_gt[z],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "detection_rate": round(det_rate, 4),
            "precision": round(prec, 4),
            "false_alarms_per_min": round(false_alarms_per_min, 4),
            "time_to_first_detection_sec": ttfd_sec,
            "ap50": round(ap50, 4) if ap50 is not None else None
        }

    # Загальний mAP@0.5 по зонах 0-200m та 200-400m (де є GT)
    valid_aps = [zone_metrics[z]["ap50"] for z in ["0-200m", "200-400m"] if zone_metrics[z]["ap50"] is not None]
    map50_bands = round(float(np.mean(valid_aps)), 4) if valid_aps else None

    return {
        "split": split_name,
        "frames_evaluated": len(per_frame_rows),
        "assumed_fps": ASSUMED_FPS,
        "by_video_group": sub_counts,
        "auto_boxes_total": total_auto,
        "clean_boxes_total": total_clean,
        "qa_diff": {"added": total_added, "removed": total_removed, "fixed": total_fixed},
        "map50_0_200_and_200_400m": map50_bands,
        "by_distance_zone": zone_metrics,
        "per_frame": per_frame_rows
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    train_res = evaluate_split("train", only_labeled_frames=False)
    eval_res = evaluate_split("eval", only_labeled_frames=True)

    report = {
        "assumptions": {
            "vehicle_length_m": VEHICLE_LENGTH_M,
            "hfov_deg": HFOV_DEG,
            "assumed_fps": ASSUMED_FPS,
            "zones_m": ["0-200m", "200-400m"],
            "eval_note": "All labeled frames from eval_1 are included; only 10 frames from eval_2 are manually labeled due to dataset volume"
        },
        "train": train_res,
        "eval": eval_res
    }

    json_path = os.path.join(OUT_DIR, "evaluation_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    csv_path = os.path.join(OUT_DIR, "evaluation_summary.csv")
    all_rows = train_res["per_frame"] + eval_res["per_frame"]
    if all_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    print("=== EVAL ===")
    print(f"Кадрів: {eval_res['frames_evaluated']} | Розбивка: {eval_res['by_video_group']}")
    print(f"mAP@0.5 (0-200m & 200-400m): {eval_res['map50_0_200_and_200_400m']}")
    for z in ["0-200m", "200-400m"]:
        print(f"  Зона {z}: {eval_res['by_distance_zone'][z]}")

    print("\n=== TRAIN ===")
    print(f"Кадрів: {train_res['frames_evaluated']} | mAP@0.5 (0-200m & 200-400m): {train_res['map50_0_200_and_200_400m']}")
    for z in ["0-200m", "200-400m"]:
        print(f"  Зона {z}: {train_res['by_distance_zone'][z]}")

    print(f"\nЗбережено: {json_path} та {csv_path}")


if __name__ == "__main__":
    main()
