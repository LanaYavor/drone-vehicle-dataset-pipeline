import os
import csv
import cv2

METADATA_CSV = "data/video_metadata.csv"
RAW_VIDEOS_DIR = "data/raw_videos"
FRAMES_DIR = "data/frames"
MANIFEST_CSV = "data/frames_manifest.csv"

SAMPLE_FPS = 1.0


def main():
    if not os.path.exists(METADATA_CSV):
        print(f"Помилка: не знайдено {METADATA_CSV}. Спочатку запусти 01_inspect_videos.py")
        return

    os.makedirs(os.path.join(FRAMES_DIR, "train"), exist_ok=True)
    os.makedirs(os.path.join(FRAMES_DIR, "eval"), exist_ok=True)

    manifest_rows = []
    total_saved = 0

    with open(METADATA_CSV, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        videos = list(reader)

    for row in videos:
        filename = row["filename"]
        fps = float(row["fps"]) if row["fps"] else 25.0
        video_path = os.path.join(RAW_VIDEOS_DIR, filename)

        if not os.path.exists(video_path):
            print(f"Пропущено (файл не знайдено): {video_path}")
            continue

        split = "eval" if filename.lower().startswith("eval") else "train"
        video_stem = os.path.splitext(filename)[0]
        step = max(1, round(fps / SAMPLE_FPS))

        cap = cv2.VideoCapture(video_path)
        frame_idx = 0
        saved_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                saved_idx += 1
                timestamp_sec = round(frame_idx / fps, 3) if fps > 0 else 0.0
                out_name = f"{video_stem}_frame_{saved_idx:04d}.jpg"
                out_path = os.path.join(FRAMES_DIR, split, out_name)

                cv2.imwrite(out_path, frame)
                total_saved += 1

                manifest_rows.append({
                    "frame_file": out_name,
                    "split": split,
                    "video_filename": filename,
                    "source_frame_idx": frame_idx,
                    "sample_idx": saved_idx,
                    "timestamp_sec": timestamp_sec,
                    "relative_path": os.path.join(FRAMES_DIR, split, out_name).replace("\\", "/")
                })

            frame_idx += 1

        cap.release()
        print(f"[{split.upper():<5}] {filename:<28} -> збережено {saved_idx} кадрів (крок: кожен {step}-й кадр)")

    with open(MANIFEST_CSV, mode="w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "frame_file",
            "split",
            "video_filename",
            "source_frame_idx",
            "sample_idx",
            "timestamp_sec",
            "relative_path"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"\nГотово! Усього збережено кадрів: {total_saved}")
    print(f"Маніфест збережено у: {MANIFEST_CSV}")


if __name__ == "__main__":
    main()
