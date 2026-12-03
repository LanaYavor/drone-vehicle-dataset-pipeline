import cv2
import os
import csv

VIDEO_DIR = "data/raw_videos"
OUTPUT_CSV = "data/video_metadata.csv"

videos = sorted([f for f in os.listdir(VIDEO_DIR) if f.endswith((".mp4", ".mov", ".avi"))])

rows = []
print(f"{'Filename':<28} | {'Resolution':<12} | {'FPS':<8} | {'Frames':<8} | {'Duration (s)':<12}")
print("-" * 80)

for v in videos:
    path = os.path.join(VIDEO_DIR, v)
    cap = cv2.VideoCapture(path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = round(total_frames / fps, 2) if fps > 0 else 0
    cap.release()

    print(f"{v:<28} | {width}x{height:<6} | {fps:<8.2f} | {total_frames:<8} | {duration:<12}")
    rows.append({
        "filename": v,
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "duration_sec": duration
    })

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["filename", "width", "height", "fps", "total_frames", "duration_sec"])
    writer.writeheader()
    writer.writerows(rows)

print(f"\nГотово! Метадані збережено у {OUTPUT_CSV}")
