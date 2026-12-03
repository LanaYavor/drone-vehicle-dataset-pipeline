import os
import json
import base64
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

FRAMES_DIR = "data/frames"
AUTO_LABELS_DIR = "data/auto_labels"
CLEAN_LABELS_DIR = "data/clean_labels"

HTML_PAGE = """<!DOCTYPE html>
<html lang="uk">
<head>
<meta charset="UTF-8">
<title>QA Box Editor (vehicle)</title>
<style>
  body { font-family: Arial, sans-serif; background: #181a1f; color: #f0f0f0; margin: 0; padding: 16px; }
  .top { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 12px; }
  select, button { padding: 7px 12px; border-radius: 6px; border: 1px solid #444; background: #262930; color: #fff; cursor: pointer; }
  button.primary { background: #1f8f4e; border-color: #27ae60; font-weight: bold; }
  button.danger { background: #9b2c2c; border-color: #c53030; }
  .stats { margin-left: auto; background: #22252c; padding: 7px 12px; border-radius: 6px; font-size: 14px; }
  .wrap { display: flex; gap: 16px; align-items: flex-start; }
  canvas { border: 1px solid #555; background: #000; max-width: 72vw; max-height: 78vh; cursor: crosshair; }
  .panel { width: 280px; background: #22252c; padding: 12px; border-radius: 8px; }
  .box-item { display: flex; justify-content: space-between; align-items: center; padding: 5px 8px; margin: 4px 0; background: #2d313a; border-radius: 4px; font-size: 13px; }
  .hint { font-size: 12px; color: #b8c0cc; line-height: 1.45; margin-top: 10px; }
</style>
</head>
<body>
<div class="top">
  <label>Спліт:
    <select id="splitSelect" onchange="loadImages()">
      <option value="train">train</option>
      <option value="eval">eval</option>
    </select>
  </label>
  <label>Кадр:
    <select id="imgSelect" onchange="selectImage()"></select>
  </label>
  <button onclick="prevImg()">← Попередній</button>
  <button onclick="nextImg()">Наступний →</button>
  <button class="primary" onclick="saveLabels()">Зберегти в clean_labels</button>
  <div class="stats" id="statsBar">Боксів: 0</div>
</div>

<div class="wrap">
  <canvas id="canvas"></canvas>
  <div class="panel">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <strong>Бокси на кадрі (class 0: vehicle)</strong>
      <button class="danger" onclick="clearBoxes()">Очистити</button>
    </div>
    <div id="boxesList" style="margin-top:8px; max-height: 45vh; overflow-y: auto;"></div>
    <div class="hint">
      • <strong>Малювати бокс:</strong> затисни ліву кнопку миші та протягни рамку навколо авто.<br>
      • <strong>Видалити бокс:</strong> натисни <em>Видалити</em> біля боксу у списку або клікни правою кнопкою миші по боксу.<br>
      • <strong>Збереження:</strong> натисни <em>Зберегти в clean_labels</em> — запише YOLO <code>.txt</code> файл.
    </div>
  </div>
</div>

<script>
let images = [];
let boxes = []; // [{xc, yc, w, h}] normalized
let imgObj = new Image();
let drawing = false;
let startX = 0, startY = 0, curX = 0, curY = 0;

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

async function loadImages() {
  const split = document.getElementById("splitSelect").value;
  const res = await fetch(`/api/images?split=${split}`);
  images = await res.json();
  const sel = document.getElementById("imgSelect");
  sel.innerHTML = "";
  images.forEach((name, idx) => {
    const opt = document.createElement("option");
    opt.value = idx;
    opt.textContent = `${idx + 1}/${images.length}: ${name}`;
    sel.appendChild(opt);
  });
  if (images.length > 0) {
    sel.value = 0;
    await selectImage();
  }
}

async function selectImage() {
  const split = document.getElementById("splitSelect").value;
  const idx = parseInt(document.getElementById("imgSelect").value || "0", 10);
  const fname = images[idx];
  if (!fname) return;

  const res = await fetch(`/api/frame_data?split=${split}&filename=${encodeURIComponent(fname)}`);
  const data = await res.json();
  boxes = data.boxes || [];

  imgObj = new Image();
  imgObj.onload = () => {
    const maxW = window.innerWidth * 0.72;
    const maxH = window.innerHeight * 0.78;
    const scale = Math.min(maxW / imgObj.width, maxH / imgObj.height, 1);
    canvas.width = Math.round(imgObj.width * scale);
    canvas.height = Math.round(imgObj.height * scale);
    redraw();
  };
  imgObj.src = "data:image/jpeg;base64," + data.image_b64;
}

function redraw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(imgObj, 0, 0, canvas.width, canvas.height);

  boxes.forEach((b, i) => {
    const x1 = (b.xc - b.w / 2) * canvas.width;
    const y1 = (b.yc - b.h / 2) * canvas.height;
    const w = b.w * canvas.width;
    const h = b.h * canvas.height;

    ctx.strokeStyle = "#00ff55";
    ctx.lineWidth = 2;
    ctx.strokeRect(x1, y1, w, h);

    ctx.fillStyle = "#00ff55";
    ctx.font = "12px Arial";
    ctx.fillText(`#${i + 1} vehicle`, x1 + 2, Math.max(12, y1 - 4));
  });

  if (drawing) {
    const x = Math.min(startX, curX);
    const y = Math.min(startY, curY);
    const w = Math.abs(curX - startX);
    const h = Math.abs(curY - startY);
    ctx.strokeStyle = "#ffcc00";
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);
  }

  renderList();
  document.getElementById("statsBar").textContent = `Боксів на кадрі: ${boxes.length}`;
}

function renderList() {
  const list = document.getElementById("boxesList");
  list.innerHTML = "";
  boxes.forEach((b, i) => {
    const div = document.createElement("div");
    div.className = "box-item";
    div.innerHTML = `<span>#${i + 1} (w:${(b.w*100).toFixed(1)}%, h:${(b.h*100).toFixed(1)}%)</span>
                     <button class="danger" onclick="removeBox(${i})">Видалити</button>`;
    list.appendChild(div);
  });
}

function removeBox(i) {
  boxes.splice(i, 1);
  redraw();
}

function clearBoxes() {
  boxes = [];
  redraw();
}

canvas.addEventListener("mousedown", (e) => {
  const rect = canvas.getBoundingClientRect();
  if (e.button === 2) {
    const mx = (e.clientX - rect.left) / canvas.width;
    const my = (e.clientY - rect.top) / canvas.height;
    const idx = boxes.findIndex(b =>
      mx >= b.xc - b.w/2 && mx <= b.xc + b.w/2 &&
      my >= b.yc - b.h/2 && my <= b.yc + b.h/2
    );
    if (idx !== -1) {
      boxes.splice(idx, 1);
      redraw();
    }
    return;
  }
  drawing = true;
  startX = e.clientX - rect.left;
  startY = e.clientY - rect.top;
  curX = startX;
  curY = startY;
});

canvas.addEventListener("mousemove", (e) => {
  if (!drawing) return;
  const rect = canvas.getBoundingClientRect();
  curX = e.clientX - rect.left;
  curY = e.clientY - rect.top;
  redraw();
});

canvas.addEventListener("mouseup", (e) => {
  if (!drawing) return;
  drawing = false;
  const rect = canvas.getBoundingClientRect();
  curX = e.clientX - rect.left;
  curY = e.clientY - rect.top;

  const x1 = Math.max(0, Math.min(startX, curX));
  const y1 = Math.max(0, Math.min(startY, curY));
  const x2 = Math.min(canvas.width, Math.max(startX, curX));
  const y2 = Math.min(canvas.height, Math.max(startY, curY));

  if ((x2 - x1) > 4 && (y2 - y1) > 4) {
    const xc = ((x1 + x2) / 2) / canvas.width;
    const yc = ((y1 + y2) / 2) / canvas.height;
    const w = (x2 - x1) / canvas.width;
    const h = (y2 - y1) / canvas.height;
    boxes.push({ xc, yc, w, h });
  }
  redraw();
});

canvas.addEventListener("contextmenu", (e) => e.preventDefault());

async function saveLabels() {
  const split = document.getElementById("splitSelect").value;
  const idx = parseInt(document.getElementById("imgSelect").value || "0", 10);
  const fname = images[idx];
  const res = await fetch("/api/save_labels", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ split, filename: fname, boxes })
  });
  const out = await res.json();
  if (out.ok) {
    alert(`Збережено у ${out.saved_path} (боксів: ${boxes.length})`);
  }
}

function prevImg() {
  const sel = document.getElementById("imgSelect");
  if (parseInt(sel.value, 10) > 0) {
    sel.value = parseInt(sel.value, 10) - 1;
    selectImage();
  }
}

function nextImg() {
  const sel = document.getElementById("imgSelect");
  if (parseInt(sel.value, 10) < images.length - 1) {
    sel.value = parseInt(sel.value, 10) + 1;
    selectImage();
  }
}

loadImages();
</script>
</body>
</html>
"""


def parse_yolo_file(path):
    boxes = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    _, xc, yc, w, h = map(float, parts[:5])
                    boxes.append({"xc": xc, "yc": yc, "w": w, "h": h})
    return boxes


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)

        if parsed.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
            return

        if parsed.path == "/api/images":
            split = qs.get("split", ["train"])[0]
            folder = os.path.join(FRAMES_DIR, split)
            files = sorted([
                f for f in os.listdir(folder)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]) if os.path.exists(folder) else []
            self.send_json(files)
            return

        if parsed.path == "/api/frame_data":
            split = qs.get("split", ["train"])[0]
            fname = os.path.basename(qs.get("filename", [""])[0])
            img_path = os.path.join(FRAMES_DIR, split, fname)
            stem = os.path.splitext(fname)[0] + ".txt"

            clean_path = os.path.join(CLEAN_LABELS_DIR, split, stem)
            auto_path = os.path.join(AUTO_LABELS_DIR, split, stem)
            lbl_path = clean_path if os.path.exists(clean_path) else auto_path

            with open(img_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")

            self.send_json({"image_b64": b64, "boxes": parse_yolo_file(lbl_path)})
            return

        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/save_labels":
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            split = payload.get("split", "train")
            fname = os.path.basename(payload.get("filename", ""))
            boxes = payload.get("boxes", [])

            out_dir = os.path.join(CLEAN_LABELS_DIR, split)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, os.path.splitext(fname)[0] + ".txt")

            lines = [
                f"0 {b['xc']:.6f} {b['yc']:.6f} {b['w']:.6f} {b['h']:.6f}"
                for b in boxes
            ]
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))

            self.send_json({"ok": True, "saved_path": out_path})
            return

        self.send_response(404)
        self.end_headers()

    def send_json(self, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format, *args):
        return


def main():
    os.makedirs(os.path.join(CLEAN_LABELS_DIR, "train"), exist_ok=True)
    os.makedirs(os.path.join(CLEAN_LABELS_DIR, "eval"), exist_ok=True)
    port = 8090
    print(f"Редактор запущено! Відкрий у браузері: http://127.0.0.1:{port}")
    print("Для зупинки натисни Ctrl + C у терміналі.")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
