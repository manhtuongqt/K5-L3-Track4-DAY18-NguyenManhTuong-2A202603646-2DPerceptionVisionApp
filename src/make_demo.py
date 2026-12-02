"""Hậu kỳ video demo: cắt đoạn thừa, làm mờ mặt người khác, nén H.264 (< 50 MB) và cắt GIF ngắn.

    python src/make_demo.py --input outputs/raw.mp4 --start 1.6 --end 38.4 \\
        --out docs/demo/demo.mp4 --gif docs/demo/demo.gif --gif-start 10 --gif-dur 6 [--blur-bottom]

Riêng tư (RULES: không đưa mặt người lạ lên repo):
- Mỗi frame chạy MediaPipe Face Detector (full range) trên cả khung và trên nửa dưới phóng to 2 lần
  (bắt mặt nhỏ ở xa). Mặt LỚN NHẤT là người chơi và được giữ nguyên; mọi mặt khác bị làm mờ mạnh,
  và vị trí đó được tiếp tục làm mờ 1.5 s để detector bỏ sót vài frame cũng không lộ.
- --blur-bottom: làm mờ thêm dải từ 68% chiều cao xuống đáy, trừ đúng cột dưới mặt người chơi. Dùng khi
  phía sau có người ngồi mà detector có thể bỏ sót (mặt bị che, quá nhỏ).
- --no-blur: tắt làm mờ, chỉ cắt + nén. Dùng khi đã kiểm tra bằng mắt là khung hình không có người lạ;
  detector có thể nhận nhầm bàn tay / mặt bị tay che của chính người chơi thành "mặt khác".
Cần ffmpeg trong PATH.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parents[1]


def blur_box(img, x0, y0, x1, y1, k=0.35):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    roi = img[y0:y1, x0:x1]
    small = cv2.resize(roi, (max(1, int((x1 - x0) * 0.08)), max(1, int((y1 - y0) * 0.08))))
    img[y0:y1, x0:x1] = cv2.GaussianBlur(cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST),
                                         (0, 0), max(1, (x1 - x0) * k * 0.1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--out", default="docs/demo/demo.mp4")
    ap.add_argument("--gif")
    ap.add_argument("--gif-start", type=float, default=0.0, help="giây, tính trên video đã cắt")
    ap.add_argument("--gif-dur", type=float, default=6.0)
    ap.add_argument("--blur-bottom", action="store_true")
    ap.add_argument("--no-blur", action="store_true")
    args = ap.parse_args()

    det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(ROOT / "models" / "face_detector_full_range.tflite")),
        min_detection_confidence=0.3))
    cap = cv2.VideoCapture(args.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    tmp = Path(tempfile.mkdtemp()) / "edited.mp4"
    writer, n, blurred, user = None, 0, 0, None
    memory = []  # [x, y, w, h, frame_cuối_thấy]: mặt lạ được làm mờ tiếp 1.5 s
    while True:
        ok, f = cap.read()
        if not ok or (args.end is not None and cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 > args.end):
            break
        h, w = f.shape[:2]
        if args.no_blur:
            if writer is None:
                writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(f)
            n += 1
            continue
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        boxes = [(b.bounding_box.origin_x, b.bounding_box.origin_y, b.bounding_box.width, b.bounding_box.height)
                 for b in det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).detections]
        y_half = h // 2  # lượt 2: nửa dưới phóng to 2 lần cho mặt nhỏ
        big = cv2.resize(rgb[y_half:], (w * 2, (h - y_half) * 2))
        for b in det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=big)).detections:
            bb = b.bounding_box
            boxes.append((bb.origin_x / 2, y_half + bb.origin_y / 2, bb.width / 2, bb.height / 2))
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        if boxes:
            user = boxes[0]
        ux, uy, uw, uh = user if user else (0, 0, 0, 0)
        for x, y, bw, bh in boxes[1:]:  # mọi mặt trừ người chơi (bỏ trùng với mặt người chơi)
            if abs(x + bw / 2 - (ux + uw / 2)) < uw * 0.4 and abs(y + bh / 2 - (uy + uh / 2)) < uh * 0.4:
                continue
            memory.append([x, y, bw, bh, n])
        memory = [m for m in memory if n - m[4] <= int(1.5 * fps)][-60:]

        def hits_user(x, y, bw, bh):  # vùng nhớ chồng lên mặt người chơi (nới 25%) thì không làm mờ
            return (x < ux + 1.25 * uw and x + bw > ux - 0.25 * uw and
                    y < uy + 1.25 * uh and y + bh > uy - 0.25 * uh)
        for x, y, bw, bh, _ in memory:
            if not hits_user(x - 0.4 * bw, y - 0.6 * bh, 1.8 * bw, 2.1 * bh):
                blur_box(f, x - 0.4 * bw, y - 0.6 * bh, x + 1.4 * bw, y + 1.5 * bh)
                blurred += 1
        if args.blur_bottom and user is not None:
            band = int(h * 0.68)
            blur_box(f, 0, band, ux - 0.1 * uw, h)
            blur_box(f, ux + 1.1 * uw, band, w, h)
        if writer is None:
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(f)
        n += 1
    writer.release()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-preset", "medium", "-crf", "26",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
    print(f"{out}: {n} frame ({n / fps:.1f} s), {out.stat().st_size / 2**20:.1f} MB, làm mờ {blurred} lượt vùng mặt khác")
    if args.gif:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(args.gif_start), "-t", str(args.gif_dur), "-i", str(out),
                        "-vf", "fps=10,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse",
                        args.gif], check=True)
        print(f"{args.gif}: {Path(args.gif).stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
