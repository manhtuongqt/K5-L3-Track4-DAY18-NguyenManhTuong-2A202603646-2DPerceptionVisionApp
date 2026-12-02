"""Quay một buổi dữ liệu webcam TỰ LÀM, nhãn sinh theo lời nhắc trên màn hình.

    python src/record_session.py --session s1        # s1, s2, s3: mỗi buổi khác chỗ / ánh sáng / khoảng cách

Màn hình nhắc lần lượt từng cử chỉ: tay phải 4 s, tay trái 4 s, hai tay 4 s; giữa hai bước có 1.5 s chuyển tư thế
(không gán nhãn). Thứ tự lớp được xáo theo tên buổi để nhãn không trùng với vị trí trong video.
Đầu ra (data/ nằm trong .gitignore vì video có mặt người quay):
  data/webcam/<session>.mp4            khung hình gốc, chưa lật, không vẽ gì
  data/webcam/<session>_frames.csv     thời điểm của từng frame (nhãn ghép theo thời gian, không theo số frame)
  data/webcam/<session>_segments.csv   các đoạn có nhãn: start, end, label, hands
Phím: q huỷ buổi quay (không ghi file nhãn).
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
HOLD, GAP, INTRO = 4.0, 1.5, 4.0
PROMPTS = {
    "fist": "NAM TAY (fist)",
    "palm": "XOE BAN TAY (palm)",
    "one": "GIO 1 NGON TRO (one)",
    "peace": "CHU V - 2 NGON (peace)",
    "like": "NGON CAI - LIKE (like)",
    "no_gesture": "THA LONG TAY, cu dong tu nhien",
}
HANDS = {"right": "TAY PHAI", "left": "TAY TRAI", "both": "CA HAI TAY"}
TIPS = {"right": "tay trai ha xuong khoi khung hinh", "left": "tay phai ha xuong khoi khung hinh",
        "both": "hai tay cung lam"}


def schedule(session: str):
    order = list(PROMPTS)
    random.Random(sum(session.encode())).shuffle(order)
    steps, t = [], INTRO
    for label in order:
        for hands in ("right", "left", "both"):
            steps.append((t, t + GAP, None, label, hands))          # chuyển tư thế: không gán nhãn
            steps.append((t + GAP, t + GAP + HOLD, label, label, hands))
            t += GAP + HOLD
    return steps, t


def text(img, s, org, scale, color, thick=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, help="tên buổi, ví dụ s1")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    out_dir = ROOT / "data" / "webcam"
    out_dir.mkdir(parents=True, exist_ok=True)
    seg_path = out_dir / f"{args.session}_segments.csv"
    if seg_path.exists():
        sys.exit(f"{seg_path} đã có. Đổi tên buổi hoặc tự xoá file cũ nếu muốn quay lại.")
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        sys.exit("Không mở được webcam")
    steps, total = schedule(args.session)
    print(f"Buổi {args.session}: {len(steps) // 2} bước, khoảng {total:.0f} s. Đứng sao cho thấy rõ cả hai tay.")

    writer, times, t0 = None, [], time.time()
    aborted = False
    while True:
        ok, frame = cap.read()
        if not ok:
            aborted = True
            break
        t = time.time() - t0
        if t >= total:
            break
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(out_dir / f"{args.session}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        writer.write(frame)
        times.append(t)

        view = cv2.flip(frame, 1)  # chỉ lật để hiển thị như gương; file ghi là ảnh gốc
        h, w = view.shape[:2]
        if t < INTRO:
            text(view, f"CHUAN BI... {INTRO - t:3.1f}", (20, 50), 1.1, (255, 255, 255), 3)
            first = steps[0]
            text(view, f"Dau tien: {PROMPTS[first[3]]} - {HANDS[first[4]]}", (20, 95), 0.7, (0, 230, 255))
        else:
            cur = next(s for s in steps if s[0] <= t < s[1])
            idx = steps.index(cur) // 2 + 1
            if cur[2] is None:
                text(view, f"TIEP THEO ({idx}/{len(steps) // 2}):", (20, 45), 0.8, (0, 230, 255))
                text(view, PROMPTS[cur[3]], (20, 90), 1.0, (0, 230, 255), 3)
                text(view, f"{HANDS[cur[4]]} - {TIPS[cur[4]]}", (20, 130), 0.7, (0, 230, 255))
            else:
                cv2.circle(view, (w - 30, 30), 10, (0, 0, 255), -1)
                text(view, f"GIU ({idx}/{len(steps) // 2}):", (20, 45), 0.8, (80, 255, 80))
                text(view, PROMPTS[cur[3]], (20, 90), 1.0, (80, 255, 80), 3)
                text(view, f"{HANDS[cur[4]]} - di chuyen nhe: gan/xa, nghieng, xoay", (20, 130), 0.65, (80, 255, 80))
            frac = (t - cur[0]) / (cur[1] - cur[0])
            cv2.rectangle(view, (20, h - 30), (20 + int((w - 40) * frac), h - 15),
                          (80, 255, 80) if cur[2] else (0, 230, 255), -1)
        text(view, f"{args.session}  {t:5.1f}/{total:.0f}s  (q: huy)", (20, h - 45), 0.55, (255, 255, 255), 1)
        cv2.imshow("Quay du lieu webcam", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            aborted = True
            break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    if aborted:
        sys.exit("Đã huỷ: không ghi file nhãn. Chạy lại cùng lệnh để quay lại.")
    with open(out_dir / f"{args.session}_frames.csv", "w", newline="") as f:
        csv.writer(f).writerows([("frame", "t")] + [(i, f"{t:.4f}") for i, t in enumerate(times)])
    with open(seg_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(("start", "end", "label", "hands"))
        for s in steps:
            if s[2] is not None:
                wr.writerow((f"{s[0]:.2f}", f"{s[1]:.2f}", s[2], s[4]))
    print(f"Xong: {len(times)} frame trong {times[-1]:.1f} s ({len(times) / times[-1]:.1f} FPS) -> {out_dir}")


if __name__ == "__main__":
    main()
