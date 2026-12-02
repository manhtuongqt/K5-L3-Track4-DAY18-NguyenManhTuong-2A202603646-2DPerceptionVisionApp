"""Biến các buổi quay webcam tự làm thành landmark có nhãn, theo docs/webcam-protocol.md.

    python src/prepare_webcam.py            # đọc data/webcam/<s>.mp4, <s>_frames.csv, <s>_segments.csv

Ghi (được commit, không chứa ảnh gốc):
  webcam/frames_<s>.csv.gz   landmark của MỌI frame, đúng cách app nhận tay (dùng để đo mức app)
  webcam/times_<s>.csv, webcam/segments_<s>.csv  thời điểm từng frame và các đoạn có nhãn (chép từ data/webcam)
  webcam/hands.csv           tay có nhãn: lấy mẫu 5 khung/giây, bỏ 0.5 s đầu mỗi đoạn
  webcam/review/<s>_<lớp>.jpg  bảng rà nhãn: crop từng tay, ngoài bàn tay bị làm mờ, có số thứ tự
  webcam/summary.txt         số lượng theo buổi, lớp và số tay bị bỏ
Nhãn bị loại khi rà ghi trong webcam/rejects.csv (session, frame, key, lý do); hands.csv giữ cột rejected.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import detect_hands  # noqa: E402  (dùng đúng hàm nhận tay của app)
from evaluate import hand_crop  # noqa: E402
from features import GESTURES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "data" / "webcam", ROOT / "webcam"
SPLITS = {"s1": "train", "s2": "val", "s3": "test"}  # chốt trong docs/webcam-protocol.md
TRIM, FPS_SAMPLE = 0.5, 5
RAW = [f"r{i}" for i in range(63)]


def segment_of(t: float, segs: pd.DataFrame):
    hit = segs[(segs.start <= t) & (t < segs.end)]
    return None if hit.empty else hit.index[0]


def main() -> None:
    (OUT / "review").mkdir(parents=True, exist_ok=True)
    rejects_path = OUT / "rejects.csv"
    rejects = pd.read_csv(rejects_path) if rejects_path.exists() else pd.DataFrame(
        columns=["session", "frame", "key", "reason"])
    reject_keys = {(r.session, int(r.frame), r.key) for r in rejects.itertuples()}
    rows, summary = [], []
    for session, split in SPLITS.items():
        video = SRC / f"{session}.mp4"
        if not video.exists():
            print(f"bỏ qua {session}: chưa có {video}")
            continue
        times = pd.read_csv(SRC / f"{session}_frames.csv").t.to_numpy()
        segs = pd.read_csv(SRC / f"{session}_segments.csv")
        landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(ROOT / "models" / "hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5))
        cap = cv2.VideoCapture(str(video))
        frame_rows, crops, last_bin, last_ms = [], {}, {}, -1
        dropped = {"hai_tay_trong_doan_mot_tay": 0, "khong_thay_tay": 0}
        for i, t in enumerate(times):
            ok, frame = cap.read()
            if not ok:
                break
            last_ms = max(last_ms + 1, int(t * 1000))
            hands = detect_hands(landmarker, frame, last_ms)
            for pts, key, name in hands:
                frame_rows.append([i, round(float(t), 4), key, name, *np.round(pts.reshape(-1), 5)])
            seg = segment_of(t, segs)
            if seg is None or t < segs.start[seg] + TRIM:
                continue
            b = int(t * FPS_SAMPLE)  # lấy mẫu 5 khung/giây: frame đầu tiên của mỗi ô 0.2 s
            if last_bin.get(seg) == b:
                continue
            last_bin[seg] = b
            label, kind = segs.label[seg], segs.hands[seg]
            if not hands:
                dropped["khong_thay_tay"] += 1
                continue
            if kind != "both" and len(hands) != 1:
                dropped["hai_tay_trong_doan_mot_tay"] += 1
                continue
            for pts, key, name in hands:
                rejected = (session, i, key) in reject_keys
                rows.append([session, split, i, round(float(t), 4), int(seg), label, kind, key, name, rejected,
                             *pts.reshape(-1)])
                crops.setdefault(label, []).append((i, key, rejected, hand_crop(frame, pts)))
        cap.release()
        pd.DataFrame(frame_rows, columns=["frame", "t", "key", "handedness", *RAW]).to_csv(
            OUT / f"frames_{session}.csv.gz", index=False)
        pd.DataFrame({"frame": range(len(times)), "t": times}).to_csv(OUT / f"times_{session}.csv", index=False)
        segs.to_csv(OUT / f"segments_{session}.csv", index=False)
        for label, items in crops.items():  # bảng rà: 10 cột, ô 112 px, ghi frame và tay
            cells = []
            for i, key, rejected, crop in items:
                c = cv2.resize(crop, (112, 112))
                cv2.putText(c, f"{i}{key[0]}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(c, f"{i}{key[0]}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
                if rejected:
                    cv2.rectangle(c, (0, 0), (111, 111), (0, 0, 255), 3)
                cells.append(c)
            while len(cells) % 10:
                cells.append(np.zeros((112, 112, 3), np.uint8))
            sheet = np.vstack([np.hstack(cells[r:r + 10]) for r in range(0, len(cells), 10)])
            cv2.imwrite(str(OUT / "review" / f"{session}_{label}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        n_frames = len(times)
        summary.append(f"{session} ({split}): {n_frames} frame, {times[-1]:.1f} s ({n_frames / times[-1]:.1f} FPS); "
                       f"bỏ khi lấy mẫu: {dropped}")
    cols = ["session", "split", "frame", "t", "segment", "label", "hands", "key", "handedness", "rejected", *RAW]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(OUT / "hands.csv", index=False)
    kept = df[~df.rejected]
    lines = ["Dữ liệu webcam tự làm: 1 người (tác giả), 3 buổi = 3 nguồn; nhãn theo lời nhắc, đã rà từng crop", ""]
    lines += summary + ["", f"Tay có nhãn: {len(df)} · bị loại khi rà: {int(df.rejected.sum())} · giữ: {len(kept)}", ""]
    tab = kept.groupby(["session", "label"]).size().unstack(fill_value=0).reindex(columns=GESTURES, fill_value=0)
    lines.append(tab.to_string())
    if len(rejects):
        lines += ["", "Lý do loại:", rejects.groupby("reason").size().to_string()]
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
