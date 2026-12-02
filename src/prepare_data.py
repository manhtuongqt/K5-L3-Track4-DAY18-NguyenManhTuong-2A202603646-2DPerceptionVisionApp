"""Trích landmark bàn tay và chia train/val/test THEO NGƯỜI.

    python src/prepare_data.py

1. Đọc nhãn HaGRID (box + nhãn từng bàn tay + user_id) của các lớp đã tải.
2. Chạy MediaPipe HandLandmarker trên từng ảnh, ghép tay phát hiện được với box nhãn theo IoU.
   Nhãn của tay = nhãn của box HaGRID (gán tay bởi tác giả HaGRID); tay không ghép được thì bỏ và đếm lại.
3. Chia người (user_id) vào train/val/test 70/15/15 bằng seed cố định: một người chỉ nằm trong một split.

Ghi:
  data/processed/hands.csv   mỗi dòng một bàn tay: split, nhãn, handedness, 63 toạ độ thô
  docs/split.csv             image_id, user_id, split (để Coach kiểm không rò rỉ)
  docs/data-summary.txt      số ảnh, số người, số tay theo lớp/split, tỉ lệ MediaPipe bỏ sót
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import GESTURES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SEED = 18
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
IOU_MIN = 0.3
_landmarker = None


def _get_landmarker():
    global _landmarker
    if _landmarker is None:
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        opts = vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(ROOT / "models" / "hand_landmarker.task")),
            running_mode=vision.RunningMode.IMAGE, num_hands=2,
            min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3)
        _landmarker = vision.HandLandmarker.create_from_options(opts)
    return _landmarker


def iou(a, b) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-9)


def detect(job):
    """job = (image_id, folder, bboxes, labels) → danh sách tay đã ghép, số box không ghép được."""
    import cv2
    import mediapipe as mp
    image_id, folder, bboxes, labels = job
    img = cv2.imread(str(RAW_DIR / "images" / folder / f"{image_id}.jpg"))
    if img is None:
        return [], len(bboxes), labels
    res = _get_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                            data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    dets = []
    for lms, hd in zip(res.hand_landmarks, res.handedness):
        pts = np.array([[p.x, p.y, p.z] for p in lms], np.float32)
        box = (pts[:, 0].min(), pts[:, 1].min(), np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
        dets.append((pts, hd[0].category_name, hd[0].score, box))
    pairs = sorted(((iou(d[3], g), di, gi) for di, d in enumerate(dets) for gi, g in enumerate(bboxes)),
                   reverse=True)
    used_d, used_g, out = set(), set(), []
    for v, di, gi in pairs:
        if v < IOU_MIN or di in used_d or gi in used_g:
            continue
        used_d.add(di)
        used_g.add(gi)
        pts, hand, score, _ = dets[di]
        out.append({"image_id": image_id, "folder": folder, "label": labels[gi], "handedness": hand,
                    "hand_score": round(float(score), 4), "iou": round(float(v), 4),
                    **{f"r{k}": round(float(x), 5) for k, x in enumerate(pts.reshape(-1))}})
    missed = [labels[g] for g in range(len(bboxes)) if g not in used_g]
    return out, len(missed), missed


def split_users(users: pd.Series) -> dict:
    """users: số ảnh theo user_id. Xáo người với seed cố định rồi cắt theo tỉ lệ số ảnh."""
    order = np.random.default_rng(SEED).permutation(sorted(users.index))
    counts = users.loc[order].to_numpy()
    cum = np.cumsum(counts) / counts.sum()
    assign = {}
    for u, c in zip(order, cum):
        assign[u] = "train" if c <= SPLIT["train"] else ("val" if c <= SPLIT["train"] + SPLIT["val"] else "test")
    return assign


def main() -> None:
    ann = pd.read_parquet(RAW_DIR / "annotations_df.parquet")
    classes = sorted(p.name for p in (RAW_DIR / "images").iterdir() if p.is_dir())
    gestures = [g for g in GESTURES if g != "no_gesture"]
    assert set(classes) == set(gestures), f"cần đủ thư mục ảnh {gestures}, đang có {classes}"
    ann["main"] = ann.labels.apply(lambda l: next((x for x in l if x != "no_gesture"), "no_gesture"))
    ann = ann[ann.main.isin(classes)].copy()
    ann.index.name = "image_id"
    ann = ann.reset_index()
    have = {p.stem for c in classes for p in (RAW_DIR / "images" / c).glob("*.jpg")}
    ann = ann[ann.image_id.isin(have)].reset_index(drop=True)  # chỉ ảnh đã tải (download_data.py --max-per-class)
    assign = split_users(ann.groupby("user_id").size())
    ann["split"] = ann.user_id.map(assign)

    jobs = [(r.image_id, r.main, [list(b) for b in r.bboxes], list(r.labels)) for r in ann.itertuples()]
    rows, missed = [], []
    workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(workers) as ex:
        for k, (out, _, miss) in enumerate(ex.map(detect, jobs, chunksize=32)):
            rows.extend(out)
            missed.extend(miss)
            if k % 1000 == 0:
                print(f"{k}/{len(jobs)} ảnh", flush=True)

    hands = pd.DataFrame(rows)
    meta = ann.set_index("image_id")[["user_id", "split"]]
    hands = hands.join(meta, on="image_id")
    cols = ["image_id", "folder", "user_id", "split", "label", "handedness", "hand_score", "iou"]
    hands = hands[cols + [f"r{k}" for k in range(63)]]
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    hands.to_csv(ROOT / "data" / "processed" / "hands.csv", index=False)
    (ROOT / "docs").mkdir(exist_ok=True)
    ann[["image_id", "user_id", "split"]].sort_values(["split", "user_id"]).to_csv(ROOT / "docs" / "split.csv",
                                                                                     index=False)

    gt = pd.Series([x for l in ann.labels for x in l]).value_counts()
    ms = pd.Series(missed, dtype=object).value_counts()
    lines = [
        "Nguồn: HaGRID Sample 30k 384p (cj-mills/hagrid-sample-30k-384p @ 40b00da), CC BY-SA 4.0",
        f"Lớp dùng: {classes} + no_gesture (tay thứ hai không ra cử chỉ)",
        f"Ảnh: {len(ann)} · người: {ann.user_id.nunique()} · box tay gán nhãn: {int(gt.sum())}",
        f"MediaPipe ghép được: {len(hands)} tay ({len(hands) / gt.sum():.1%}); bỏ sót {len(missed)} box",
        "", "Bỏ sót theo nhãn (box không có tay MediaPipe nào ghép được với IoU >= 0.3):",
    ]
    lines += [f"  {g:11s} {int(ms.get(g, 0)):5d}/{int(gt.get(g, 0)):5d} ({ms.get(g, 0) / gt.get(g, 1):.1%})"
              for g in GESTURES]
    lines += ["", "Số người và số tay theo split (người không trùng giữa các split):"]
    for s in ["train", "val", "test"]:
        h = hands[hands.split == s]
        lines.append(f"  {s:5s}: {ann[ann.split == s].user_id.nunique():4d} người, "
                     f"{(ann.split == s).sum():5d} ảnh, {len(h):5d} tay · "
                     + ", ".join(f"{g}={int((h.label == g).sum())}" for g in GESTURES))
    inter = [set(ann[ann.split == a].user_id) & set(ann[ann.split == b].user_id)
             for a, b in [("train", "val"), ("train", "test"), ("val", "test")]]
    lines.append(f"Kiểm rò rỉ: số người trùng train∩val, train∩test, val∩test = {[len(i) for i in inter]}")
    (ROOT / "docs" / "data-summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
