"""Đo mô hình đã chốt trên TEST, một lần. Mọi cấu hình đọc từ models/config.json (chọn trên val).

    python src/evaluate.py            # từ chối chạy nếu docs/test-metrics.txt đã có
    python src/evaluate.py --force    # chạy lại để kiểm tái lập (kết quả phải giống hệt)

Ghi:
  docs/test-metrics.txt      chỉ số của MLP và của baseline luật trên cùng tập test
  docs/test-predictions.csv  dự đoán từng tay
  docs/confusion-matrix.png  ma trận nhầm lẫn của MLP
  docs/errors/               ảnh crop bàn tay của các lỗi (không lưu cả khung hình)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import GESTURES, normalize, rule_baseline  # noqa: E402
from train import RAW, apply_threshold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def hand_crop(img: np.ndarray, raw: np.ndarray, pad: float = 0.35) -> np.ndarray:
    h, w = img.shape[:2]
    xs, ys = raw[:, 0] * w, raw[:, 1] * h
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    c, d = int(min(cx + side / 2, w)), int(min(cy + side / 2, h))
    crop = img[b:d, a:c].copy()
    pts = np.stack([xs - a, ys - b], 1).astype(int)
    # riêng tư: chỉ giữ rõ vùng bàn tay (bao lồi landmark nới rộng), làm mờ mạnh phần còn lại (mặt, nền)
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts), 255)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=max(3, int(side * 0.06)))
    blurred = cv2.GaussianBlur(crop, (0, 0), 12)
    crop = np.where(mask[..., None] > 0, crop, blurred)
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                 (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]:
        cv2.line(crop, tuple(pts[i]), tuple(pts[j]), (0, 255, 0), 1, cv2.LINE_AA)
    return cv2.resize(crop, (224, 224))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_txt = DOCS / "test-metrics.txt"
    if out_txt.exists() and not args.force:
        sys.exit("docs/test-metrics.txt đã có: test chỉ đo một lần. Dùng --force chỉ để kiểm tái lập.")

    cfg = json.loads((ROOT / "models" / "config.json").read_text())
    model_path = ROOT / "models" / "gesture_mlp.joblib"
    model = joblib.load(model_path)
    df = pd.read_csv(ROOT / "data" / "processed" / "hands.csv")
    te = df[df.split == "test"].reset_index(drop=True)
    raw = te[RAW].to_numpy(np.float32).reshape(-1, 21, 3)
    X = np.stack([normalize(r, h) for r, h in zip(raw, te.handedness)])
    y = te.label.to_numpy()

    proba = model.predict_proba(X)
    pred = apply_threshold(proba, model.classes_, cfg["confidence_threshold"])
    pred_rule = np.array([rule_baseline(r, h, cfg["rule_ratio"]) for r, h in zip(raw, te.handedness)])

    acc, f1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
    acc_r, f1_r = accuracy_score(y, pred_rule), f1_score(y, pred_rule, average="macro")
    md5 = hashlib.md5(model_path.read_bytes()).hexdigest()
    lines = [
        f"Kết quả test: Macro-F1 = {f1:.4f}",
        f"Accuracy = {acc:.4f}",
        f"Test: {len(te)} bàn tay trong {te.image_id.nunique()} ảnh của {te.user_id.nunique()} người,"
        f" không trùng người với train/val",
        f"Mô hình: {cfg['chosen_config']} epoch {cfg['chosen_epoch']}, ngưỡng confidence {cfg['confidence_threshold']}"
        f" (chọn trên val), md5 {md5}",
        "",
        "== MLP (đã train) ==",
        classification_report(y, pred, labels=GESTURES, digits=4, zero_division=0),
        f"== Baseline luật đếm ngón (ratio {cfg['rule_ratio']} chọn trên val), cùng tập test ==",
        f"Macro-F1 = {f1_r:.4f}   Accuracy = {acc_r:.4f}",
        classification_report(y, pred_rule, labels=GESTURES, digits=4, zero_division=0),
    ]
    cm = confusion_matrix(y, pred, labels=GESTURES)
    lines += ["== Ma trận nhầm lẫn MLP (hàng = nhãn thật, cột = dự đoán) ==",
              "            " + " ".join(f"{g[:8]:>8s}" for g in GESTURES)]
    lines += [f"{g[:10]:>10s}  " + " ".join(f"{v:8d}" for v in row) for g, row in zip(GESTURES, cm)]
    n_err = int((pred != y).sum())
    lines += ["", f"Số lỗi MLP: {n_err}/{len(te)}"]
    out_txt.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    te_out = te[["image_id", "user_id", "label", "handedness"]].copy()
    te_out["pred_mlp"], te_out["conf_mlp"], te_out["pred_rule"] = pred, proba.max(1).round(4), pred_rule
    te_out.to_csv(DOCS / "test-predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(GESTURES)), GESTURES, rotation=35, ha="right")
    ax.set_yticks(range(len(GESTURES)), GESTURES)
    for i in range(len(GESTURES)):
        for j in range(len(GESTURES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(f"MLP trên test · macro-F1 {f1:.3f}")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(DOCS / "confusion-matrix.png", dpi=120)

    err_dir = DOCS / "errors"
    err_dir.mkdir(exist_ok=True)
    for old in err_dir.glob("*.jpg"):
        old.unlink()
    errs = te_out[te_out.pred_mlp != te_out.label].sort_values("conf_mlp", ascending=False)
    for k, (i, r) in enumerate(errs.head(16).iterrows()):
        img = cv2.imread(str(ROOT / "data" / "raw" / "images" / te.loc[i, "folder"] / f"{r.image_id}.jpg"))
        crop = hand_crop(img, raw[i])
        cv2.imwrite(str(err_dir / f"err{k:02d}_{r.label}_as_{r.pred_mlp}_{r.conf_mlp:.2f}.jpg"), crop)
    print(f"Đã lưu {min(len(errs), 16)} ảnh lỗi vào docs/errors/")


if __name__ == "__main__":
    main()
