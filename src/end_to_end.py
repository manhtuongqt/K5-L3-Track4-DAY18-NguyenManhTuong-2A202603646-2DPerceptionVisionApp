"""Chỉ số đầu-cuối trên test: tính cả bàn tay MediaPipe bỏ sót là lỗi.

    python src/end_to_end.py

Không chạy lại model: đọc dự đoán đã lưu (docs/test-predictions.csv), nhãn gốc HaGRID và docs/split.csv.
Ghi docs/end-to-end.txt.
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy 95% Wilson cho tỉ lệ k/n."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - m, c + m


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ann = pd.read_parquet(ROOT / "data" / "raw" / "annotations_df.parquet")
    split = pd.read_csv(ROOT / "docs" / "split.csv")
    test_ids = set(split[split.split == "test"].image_id)
    gt = pd.Series([lab for i, labs in zip(ann.index, ann.labels) if i in test_ids for lab in labs])
    pred = pd.read_csv(ROOT / "docs" / "test-predictions.csv")
    correct = pred[pred.pred_mlp == pred.label]
    lines = [f"Test: {len(test_ids)} ảnh, {len(gt)} bàn tay có nhãn HaGRID",
             f"MediaPipe tìm thấy và ghép được: {len(pred)} ({len(pred) / len(gt):.1%})",
             f"Đúng đầu-cuối (tìm thấy VÀ phân loại đúng): {len(correct)}/{len(gt)} = {len(correct) / len(gt):.4f}",
             f"Khoảng tin cậy 95% (Wilson) accuracy trên tay tìm thấy: {len(correct)}/{len(pred)} ->"
             f" [{wilson(len(correct), len(pred))[0]:.4f}, {wilson(len(correct), len(pred))[1]:.4f}]",
             f"Khoảng tin cậy 95% (Wilson) đầu-cuối: [{wilson(len(correct), len(gt))[0]:.4f},"
             f" {wilson(len(correct), len(gt))[1]:.4f}]",
             "", "Recall đầu-cuối theo lớp:"]
    for g, n in gt.value_counts().items():
        found = int((pred.label == g).sum())
        ok = int((correct.label == g).sum())
        lines.append(f"  {g:11s} tìm thấy {found:4d}/{n:4d} · đúng {ok:4d}/{n:4d} = {ok / n:.3f}")
    (ROOT / "docs" / "end-to-end.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
