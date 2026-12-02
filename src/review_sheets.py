"""Tạo bảng rà nhãn test: mỗi lớp một ảnh ghép các bàn tay test (đã làm mờ ngoài vùng tay).

    python src/review_sheets.py

Ghi docs/test-review/<nhãn>.jpg. Mỗi ô ghi số thứ tự dòng trong test để tra lại docs/test-predictions.csv.
Ô viền đỏ là tay MLP dự đoán sai.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import hand_crop  # noqa: E402
from features import GESTURES  # noqa: E402
from train import RAW  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CELL, COLS = 96, 16


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "hands.csv")
    te = df[df.split == "test"].reset_index(drop=True)
    pred = pd.read_csv(ROOT / "docs" / "test-predictions.csv")
    out_dir = ROOT / "docs" / "test-review"
    out_dir.mkdir(parents=True, exist_ok=True)
    for g in GESTURES:
        idx = te.index[te.label == g].tolist()
        rows = (len(idx) + COLS - 1) // COLS
        sheet = np.zeros((rows * CELL, COLS * CELL, 3), np.uint8)
        for k, i in enumerate(idx):
            img = cv2.imread(str(ROOT / "data" / "raw" / "images" / te.loc[i, "folder"] / f"{te.loc[i, 'image_id']}.jpg"))
            crop = cv2.resize(hand_crop(img, te.loc[i, RAW].to_numpy(np.float32).reshape(21, 3)), (CELL, CELL))
            if pred.loc[i, "pred_mlp"] != g:
                cv2.rectangle(crop, (0, 0), (CELL - 1, CELL - 1), (0, 0, 255), 3)
            cv2.putText(crop, str(i), (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
            r, c = divmod(k, COLS)
            sheet[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = crop
        cv2.imwrite(str(out_dir / f"{g}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(g, len(idx))


if __name__ == "__main__":
    main()
