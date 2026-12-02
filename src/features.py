"""Biến 21 landmark của MediaPipe thành vector đặc trưng, dùng chung cho train, đo và app."""
from __future__ import annotations

import numpy as np

GESTURES = ["fist", "palm", "one", "peace", "like", "no_gesture"]
WRIST, MIDDLE_MCP = 0, 9
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 6, 10, 14, 18]  # với ngón cái dùng khớp IP


def normalize(landmarks: np.ndarray, handedness: str) -> np.ndarray:
    """landmarks: (21, 3) toạ độ chuẩn hoá theo ảnh (x, y trong [0, 1], z tương đối).

    - Lật trục x cho tay trái để model chỉ học một loại tay.
    - Dời cổ tay về gốc, chia cho khoảng cách cổ tay → khớp gốc ngón giữa (bất biến tỉ lệ).
    Trả về vector 63 chiều.
    """
    pts = np.asarray(landmarks, dtype=np.float32).copy()
    if handedness.lower().startswith("left"):
        pts[:, 0] = -pts[:, 0]
    pts -= pts[WRIST]
    scale = np.linalg.norm(pts[MIDDLE_MCP, :2]) + 1e-6
    return (pts / scale).reshape(-1)


def extended_fingers(landmarks: np.ndarray, handedness: str, ratio: float = 1.1) -> list[bool]:
    """Luật đếm ngón tay kiểu các repo OpenCV: đầu ngón xa cổ tay hơn khớp giữa → ngón duỗi."""
    pts = normalize(landmarks, handedness).reshape(21, 3)[:, :2]
    out = []
    for tip, pip in zip(FINGER_TIPS, FINGER_PIPS):
        if tip == 4:  # ngón cái: so khoảng cách tới gốc ngón út theo phương ngang
            out.append(np.linalg.norm(pts[4] - pts[17]) > np.linalg.norm(pts[3] - pts[17]) * ratio)
        else:
            out.append(np.linalg.norm(pts[tip]) > np.linalg.norm(pts[pip]) * ratio)
    return out


def rule_baseline(landmarks: np.ndarray, handedness: str, ratio: float = 1.1) -> str:
    """Baseline không học: ánh xạ số ngón duỗi sang cử chỉ. ratio được chọn trên val."""
    thumb, index, middle, ring, pinky = extended_fingers(landmarks, handedness, ratio)
    n = sum([thumb, index, middle, ring, pinky])
    if n == 0:
        return "fist"
    if n == 5:
        return "palm"
    if index and not middle and not ring and not pinky:
        return "one"
    if index and middle and not ring and not pinky:
        return "peace"
    if thumb and not index and not middle and not ring and not pinky:
        return "like"
    return "no_gesture"
