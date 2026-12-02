"""Đo MỘT LẦN trên buổi webcam s3 (test), theo docs/webcam-protocol.md.

    python src/eval_webcam.py           # từ chối chạy nếu docs/webcam-test.txt đã có
    python src/eval_webcam.py --force   # chạy lại để kiểm tái lập (kết quả phải giống hệt)

So model A (chỉ HaGRID) với model B (HaGRID + webcam s1), cả hai đã chốt trên val:
  1. theo từng tay: macro-F1 trên các tay s3 đã rà nhãn (kèm baseline luật);
  2. mức app: chạy mọi frame của s3 qua bộ ổn định 4/5 frame của app;
  3. B trên HaGRID test (một lần): thêm webcam có làm giảm chất lượng trên HaGRID không.
Ghi docs/webcam-test.txt, docs/webcam-test-predictions.csv, docs/webcam-confusion.png, docs/errors-webcam/.
"""
from __future__ import annotations

import argparse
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
from app import CLOSE_HANDS, Stabilizer  # noqa: E402
from end_to_end import wilson  # noqa: E402
from evaluate import hand_crop  # noqa: E402
from features import GESTURES, normalize, rule_baseline  # noqa: E402
from train import RAW, apply_threshold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOCS, WC = ROOT / "docs", ROOT / "webcam"
TRIM, GAP = 0.5, 1.5
ACTIONS = {"fist", "palm", "one", "peace", "like"}


def feats(df):
    raw = df[RAW].to_numpy(np.float32).reshape(-1, 21, 3)
    return raw, np.stack([normalize(r, h) for r, h in zip(raw, df.handedness)])


def app_level(model, tau, frames, times, segs, aspect=480 / 640):
    """Mô phỏng đúng vòng lặp app: phân loại từng tay, ổn định 4/5 frame theo khoá tay, tay vắng cập nhật no_gesture."""
    raw, X = feats(frames)
    labels = apply_threshold(model.predict_proba(X), model.classes_, tau) if len(frames) else []
    frames = frames.assign(pred=labels)
    by_frame = {i: g for i, g in frames.groupby("frame")}
    stab = {"Left": Stabilizer(), "Right": Stabilizer()}
    rows = []
    for i, t in zip(times.frame, times.t):
        g = by_frame.get(i)
        present = {}
        if g is not None:
            for r in g.itertuples():
                present[r.key] = (stab[r.key].update(r.pred), np.array([getattr(r, "r0"), getattr(r, "r1")]))
        for k in stab:
            if k not in present:
                stab[k].update("no_gesture")
        states = [s for s, _ in present.values()]
        if len(present) == 2 and all(s == "fist" for s in states):  # giống app: khoảng cách cổ tay / bề rộng khung
            d = present["Left"][1] - present["Right"][1]
            charge = float(np.hypot(d[0], d[1] * aspect)) < CLOSE_HANDS
        else:
            charge = False
        rows.append((i, t, states, charge))
    out = []
    for seg in segs.itertuples():
        inseg = [r for r in rows if seg.start - GAP <= r[1] < seg.end]
        def correct(states):
            acts = [s for s in states if s in ACTIONS]
            if seg.label == "no_gesture":
                return not acts
            if seg.hands == "both":
                return len(states) == 2 and all(s == seg.label for s in states)
            return seg.label in states and all(s == seg.label for s in acts)
        scored = [(t, correct(s), s, ch) for _, t, s, ch in inseg if t >= seg.start + TRIM]
        first = next((t for _, t, s, _ in inseg if correct(s)), None)
        out.append({"label": seg.label, "hands": seg.hands, "frames": len(scored),
                    "correct": sum(c for _, c, _, _ in scored),
                    "trigger": sum(any(x in ACTIONS for x in s) for _, _, s, _ in scored) if seg.label == "no_gesture" else 0,
                    "onsets": sum(1 for (_, _, a, _), (_, _, b, _) in zip(scored, scored[1:])
                                  if not any(x in ACTIONS for x in a) and any(x in ACTIONS for x in b))
                    if seg.label == "no_gesture" else 0,
                    "false_charge": sum(ch for _, _, _, ch in scored) if not (seg.label == "fist" and seg.hands == "both") else 0,
                    "latency": None if first is None else first - (seg.start - GAP)})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_txt = DOCS / "webcam-test.txt"
    if out_txt.exists() and not args.force:
        sys.exit("docs/webcam-test.txt đã có: s3 chỉ đo một lần. Dùng --force chỉ để kiểm tái lập.")
    models = {}
    for name, sfx in [("A", ""), ("B", "_b")]:
        cfg = json.loads((ROOT / "models" / f"config{sfx}.json").read_text())
        models[name] = (joblib.load(ROOT / "models" / f"gesture_mlp{sfx}.joblib"), cfg["confidence_threshold"])
    cfg_a = json.loads((ROOT / "models" / "config.json").read_text())
    app_pick = json.loads((ROOT / "models" / "config_b.json").read_text())["app_model"]

    hands = pd.read_csv(WC / "hands.csv")
    te = hands[(hands.split == "test") & (~hands.rejected)].reset_index(drop=True)
    raw, X = feats(te)
    y = te.label.to_numpy()
    preds = {k: apply_threshold(m.predict_proba(X), m.classes_, tau) for k, (m, tau) in models.items()}
    preds["luật"] = np.array([rule_baseline(r, h, cfg_a["rule_ratio"]) for r, h in zip(raw, te.handedness)])

    lines = [f"Kết quả webcam s3 (test, một lần): {len(te)} tay đã rà nhãn, 1 người, buổi không dùng để train/chọn",
             f"Model app dùng (chọn trên val trước khi đo, docs/webcam-selection.txt): {app_pick}", "",
             "== 1. Theo từng tay =="]
    for k, p in preds.items():
        acc = accuracy_score(y, p)
        lo, hi = wilson(int((p == y).sum()), len(y))
        lines.append(f"{k:5s} macro-F1 {f1_score(y, p, average='macro', labels=GESTURES):.4f}  accuracy {acc:.4f}"
                     f"  (CI 95% [{lo:.3f}, {hi:.3f}])")
    for k in ("A", "B"):
        lines += ["", f"-- model {k} --", classification_report(y, preds[k], labels=GESTURES, digits=4, zero_division=0)]

    lines += ["== 2. Mức app: mọi frame s3 qua bộ ổn định 4/5 frame ==",
              "đúng = trạng thái ổn định khớp lời nhắc (đoạn hai tay: cả hai tay); bỏ 0.5 s đầu mỗi đoạn",
              "độ trễ = từ lúc lời nhắc hiện (đầu 1.5 s chuyển tư thế) đến frame đúng đầu tiên, GỒM cả phản xạ người"]
    frames = pd.read_csv(WC / "frames_s3.csv.gz")
    times = pd.read_csv(WC / "times_s3.csv")
    segs = pd.read_csv(WC / "segments_s3.csv")
    app_rows = {}
    for k, (m, tau) in models.items():
        r = app_level(m, tau, frames, times, segs)
        app_rows[k] = r
        act = r[r.label != "no_gesture"]
        ng = r[r.label == "no_gesture"]
        lat = act.latency.dropna()
        lines.append(f"{k}: khung đúng {r.correct.sum()}/{r.frames.sum()} = {r.correct.sum() / r.frames.sum():.4f}"
                     f" · đoạn cử chỉ {act.correct.sum() / act.frames.sum():.4f}"
                     f" · kích hoạt nhầm trong no_gesture {ng.trigger.sum()}/{ng.frames.sum()} khung"
                     f" ({ng.onsets.sum()} lần bật) · tích chưởng nhầm {r.false_charge.sum()} khung"
                     f" · độ trễ trung vị {lat.median():.2f} s (đoạn không bao giờ đúng: {act.latency.isna().sum()})")
    lines.append("")
    for k in ("A", "B"):
        per = app_rows[k].groupby("label")[["correct", "frames"]].sum()
        lines.append(f"{k} theo lớp (khung đúng): " + " · ".join(
            f"{g} {per.correct[g] / per.frames[g]:.3f}" for g in GESTURES if g in per.index and per.frames[g]))

    m_b, tau_b = models["B"]
    hg = pd.read_csv(ROOT / "data" / "processed" / "hands.csv")
    hg = hg[hg.split == "test"].reset_index(drop=True)
    _, Xh = feats(hg)
    pb = apply_threshold(m_b.predict_proba(Xh), m_b.classes_, tau_b)
    lines += ["", "== 3. Model B trên HaGRID test (một lần; A: macro-F1 0.9963, docs/test-metrics.txt) ==",
              f"B macro-F1 {f1_score(hg.label, pb, average='macro'):.4f}  accuracy {accuracy_score(hg.label, pb):.4f}"
              f"  ({len(hg)} tay)"]

    pick = preds[app_pick]
    te.assign(pred_A=preds["A"], pred_B=preds["B"], pred_rule=preds["luật"])[
        ["session", "frame", "t", "label", "hands", "key", "pred_A", "pred_B", "pred_rule"]].to_csv(
        DOCS / "webcam-test-predictions.csv", index=False)
    cm = confusion_matrix(y, pick, labels=GESTURES)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(6), GESTURES, rotation=45)
    ax.set_yticks(range(6), GESTURES)
    for a in range(6):
        for b in range(6):
            ax.text(b, a, cm[a, b], ha="center", va="center", color="white" if cm[a, b] > cm.max() / 2 else "black")
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Nhãn")
    ax.set_title(f"Model {app_pick} trên webcam s3 · macro-F1 {f1_score(y, pick, average='macro'):.3f}")
    fig.tight_layout()
    fig.savefig(DOCS / "webcam-confusion.png", dpi=120)

    err_dir = DOCS / "errors-webcam"
    wrong = te[pick != y].assign(pred=pick[pick != y])
    video = ROOT / "data" / "webcam" / "s3.mp4"  # video gốc không nằm trong Git: không có thì giữ ảnh lỗi đã commit
    lines += ["", f"Lỗi theo từng tay của model {app_pick}: {len(wrong)}"]
    if video.exists() and len(wrong):
        err_dir.mkdir(exist_ok=True)
        for f in err_dir.glob("*.jpg"):
            f.unlink()
        cap = cv2.VideoCapture(str(video))
        want = {int(r.frame): [] for r in wrong.itertuples()}
        for r in wrong.itertuples():
            want[int(r.frame)].append(r)
        i = 0
        while want:
            ok, frame = cap.read()
            if not ok:
                break
            for k, r in enumerate(want.pop(i, [])):
                pts = np.array([getattr(r, c) for c in RAW], np.float32).reshape(21, 3)
                name = f"s3_f{i:05d}{r.key[0]}_{r.label}_as_{r.pred}.jpg"
                cv2.imwrite(str(err_dir / name), hand_crop(frame, pts))
                lines.append(f"  {name}")
            i += 1
    out_txt.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
