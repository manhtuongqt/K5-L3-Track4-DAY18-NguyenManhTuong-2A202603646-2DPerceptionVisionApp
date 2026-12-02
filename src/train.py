"""Train bộ phân loại cử chỉ (MLP trên landmark) và chọn mọi cấu hình trên VAL.

    python src/train.py                 # model A: chỉ HaGRID
    python src/train.py --with-webcam   # model B: HaGRID train + webcam s1, chọn trên HaGRID val + webcam s2

Đọc data/processed/hands.csv (do src/prepare_data.py tạo) và webcam/hands.csv (src/prepare_webcam.py).
Không đọc dòng nào của split test (HaGRID test, webcam s3).
Ghi (model B dùng hậu tố -b / _b, không ghi đè model A):
  docs/train-log.csv        log từng epoch của mọi cấu hình
  models/gesture_mlp.joblib model đã chọn (StandardScaler + MLP)
  models/config.json        cấu hình, epoch, ngưỡng confidence và hệ số luật baseline đã chọn trên val
  docs/webcam-selection.txt (chỉ model B) so A với B trên cùng val để chọn model cho app
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import GESTURES, normalize, rule_baseline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 18
EPOCHS = 80
PATIENCE = 12
CONFIGS = [  # (tên, lớp ẩn, alpha)
    ("h64_a1e-4", (64,), 1e-4),
    ("h128-64_a1e-4", (128, 64), 1e-4),
    ("h128-64_a1e-3", (128, 64), 1e-3),
    ("h256-128_a1e-3", (256, 128), 1e-3),
]
THRESHOLDS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
RULE_RATIOS = [1.0, 1.05, 1.1, 1.2, 1.3]
RAW = [f"r{i}" for i in range(63)]


def load(split: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "processed" / "hands.csv")
    assert split != "test", "train.py không được đọc test"
    return df[df.split == split].reset_index(drop=True)


def load_webcam(split: str) -> pd.DataFrame:
    """Tay webcam tự làm của một split (bỏ các tay bị loại khi rà nhãn)."""
    assert split != "test", "train.py không được đọc test"
    df = pd.read_csv(ROOT / "webcam" / "hands.csv")
    df = df[(df.split == split) & (~df.rejected)]
    return df[["label", "handedness", *RAW]].assign(user_id=f"webcam_{split}").reset_index(drop=True)


def macro_f1(model, df: pd.DataFrame, tau: float) -> float:
    return f1_score(df.label, apply_threshold(model.predict_proba(featurize(df)), model.classes_, tau), average="macro")


def featurize(df: pd.DataFrame) -> np.ndarray:
    raw = df[RAW].to_numpy(np.float32).reshape(-1, 21, 3)
    return np.stack([normalize(r, h) for r, h in zip(raw, df.handedness)])


def apply_threshold(proba: np.ndarray, classes: np.ndarray, tau: float) -> np.ndarray:
    pred = classes[proba.argmax(1)]
    return np.where(proba.max(1) >= tau, pred, "no_gesture")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-webcam", action="store_true", help="model B: thêm dữ liệu webcam tự làm")
    args = ap.parse_args()
    sfx = "_b" if args.with_webcam else ""
    tr, va = load("train"), load("val")
    if args.with_webcam:
        hg_va, wc_va = va, load_webcam("val")
        tr = pd.concat([tr, load_webcam("train")], ignore_index=True)
        va = pd.concat([va, wc_va], ignore_index=True)
    Xtr, Xva = featurize(tr), featurize(va)
    ytr, yva = tr.label.to_numpy(), va.label.to_numpy()
    print(f"train {len(tr)} tay / {tr.user_id.nunique()} người · val {len(va)} tay / {va.user_id.nunique()} người")

    log_rows, best = [], None
    for name, hidden, alpha in CONFIGS:
        scaler = StandardScaler().fit(Xtr)
        Ztr, Zva = scaler.transform(Xtr), scaler.transform(Xva)
        mlp = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, batch_size=64,
                            learning_rate_init=1e-3, random_state=SEED)
        rng = np.random.default_rng(SEED)
        cfg_best, wait = None, 0
        for epoch in range(1, EPOCHS + 1):
            order = rng.permutation(len(Ztr))
            for s in range(0, len(order), 512):
                idx = order[s:s + 512]
                mlp.partial_fit(Ztr[idx], ytr[idx], classes=np.array(GESTURES))
            ptr, pva = mlp.predict_proba(Ztr), mlp.predict_proba(Zva)
            row = {
                "config": name, "epoch": epoch,
                "train_loss": log_loss(ytr, ptr, labels=mlp.classes_),
                "train_acc": accuracy_score(ytr, mlp.classes_[ptr.argmax(1)]),
                "val_loss": log_loss(yva, pva, labels=mlp.classes_),
                "val_acc": accuracy_score(yva, mlp.classes_[pva.argmax(1)]),
                "val_macro_f1": f1_score(yva, mlp.classes_[pva.argmax(1)], average="macro"),
            }
            log_rows.append(row)
            if cfg_best is None or row["val_macro_f1"] > cfg_best["val_macro_f1"]:
                cfg_best, wait = dict(row, model=copy.deepcopy(mlp), scaler=scaler), 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        print(f"{name:16s} best epoch {cfg_best['epoch']:3d}  val macro-F1 {cfg_best['val_macro_f1']:.4f}"
              f"  val acc {cfg_best['val_acc']:.4f}")
        if best is None or cfg_best["val_macro_f1"] > best["val_macro_f1"]:
            best = cfg_best

    model = Pipeline([("scaler", best["scaler"]), ("mlp", best["model"])])
    pva = model.predict_proba(Xva)
    tau_scores = {t: f1_score(yva, apply_threshold(pva, model.classes_, t), average="macro") for t in THRESHOLDS}
    tau = max(tau_scores, key=lambda t: (round(tau_scores[t], 4), t))  # hoà thì lấy ngưỡng cao hơn (an toàn hơn)

    raw_va = va[RAW].to_numpy(np.float32).reshape(-1, 21, 3)
    rule_scores = {}
    for r in RULE_RATIOS:
        pred = [rule_baseline(x, h, r) for x, h in zip(raw_va, va.handedness)]
        rule_scores[r] = f1_score(yva, pred, average="macro")
    ratio = max(rule_scores, key=rule_scores.get)

    (ROOT / "docs").mkdir(exist_ok=True)
    with open(ROOT / "docs" / f"train-log{sfx.replace('_', '-')}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0]))
        w.writeheader()
        for r in log_rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})
    joblib.dump(model, ROOT / "models" / f"gesture_mlp{sfx}.joblib")
    cfg = {
        "chosen_config": best["config"], "chosen_epoch": best["epoch"],
        "val_macro_f1_argmax": round(best["val_macro_f1"], 4), "val_acc_argmax": round(best["val_acc"], 4),
        "confidence_threshold": tau,
        "val_macro_f1_by_threshold": {str(k): round(v, 4) for k, v in tau_scores.items()},
        "rule_ratio": ratio,
        "rule_val_macro_f1_by_ratio": {str(k): round(v, 4) for k, v in rule_scores.items()},
        "classes": list(model.classes_), "seed": SEED,
        "n_train": len(tr), "n_val": len(va),
    }
    if args.with_webcam:  # chọn model cho app trên CÙNG val (HaGRID val + webcam s2), trước khi chạm vào s3
        model_a = joblib.load(ROOT / "models" / "gesture_mlp.joblib")
        tau_a = json.loads((ROOT / "models" / "config.json").read_text())["confidence_threshold"]
        score = {name: {"val_gop": macro_f1(m, va, t), "val_hagrid": macro_f1(m, hg_va, t),
                        "val_webcam_s2": macro_f1(m, wc_va, t)}
                 for name, m, t in [("A", model_a, tau_a), ("B", model, tau)]}
        pick = "B" if score["B"]["val_gop"] >= score["A"]["val_gop"] else "A"
        cfg["webcam_val_scores"] = {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in score.items()}
        cfg["app_model"] = pick
        lines = [f"So A (chỉ HaGRID) với B (HaGRID + webcam s1) trên val, mỗi model dùng ngưỡng của mình (A {tau_a}, B {tau})",
                 f"{'':4s}{'val gộp':>10s}{'HaGRID val':>12s}{'webcam s2':>11s}"]
        lines += [f"{k:4s}{v['val_gop']:10.4f}{v['val_hagrid']:12.4f}{v['val_webcam_s2']:11.4f}" for k, v in score.items()]
        lines.append(f"Luật chốt trước (docs/webcam-protocol.md): chọn B nếu val gộp của B >= A -> app dùng {pick}")
        (ROOT / "docs" / "webcam-selection.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
    (ROOT / "models" / f"config{sfx}.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    print(f"Chọn {best['config']} epoch {best['epoch']}; ngưỡng {tau} (val macro-F1 {tau_scores[tau]:.4f});"
          f" luật: ratio {ratio} (val macro-F1 {rule_scores[ratio]:.4f})")


if __name__ == "__main__":
    main()
