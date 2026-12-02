"""Train bộ phân loại cử chỉ (MLP trên landmark) và chọn mọi cấu hình trên VAL.

    python src/train.py

Đọc data/processed/hands.csv (do src/prepare_data.py tạo). Không đọc dòng nào của split test.
Ghi:
  docs/train-log.csv        log từng epoch của mọi cấu hình
  models/gesture_mlp.joblib model đã chọn (StandardScaler + MLP)
  models/config.json        cấu hình, epoch, ngưỡng confidence và hệ số luật baseline đã chọn trên val
"""
from __future__ import annotations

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


def featurize(df: pd.DataFrame) -> np.ndarray:
    raw = df[RAW].to_numpy(np.float32).reshape(-1, 21, 3)
    return np.stack([normalize(r, h) for r, h in zip(raw, df.handedness)])


def apply_threshold(proba: np.ndarray, classes: np.ndarray, tau: float) -> np.ndarray:
    pred = classes[proba.argmax(1)]
    return np.where(proba.max(1) >= tau, pred, "no_gesture")


def main() -> None:
    tr, va = load("train"), load("val")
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
    with open(ROOT / "docs" / "train-log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0]))
        w.writeheader()
        for r in log_rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})
    joblib.dump(model, ROOT / "models" / "gesture_mlp.joblib")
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
    (ROOT / "models" / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    print(f"Chọn {best['config']} epoch {best['epoch']}; ngưỡng {tau} (val macro-F1 {tau_scores[tau]:.4f});"
          f" luật: ratio {ratio} (val macro-F1 {rule_scores[ratio]:.4f})")


if __name__ == "__main__":
    main()
