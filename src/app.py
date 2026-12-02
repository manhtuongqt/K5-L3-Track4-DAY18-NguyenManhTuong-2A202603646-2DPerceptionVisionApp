"""Hand Magic: vẽ neon, lốc xoáy năng lượng và tung chưởng bằng cử chỉ tay.

    python src/app.py                                   # webcam 0, mở cửa sổ
    python src/app.py --source video.mp4 --save docs/demo/demo.mp4 --headless

Cử chỉ do MLP tự train phân loại (models/gesture_mlp.joblib), mỗi tay được ổn định qua 5 frame:
  ☝ one     : vẽ neon theo đầu ngón trỏ
  ✌ peace   : đổi màu bút (mỗi lần giơ)
  🖐 palm    : lốc xoáy năng lượng neo trên lòng bàn tay (một tay)
  ✊ fist    : giữ 1 giây để xoá tranh (một tay)
  👍 like    : chụp ảnh màn hình vào outputs/
  ✊+✊ hai nắm tay sát nhau : tích năng lượng
  rồi 🖐+🖐 xoè hai tay      : bắn chưởng khi năng lượng >= 60%, hướng theo hướng bàn tay
Phím: q thoát · c xoá tranh · m bật/tắt soi gương
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

sys.path.insert(0, str(Path(__file__).resolve().parent))
import effects as fx  # noqa: E402
from features import normalize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STABLE_N, STABLE_K = 5, 4      # cử chỉ phải chiếm >= 4/5 frame gần nhất mới được đổi
CHARGE_SECONDS = 1.5           # giữ hai nắm tay 1.5 s thì đầy năng lượng
FIRE_MIN_ENERGY = 0.6
FIRE_WINDOW = 1.2              # sau khi thả nắm tay có 1.2 s để xoè hai tay
BEAM_GROW = 0.35               # thời gian tia vươn hết khung hình
CLOSE_HANDS = 0.30             # hai cổ tay cách nhau < 30% chiều rộng khung hình
CLEAR_HOLD = 1.0
NAMES = {"one": "VE", "peace": "DOI MAU", "palm": "XOE", "fist": "NAM", "like": "LIKE", "no_gesture": "-"}


class Stabilizer:
    """Bỏ phiếu theo N frame gần nhất để cử chỉ không chớp theo từng frame."""

    def __init__(self):
        self.hist = collections.deque(maxlen=STABLE_N)
        self.state = "no_gesture"

    def update(self, label):
        self.hist.append(label)
        top, cnt = collections.Counter(self.hist).most_common(1)[0]
        if cnt >= STABLE_K:
            self.state = top
        return self.state


class HandMagic:
    def __init__(self, shape):
        self.model = joblib.load(ROOT / "models" / "gesture_mlp.joblib")
        self.tau = json.loads((ROOT / "models" / "config.json").read_text())["confidence_threshold"]
        self.canvas = fx.NeonCanvas(shape)
        self.particles = fx.Particles()
        self.stab = {"Left": Stabilizer(), "Right": Stabilizer()}
        self.orb = {"Left": fx.Smoother(), "Right": fx.Smoother()}
        self.prev = {"Left": "no_gesture", "Right": "no_gesture"}
        self.angle = fx.AngleSmoother(12)
        self.state = "idle"            # idle | charging | firing
        self.energy = 0.0
        self.last_charge = -1e9
        self.fire_start = self.fire_end = -1e9
        self.origin, self.beam_angle, self.power = (0, 0), 0.0, 0.0
        self.fist_since = None
        self.last_snap = -1e9
        self.want_snapshot = False

    def classify(self, pts, handedness):
        proba = self.model.predict_proba(normalize(pts, handedness)[None])[0]
        k = int(proba.argmax())
        return (self.model.classes_[k] if proba[k] >= self.tau else "no_gesture"), float(proba[k])

    def step(self, frame, hands, t, dt, mirror):
        """hands: list (pts (21,3) theo ảnh CHƯA lật, tên tay, nhãn MLP, confidence)."""
        h, w = frame.shape[:2]

        def px(p):
            return int(((1 - p[0]) if mirror else p[0]) * w), int(p[1] * h)

        states = {}
        for pts, hand, label, conf in hands:
            states[hand] = (self.stab[hand].update(label), pts, conf)
        for hand in self.stab:
            if hand not in states:
                self.stab[hand].update("no_gesture")
                self.orb[hand].reset()
        two = len(states) == 2
        both = lambda g: two and all(s[0] == g for s in states.values())  # noqa: E731
        layer = np.zeros_like(frame)
        seed = int(t * 15)
        mode = ""

        if two:
            (_, pa, _), (_, pb, _) = states.values()
            wa, wb = np.array(px(pa[0])), np.array(px(pb[0]))
            center = tuple(((np.array(px(pa[9])) + np.array(px(pb[9]))) // 2).tolist())
            tips = (np.array(px(pa[12])) + np.array(px(pb[12]))) / 2
            raw_angle = math.atan2(tips[1] - (wa[1] + wb[1]) / 2, tips[0] - (wa[0] + wb[0]) / 2)
            close = np.linalg.norm(wa - wb) / w < CLOSE_HANDS

        # ---- máy trạng thái chưởng ----
        if self.state == "firing" and t >= self.fire_end:
            self.state, self.energy = "idle", 0.0
        if self.state != "firing":
            if both("fist") and close:
                self.state = "charging"
                self.energy = min(1.0, self.energy + dt / CHARGE_SECONDS)
                self.last_charge, self.origin = t, center
                self.angle.reset()
            elif both("palm") and self.energy >= FIRE_MIN_ENERGY and t - self.last_charge < FIRE_WINDOW:
                self.state, self.power = "firing", self.energy
                self.fire_start, self.fire_end = t, t + 1.0 + 1.2 * self.energy
                self.origin, self.beam_angle = center, self.angle.update(raw_angle)
                self.particles.emit(center, 80, fx.WHITE, speed=16)
            else:
                if self.state == "charging":
                    self.state = "idle"
                if t - self.last_charge > FIRE_WINDOW:
                    self.energy = max(0.0, self.energy - dt * 0.6)

        if self.state == "charging":
            fx.charge_ball(layer, self.origin, 12 + 70 * self.energy, t, seed)
            self.particles.implode(self.origin, 12 + 70 * self.energy, 3, fx.BLUE_CORE)
            mode = f"TICH NANG LUONG {int(self.energy * 100)}%"
        elif self.state == "firing":
            if two:  # tia bám theo tay khi hai tay còn trong khung hình
                self.origin = tuple(int(v) for v in fx.lerp(np.array(self.origin), np.array(center), 0.3))
                self.beam_angle = self.angle.update(raw_angle)
            progress = min(1.0, (t - self.fire_start) / BEAM_GROW)
            fade = min(1.0, (self.fire_end - t) * 3)
            fx.tapered_beam(layer, self.origin, self.beam_angle, progress, self.power * fade, t, seed)
            mode = "BAN CHUONG!"
        elif self.energy > 0 and t - self.last_charge < FIRE_WINDOW:
            fx.charge_ball(layer, self.origin, 12 + 70 * self.energy, t, seed)
            mode = "XOE HAI TAY DE BAN!" if self.energy >= FIRE_MIN_ENERGY else "CHUA DU NANG LUONG"

        # ---- thao tác một tay (khi không tích / bắn chưởng) ----
        drawing = False
        if self.state == "idle" and not (both("fist") or both("palm")):
            for hand, (s, pts, _) in states.items():
                prev = self.prev[hand]
                if s == "one" and not drawing:
                    tip = px(pts[8])
                    self.canvas.draw(tip)
                    cv2.circle(layer, tip, 7, self.canvas.color, -1, cv2.LINE_AA)
                    drawing, mode = True, "VE"
                if s == "peace" and prev != "peace":
                    self.canvas.next_color()
                    self.particles.emit(px(pts[8]), 30, self.canvas.color, speed=5)
                if s == "palm":
                    ctr = np.mean([px(pts[i]) for i in (0, 5, 9, 13, 17)], axis=0)
                    size = (math.dist(px(pts[5]), px(pts[17])) * 1.45 + math.dist(px(pts[0]), px(pts[9])) * 1.1) / 2
                    c, sz = self.orb[hand].update(ctr, size)
                    fx.swirl_orb(layer, c, sz * 0.9, t, seed, self.canvas.color)
                    mode = mode or "LOC XOAY"
                else:
                    self.orb[hand].reset()
                if s == "like" and prev != "like" and t - self.last_snap > 2.0:
                    self.last_snap, self.want_snapshot = t, True
                if s == "fist" and not two:
                    self.fist_since = self.fist_since or t
                    held = t - self.fist_since
                    cv2.ellipse(layer, px(pts[9]), (40, 40), -90, 0, int(360 * min(held / CLEAR_HOLD, 1)),
                                (80, 80, 255), 4, cv2.LINE_AA)
                    mode = "GIU DE XOA"
                    if held >= CLEAR_HOLD:
                        self.canvas.clear()
                        self.particles.emit(px(pts[9]), 70, (80, 80, 255), speed=9)
                        self.fist_since = None
            if not any(s[0] == "fist" for s in states.values()) or two:
                self.fist_since = None
        if not drawing:
            self.canvas.lift()
        for hand, (s, _, _) in states.items():
            self.prev[hand] = s

        # ---- ghép lớp ----
        self.particles.step_and_draw(layer)
        out = fx.add_glow(self.canvas.render(frame), layer, 1.0)
        if self.state == "firing":
            out = fx.vignette(out, 0.45)
            out = fx.flash(out, max(0.0, 1 - (t - self.fire_start) / 0.2) * 0.75)
            out = fx.shake(out, int(4 + 6 * self.power))
        if t - self.last_snap < 0.15:
            out = fx.flash(out, 0.6)
        for hand, (s, pts, conf) in states.items():
            x, y = px(pts[0])
            fx.hud_text(out, f"{NAMES.get(s, s)} {conf:.2f}", (x - 40, y + 30), 0.55, (180, 255, 255))
        if mode:
            fx.hud_text(out, mode, (20, 40), 0.9, (60, 255, 255))
        fx.energy_bar(out, self.energy)
        cv2.rectangle(out, (w - 250, 20), (w - 236, 38), self.canvas.color, -1)
        fx.legend(out)
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="chỉ số webcam hoặc đường dẫn video")
    ap.add_argument("--save", help="ghi video kết quả, ví dụ docs/demo/demo.mp4")
    ap.add_argument("--headless", action="store_true", help="không mở cửa sổ")
    ap.add_argument("--no-mirror", action="store_true", help="không lật gương khi hiển thị webcam")
    ap.add_argument("--width", type=int, default=960)
    args = ap.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"Không mở được nguồn {args.source}")
    is_file = not isinstance(src, int)
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
    mirror = not args.no_mirror and not is_file

    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(ROOT / "models" / "hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5))

    writer, app, frame_i, t0 = None, None, 0, time.time()
    fps_ema, last = 0.0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (args.width, int(frame.shape[0] * args.width / frame.shape[1])))
        app = app or HandMagic(frame.shape)
        now = time.time()
        # video: thời gian theo số frame (chạy lại ra cùng kết quả); webcam: theo đồng hồ
        t = frame_i / fps_src if is_file else now - t0
        dt = 1 / fps_src if is_file else max(1e-3, now - last)
        # MediaPipe chạy trên ảnh CHƯA lật, giống ảnh HaGRID lúc train
        res = landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int(t * 1000))
        hands, seen = [], set()
        for lms, hd in zip(res.hand_landmarks, res.handedness):
            name = hd[0].category_name
            key = name if name not in seen else ("Left" if name == "Right" else "Right")
            seen.add(key)
            pts = np.array([[p.x, p.y, p.z] for p in lms], np.float32)
            label, conf = app.classify(pts, name)
            hands.append((pts, key, label, conf))
        out = app.step(cv2.flip(frame, 1) if mirror else frame, hands, t, dt, mirror)
        fps_ema = 0.9 * fps_ema + 0.1 / max(now - last, 1e-3)
        last = now
        fx.hud_text(out, f"FPS {fps_ema:4.1f}", (out.shape[1] - 130, out.shape[0] - 20), 0.6)
        if app.want_snapshot:
            (ROOT / "outputs").mkdir(exist_ok=True)
            cv2.imwrite(str(ROOT / "outputs" / f"snap_{int(now)}.png"), out)
            app.want_snapshot = False
        if args.save:
            if writer is None:
                Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_src,
                                         (out.shape[1], out.shape[0]))
            writer.write(out)
        if not args.headless:
            cv2.imshow("Hand Magic", out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                app.canvas.clear()
            if key == ord("m"):
                mirror = not mirror
        frame_i += 1
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
