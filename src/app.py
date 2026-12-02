"""Hand Magic: vẽ neon, lốc xoáy năng lượng và tung chưởng bằng cử chỉ tay.

    python src/app.py                                   # webcam 0, mở cửa sổ
    python src/app.py --source video.mp4 --save docs/demo/demo.mp4 --headless

Cử chỉ do MLP tự train phân loại (models/gesture_mlp.joblib, hoặc gesture_mlp_b.joblib nếu model B thắng trên
val), mỗi tay được ổn định qua 5 frame:
  ☝ one     : vẽ neon theo đầu ngón trỏ
  ✌ peace   : biến hình: bật/tắt tóc vàng rực + hào quang (năng lượng chuyển sang màu vàng)
  🖐 palm    : lốc xoáy năng lượng neo trên lòng bàn tay (một tay)
  ✊ fist    : giữ 1 giây để xoá tranh (một tay)
  👍 like    : đổi màu bút
  ✊+✊ hai nắm tay sát nhau : tích năng lượng (1.5 s là đầy)
  đầy rồi THẢ TAY ra         : bắn chưởng dài 10 s (xoè tay, tách tay hay hạ tay đều tính là thả);
                               tia bám theo tay, ngón chĩa lên trời thì bắn ngang về phía tay
Phím: q thoát · c xoá tranh · m bật/tắt soi gương · s chụp ảnh vào outputs/
Tóc vàng dùng MediaPipe Hair Segmenter + Face Detector (pretrained, chỉ để trang trí):
models/hair_segmenter.tflite, models/face_detector.tflite.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import threading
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
FULL_ENERGY = 0.999           # phải tích đầy mới bắn được
RELEASE_FRAMES = 4             # tư thế tích phải vỡ 4 frame liền mới tính là thả tay (chống mất dấu 1-2 frame)
FIRE_SECONDS = 10.0            # chưởng kéo dài 10 s
BEAM_GROW = 0.35               # thời gian tia vươn hết khung hình
AIM_UP_CONE = math.radians(40)  # tia chĩa lên trong ±40° quanh phương thẳng đứng → bắn ngang
CLOSE_HANDS = 0.30             # hai cổ tay cách nhau < 30% chiều rộng khung hình
CLEAR_HOLD = 1.0
HAIR_INTERVAL = 0.12           # webcam: tách tóc tối đa ~8 lần/giây, nhường CPU cho nhận diện tay
NAMES = {"one": "VE", "peace": "BIEN HINH", "palm": "XOE", "fist": "NAM", "like": "DOI MAU", "no_gesture": "-"}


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
        # model B (HaGRID + webcam tự làm) chỉ được dùng khi đã thắng A trên val (models/config_b.json, app_model)
        cfg_b = ROOT / "models" / "config_b.json"
        sfx = "_b" if cfg_b.exists() and json.loads(cfg_b.read_text()).get("app_model") == "B" else ""
        self.model = joblib.load(ROOT / "models" / f"gesture_mlp{sfx}.joblib")
        self.tau = json.loads((ROOT / "models" / f"config{sfx}.json").read_text())["confidence_threshold"]
        self.canvas = fx.NeonCanvas(shape)
        self.particles = fx.Particles()
        self.stab = {"Left": Stabilizer(), "Right": Stabilizer()}
        self.orb = {"Left": fx.Smoother(), "Right": fx.Smoother()}
        self.prev = {"Left": "no_gesture", "Right": "no_gesture"}
        self.angle = fx.AngleSmoother(12)
        self.state = "idle"            # idle | charging | firing
        self.energy = 0.0
        self.release_frames = 0
        self.fire_start = self.fire_end = -1e9
        self.origin, self.beam_angle, self.power = (0, 0), 0.0, 0.0
        self.fist_since = None
        self.last_snap = -1e9
        self.last_color = -1e9
        self.want_snapshot = False
        self.golden = False            # chế độ biến hình tóc vàng
        self.transform_at = -1e9

    def classify(self, pts, handedness):
        proba = self.model.predict_proba(normalize(pts, handedness)[None])[0]
        k = int(proba.argmax())
        return (self.model.classes_[k] if proba[k] >= self.tau else "no_gesture"), float(proba[k])

    def step(self, frame, hands, t, dt, mirror, hair=None):
        """hands: list (pts (21,3) theo ảnh CHƯA lật, tên tay, nhãn MLP, confidence).
        hair: (mask tóc cỡ frame, mask tóc nửa độ phân giải, hộp mặt nửa độ phân giải), cùng chiều với
        frame hiển thị, hoặc None."""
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
        theme = "gold" if self.golden else "blue"

        center = raw_angle = None
        close = False
        if two:
            (_, pa, _), (_, pb, _) = states.values()
            wa, wb = np.array(px(pa[0])), np.array(px(pb[0]))
            center = tuple(((np.array(px(pa[9])) + np.array(px(pb[9]))) // 2).tolist())
            tips = (np.array(px(pa[12])) + np.array(px(pb[12]))) / 2
            raw_angle = math.atan2(tips[1] - (wa[1] + wb[1]) / 2, tips[0] - (wa[0] + wb[0]) / 2)
            close = np.linalg.norm(wa - wb) / w < CLOSE_HANDS
        elif len(states) == 1:
            (_, pa, _), = states.values()
            center = px(pa[9])
            raw_angle = math.atan2(px(pa[12])[1] - px(pa[0])[1], px(pa[12])[0] - px(pa[0])[0])

        def aim(angle, x):
            """Ngón tay chĩa lên trời (đẩy tay về phía camera) → bắn ngang về phía tay đang đứng."""
            if abs(angle + math.pi / 2) < AIM_UP_CONE:
                return 0.0 if x >= w / 2 else math.pi
            return angle

        # ---- máy trạng thái chưởng: idle → charging → (thả tay khi đầy) → firing 10 s → idle ----
        if self.state == "firing":
            if t >= self.fire_end:
                self.state, self.energy = "idle", 0.0
        elif both("fist") and close:
            self.state, self.release_frames = "charging", 0
            self.energy = min(1.0, self.energy + dt / CHARGE_SECONDS)
            self.origin = center
            self.angle.reset()
        elif self.state == "charging":
            self.release_frames += 1  # tư thế tích vừa vỡ: chờ vài frame cho chắc là thả tay thật
            if self.release_frames >= RELEASE_FRAMES:
                if self.energy >= FULL_ENERGY:
                    self.state, self.power = "firing", 1.0
                    self.fire_start, self.fire_end = t, t + FIRE_SECONDS
                    if center is not None:
                        self.origin = center
                        self.beam_angle = self.angle.update(aim(raw_angle, center[0]))
                    else:  # tay đã ra khỏi khung: bắn ngang từ chỗ quả cầu
                        self.beam_angle = 0.0 if self.origin[0] >= w / 2 else math.pi
                    self.particles.emit(self.origin, 120, fx.WHITE, speed=18)
                else:
                    self.state = "idle"
        else:
            self.energy = max(0.0, self.energy - dt * 0.6)

        if self.state == "charging":
            fx.charge_ball(layer, self.origin, 12 + 70 * self.energy, t, seed, theme)
            self.particles.implode(self.origin, 12 + 70 * self.energy, 3, fx.THEMES[theme]["core"])
            mode = "DAY! THA TAY DE BAN!" if self.energy >= FULL_ENERGY else f"TICH NANG LUONG {int(self.energy * 100)}%"
        elif self.state == "firing":
            if center is not None:  # tia bám theo tay khi tay còn trong khung hình
                self.origin = tuple(int(v) for v in fx.lerp(np.array(self.origin), np.array(center), 0.3))
                self.beam_angle = self.angle.update(aim(raw_angle, center[0]))
            progress = min(1.0, (t - self.fire_start) / BEAM_GROW)
            fade = min(1.0, (self.fire_end - t) * 2)  # tắt dần trong 0.5 s cuối
            power = (0.9 + 0.1 * math.sin(t * 9)) * fade
            fx.tapered_beam(layer, self.origin, self.beam_angle, progress, power, t, seed, theme)
            self.particles.emit(self.origin, 4, fx.THEMES[theme]["core"], speed=10, spread=0.9,
                                direction=self.beam_angle, gravity=0.0)
            self.energy = max(0.0, (self.fire_end - t) / FIRE_SECONDS)  # thanh năng lượng rút dần
            mode = f"BAN CHUONG! {self.fire_end - t:4.1f}s"
        elif self.energy > 0:
            fx.charge_ball(layer, self.origin, 12 + 70 * self.energy, t, seed, theme)  # quả cầu tắt dần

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
                if s == "peace" and prev != "peace" and t - self.transform_at > 1.0:
                    self.golden, self.transform_at = not self.golden, t
                    self.particles.emit(px(pts[8]), 120 if self.golden else 40, fx.GOLD, speed=12)
                if s == "palm":
                    ctr = np.mean([px(pts[i]) for i in (0, 5, 9, 13, 17)], axis=0)
                    size = (math.dist(px(pts[5]), px(pts[17])) * 1.45 + math.dist(px(pts[0]), px(pts[9])) * 1.1) / 2
                    c, sz = self.orb[hand].update(ctr, size)
                    fx.swirl_orb(layer, c, sz * 0.9, t, seed, self.canvas.color)
                    mode = mode or "LOC XOAY"
                else:
                    self.orb[hand].reset()
                if s == "like" and prev != "like" and t - self.last_color > 0.5:
                    self.last_color = t
                    self.canvas.next_color()
                    self.particles.emit(px(pts[4]), 30, self.canvas.color, speed=5)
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
        base = frame
        if self.golden and hair is not None:
            ramp = min(1.0, (t - self.transform_at) / 0.4)  # tóc chuyển màu dần trong 0.4 s
            base = fx.golden_hair(frame, hair[0], ramp)
            fx.hair_aura(layer, hair[1], hair[2], t, seed, self.particles, scale=2)
            mode = mode or "BIEN HINH: TOC VANG"
        self.particles.step_and_draw(layer)
        out = fx.add_glow(base, cv2.add(layer, self.canvas.layer), 1.0)  # một lượt glow chung cho nét vẽ + hiệu ứng
        since = t - self.transform_at
        if since < 0.6:  # khoảnh khắc biến hình
            out = fx.flash(out, max(0.0, 1 - since / 0.25) * 0.8)
            out = fx.shake(out, 8)
        if self.state == "firing":
            since_fire = t - self.fire_start
            out = fx.vignette(out, 0.4)
            out = fx.flash(out, max(0.0, 1 - since_fire / 0.25) * 0.8)
            out = fx.shake(out, 10 if since_fire < 0.6 else 3)  # rung mạnh lúc phát chưởng, sau đó rung nhẹ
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


def detect_hands(landmarker, frame, ts_ms):
    """MediaPipe chạy trên ảnh CHƯA lật, giống ảnh HaGRID lúc train. Trả về [(pts, khoá tay, handedness)]."""
    res = landmarker.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts_ms)
    out, seen = [], set()
    for lms, hd in zip(res.hand_landmarks, res.handedness):
        name = hd[0].category_name
        key = name if name not in seen else ("Left" if name == "Right" else "Right")
        seen.add(key)
        out.append((np.array([[p.x, p.y, p.z] for p in lms], np.float32), key, name))
    return out


class HairTracker:
    """Tách tóc cho chế độ biến hình: Face Detector + Hair Segmenter ở nửa độ phân giải (tạo khi cần)."""

    def __init__(self):
        self.seg = self.face_det = None
        self.last_ms = -1

    def compute(self, frame, t, mirror):
        """Trả về (mask cỡ frame, mask nửa độ phân giải, hộp mặt nửa độ phân giải) theo chiều hiển thị,
        hoặc None nếu không thấy mặt."""
        if self.seg is None:
            self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(ROOT / "models" / "hair_segmenter.tflite")),
                running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True))
            self.face_det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(ROOT / "models" / "face_detector.tflite")),
                running_mode=vision.RunningMode.VIDEO, min_detection_confidence=0.5))
        ms = self.last_ms = max(self.last_ms + 1, int(t * 1000))
        small = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2))
        mp_small = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        dets = self.face_det.detect_for_video(mp_small, ms).detections
        if not dets:
            return None
        b = max(dets, key=lambda d: d.bounding_box.width).bounding_box  # mặt lớn nhất = người chơi
        face = (small.shape[1] - b.origin_x - b.width if mirror else b.origin_x, b.origin_y, b.width, b.height)
        mask = self.seg.segment_for_video(mp_small, ms).confidence_masks[1].numpy_view().squeeze().astype(np.float32)
        mask = cv2.flip(mask, 1) if mirror else mask
        small_mask = fx.refine_hair(mask, face)
        return cv2.resize(small_mask, (frame.shape[1], frame.shape[0])), small_mask, face


class LivePipeline:
    """Webcam: chạy nhận diện song song với vẽ hiệu ứng để tăng FPS.

    - luồng camera: đọc khung mới nhất + chạy Hand Landmarker (~26 ms);
    - luồng tóc: tách tóc trên khung mới nhất khi đang biến hình, tối đa ~8 lần/giây, mask dùng lại cho tới lần sau;
    - luồng chính: phân loại cử chỉ, vẽ hiệu ứng, hiển thị.
    MediaPipe nhả GIL khi suy luận nên các luồng chạy song song thật.
    """

    def __init__(self, cap, width, landmarker):
        self.cap, self.width, self.landmarker = cap, width, landmarker
        self.cond = threading.Condition()
        self.latest = None      # (số thứ tự, frame, t, hands)
        self.hair = None
        self.want_hair = False  # luồng chính bật khi đang biến hình
        self.mirror = True
        self.running = True
        self.t0 = time.time()
        threading.Thread(target=self._camera_loop, daemon=True).start()
        threading.Thread(target=self._hair_loop, daemon=True).start()

    def _camera_loop(self):
        seq, last_ms = 0, -1
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (self.width, int(frame.shape[0] * self.width / frame.shape[1])))
            t = time.time() - self.t0
            last_ms = max(last_ms + 1, int(t * 1000))
            hands = detect_hands(self.landmarker, frame, last_ms)
            seq += 1
            with self.cond:
                self.latest = (seq, frame, t, hands)
                self.cond.notify_all()
        with self.cond:
            self.running = False
            self.cond.notify_all()

    def _hair_loop(self):
        tracker, done = HairTracker(), 0
        while self.running:
            with self.cond:
                self.cond.wait_for(lambda: not self.running or (self.latest and self.latest[0] > done), 0.1)
                if not self.running or not self.latest or self.latest[0] <= done:
                    continue
                done, frame, t, _ = self.latest
            if not self.want_hair:
                self.hair = None
                continue
            start = time.time()
            hair = tracker.compute(frame, t, self.mirror)
            if hair is not None:  # không thấy mặt thì giữ mask cũ
                self.hair = hair
            time.sleep(max(0.0, HAIR_INTERVAL - (time.time() - start)))

    def next(self, after_seq):
        """Chờ khung mới hơn after_seq; trả về (seq, frame, t, hands) hoặc None khi camera dừng."""
        with self.cond:
            self.cond.wait_for(lambda: not self.running or (self.latest and self.latest[0] > after_seq))
            return self.latest if self.running else None

    def stop(self):
        self.running = False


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

    # video: chạy tuần tự, thời gian theo số frame (chạy lại ra cùng kết quả); webcam: chạy song song
    live = None if is_file else LivePipeline(cap, args.width, landmarker)
    tracker, hair = HairTracker(), None
    writer, app, frame_i, seq = None, None, 0, 0
    fps_ema, last, last_t = 0.0, time.time(), None
    while True:
        if live:
            item = live.next(seq)
            if item is None:
                break
            seq, frame, t, raw_hands = item
            dt = max(1e-3, t - last_t) if last_t is not None else 1 / fps_src
            last_t = t
        else:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (args.width, int(frame.shape[0] * args.width / frame.shape[1])))
            t, dt = frame_i / fps_src, 1 / fps_src
            raw_hands = detect_hands(landmarker, frame, int(t * 1000))
        app = app or HandMagic(frame.shape)
        now = time.time()
        hands = [(pts, key, *app.classify(pts, name)) for pts, key, name in raw_hands]
        if live:
            live.want_hair, live.mirror = app.golden, mirror
            hair = live.hair if app.golden else None
        elif not app.golden:
            hair = None
        elif frame_i % 2 == 0 or hair is None:  # tách tóc cách một frame một lần, frame lẻ dùng lại mask cũ
            hair = tracker.compute(frame, t, mirror) or hair
        out = app.step(cv2.flip(frame, 1) if mirror else frame, hands, t, dt, mirror, hair)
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
                next_slot = now
            if is_file:
                writer.write(out)
            else:  # webcam: app có thể chậm hơn fps_src nên lặp khung theo thời gian thực, video không bị tua nhanh
                while next_slot <= now:
                    writer.write(out)
                    next_slot += 1 / fps_src
        if not args.headless:
            cv2.imshow("Hand Magic", out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                app.canvas.clear()
            if key == ord("m"):
                mirror = not mirror
            if key == ord("s"):
                app.want_snapshot = True
        frame_i += 1
    if live:
        live.stop()
        time.sleep(0.1)
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
