"""Hiệu ứng vẽ bằng OpenCV, tự viết, không dùng asset ngoài.

Mọi hiệu ứng sáng được vẽ lên một lớp nền đen rồi cộng vào khung hình kèm quầng sáng (add_glow),
nên chồng nhiều lớp sẽ sáng dần lên như ánh sáng thật.

Kỹ thuật tham khảo (viết lại, không chép code):
- Ashfak-Kausik/Kamehameha: tia hình côn nhiều lớp + lõi trắng, tia điện dọc thân tia, tia vươn dần,
  hướng tia theo bàn tay làm mượt bằng trung bình góc, chớp trắng + vignette khi bắn.
- vietnh1009/Naruto (Apache-2.0): hiệu ứng neo vào tâm lòng bàn tay, tỉ lệ theo cỡ bàn tay, làm mượt lerp.
"""
from __future__ import annotations

import collections
import math
import random

import cv2
import numpy as np

PALETTE = [  # BGR
    ("cyan", (255, 230, 60)),
    ("magenta", (230, 60, 255)),
    ("lime", (60, 255, 120)),
    ("orange", (40, 160, 255)),
    ("white", (255, 255, 255)),
]
BLUE_CORE = (255, 200, 80)
BLUE_EDGE = (255, 140, 20)
WHITE = (255, 255, 255)


# ---------- tiện ích ----------

def add_glow(base: np.ndarray, layer: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Cộng lớp sáng (nền đen) lên ảnh, kèm hai tầng quầng sáng mờ."""
    small = cv2.resize(layer, (layer.shape[1] // 2, layer.shape[0] // 2))  # blur ở nửa độ phân giải cho nhanh
    blur1 = cv2.resize(cv2.GaussianBlur(small, (0, 0), 4), (layer.shape[1], layer.shape[0]))
    blur2 = cv2.resize(cv2.GaussianBlur(small, (0, 0), 12), (layer.shape[1], layer.shape[0]))
    glow = cv2.addWeighted(blur1, strength, blur2, strength, 0)
    return cv2.add(cv2.add(base, glow), layer)


def lerp(a, b, k):
    return a + (b - a) * k


class Smoother:
    """Làm mượt vị trí/tỉ lệ bằng lerp như hiệu ứng neo tay của repo Naruto."""

    def __init__(self, k_pos=0.32, k_scale=0.28):
        self.k_pos, self.k_scale = k_pos, k_scale
        self.pos, self.scale = None, None

    def update(self, pos, scale):
        if self.pos is None:
            self.pos, self.scale = np.array(pos, float), float(scale)
        else:
            self.pos = lerp(self.pos, np.array(pos, float), self.k_pos)
            self.scale = lerp(self.scale, float(scale), self.k_scale)
        return (int(self.pos[0]), int(self.pos[1])), self.scale

    def reset(self):
        self.pos = self.scale = None


class AngleSmoother:
    """Trung bình góc trên vòng tròn (sin/cos) qua N frame, tránh nhảy 179° → -179°."""

    def __init__(self, n=12):
        self.hist = collections.deque(maxlen=n)

    def update(self, angle):
        self.hist.append(angle)
        s = sum(math.sin(a) for a in self.hist)
        c = sum(math.cos(a) for a in self.hist)
        return math.atan2(s, c)

    def reset(self):
        self.hist.clear()


_vignette = {}


def vignette(frame, strength, color=(255, 170, 40)):
    """Viền màu tối dần ra mép khung hình (cache mặt nạ theo kích thước)."""
    h, w = frame.shape[:2]
    if (h, w) not in _vignette:
        y, x = np.ogrid[:h, :w]
        d = np.sqrt(((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2)
        _vignette[(h, w)] = np.clip((d - 0.55) / 0.6, 0, 1).astype(np.float32)[..., None]
    m = _vignette[(h, w)] * strength
    out = frame.astype(np.float32) * (1 - m) + np.array(color, np.float32) * m
    return out.clip(0, 255).astype(np.uint8)


def flash(frame, ratio):
    if ratio <= 0:
        return frame
    return cv2.addWeighted(frame, 1 - ratio, np.full_like(frame, 255), ratio, 0)


def shake(frame, amount):
    if amount <= 0:
        return frame
    dx, dy = random.randint(-amount, amount), random.randint(-amount, amount)
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame, m, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REFLECT)


# ---------- các mảnh hiệu ứng ----------

def lightning(layer, start, angle, length, color, rng, segments=4, thick=2, branch=0.5):
    """Tia điện zig-zag, có nhánh phụ."""
    x, y = start
    for s in range(segments):
        reach = length / segments * rng.uniform(0.7, 1.3)
        a = angle + rng.uniform(-0.7, 0.7)
        nx, ny = x + math.cos(a) * reach, y + math.sin(a) * reach
        cv2.line(layer, (int(x), int(y)), (int(nx), int(ny)), color, max(1, thick - s // 2), cv2.LINE_AA)
        if rng.random() < branch:
            ba = a + rng.choice([-1, 1]) * rng.uniform(0.5, 1.1)
            bl = reach * rng.uniform(0.3, 0.7)
            cv2.line(layer, (int(x), int(y)), (int(x + math.cos(ba) * bl), int(y + math.sin(ba) * bl)),
                     color, 1, cv2.LINE_AA)
        x, y = nx, ny


class Particles:
    """Hạt sáng: bay ra (emit) hoặc hút vào tâm (implode)."""

    def __init__(self):
        self.items = []  # [x, y, vx, vy, life, max_life, color, gravity]

    def emit(self, center, n, color, speed=6.0, spread=math.pi * 2, direction=0.0, gravity=0.15):
        for _ in range(n):
            a = direction + random.uniform(-spread / 2, spread / 2)
            v = random.uniform(0.3, 1.0) * speed
            life = random.randint(10, 25)
            self.items.append([center[0], center[1], math.cos(a) * v, math.sin(a) * v, life, life, color, gravity])

    def implode(self, center, radius, n, color):
        """Hạt xuất hiện quanh vòng tròn rồi bay vào tâm (dùng lúc tích năng lượng)."""
        for _ in range(n):
            a = random.uniform(0, 2 * math.pi)
            r = radius * random.uniform(1.8, 3.0)
            x, y = center[0] + math.cos(a) * r, center[1] + math.sin(a) * r
            life = random.randint(8, 14)
            self.items.append([x, y, (center[0] - x) / life, (center[1] - y) / life, life, life, color, 0.0])

    def step_and_draw(self, layer):
        alive = []
        for p in self.items:
            p[0] += p[2]
            p[1] += p[3]
            p[3] += p[7]
            p[4] -= 1
            if p[4] > 0:
                k = p[4] / p[5]
                col = tuple(int(c * k) for c in p[6])
                cv2.circle(layer, (int(p[0]), int(p[1])), 1 + int(2 * k), col, -1, cv2.LINE_AA)
                alive.append(p)
        self.items = alive[-800:]


def charge_ball(layer, center, radius, t, seed):
    """Quả cầu năng lượng: quầng xanh, vỏ, lõi trắng, vòng nhịp đập, tia điện phân nhánh."""
    rng = random.Random(seed)
    r = max(4, int(radius))
    cv2.circle(layer, center, int(r * 1.35), (120, 60, 10), -1, cv2.LINE_AA)
    cv2.circle(layer, center, r, BLUE_EDGE, -1, cv2.LINE_AA)
    cv2.circle(layer, center, int(r * 0.72), BLUE_CORE, -1, cv2.LINE_AA)
    cv2.circle(layer, center, int(r * 0.42), WHITE, -1, cv2.LINE_AA)
    pulse = int(r * (1.25 + 0.12 * math.sin(t * 14)))
    cv2.circle(layer, center, pulse, BLUE_EDGE, 2, cv2.LINE_AA)
    for _ in range(6 + int(r / 10)):
        a = rng.uniform(0, 2 * math.pi)
        s = (center[0] + math.cos(a) * r * 0.9, center[1] + math.sin(a) * r * 0.9)
        lightning(layer, s, a, r * rng.uniform(0.6, 1.2), rng.choice([WHITE, BLUE_CORE]), rng, 3, 2, 0.6)


def tapered_beam(layer, origin, angle, progress, power, t, seed):
    """Tia chưởng hình côn: gốc hẹp ở tay, ngọn rộng, nhiều lớp + lõi trắng + tia điện dọc thân."""
    h, w = layer.shape[:2]
    rng = random.Random(seed)
    ox, oy = origin
    ca, sa = math.cos(angle), math.sin(angle)
    cp, sp = math.cos(angle + math.pi / 2), math.sin(angle + math.pi / 2)
    length = math.hypot(w, h) * progress
    tx, ty = ox + ca * length, oy + sa * length
    w0 = 10 + 10 * power
    w1 = (50 + 70 * power) * (1 + 0.06 * math.sin(t * 22))  # nhấp nháy bề rộng

    def quad(k):
        a, b = w0 * k, w1 * k
        return np.array([(ox + cp * a, oy + sp * a), (tx + cp * b, ty + sp * b),
                         (tx - cp * b, ty - sp * b), (ox - cp * a, oy - sp * a)], np.int32)

    for k, col in [(1.6, (90, 40, 5)), (1.15, (200, 100, 15)), (0.85, BLUE_EDGE), (0.55, BLUE_CORE), (0.28, WHITE)]:
        cv2.fillPoly(layer, [quad(k)], col, cv2.LINE_AA)
    for _ in range(14):  # tia điện bắn ra từ mép tia
        u = rng.uniform(0.05, 0.95)
        half = (w0 + (w1 - w0) * u) * 0.9
        side = rng.choice([-1, 1])
        bx, by = ox + ca * length * u + cp * half * side, oy + sa * length * u + sp * half * side
        lightning(layer, (bx, by), angle + side * math.pi / 2 + rng.uniform(-0.6, 0.6),
                  rng.uniform(15, 40), WHITE, rng, 2, 1, 0.4)
    charge_ball(layer, origin, (35 + 40 * power) * (1 - 0.3 * progress), t, seed + 1)


def swirl_orb(layer, center, size, t, seed, color=(255, 150, 40)):
    """Lốc xoáy năng lượng neo trên lòng bàn tay: các cánh xoắn quay quanh lõi + tia lửa quỹ đạo."""
    rng = random.Random(seed)
    cx, cy = center
    r = max(10.0, size)
    for arm in range(5):  # cánh xoắn ốc
        base = t * 9 + arm * 2 * math.pi / 5
        pts = [(cx + math.cos(base + u * 2.2) * r * u, cy + math.sin(base + u * 2.2) * r * u)
               for u in np.linspace(0.15, 1.0, 14)]
        cv2.polylines(layer, [np.array(pts, np.int32)], False, color, 3, cv2.LINE_AA)
        cv2.polylines(layer, [np.array(pts, np.int32)], False, WHITE, 1, cv2.LINE_AA)
    cv2.circle(layer, center, int(r * 1.05), color, 2, cv2.LINE_AA)
    cv2.circle(layer, center, int(r * 0.35), BLUE_CORE, -1, cv2.LINE_AA)
    cv2.circle(layer, center, int(r * 0.2), WHITE, -1, cv2.LINE_AA)
    for i in range(14):  # tia lửa bay theo quỹ đạo
        a = t * 6 + i * 2 * math.pi / 14 + rng.uniform(-0.2, 0.2)
        rr = r * rng.uniform(1.05, 1.35)
        p = (cx + math.cos(a) * rr, cy + math.sin(a) * rr)
        lightning(layer, p, a + math.pi / 2, rng.uniform(6, 16), WHITE, rng, 2, 1, 0.0)


class NeonCanvas:
    """Nét vẽ neon theo đầu ngón trỏ; nét dày khi tay chậm, mảnh khi tay nhanh."""

    def __init__(self, shape):
        self.layer = np.zeros(shape, np.uint8)
        self.prev = None
        self.color_idx = 0

    @property
    def color(self):
        return PALETTE[self.color_idx][1]

    def next_color(self):
        self.color_idx = (self.color_idx + 1) % len(PALETTE)

    def draw(self, pt):
        if self.prev is not None and math.dist(pt, self.prev) < 150:  # bỏ nét nhảy khi mất dấu tay
            thick = int(np.clip(10 - math.dist(pt, self.prev) / 8, 3, 10))
            cv2.line(self.layer, self.prev, pt, self.color, thick, cv2.LINE_AA)
        self.prev = pt

    def lift(self):
        self.prev = None

    def clear(self):
        self.layer[:] = 0
        self.prev = None

    def render(self, frame):
        return add_glow(frame, self.layer, 0.8)


# ---------- HUD ----------

def hud_text(frame, text, org, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def energy_bar(frame, level):
    h, w = frame.shape[:2]
    x0, y0, bw, bh = w - 230, 20, 200, 18
    cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + bh), (60, 60, 60), -1)
    col = (255, 200, 60) if level < 1 else (60, 255, 255)
    cv2.rectangle(frame, (x0, y0), (x0 + int(bw * min(level, 1)), y0 + bh), col, -1)
    cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + bh), (255, 255, 255), 1)
    hud_text(frame, "NANG LUONG", (x0, y0 + bh + 20), 0.5)


def legend(frame):
    lines = ["1 ngon: ve", "2 ngon: doi mau", "xoe 1 tay: loc xoay", "nam giu 1s: xoa", "like: chup anh",
             "2 nam tay sat: tich", "roi xoe 2 tay: BAN"]
    h = frame.shape[0]
    for i, s in enumerate(lines):
        hud_text(frame, s, (20, h - 60 - 22 * (len(lines) - 1 - i)), 0.5, (220, 220, 220), 1)
