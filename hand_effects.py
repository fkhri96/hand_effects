import os
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import math
import random
import time
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_selfie = mp.solutions.selfie_segmentation
HAND_LINES = list(mp_hands.HAND_CONNECTIONS)

DISPLAY_WIDTH = 860
PROCESS_WIDTH = 640
MODEL_COMPLEXITY = 1
HOLD_TIME = 0.14
MIN_FRAMES = 2
WIN = "Hand Effects"

HEART_SPAWN_INTERVAL = 0.06
HEART_MAX_PARTICLES = 90
DISCO_BEAT = 3.0

TIPS = [4, 8, 12, 16, 20]
PIPS = [2, 6, 10, 14, 18]
FINGER_NAMES = ["Jempol", "Telunjuk", "Tengah", "Manis", "Kelingking"]

PINK = (205, 150, 255)
SKY = (255, 205, 130)
MAGENTA = (255, 90, 230)
MINT = (190, 255, 200)
FIRE_ORANGE = (60, 160, 255)
ICE_CYAN = (255, 240, 140)
GOLD = (80, 220, 255)
VIOLET = (255, 110, 190)

BACKENDS = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW), ("AUTO", cv2.CAP_ANY)]
FORMATS = [None, "MJPG", "YUY2"]
SIZES = [(640, 480), (1280, 720), (1920, 1080)]
MAX_INDEX = 6

FONT = cv2.FONT_HERSHEY_SIMPLEX


def put_text(img, text, org, scale=0.5, color=(255, 255, 255), thick=1):
    x, y = int(org[0]), int(org[1])
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cv2.putText(img, text, (x + dx, y + dy), FONT, scale, (20, 12, 24), thick, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def text_w(text, scale, thick=1):
    return cv2.getTextSize(text, FONT, scale, thick)[0][0]


def mix_color(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def draw_alpha(frame, x0, y0, x1, y1, alpha, fn):
    h, w = frame.shape[:2]
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(w, int(x1) + 1), min(h, int(y1) + 1)
    if x1 <= x0 or y1 <= y0 or alpha <= 0.01:
        return
    roi = frame[y0:y1, x0:x1]
    patch = roi.copy()
    fn(patch, -x0, -y0)
    if alpha >= 0.99:
        roi[:] = patch
    else:
        roi[:] = cv2.addWeighted(patch, alpha, roi, 1 - alpha, 0)


def rounded_rect(img, x0, y0, x1, y1, r, color):
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    r = int(max(1, min(r, (x1 - x0) // 2, (y1 - y0) // 2)))
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1, cv2.LINE_AA)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


def panel(frame, x0, y0, x1, y1, r=10, color=(28, 20, 32), alpha=0.55, border=None):
    def fn(p, ox, oy):
        if border is not None:
            rounded_rect(p, x0 + ox - 1, y0 + oy - 1, x1 + ox + 1, y1 + oy + 1, r + 1, border)
        rounded_rect(p, x0 + ox, y0 + oy, x1 + ox, y1 + oy, r, color)
    draw_alpha(frame, x0 - 2, y0 - 2, x1 + 2, y1 + 2, alpha, fn)


def glow(img, sigma, scale=4):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // scale), max(1, h // scale)),
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _make_sprite(n=96):
    ys, xs = np.mgrid[-1:1:complex(n), -1:1:complex(n)]
    r = np.sqrt(xs ** 2 + ys ** 2)
    return (np.clip(1 - r, 0, 1) ** 2).astype(np.float32)


GLOW_SPRITE = _make_sprite()


def add_glow(frame, cx, cy, radius, color, strength=1.0):
    radius = int(radius)
    if radius < 3 or strength <= 0.01:
        return
    h, w = frame.shape[:2]
    x0, y0 = int(cx) - radius, int(cy) - radius
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + 2 * radius), min(h, y0 + 2 * radius)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    spr = cv2.resize(GLOW_SPRITE, (2 * radius, 2 * radius), interpolation=cv2.INTER_LINEAR)
    spr = spr[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] * strength
    add = np.clip(spr[..., None] * np.array(color, np.float32), 0, 255).astype(np.uint8)
    roi = frame[sy0:sy1, sx0:sx1]
    roi[:] = cv2.add(roi, add)


def _build_hue_lut():
    hsv = np.zeros((1, 180, 3), np.uint8)
    hsv[0, :, 0] = np.arange(180)
    hsv[0, :, 1] = 255
    hsv[0, :, 2] = 255
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]
    return [tuple(int(c) for c in px) for px in bgr]


HUE_LUT = _build_hue_lut()


def hue_color(hue):
    return HUE_LUT[int(hue) % 180]


def fit_width(img, width):
    h, w = img.shape[:2]
    if w == width:
        return img
    interp = cv2.INTER_AREA if width < w else cv2.INTER_LINEAR
    return cv2.resize(img, (width, int(h * width / w)), interpolation=interp)


class Smoother:
    def __init__(self, alpha=0.55, timeout=0.3):
        self.alpha, self.timeout, self.state = alpha, timeout, {}

    def __call__(self, key, x, y, now):
        old = self.state.get(key)
        if old is not None and now - old[2] < self.timeout:
            x = old[0] + (x - old[0]) * self.alpha
            y = old[1] + (y - old[1]) * self.alpha
        self.state[key] = (x, y, now)
        return x, y


def open_cam(index, b, f, s):
    cap = cv2.VideoCapture(index, BACKENDS[b][1])
    if not cap.isOpened():
        cap.release()
        return None
    fourcc = FORMATS[f]
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZES[s][0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZES[s][1])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def cfg_text(cfg):
    index, b, f, s = cfg
    fmt = FORMATS[f] or "default"
    return f"Kamera {index} | {BACKENDS[b][0]} | {fmt} | {SIZES[s][0]}x{SIZES[s][1]}"


def select_camera(current=None):
    index, b, f, s = current if current else (0, 0, 0, 0)
    win = "Pilih Kamera"
    cap = None
    need_open = True

    while True:
        if need_open:
            if cap is not None:
                cap.release()
            cap = open_cam(index, b, f, s)
            need_open = False

        frame = None
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                frame = None

        if frame is None:
            view = np.zeros((480, 640, 3), np.uint8)
            put_text(view, "Tidak ada gambar dari pengaturan ini",
                     (110, 240), 0.7, (90, 90, 255), 2)
        else:
            view = frame.copy()
            if view.shape[1] > 960:
                view = fit_width(view, 960)

        vh, vw = view.shape[:2]
        panel(view, 8, 8, vw - 8, 66, r=10, alpha=0.65)
        put_text(view, cfg_text((index, b, f, s)), (20, 32), 0.6, (120, 255, 140), 1)
        put_text(view, "n/p=kamera  b=backend  f=format  r=resolusi  ENTER=pakai  q=keluar",
                 (20, 54), 0.48, (235, 235, 235), 1)
        cv2.imshow(win, view)

        key = cv2.waitKey(30) & 0xFF
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            key = ord("q")

        if key in (13, 32):
            if cap is not None and frame is not None:
                cv2.destroyWindow(win)
                cv2.waitKey(1)
                return cap, (index, b, f, s)
        elif key in (ord("q"), 27):
            if cap is not None:
                cap.release()
            cv2.destroyAllWindows()
            return None, None
        elif key == ord("n"):
            index = (index + 1) % MAX_INDEX
            need_open = True
        elif key == ord("p"):
            index = (index - 1) % MAX_INDEX
            need_open = True
        elif key == ord("b"):
            b = (b + 1) % len(BACKENDS)
            need_open = True
        elif key == ord("f"):
            f = (f + 1) % len(FORMATS)
            need_open = True
        elif key == ord("r"):
            s = (s + 1) % len(SIZES)
            need_open = True


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def hand_size(lm):
    return dist(lm[0], lm[9]) + 1e-6


def fingers_up(lm):
    up = [dist(lm[4], lm[17]) > dist(lm[3], lm[17])]
    for tip, pip in zip(TIPS[1:], PIPS[1:]):
        up.append(dist(lm[tip], lm[0]) > dist(lm[pip], lm[0]))
    return up


def is_thumb_down(lm, up):
    size = hand_size(lm)
    others_folded = not any(up[1:])
    pointing_down = lm[4].y > lm[3].y > lm[2].y
    below_knuckle = lm[4].y > lm[5].y + 0.35 * size
    vertical = abs(lm[4].y - lm[2].y) > 1.0 * abs(lm[4].x - lm[2].x)
    not_touching_index = dist(lm[4], lm[8]) > 0.5 * size
    return (others_folded and pointing_down and below_knuckle
            and vertical and not_touching_index)


def is_thumb_up(lm, up):
    size = hand_size(lm)
    others_folded = not any(up[1:])
    pointing_up = lm[4].y < lm[3].y < lm[2].y
    above_knuckle = lm[4].y < lm[5].y - 0.30 * size
    vertical = abs(lm[4].y - lm[2].y) > 0.9 * abs(lm[4].x - lm[2].x)
    return others_folded and pointing_up and above_knuckle and vertical


def is_finger_heart(lm, up):
    close = dist(lm[4], lm[8]) < 0.45 * hand_size(lm)
    return close and not (up[2] or up[3] or up[4])


def is_ok_sign(lm, up):
    close = dist(lm[4], lm[8]) < 0.38 * hand_size(lm)
    return close and up[2] and up[3] and up[4]


def is_rock(lm, up):
    return up[1] and up[4] and not up[2] and not up[3]


def is_spiderman(lm, up):
    return up[0] and up[1] and up[4] and not up[2] and not up[3]


def is_peace(lm, up):
    return up[1] and up[2] and not up[3] and not up[4] and not up[0]


def is_three_claw(lm, up):
    return up[1] and up[2] and up[3] and not up[4]


def is_shaka(lm, up):
    return up[0] and up[4] and not up[1] and not up[2] and not up[3]


def is_point_up(lm, up):
    return up[1] and not up[0] and not up[2] and not up[3] and not up[4]


def is_open_palm(lm, up):
    return all(up)


def is_fist(lm, up):
    return not any(up) and not is_thumb_down(lm, up) and not is_thumb_up(lm, up)


def two_hand_heart(hands):
    if len(hands) < 2:
        return None
    a, b = hands[0], hands[1]
    ref = (hand_size(a) + hand_size(b)) / 2
    if dist(a[4], b[4]) < 0.8 * ref and dist(a[8], b[8]) < 0.8 * ref:
        cx = (a[4].x + b[4].x + a[8].x + b[8].x) / 4
        cy = (a[4].y + b[4].y + a[8].y + b[8].y) / 4
        return cx, cy
    return None


def two_hand_kamehameha(hands):
    if len(hands) < 2:
        return None
    a, b = hands[0], hands[1]
    ref = (hand_size(a) + hand_size(b)) / 2
    wrist_dist = dist(a[0], b[0])
    palm_dist = dist(a[9], b[9])
    if 0.6 * ref < palm_dist < 2.2 * ref and wrist_dist < 2.0 * ref:
        if sum(fingers_up(a)) >= 4 and sum(fingers_up(b)) >= 4:
            return (a[9].x + b[9].x) / 2, (a[9].y + b[9].y) / 2, palm_dist / ref
    return None


_t = np.linspace(0, 2 * math.pi, 48)
HEART_UNIT = np.stack([
    16 * np.sin(_t) ** 3,
    -(13 * np.cos(_t) - 5 * np.cos(2 * _t) - 2 * np.cos(3 * _t) - np.cos(4 * _t)),
], axis=1) / 16.0

PALETTE = [
    ((203, 182, 255), (140, 100, 230)),
    ((180, 140, 255), (120, 70, 220)),
    ((230, 190, 255), (170, 110, 230)),
    ((190, 205, 255), (120, 135, 235)),
    ((210, 170, 255), (150, 90, 225)),
]
DARK = (60, 30, 50)


def ease_out_back(t):
    t = max(0.0, min(1.0, t))
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2


def draw_cute_heart(img, cx, cy, size, fill, outline, alpha=1.0, rot=0.0, face=True):
    if size < 2 or alpha <= 0.01:
        return
    c, s = math.cos(rot), math.sin(rot)
    rotm = np.array([[c, s], [-s, c]])
    base = HEART_UNIT @ rotm

    def rot_pt(dx, dy):
        return dx * c - dy * s, dx * s + dy * c

    light = mix_color(fill, (255, 255, 255), 0.45)
    lighter = mix_color(fill, (255, 255, 255), 0.75)

    def fn(p, ox, oy):
        X, Y = cx + ox, cy + oy
        pts = (base * size + (X, Y)).astype(np.int32)
        cv2.fillPoly(p, [pts], fill, cv2.LINE_AA)
        for sc, shift, col in ((0.74, 0.07, light), (0.46, 0.13, lighter)):
            q = (base * size * sc + (X - size * shift, Y - size * shift)).astype(np.int32)
            cv2.fillPoly(p, [q], col, cv2.LINE_AA)
        cv2.polylines(p, [pts], True, outline, max(1, int(size / 9)), cv2.LINE_AA)
        gx, gy = rot_pt(-size * 0.5, -size * 0.35)
        cv2.ellipse(p, (int(X + gx), int(Y + gy)),
                    (max(1, int(size * 0.2)), max(1, int(size * 0.11))),
                    math.degrees(rot) - 35, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
        if face and size >= 15:
            eye_r = max(1, int(size * 0.09))
            for sx in (-1, 1):
                bx, by = rot_pt(sx * size * 0.55, size * 0.30)
                cv2.circle(p, (int(X + bx), int(Y + by)), max(1, int(size * 0.11)),
                           (150, 150, 255), -1, cv2.LINE_AA)
                ex, ey = rot_pt(sx * size * 0.32, size * 0.08)
                ex, ey = int(X + ex), int(Y + ey)
                cv2.circle(p, (ex, ey), eye_r, DARK, -1, cv2.LINE_AA)
                if size >= 24:
                    cv2.circle(p, (ex - eye_r // 3, ey - eye_r // 3),
                               max(1, eye_r // 3), (255, 255, 255), -1, cv2.LINE_AA)
            mx, my = rot_pt(0, size * 0.28)
            cv2.ellipse(p, (int(X + mx), int(Y + my)),
                        (max(1, int(size * 0.10)), max(1, int(size * 0.07))),
                        math.degrees(rot), 0, 180, DARK, max(1, int(size / 18)), cv2.LINE_AA)

    r = size * 1.3
    draw_alpha(img, cx - r, cy - r, cx + r, cy + r, alpha, fn)


def draw_sparkle(img, cx, cy, s, color, alpha=1.0):
    if s < 1 or alpha <= 0.01:
        return
    k = 0.28

    def fn(p, ox, oy):
        x, y = cx + ox, cy + oy
        pts = np.array([[x, y - s], [x + s * k, y - s * k], [x + s, y],
                        [x + s * k, y + s * k], [x, y + s], [x - s * k, y + s * k],
                        [x - s, y], [x - s * k, y - s * k]]).astype(np.int32)
        cv2.fillPoly(p, [pts], color, cv2.LINE_AA)

    draw_alpha(img, cx - s - 1, cy - s - 1, cx + s + 1, cy + s + 1, alpha, fn)


class Hearts:
    def __init__(self):
        self.particles = []
        self.rings = []
        self.last_active = -1e9

    def spawn(self, cx, cy, count, scale):
        for _ in range(count):
            fill, outline = random.choice(PALETTE)
            self.particles.append({
                "kind": "heart" if random.random() < 0.72 else "spark",
                "x": cx + random.uniform(-60, 60) * scale,
                "y": cy + random.uniform(-60, 60) * scale,
                "vx": random.uniform(-1.2, 1.2) * scale,
                "vy": random.uniform(-4.2, -2.0) * scale,
                "drag": 0.992,
                "size": random.uniform(8, 21) * scale,
                "life": random.uniform(1.0, 2.0),
                "age": 0.0,
                "phase": random.uniform(0, 6.28),
                "rot": random.uniform(-0.3, 0.3),
                "fill": fill,
                "outline": outline,
            })

    def burst(self, cx, cy, scale):
        for i in range(18):
            fill, outline = random.choice(PALETTE)
            a = i / 18 * 2 * math.pi + random.uniform(-0.2, 0.2)
            sp = random.uniform(3.5, 8.5) * scale
            self.particles.append({
                "kind": "heart" if i % 3 else "spark",
                "x": cx, "y": cy,
                "vx": math.cos(a) * sp, "vy": math.sin(a) * sp - 1.0 * scale,
                "drag": 0.93,
                "size": random.uniform(9, 18) * scale,
                "life": random.uniform(0.8, 1.4),
                "age": 0.0,
                "phase": random.uniform(0, 6.28),
                "rot": random.uniform(-0.4, 0.4),
                "fill": fill,
                "outline": outline,
            })
        self.rings.append([cx, cy, 0.0])

    def trigger(self, pts, scale, now):
        if pts:
            if now - self.last_active > 0.5:
                for (x, y, _) in pts:
                    self.burst(x, y, scale)
            self.last_active = now

    def update_draw(self, frame, big_points, scale, now, dt):
        k = dt * 30.0

        ring_alive = []
        for ring in self.rings:
            ring[2] += dt
            t = ring[2] / 0.6
            if t >= 1:
                continue
            ring_alive.append(ring)
            r = (18 + 100 * (1 - (1 - t) ** 2)) * scale
            thick = max(1, int(3 * scale * (1 - t)))

            def fn(p, ox, oy, ring=ring, r=r, thick=thick):
                cv2.circle(p, (int(ring[0] + ox), int(ring[1] + oy)), int(r),
                           (210, 160, 255), thick, cv2.LINE_AA)

            draw_alpha(frame, ring[0] - r - 4, ring[1] - r - 4,
                       ring[0] + r + 4, ring[1] + r + 4, 0.8 * (1 - t), fn)
        self.rings = ring_alive

        alive = []
        for p in self.particles:
            p["age"] += dt
            left = p["life"] - p["age"]
            if left <= 0:
                continue
            p["x"] += (p["vx"] + math.sin(p["phase"]) * 1.2 * scale) * k
            p["y"] += p["vy"] * k
            p["vx"] *= p["drag"] ** k
            p["vy"] *= p["drag"] ** k
            p["phase"] += 0.2 * k

            pop = ease_out_back(p["age"] / 0.18)
            fade = min(1.0, left / 0.45)
            s = p["size"] * pop * (0.6 + 0.4 * fade)
            if p["kind"] == "heart":
                draw_cute_heart(frame, p["x"], p["y"], s, p["fill"], p["outline"],
                                alpha=0.35 + 0.65 * fade, rot=p["rot"] + math.sin(p["phase"]) * 0.12)
            else:
                twinkle = 0.6 + 0.4 * math.sin(p["phase"] * 2)
                color = (255, 255, 255) if int(p["phase"]) % 2 == 0 else (150, 240, 255)
                draw_sparkle(frame, p["x"], p["y"], s * 0.9 * twinkle, color, alpha=fade)
            alive.append(p)
        self.particles = alive

        for (bx, by) in big_points:
            pulse = 1 + 0.12 * math.sin(now * 9)
            size = 28 * scale * pulse
            cy = by - 65 * scale
            add_glow(frame, bx, cy, size * 2.6, (170, 110, 255), 0.55 + 0.25 * pulse)
            draw_cute_heart(frame, bx, cy, size, (203, 182, 255), (140, 100, 230),
                            rot=math.sin(now * 3) * 0.08)
            for j in range(2):
                a = now * 3 + j * 3.14
                draw_sparkle(frame, bx + math.cos(a) * 55 * scale,
                             cy + math.sin(a) * 45 * scale, 7 * scale, (255, 255, 255))


class Rain:
    SPLASH_MAX = 160
    DROP_MAX = 1400

    def __init__(self):
        self.drops = []
        self.splashes = []
        self.intensity = 0.0
        self.next_bolt = 0.0
        self.bolt = None
        self.bolt_time = -10.0
        self.was_active = False
        self._vig = None
        self._vig_size = None

    @staticmethod
    def jagged(x, y, steps, step_h, spread, drift=0):
        pts = [(int(x), int(y))]
        for _ in range(steps):
            x += random.randint(-spread, spread) + drift
            y += random.randint(int(step_h * 0.6), int(step_h * 1.2))
            pts.append((int(x), int(y)))
        return pts

    def make_bolt(self, w, h):
        main = self.jagged(random.randint(int(w * 0.1), int(w * 0.9)), 0,
                           random.randint(6, 9), h / 8, max(2, int(w * 0.05)))
        paths = [main]
        for _ in range(2):
            i = random.randint(2, len(main) - 2)
            bx, by = main[i]
            paths.append(self.jagged(bx, by, random.randint(2, 4), h / 12,
                                     max(2, int(w * 0.04)),
                                     random.choice([-1, 1]) * int(w * 0.03)))
        return paths

    def vignette(self, w, h):
        if self._vig_size != (w, h):
            ys, xs = np.ogrid[:h, :w]
            d = np.sqrt(((xs - w / 2) / (w / 2)) ** 2 + ((ys - h / 2) / (h / 2)) ** 2)
            d /= math.sqrt(2)
            v = np.clip(255 * (1 - 0.65 * d ** 2), 0, 255).astype(np.uint8)
            self._vig = cv2.merge([v, v, v])
            self._vig_size = (w, h)
        return self._vig

    def render_bolt(self, w, h, S):
        layer = np.zeros((h, w, 3), np.uint8)
        for idx, pts in enumerate(self.bolt):
            k = 1.0 if idx == 0 else 0.6
            n = max(1, len(pts) - 1)
            for i in range(n):
                taper = 1.0 - 0.55 * i / n
                a, b = pts[i], pts[i + 1]
                for col, wd in (((200, 120, 40), 11), ((255, 200, 130), 5), ((255, 255, 255), 2)):
                    t = max(1, int(wd * S * k * taper))
                    cv2.line(layer, a, b, col, t, cv2.LINE_AA)
                    if t > 2:
                        cv2.circle(layer, b, t // 2, col, -1, cv2.LINE_AA)
        return cv2.add(layer, glow(layer, 5))

    def update_draw(self, frame, active, power, now, dt):
        h, w = frame.shape[:2]
        S = w / 640.0
        k = dt * 30.0
        self.intensity += ((1.0 if active else 0.0) - self.intensity) * (1 - 0.88 ** k)
        I = self.intensity

        if active:
            if not self.was_active:
                self.next_bolt = now + random.uniform(0.3, 0.8)
            n = 12 * power * k
            cnt = int(n) + (1 if random.random() < n - int(n) else 0)
            for _ in range(cnt):
                if len(self.drops) >= self.DROP_MAX:
                    break
                depth = random.random()
                self.drops.append([
                    random.uniform(0, w * 1.1), -20.0,
                    (13 + 20 * depth + random.uniform(-2, 2)) * S,
                    (10 + 28 * depth) * S,
                    h * (0.80 + 0.19 * depth) + random.uniform(-0.02, 0.02) * h,
                    depth])
            if now >= self.next_bolt:
                self.bolt = self.make_bolt(w, h)
                self.bolt_time = now
                self.next_bolt = now + random.uniform(0.7, 2.0) / power
        self.was_active = active

        if I > 0.02:
            frame = cv2.convertScaleAbs(frame, alpha=1 - 0.42 * I, beta=0)
            frame = cv2.add(frame, (70 * 0.42 * I, 40 * 0.42 * I, 15 * 0.42 * I, 0))
            vig = cv2.convertScaleAbs(self.vignette(w, h), alpha=I, beta=255 * (1 - I))
            frame = cv2.multiply(frame, vig, scale=1 / 255.0)

        streak = np.zeros_like(frame)
        alive = []
        for d in self.drops:
            x, y, speed, length, land, depth = d
            if y >= land:
                if random.random() < 0.6 and len(self.splashes) < self.SPLASH_MAX:
                    self.splashes.append([x, land, 0.0, depth])
                continue
            b = 0.45 + 0.55 * depth
            col = (int(255 * b), int(222 * b), int(170 * b))
            thick = 1 if depth < 0.6 else max(1, int(2 * S))
            cv2.line(streak, (int(x), int(y)), (int(x - 0.12 * length), int(y + length)),
                     col, thick, cv2.LINE_AA if depth > 0.5 else cv2.LINE_8)
            d[0] -= 0.12 * speed * k
            d[1] += speed * k
            alive.append(d)
        self.drops = alive

        sp_alive = []
        for sp in self.splashes:
            sp[2] += dt
            t = sp[2] / 0.35
            if t >= 1:
                continue
            sp_alive.append(sp)
            r = (4 + 14 * sp[3]) * S * (0.25 + 0.75 * t)
            a = (1 - t) * (0.4 + 0.6 * sp[3])
            col = tuple(int(c * a) for c in (255, 232, 195))
            cv2.ellipse(streak, (int(sp[0]), int(sp[1])),
                        (max(1, int(r)), max(1, int(r * 0.3))), 0, 0, 360, col, 1, cv2.LINE_AA)
            lift = math.sin(math.pi * t) * 9 * S * sp[3]
            for sgn in (-1, 1):
                cv2.circle(streak, (int(sp[0] + sgn * r * 0.7), int(sp[1] - lift)),
                           1, col, -1, cv2.LINE_AA)
        self.splashes = sp_alive
        frame = cv2.add(frame, streak)

        age = now - self.bolt_time
        if self.bolt is not None and age < 0.45:
            if age < 0.18:
                amp = 7 * S * (1 - age / 0.18)
                M = np.float32([[1, 0, random.uniform(-1, 1) * amp],
                                [0, 1, random.uniform(-1, 1) * amp]])
                frame = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            if age < 0.2 and not (0.09 < age < 0.12):
                frame = cv2.add(frame, self.render_bolt(w, h, S))
                ex, ey = self.bolt[0][-1]
                add_glow(frame, ex, ey, 120 * S, (255, 220, 180), 0.8 * (1 - age / 0.2))
            flash = (0.55 * max(0.0, 1 - age / 0.35)
                     + 0.25 * max(0.0, 1 - abs(age - 0.13) / 0.06))
            if flash > 0.01:
                frame = cv2.addWeighted(frame, 1 - flash,
                                        np.full_like(frame, (255, 245, 235)), flash, 0)
        return frame


LASER_COLORS = [(0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]


def draw_disco_ball(img, cx, cy, r, t, S):
    cx, cy, r = int(cx), int(cy), int(r)
    cv2.line(img, (cx, 0), (cx, cy - r), (210, 210, 210), max(1, int(S)), cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r, (140, 140, 140), -1, cv2.LINE_AA)
    cv2.circle(img, (cx - r // 3, cy - r // 3), int(r * 0.6), (205, 205, 205), -1, cv2.LINE_AA)
    for lat in (-0.6, -0.3, 0.0, 0.3, 0.6):
        dy = r * lat
        hc = math.sqrt(max(0.0, r * r - dy * dy))
        cv2.line(img, (int(cx - hc), int(cy + dy)), (int(cx + hc), int(cy + dy)),
                 (80, 80, 80), 1, cv2.LINE_AA)
    for i in range(12):
        a = t * 1.2 + i * (2 * math.pi / 12)
        if math.cos(a) > 0:
            dx = r * math.sin(a)
            hc = math.sqrt(max(0.0, r * r - dx * dx))
            cv2.line(img, (int(cx + dx), int(cy - hc)), (int(cx + dx), int(cy + hc)),
                     (80, 80, 80), 1, cv2.LINE_AA)
    for _ in range(5):
        a = random.uniform(0, 2 * math.pi)
        rr = random.uniform(0, r * 0.85)
        cv2.circle(img, (int(cx + math.cos(a) * rr), int(cy + math.sin(a) * rr)),
                   random.randint(1, 2), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r, (60, 60, 60), 1, cv2.LINE_AA)


class Disco:
    BARS = 28

    def __init__(self):
        self.intensity = 0.0
        self.mask = None
        self.eq = [0.0] * self.BARS
        self._grad = None
        self._grad_size = None

    def gradient(self, w, h):
        if self._grad_size != (w, h):
            col = np.linspace(255, 120, h).astype(np.uint8)
            g = np.repeat(col[:, None], w, axis=1)
            self._grad = cv2.merge([g, g, g])
            self._grad_size = (w, h)
        return self._grad

    def draw_lasers(self, img, w, h, t, power, S):
        emitters = [(0.0, 0.0), (1.0, 0.0), (0.5, 0.0)]
        if power >= 2:
            emitters += [(0.25, 0.0), (0.75, 0.0)]
        cx, cy = w / 2, h * 0.6
        length = 2 * math.hypot(w, h)
        for ei, (ex, ey) in enumerate(emitters):
            ox, oy = ex * w, ey * h
            color = LASER_COLORS[ei % len(LASER_COLORS)]
            dim = tuple(int(c * 0.35) for c in color)
            base = math.atan2(cy - oy, cx - ox)
            for k in range(5):
                ang = base + math.radians(55) * math.sin(t * 1.7 + k * 0.9 + ei * 1.3)
                p0 = (int(ox), int(oy))
                p1 = (int(ox + math.cos(ang) * length), int(oy + math.sin(ang) * length))
                cv2.line(img, p0, p1, dim, max(1, int(7 * S)), cv2.LINE_AA)
                cv2.line(img, p0, p1, color, max(1, int(2 * S)), cv2.LINE_AA)

    def update_draw(self, frame, active, power, mask, now, dt):
        h, w = frame.shape[:2]
        S = w / 640.0
        k = dt * 30.0
        self.intensity += ((1.0 if active else 0.0) - self.intensity) * (1 - 0.85 ** k)
        I = self.intensity
        if I < 0.02:
            self.mask = None
            return frame
        t = now
        beat = (t * DISCO_BEAT) % 1.0
        pulse = (1.0 - beat) ** 3

        bg = cv2.convertScaleAbs(frame, alpha=0.36)

        layer = np.zeros_like(frame)
        n = 7
        for i in range(n):
            color = hue_color(t * 80 + i * 25)
            x0 = (i + 0.5) * w / n
            angle = math.sin(t * 2.2 + i * 1.3) * 0.7
            x1 = x0 + math.tan(angle) * h
            pts = np.array([[x0 - 8 * S, 0], [x0 + 8 * S, 0],
                            [x1 + 110 * S, h], [x1 - 110 * S, h]], dtype=np.int32)
            cv2.fillPoly(layer, [pts], color)
        for i in range(14):
            a = t * 0.7 + i * (2 * math.pi / 14)
            rr = 0.18 + 0.32 * ((i * 0.618) % 1.0)
            sx = w * 0.5 + math.cos(a) * rr * w
            sy = h * 0.42 + math.sin(a * 1.3) * rr * h * 0.8
            cv2.circle(layer, (int(sx), int(sy)), int((9 + 6 * pulse) * S),
                       hue_color(t * 70 + i * 13), -1, cv2.LINE_AA)
        layer = cv2.multiply(layer, self.gradient(w, h), scale=1 / 255.0)
        layer = cv2.add(layer, glow(layer, 5))
        bg = cv2.add(bg, cv2.convertScaleAbs(layer, alpha=0.5 + 0.35 * pulse))

        fx = np.zeros_like(frame)
        bw = w / self.BARS
        for i in range(self.BARS):
            target = (0.6 * abs(math.sin(t * 3 + i * 0.7)) + 0.4 * random.random()) \
                     * (0.4 + 0.6 * pulse)
            self.eq[i] += (target - self.eq[i]) * 0.35
            bh = int(self.eq[i] * h * 0.22) + 2
            col = hue_color(i * 180 / self.BARS + t * 40)
            x0, x1 = int(i * bw + 2 * S), int((i + 1) * bw - 2 * S)
            cv2.rectangle(fx, (x0, h - bh), (x1, h), col, -1)
            cv2.rectangle(fx, (x0, h - bh), (x1, h - bh + max(1, int(3 * S))),
                          (255, 255, 255), -1)
        self.draw_lasers(fx, w, h, t, power, S)
        bg = cv2.add(bg, cv2.add(fx, glow(fx, 4)))

        add_glow(bg, w / 2, 34 * S, 80 * S, (255, 255, 255), 0.45 + 0.4 * pulse)
        draw_disco_ball(bg, w / 2, 34 * S, 20 * S, t, S)

        if beat < 0.08:
            bg = cv2.convertScaleAbs(bg, alpha=0.82, beta=255 * 0.18)

        for _ in range(20):
            cv2.circle(bg, (random.randint(0, w - 1), random.randint(0, h - 1)),
                       random.randint(1, 3), (255, 255, 255), -1)

        out = bg
        if mask is not None:
            m = cv2.resize(mask.astype(np.float32), (max(8, w // 4), max(8, h // 4)),
                           interpolation=cv2.INTER_AREA)
            if self.mask is None or self.mask.shape != m.shape:
                self.mask = m
            else:
                self.mask = cv2.addWeighted(self.mask, 0.45, m, 0.55, 0)
            soft = np.clip((self.mask - 0.35) / 0.3, 0, 1)
            outer = cv2.GaussianBlur(soft, (0, 0), 2.5)
            halo = np.clip(outer * 1.5, 0, 1) * (1 - soft)
            col = np.array(hue_color(t * 90 + 60), np.float32) * (0.55 + 0.45 * pulse)
            halo_img = (halo[..., None] * col).astype(np.uint8)
            bg = cv2.add(bg, cv2.resize(halo_img, (w, h), interpolation=cv2.INTER_LINEAR))

            wash = np.empty_like(frame)
            wash[:] = hue_color(t * 60)
            person = cv2.addWeighted(frame, 0.85, wash, 0.15, 0)
            a8 = cv2.resize((soft * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
            a3 = cv2.cvtColor(a8, cv2.COLOR_GRAY2BGR)
            out = cv2.add(cv2.multiply(person, a3, scale=1 / 255.0),
                          cv2.multiply(bg, 255 - a3, scale=1 / 255.0))
        return cv2.addWeighted(frame, 1 - I, out, I, 0)


class FingerMagic:
    def __init__(self):
        self.particles = []
        self.shockwaves = []
        self.trails = {}
        self.last_burst = {}

    def add_particle(self, x, y, vx, vy, size, life, col1, col2, kind="orb", drag=0.96, grav=0.0):
        if len(self.particles) > 650:
            return
        self.particles.append({
            "x": x, "y": y, "vx": vx, "vy": vy,
            "size": size, "life": life, "age": 0.0,
            "col1": col1, "col2": col2, "kind": kind,
            "drag": drag, "grav": grav,
            "phase": random.uniform(0, 6.28),
            "ang": random.uniform(0, 6.28)
        })

    def trigger_shockwave(self, key, x, y, color, max_r, now):
        if now - self.last_burst.get(key, -10) > 0.65:
            self.shockwaves.append({"x": x, "y": y, "age": 0.0, "dur": 0.55, "col": color, "max_r": max_r})
            self.last_burst[key] = now

    def emit_fire(self, x, y, S, count=4):
        for _ in range(count):
            a = random.uniform(-math.pi * 0.8, -math.pi * 0.2)
            sp = random.uniform(1.5, 5.0) * S
            self.add_particle(
                x + random.uniform(-10, 10) * S,
                y + random.uniform(-6, 6) * S,
                math.cos(a) * sp, math.sin(a) * sp - 2.0 * S,
                random.uniform(7, 16) * S, random.uniform(0.35, 0.75),
                (255, 255, 200), (20, 80, 255), kind="fire", drag=0.95, grav=-0.12 * S
            )

    def emit_ice(self, x, y, S, count=4):
        for _ in range(count):
            a = random.uniform(0, 2 * math.pi)
            sp = random.uniform(1.0, 4.2) * S
            self.add_particle(
                x + random.uniform(-12, 12) * S,
                y + random.uniform(-12, 12) * S,
                math.cos(a) * sp, math.sin(a) * sp + 0.8 * S,
                random.uniform(5, 11) * S, random.uniform(0.5, 1.1),
                (255, 255, 255), (255, 210, 90), kind="crystal", drag=0.94, grav=0.06 * S
            )

    def emit_neon_trail(self, key, x, y, S, now):
        pts = self.trails.setdefault(key, [])
        pts.append((x, y, now, hue_color(now * 160)))
        if len(pts) > 22:
            pts.pop(0)

    def draw_shield(self, frame, cx, cy, r, now, S):
        r = max(20, r)
        add_glow(frame, cx, cy, r * 1.45, (255, 190, 60), 0.45)

        def fn(p, ox, oy):
            X, Y = int(cx + ox), int(cy + oy)
            for ring_i, mult in enumerate((1.0, 0.76, 0.52)):
                rr = int(r * mult)
                col = (255, 230, 110) if ring_i != 1 else (120, 220, 255)
                cv2.circle(p, (X, Y), rr, col, max(1, int(2 * S)), cv2.LINE_AA)
                segs = 6 + ring_i * 6
                rot = now * (1.8 if ring_i % 2 == 0 else -2.4)
                for s in range(segs):
                    ang = rot + s * (2 * math.pi / segs)
                    p1 = (int(X + math.cos(ang) * rr * 0.88), int(Y + math.sin(ang) * rr * 0.88))
                    p2 = (int(X + math.cos(ang) * rr * 1.06), int(Y + math.sin(ang) * rr * 1.06))
                    cv2.line(p, p1, p2, (255, 255, 255), max(1, int(1.5 * S)), cv2.LINE_AA)
            pts = []
            for i in range(6):
                ang = now * 1.2 + i * math.pi / 3
                pts.append([int(X + math.cos(ang) * r * 0.76), int(Y + math.sin(ang) * r * 0.76)])
            cv2.polylines(p, [np.array(pts, np.int32)], True, (255, 255, 220), max(1, int(1.5 * S)), cv2.LINE_AA)

        pad = r * 1.2
        draw_alpha(frame, cx - pad, cy - pad, cx + pad, cy + pad, 0.85, fn)

    def draw_energy_orb(self, frame, cx, cy, r, now, S, col_core=(255, 255, 255), col_outer=(255, 180, 40)):
        pulse = 1.0 + 0.14 * math.sin(now * 18)
        rr = r * pulse
        add_glow(frame, cx, cy, rr * 2.6, col_outer, 0.85)
        add_glow(frame, cx, cy, rr * 1.2, col_core, 0.95)
        for i in range(6):
            a0 = now * 7 + i * 1.05
            pts = []
            for step in range(6):
                rad = rr * (0.3 + step * 0.22)
                ang = a0 + math.sin(now * 15 + step + i) * 0.45
                pts.append((int(cx + math.cos(ang) * rad), int(cy + math.sin(ang) * rad)))
            cv2.polylines(frame, [np.array(pts, np.int32)], False, col_core, max(1, int(2 * S)), cv2.LINE_AA)
        cv2.circle(frame, (int(cx), int(cy)), max(4, int(rr * 0.42)), (255, 255, 255), -1, cv2.LINE_AA)

    def draw_spider_web(self, frame, x0, y0, x1, y1, now, S):
        dx, dy = x1 - x0, y1 - y0
        dist_len = math.hypot(dx, dy)
        if dist_len < 10:
            return
        nx, ny = -dy / dist_len, dx / dist_len
        for strand in (-1, 0, 1):
            pts = []
            steps = 14
            for i in range(steps + 1):
                t = i / steps
                wave = math.sin(t * math.pi * 3 + now * 10 + strand) * 7 * S * math.sin(t * math.pi)
                offset = strand * 8 * S * math.sin(t * math.pi) + wave
                px = x0 + dx * t + nx * offset
                py = y0 + dy * t + ny * offset
                pts.append((int(px), int(py)))
            col = (255, 255, 255) if strand == 0 else (235, 220, 255)
            thick = max(1, int((2.5 if strand == 0 else 1.2) * S))
            cv2.polylines(frame, [np.array(pts, np.int32)], False, col, thick, cv2.LINE_AA)

    def draw_laser_beam(self, frame, x0, y0, x1, y1, color, now, S):
        add_glow(frame, x0, y0, 24 * S, color, 0.8)
        add_glow(frame, x1, y1, 35 * S, color, 0.9)
        cv2.line(frame, (int(x0), int(y0)), (int(x1), int(y1)), color, max(2, int(9 * S)), cv2.LINE_AA)
        cv2.line(frame, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 255), max(1, int(3 * S)), cv2.LINE_AA)
        for _ in range(3):
            t = random.random()
            px = x0 + (x1 - x0) * t + random.uniform(-6, 6) * S
            py = y0 + (y1 - y0) * t + random.uniform(-6, 6) * S
            draw_sparkle(frame, px, py, random.uniform(4, 9) * S, (255, 255, 255), 0.9)

    def draw_claw_slashes(self, frame, tips, dir_vec, now, S):
        ux, uy = dir_vec
        for tx, ty in tips:
            x1 = tx + ux * 95 * S
            y1 = ty + uy * 95 * S
            pts = np.array([
                [int(tx - uy * 5 * S), int(ty + ux * 5 * S)],
                [int(x1), int(y1)],
                [int(tx + uy * 5 * S), int(ty - ux * 5 * S)]
            ], np.int32)
            cv2.fillPoly(frame, [pts], (90, 220, 255), cv2.LINE_AA)
            cv2.line(frame, (int(tx), int(ty)), (int(x1), int(y1)), (255, 255, 255), max(1, int(2 * S)), cv2.LINE_AA)
            add_glow(frame, tx, ty, 20 * S, (60, 190, 255), 0.6)

    def update_draw(self, frame, now, dt, S):
        k = dt * 30.0

        for key in list(self.trails.keys()):
            pts = [p for p in self.trails[key] if now - p[2] < 0.45]
            self.trails[key] = pts
            if len(pts) >= 2:
                for i in range(1, len(pts)):
                    age_ratio = 1.0 - (now - pts[i][2]) / 0.45
                    thick = max(1, int(8 * S * age_ratio))
                    cv2.line(frame, (int(pts[i - 1][0]), int(pts[i - 1][1])),
                             (int(pts[i][0]), int(pts[i][1])), pts[i][3], thick, cv2.LINE_AA)
                    if i == len(pts) - 1:
                        add_glow(frame, pts[i][0], pts[i][1], 24 * S, pts[i][3], 0.8)

        sw_alive = []
        for sw in self.shockwaves:
            sw["age"] += dt
            t = sw["age"] / sw["dur"]
            if t >= 1.0:
                continue
            sw_alive.append(sw)
            r = sw["max_r"] * (1 - (1 - t) ** 3)
            thick = max(1, int(5 * S * (1 - t)))

            def fn(p, ox, oy, sw=sw, r=r, thick=thick):
                cv2.circle(p, (int(sw["x"] + ox), int(sw["y"] + oy)), int(r), sw["col"], thick, cv2.LINE_AA)

            draw_alpha(frame, sw["x"] - r - 6, sw["y"] - r - 6,
                       sw["x"] + r + 6, sw["y"] + r + 6, 0.85 * (1 - t), fn)
        self.shockwaves = sw_alive

        alive = []
        for p in self.particles:
            p["age"] += dt
            if p["age"] >= p["life"]:
                continue
            t = p["age"] / p["life"]
            p["x"] += p["vx"] * k
            p["y"] += p["vy"] * k
            p["vx"] *= p["drag"] ** k
            p["vy"] = p["vy"] * (p["drag"] ** k) + p["grav"] * k
            p["ang"] += 0.15 * k

            col = mix_color(p["col1"], p["col2"], t)
            alpha = 1.0 - t ** 1.6
            sz = p["size"] * (1.0 - 0.5 * t)

            if p["kind"] == "fire":
                add_glow(frame, p["x"], p["y"], sz * 1.4, col, 0.45 * alpha)
                cv2.circle(frame, (int(p["x"]), int(p["y"])), max(1, int(sz * 0.55)), col, -1, cv2.LINE_AA)
            elif p["kind"] == "crystal":
                draw_sparkle(frame, p["x"], p["y"], sz, col, alpha)
            else:
                cv2.circle(frame, (int(p["x"]), int(p["y"])), max(1, int(sz * 0.5)), col, -1, cv2.LINE_AA)
            alive.append(p)
        self.particles = alive


def hands_glow(frame, items, S):
    if not items:
        return
    h, w = frame.shape[:2]
    layer = np.zeros_like(frame)
    for lm, color in items:
        pts = [(int(p.x * w), int(p.y * h)) for p in lm]
        for a, b in HAND_LINES:
            cv2.line(layer, pts[a], pts[b], color, max(2, int(6 * S)), cv2.LINE_AA)
    frame[:] = cv2.add(frame, cv2.convertScaleAbs(glow(layer, 2.5, scale=6), alpha=1.5))


def draw_hand(frame, lm, S, color):
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in HAND_LINES:
        cv2.line(frame, pts[a], pts[b], (35, 22, 38), max(2, int(5 * S)), cv2.LINE_AA)
    for a, b in HAND_LINES:
        cv2.line(frame, pts[a], pts[b], color, max(1, int(2.5 * S)), cv2.LINE_AA)
    for i, p in enumerate(pts):
        r = max(2, int((5 if i in TIPS else 3) * S))
        cv2.circle(frame, p, r + 1, (35, 22, 38), -1, cv2.LINE_AA)
        cv2.circle(frame, p, r, (255, 255, 255) if i in TIPS else color, -1, cv2.LINE_AA)


def draw_label(frame, text, sub, x, y, color, S):
    h, w = frame.shape[:2]
    sc = 0.5 * S
    tw = text_w(text, sc)
    pw, ph = tw + int(30 * S), int(24 * S)
    x0 = int(min(max(4, x - pw / 2), w - pw - 4))
    y0 = int(min(max(4, y), h - ph - int(90 * S)))
    panel(frame, x0, y0, x0 + pw, y0 + ph, r=ph // 2, alpha=0.7, border=color)
    cv2.circle(frame, (x0 + int(12 * S), y0 + ph // 2), max(2, int(4 * S)), color, -1, cv2.LINE_AA)
    put_text(frame, text, (x0 + int(22 * S), y0 + int(ph * 0.68)), sc, (255, 255, 255))
    if sub:
        put_text(frame, sub, (x0 + int(6 * S), y0 + ph + int(16 * S)), 0.4 * S, (255, 240, 150))


def icon_heart(img, cx, cy, s, color):
    cv2.fillPoly(img, [(HEART_UNIT * s + (cx, cy)).astype(np.int32)], color, cv2.LINE_AA)


BOLT_UNIT = np.array([[0.25, -1.0], [-0.55, 0.15], [-0.05, 0.15],
                      [-0.3, 1.0], [0.6, -0.25], [0.08, -0.25]])


def icon_bolt(img, cx, cy, s, color):
    cv2.fillPoly(img, [(BOLT_UNIT * s + (cx, cy)).astype(np.int32)], color, cv2.LINE_AA)


def icon_star(img, cx, cy, s, color):
    k = 0.28
    pts = np.array([[cx, cy - s], [cx + s * k, cy - s * k], [cx + s, cy],
                    [cx + s * k, cy + s * k], [cx, cy + s], [cx - s * k, cy + s * k],
                    [cx - s, cy], [cx - s * k, cy - s * k]]).astype(np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_AA)


def icon_flame(img, cx, cy, s, color):
    pts = np.array([
        [cx, cy - s], [cx + s * 0.65, cy], [cx + s * 0.35, cy + s],
        [cx - s * 0.35, cy + s], [cx - s * 0.65, cy]
    ]).astype(np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_AA)


def icon_shield(img, cx, cy, s, color):
    cv2.circle(img, (int(cx), int(cy)), int(s * 0.85), color, 2, cv2.LINE_AA)
    cv2.circle(img, (int(cx), int(cy)), int(s * 0.45), color, 1, cv2.LINE_AA)


CHIPS = [
    ("heart", "Love", "hati 1/2 tangan", PINK, icon_heart),
    ("rain", "Badai", "jempol bawah", SKY, icon_bolt),
    ("disco", "Disko", "gestur metal", MAGENTA, icon_star),
    ("fire", "Api/Es", "telunjuk / peace", FIRE_ORANGE, icon_flame),
    ("magic", "Sihir", "5 jari / kepal / OK", GOLD, icon_shield),
]


def draw_hud(frame, S, active, show_help, fps, toast_text, toast_alpha):
    h, w = frame.shape[:2]
    pad, gap = int(6 * S), int(5 * S)
    ch = int(34 * S)
    cols = len(CHIPS)
    cw = (w - 2 * pad - (cols - 1) * gap) // cols
    y0 = h - pad - ch - (int(16 * S) if show_help else 0)
    for i, (key, name, hint, color, icon) in enumerate(CHIPS):
        x0 = pad + i * (cw + gap)
        on = active.get(key, False)
        if on:
            panel(frame, x0, y0, x0 + cw, y0 + ch, r=int(9 * S),
                  color=mix_color(color, (25, 15, 30), 0.55), alpha=0.88, border=color)
        else:
            panel(frame, x0, y0, x0 + cw, y0 + ch, r=int(9 * S), alpha=0.5)
        icon_col = color if on else mix_color(color, (110, 110, 110), 0.6)
        icon(frame, x0 + int(15 * S), y0 + ch // 2, 7 * S, icon_col)
        put_text(frame, name, (x0 + int(28 * S), y0 + int(14 * S)), 0.44 * S,
                 (255, 255, 255) if on else (185, 185, 185))
        put_text(frame, hint, (x0 + int(28 * S), y0 + int(27 * S)), 0.32 * S,
                 (235, 235, 235) if on else (150, 150, 150))
    if show_help:
        put_text(frame, "f=layar penuh  +/-=ukuran  c=kamera  s=rangka  p=foto  h=bantuan  q=keluar",
                 (pad + 2, h - pad - int(2 * S)), 0.38 * S, (210, 210, 210))
        put_text(frame, f"{fps:.0f} FPS", (int(10 * S), int(20 * S)), 0.45 * S, (210, 255, 210))
    if toast_text and toast_alpha > 0.02:
        tw = text_w(toast_text, 0.5 * S)
        x0 = (w - tw) // 2 - int(14 * S)
        panel(frame, x0, int(12 * S), x0 + tw + int(28 * S), int(42 * S), r=int(14 * S),
              alpha=0.75 * toast_alpha, border=MINT)
        if toast_alpha > 0.5:
            put_text(frame, toast_text, (x0 + int(14 * S), int(32 * S)), 0.5 * S, (255, 255, 255))


GESTURE_COLORS = {
    "Love": PINK,
    "Love 2 tangan": PINK,
    "Jempol bawah": SKY,
    "Api": FIRE_ORANGE,
    "Es": ICE_CYAN,
    "Perisai Sihir": GOLD,
    "Bola Energi": FIRE_ORANGE,
    "Jaring Laba-laba": VIOLET,
    "Cakar Energi": GOLD,
    "Laser Mata/Jari": MAGENTA,
    "Portal": GOLD,
    "Kamehameha": ICE_CYAN,
    "Jempol Atas": MINT,
}


def main():
    cap, cfg = select_camera()
    if cap is None:
        return

    rain, hearts, disco, magic = Rain(), Hearts(), Disco(), FingerMagic()
    smooth = Smoother()
    NEVER = -1e9
    last_seen = {"rain": NEVER, "heart": NEVER, "disco": NEVER, "fire": NEVER, "magic": NEVER}
    streak = {"rain": 0, "heart": 0, "disco": 0, "fire": 0, "magic": 0}
    power = {"rain": 1, "heart": 1, "disco": 1, "fire": 1, "magic": 1}

    display_width = DISPLAY_WIDTH
    need_resize = True
    fullscreen = False
    show_help = True
    show_skeleton = True
    shot_pending = False
    toast = ("", NEVER)
    shown = False
    fails = 0
    fps = 0.0
    next_heart = 0.0
    prev = time.perf_counter()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    def change_camera():
        nonlocal cap, cfg
        cap.release()
        new_cap, new_cfg = select_camera(cfg)
        if new_cap is None:
            return False
        cap, cfg = new_cap, new_cfg
        return True

    with mp_hands.Hands(max_num_hands=2,
                        model_complexity=MODEL_COMPLEXITY,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5) as hands, \
            mp_selfie.SelfieSegmentation(model_selection=1) as selfie:
        while True:
            ok, raw = cap.read()
            if not ok:
                fails += 1
                if fails > 30:
                    view = np.zeros((480, 640, 3), np.uint8)
                    put_text(view, "Kamera tidak mengirim gambar", (110, 225), 0.8, (90, 90, 255), 2)
                    put_text(view, "c = ganti kamera    q = keluar", (150, 265), 0.6, (255, 255, 255))
                    cv2.imshow(WIN, view)
                    shown = True
                key = cv2.waitKey(10) & 0xFF
                if key == ord("q") or (shown and cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1):
                    break
                if key == ord("c") and not change_camera():
                    return
                continue
            fails = 0

            raw = cv2.flip(raw, 1)
            fh, fw = raw.shape[:2]

            small = fit_width(raw, PROCESS_WIDTH) if fw > PROCESS_WIDTH else raw
            frame = fit_width(raw, display_width)
            h, w = frame.shape[:2]
            S = w / 640.0

            now = time.perf_counter()
            dt = min(0.1, max(0.001, now - prev))
            prev = now
            fps = 1.0 / dt if fps == 0 else fps + (1.0 / dt - fps) * 0.1

            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = hands.process(rgb)

            counts = {"rain": 0, "heart": 0, "disco": 0, "fire": 0, "magic": 0}
            heart_pts = []
            big_pts = []
            hand_info = []
            active_actions = []

            if res.multi_hand_landmarks:
                hand_list = [hd.landmark for hd in res.multi_hand_landmarks]
                center = two_hand_heart(hand_list)
                kame = two_hand_kamehameha(hand_list) if not center else None

                for i, hand in enumerate(res.multi_hand_landmarks):
                    lm = hand.landmark
                    side = res.multi_handedness[i].classification[0].label
                    side_id = "Kiri" if side == "Left" else "Kanan"
                    up = fingers_up(lm)

                    gesture = ""
                    if center:
                        counts["heart"] += 1
                        gesture = "Love 2 tangan"
                    elif kame:
                        counts["magic"] += 1
                        gesture = "Kamehameha"
                    elif is_finger_heart(lm, up):
                        counts["heart"] += 1
                        px, py = smooth(side_id + "_heart", (lm[4].x + lm[8].x) / 2 * w,
                                        (lm[4].y + lm[8].y) / 2 * h, now)
                        heart_pts.append((px, py, 2))
                        big_pts.append((px, py))
                        gesture = "Love"
                    elif is_thumb_down(lm, up):
                        counts["rain"] += 1
                        gesture = "Jempol bawah"
                    elif is_rock(lm, up):
                        counts["disco"] += 1
                        gesture = "Metal"
                    elif is_spiderman(lm, up):
                        counts["magic"] += 1
                        gesture = "Jaring Laba-laba"
                        wx, wy = lm[9].x * w, lm[9].y * h
                        ix, iy = lm[8].x * w, lm[8].y * h
                        dx, dy = ix - lm[5].x * w, iy - lm[5].y * h
                        norm = math.hypot(dx, dy) + 1e-6
                        tx, ty = wx + (dx / norm) * 260 * S, wy + (dy / norm) * 260 * S
                        active_actions.append(("web", (wx, wy, tx, ty)))
                    elif is_ok_sign(lm, up):
                        counts["magic"] += 1
                        gesture = "Portal"
                        px, py = smooth(side_id + "_ok", (lm[4].x + lm[8].x) / 2 * w,
                                        (lm[4].y + lm[8].y) / 2 * h, now)
                        active_actions.append(("portal", (px, py)))
                    elif is_open_palm(lm, up):
                        counts["magic"] += 1
                        gesture = "Perisai Sihir"
                        px, py = smooth(side_id + "_palm", lm[9].x * w, lm[9].y * h, now)
                        rad = hand_size(lm) * w * 1.15
                        active_actions.append(("shield", (px, py, rad)))
                    elif is_fist(lm, up):
                        counts["magic"] += 1
                        gesture = "Bola Energi"
                        px, py = smooth(side_id + "_fist", lm[9].x * w, lm[9].y * h, now)
                        active_actions.append(("orb", (px, py, side_id)))
                    elif is_peace(lm, up):
                        counts["fire"] += 1
                        gesture = "Es"
                        p1 = (lm[8].x * w, lm[8].y * h)
                        p2 = (lm[12].x * w, lm[12].y * h)
                        active_actions.append(("ice", (p1, p2)))
                    elif is_point_up(lm, up):
                        counts["fire"] += 1
                        gesture = "Api"
                        px, py = smooth(side_id + "_pt", lm[8].x * w, lm[8].y * h, now)
                        active_actions.append(("fire", (px, py, side_id)))
                    elif is_three_claw(lm, up):
                        counts["magic"] += 1
                        gesture = "Cakar Energi"
                        tips = [(lm[8].x * w, lm[8].y * h), (lm[12].x * w, lm[12].y * h), (lm[16].x * w, lm[16].y * h)]
                        dx, dy = lm[12].x - lm[9].x, lm[12].y - lm[9].y
                        norm = math.hypot(dx, dy) + 1e-6
                        active_actions.append(("claw", (tips, (dx / norm, dy / norm))))
                    elif is_shaka(lm, up):
                        counts["magic"] += 1
                        gesture = "Laser Mata/Jari"
                        p0 = (lm[4].x * w, lm[4].y * h)
                        p1 = (lm[20].x * w, lm[20].y * h)
                        active_actions.append(("laser", (p0, p1)))
                    elif is_thumb_up(lm, up):
                        counts["magic"] += 1
                        gesture = "Jempol Atas"
                        px, py = lm[4].x * w, lm[4].y * h
                        active_actions.append(("gold", (px, py)))

                    hand_info.append((lm, side_id, up, gesture))

                if center:
                    cxp, cyp = smooth("dua", center[0] * w, center[1] * h, now)
                    heart_pts.append((cxp, cyp, 4))
                    big_pts.append((cxp, cyp))
                elif kame:
                    kx, ky = smooth("kame", kame[0] * w, kame[1] * h, now)
                    active_actions.append(("kame", (kx, ky, kame[2])))

            for k, c in counts.items():
                streak[k] = streak[k] + 1 if c > 0 else 0
                if streak[k] >= MIN_FRAMES:
                    last_seen[k] = now
                    power[k] = min(2, c)
            if streak["heart"] < MIN_FRAMES:
                heart_pts, big_pts = [], []

            mask = None
            if now - last_seen["disco"] < HOLD_TIME or disco.intensity > 0.05:
                try:
                    mask = selfie.process(rgb).segmentation_mask
                except Exception:
                    mask = None

            frame = rain.update_draw(frame, now - last_seen["rain"] < HOLD_TIME,
                                     power["rain"], now, dt)
            frame = disco.update_draw(frame, now - last_seen["disco"] < HOLD_TIME,
                                      power["disco"], mask, now, dt)

            for act_type, data in active_actions:
                if act_type == "shield":
                    magic.draw_shield(frame, data[0], data[1], data[2], now, S)
                elif act_type == "portal":
                    magic.draw_shield(frame, data[0], data[1], 32 * S, now * 1.8, S)
                    magic.emit_ice(data[0], data[1], S, count=2)
                elif act_type == "orb":
                    magic.draw_energy_orb(frame, data[0], data[1], 24 * S, now, S)
                    magic.trigger_shockwave(data[2] + "_orb", data[0], data[1], (100, 210, 255), 110 * S, now)
                elif act_type == "kame":
                    rad = max(28, 36 * data[2]) * S
                    magic.draw_energy_orb(frame, data[0], data[1], rad, now, S,
                                          col_core=(255, 255, 255), col_outer=(255, 220, 70))
                elif act_type == "fire":
                    magic.emit_fire(data[0], data[1], S, count=5)
                    magic.emit_neon_trail(data[2] + "_trail", data[0], data[1], S, now)
                elif act_type == "ice":
                    magic.emit_ice(data[0][0], data[0][1], S, count=3)
                    magic.emit_ice(data[1][0], data[1][1], S, count=3)
                    cv2.line(frame, (int(data[0][0]), int(data[0][1])),
                             (int(data[1][0]), int(data[1][1])), (255, 245, 180), max(1, int(2 * S)), cv2.LINE_AA)
                elif act_type == "web":
                    magic.draw_spider_web(frame, data[0], data[1], data[2], data[3], now, S)
                elif act_type == "claw":
                    magic.draw_claw_slashes(frame, data[0], data[1], now, S)
                elif act_type == "laser":
                    magic.draw_laser_beam(frame, data[0][0], data[0][1], data[1][0], data[1][1], MAGENTA, now, S)
                elif act_type == "gold":
                    add_glow(frame, data[0], data[1], 30 * S, GOLD, 0.75)
                    draw_sparkle(frame, data[0], data[1] - 18 * S, 12 * S, (255, 255, 220), 0.95)

            magic.update_draw(frame, now, dt, S)

            if show_skeleton:
                colors = []
                for lm, side_id, up, gesture in hand_info:
                    colors.append(hue_color(now * 90) if gesture == "Metal" else
                                  GESTURE_COLORS.get(gesture, MINT))
                hands_glow(frame, [(info[0], c) for info, c in zip(hand_info, colors)
                                   if info[3]], S)
                for (lm, side_id, up, gesture), color in zip(hand_info, colors):
                    draw_hand(frame, lm, S, color)
                    text = f"{side_id}: {sum(up)} jari" + (f" | {gesture}" if gesture else "")
                    names = ", ".join(FINGER_NAMES[j] for j, v in enumerate(up) if v)
                    draw_label(frame, text, names, lm[0].x * w, lm[0].y * h + 22 * S, color, S)

            hearts.trigger(heart_pts, S, now)
            if (heart_pts and now >= next_heart
                    and len(hearts.particles) < HEART_MAX_PARTICLES):
                for (hx, hy, cnt) in heart_pts:
                    hearts.spawn(hx, hy, cnt, S)
                next_heart = now + HEART_SPAWN_INTERVAL
            hearts.update_draw(frame, big_pts, S, now, dt)

            if shot_pending:
                name = datetime.now().strftime("hand_effects_%Y%m%d_%H%M%S.png")
                saved = cv2.imwrite(name, frame)
                toast = (f"Foto tersimpan: {name}" if saved else "Gagal menyimpan foto", now)
                shot_pending = False

            hold = max(HOLD_TIME, 0.25)
            active = {k: now - last_seen[k] < hold for k in last_seen}
            t_alpha = max(0.0, min(1.0, (2.5 - (now - toast[1])) / 0.5))
            draw_hud(frame, S, active, show_help, fps, toast[0], t_alpha)

            if need_resize:
                cv2.resizeWindow(WIN, w, h)
                need_resize = False
            cv2.imshow(WIN, frame)
            shown = True

            key = cv2.waitKey(1) & 0xFF
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("q"):
                break
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    WIN, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                if not fullscreen:
                    need_resize = True
            elif key in (ord("+"), ord("=")):
                display_width = min(1600, display_width + 160)
                need_resize = True
            elif key in (ord("-"), ord("_")):
                display_width = max(640, display_width - 160)
                need_resize = True
            elif key == ord("s"):
                show_skeleton = not show_skeleton
            elif key == ord("h"):
                show_help = not show_help
            elif key == ord("p"):
                shot_pending = True
            elif key == ord("c"):
                if not change_camera():
                    return
                prev = time.perf_counter()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()