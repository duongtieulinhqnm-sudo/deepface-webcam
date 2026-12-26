"""Nhận diện cảm xúc thời gian thực. Nhấn Q hoặc ESC để thoát."""
import math
import threading
import time
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from deepface import DeepFace

CAMERA_INDEX = 0
WINDOW = "Emotion Cam"
PANEL_W, HEIGHT = 380, 720

# key: (tên hiển thị, màu RGB)
EMOTIONS = {
    "happy": ("Vui vẻ", (255, 202, 58)),
    "neutral": ("Bình thường", (160, 174, 192)),
    "surprise": ("Ngạc nhiên", (255, 146, 76)),
    "sad": ("Buồn", (76, 154, 255)),
    "angry": ("Tức giận", (255, 89, 94)),
    "fear": ("Sợ hãi", (167, 124, 255)),
    "disgust": ("Ghê tởm", (110, 201, 112)),
}
BG, TRACK = (18, 22, 33), (38, 44, 60)
WHITE, MUTED = (240, 243, 250), (135, 145, 168)


@lru_cache(maxsize=None)
def font(size, bold=False):
    names = (["C:/Windows/Fonts/segoeuib.ttf", "DejaVuSans-Bold.ttf"] if bold
             else ["C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf"])
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


class Camera(threading.Thread):
    """Đọc webcam ở luồng riêng, luôn giữ khung hình mới nhất."""

    def __init__(self):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.frame, self.seq, self.running = None, 0, True

    def run(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            frame = cv2.flip(frame, 1)
            if frame.shape[0] != HEIGHT:
                w = int(frame.shape[1] * HEIGHT / frame.shape[0])
                frame = cv2.resize(frame, (w, HEIGHT))
            self.frame, self.seq = frame, self.seq + 1
        self.cap.release()


class Analyzer(threading.Thread):
    """Tìm khuôn mặt và phân tích cảm xúc mà không làm khựng video."""

    def __init__(self, camera):
        super().__init__(daemon=True)
        self.camera, self.running = camera, True
        self.box, self.scores, self.last_seen = None, None, 0.0
        self.status = "Đang tải mô hình..."
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def analyze(self, face):
        result = DeepFace.analyze(face, actions=["emotion"], detector_backend="skip",
                                  enforce_detection=False, silent=True)
        return result[0]["emotion"]

    def run(self):
        try:
            self.analyze(np.zeros((224, 224, 3), np.uint8))  # làm nóng mô hình
        except Exception as e:
            print("Không tải được mô hình:", e)
            self.status = "Lỗi tải mô hình, xem Terminal"
            return
        self.status = "Đang tìm khuôn mặt..."
        done = 0
        while self.running:
            frame, seq = self.camera.frame, self.camera.seq
            if frame is None or seq == done:
                time.sleep(0.005)
                continue
            done = seq
            gray = cv2.cvtColor(cv2.resize(frame, None, fx=0.5, fy=0.5), cv2.COLOR_BGR2GRAY)
            faces = self.detector.detectMultiScale(gray, 1.15, 6, minSize=(60, 60))
            if len(faces) == 0:
                if time.time() - self.last_seen > 0.6:
                    self.box, self.scores = None, None
                    self.status = "Đang tìm khuôn mặt..."
                continue
            x, y, w, h = (int(v) * 2 for v in max(faces, key=lambda f: f[2] * f[3]))
            try:
                self.scores = self.analyze(frame[y:y + h, x:x + w])
                self.box, self.last_seen = (x, y, w, h), time.time()
            except Exception as e:
                print("Lỗi phân tích:", e)
                time.sleep(0.5)


@lru_cache(maxsize=16)
def label_sprite(key):
    name, color = EMOTIONS[key]
    f = font(30, True)
    width = int(f.getlength(name)) + 44
    img = Image.new("RGBA", (width, 54), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, width - 1, 53), 27, fill=color + (240,))
    d.text((width / 2, 26), name, font=f, fill=BG, anchor="mm")
    rgba = np.array(img)
    return rgba[:, :, 2::-1].astype(np.float32), rgba[:, :, 3:].astype(np.float32) / 255


def draw_face(frame, box, key):
    x, y, w, h = (int(v) for v in box)
    color = EMOTIONS[key][1][::-1]
    s = max(20, w // 5)
    for cx, cy, dx, dy in ((x, y, 1, 1), (x + w, y, -1, 1),
                           (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
        cv2.line(frame, (cx, cy), (cx + dx * s, cy), color, 4, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * s), color, 4, cv2.LINE_AA)
    rgb, alpha = label_sprite(key)
    lh, lw = alpha.shape[:2]
    lx = max(0, min(x + (w - lw) // 2, frame.shape[1] - lw))
    ly = max(0, min(y - lh - 14, frame.shape[0] - lh))
    roi = frame[ly:ly + lh, lx:lx + lw]
    roi[:] = (rgb * alpha + roi * (1 - alpha)).astype(np.uint8)


def draw_panel(values, key, status):
    img = Image.new("RGB", (PANEL_W, HEIGHT), BG)
    d = ImageDraw.Draw(img)
    d.text((30, 28), "Phân tích cảm xúc", font=font(26, True), fill=WHITE)

    if key:
        name, color = EMOTIONS[key]
        d.text((30, 80), f"{values[key]:.0f}%", font=font(76, True), fill=color)
        d.text((32, 175), name, font=font(24), fill=WHITE)
    else:
        d.text((30, 120), status, font=font(22), fill=MUTED)

    y = 240
    for k, (name, color) in EMOTIONS.items():
        value = min(100.0, max(0.0, values[k]))
        d.text((30, y), name, font=font(18, k == key), fill=WHITE if k == key else MUTED)
        d.text((PANEL_W - 30, y), f"{value:.1f}%", font=font(18, True),
               fill=color if k == key else MUTED, anchor="ra")
        d.rounded_rectangle((30, y + 32, PANEL_W - 30, y + 42), 5, fill=TRACK)
        fill_w = (PANEL_W - 60) * value / 100
        if fill_w >= 10:
            d.rounded_rectangle((30, y + 32, 30 + fill_w, y + 42), 5, fill=color)
        y += 62

    d.text((30, HEIGHT - 34), "Nhấn Q hoặc ESC để thoát", font=font(15), fill=MUTED)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def main():
    camera = Camera()
    if not camera.cap.isOpened():
        print("Không mở được webcam. Hãy đóng ứng dụng khác đang dùng camera.")
        return
    camera.start()
    analyzer = Analyzer(camera)
    analyzer.start()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, 1280 + PANEL_W, HEIGHT)

    values = {k: 0.0 for k in EMOTIONS}
    box, key, shown_seq, last = None, None, 0, time.time()
    try:
        while True:
            if camera.seq != shown_seq:
                shown_seq = camera.seq
                frame = camera.frame.copy()
                now = time.time()
                ease = 1 - math.exp(-(now - last) * 9)  # độ mượt, tăng = phản ứng nhanh hơn
                last = now

                scores, target = analyzer.scores, analyzer.box
                for k in values:
                    values[k] += ((scores or {}).get(k, 0.0) - values[k]) * ease

                if scores and target:
                    box = (np.array(target, float) if box is None
                           else box + (np.array(target) - box) * min(1.0, ease * 1.6))
                    best = max(values, key=values.get)
                    # chỉ đổi nhãn khi chênh lệch rõ, tránh nhấp nháy
                    if key is None or values[best] > values[key] + 4:
                        key = best
                    draw_face(frame, box, key)
                else:
                    box, key = None, None

                panel = draw_panel(values, key, analyzer.status)
                cv2.imshow(WINDOW, np.hstack((frame, panel)))

            pressed = cv2.waitKey(5) & 0xFF
            if pressed in (ord("q"), ord("Q"), 27):
                break
            if shown_seq and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        analyzer.running = camera.running = False
        camera.join(timeout=2)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()